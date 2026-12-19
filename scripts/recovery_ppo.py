"""Matched native PPO pilot on the training track; contrast practice starts and wall costs."""

from __future__ import annotations

import json
import time
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
import tyro
from distill import student_policy

from kartsim_gym import KARTSIM_COMMIT, EnvConfig, KartSimEnv, actions, observation, runtime
from kartsim_gym.backend import KRL1Process
from kartsim_gym.baselines import ppo
from kartsim_gym.camera_rgb import TeacherCameraEnv
from kartsim_gym.config import preset
from kartsim_gym.evaluate import EVAL_SEED
from kartsim_gym.manifest import file_sha256
from kartsim_gym.settings import Settings

TRACK = "village_R01"
STANDING_SEED = 42000
WINDOW = 375  # 12 seconds at repeat 2
STARTS = 32
DECISIONS = 65536
HANDOFFS = (("left", 143), ("left", 300), ("none", 600))
WALL = observation.index("wall_contact")
SPEED = observation.index("forward_speed")


def arms(init: Path, out: Path):
    practice = {"official": 0.0, "flying_start": False, "weak_start": 0.8, "episode_steps": WINDOW}
    overrides = {
        "standard": {},
        "standing": practice,
        "shaped": {**practice, "wall_penalty": 0.8, "wall_speed_penalty": 0.6},
    }
    return {
        name: ppo.Args(
            track=TRACK,
            init=init,
            out=out / name,
            engine="native",
            chain="polish",
            num_workers=1,
            envs_per_worker=32,
            threads=1,
            rollout=128,
            minibatch=1024,
            rounds=16,
            eval_every=16,
            seed=7,
            lr=2e-4,  # polish halves this
            config_overrides=changes,
        )
        for name, changes in overrides.items()
    }


def perturb(choice, case, step):
    if case == "none" or not 100 <= step < 108:
        return False
    steering = actions.STEER.index(case)
    changed = int(choice[0]) != steering
    choice[0] = steering
    return changed


def student_prefixes(student):
    """Capture actions and aligned state checks only; no RGB frames leave the camera loop."""
    prefixes = {}
    with TeacherCameraEnv(TRACK, width=48, height=27, auto_setup=False) as env:
        for case in dict.fromkeys(case for case, _ in HANDOFFS):
            act = student_policy(student)
            frame, _ = env.reset(seed=EVAL_SEED)
            prefix = []
            for step in range(max(n for name, n in HANDOFFS if name == case)):
                choice = act(frame).copy()
                changed = perturb(choice, case, step)
                frame, _, term, trunc, info = env.step(choice)
                if term or trunc:
                    raise RuntimeError("student ended before the planned handoff")
                prefix.append((choice, env.teacher_state(), info["progress"], changed))
            prefixes[case] = prefix
    return prefixes


def drive(env, policy, case, prefix=()):
    """Replay a fixed student prefix or drive from reset. Never perturb after a handoff."""
    obs, _ = env.reset(seed=EVAL_SEED)
    changed = contacts = 0
    progress = 0.0
    for i, (choice, state, expected, altered) in enumerate(prefix):
        obs, _, term, trunc, info = env.step(choice)
        progress = info["progress"]
        if term or trunc or progress != expected or not np.array_equal(obs, state):
            raise RuntimeError(f"camera/native prefix mismatch after decision {i}")
        contacts += int(obs[WALL] > 0)
        changed += altered
    handoff = {
        "verified_steps": len(prefix),
        "wall_steps": contacts,
        "wall": bool(obs[WALL]),
        "forward_kmh": float(obs[SPEED]) * 216,
        "progress_m": progress,
        "state_sha256": sha256(obs.tobytes()).hexdigest(),
    }
    hit = None
    for i in range(len(prefix), EnvConfig().eval_steps()):
        choice = policy(obs[None])[0].copy()
        if not prefix:
            changed += perturb(choice, case, i)
        obs, _, term, trunc, info = env.step(choice)
        elapsed = i + 1 - len(prefix)
        if hit is None and elapsed <= WINDOW and info["progress"] - progress >= 100:
            hit = elapsed * 32
        if term or trunc:
            return {
                "outcome": info["outcome"],
                "seconds": info["race_time"] if info["finished"] else None,
                "progress_m": info["progress"],
                "decisions": i + 1,
                "steering_changes": changed,
                "handoff": handoff if prefix else None,
                "hit_100_ms": hit if prefix else None,
            }
    raise RuntimeError("missing terminal packet")


def standing(ws, policy):
    """First 100 m of each initial practice episode, excluding SAME_STEP autoresets."""
    config = EnvConfig(official=0.0, flying_start=False, episode_steps=WINDOW)
    with KRL1Process(ws, TRACK, STARTS, STANDING_SEED, config, engine="native") as proc:
        obs = proc.reset()
        fingerprint = sha256(obs.tobytes()).hexdigest()
        active = np.ones(STARTS, dtype=bool)
        wall = np.zeros(STARTS, dtype=bool)
        times = np.zeros(STARTS, dtype=int)
        for i in range(WINDOW):
            block = proc.step(actions.encode(policy(obs)))
            ended = block.done != 0
            obs = np.where(ended[:, None], block.final_obs, block.obs)
            wall |= active & (obs[:, WALL] > 0)
            passed = active & (block.progress >= 100)
            times[passed] = (i + 1) * 32
            active &= ~(ended | passed)
            if not active.any():
                break
    return {
        "initial_sha256": fingerprint,
        "clear": int(np.count_nonzero(times)),
        "wall_before_or_at_clear": int(wall.sum()),
        "hit_100_ms": [int(t) or None for t in times],
    }


def evaluate(ws, path, prefixes):
    policy = ppo.load(path)[0].eval().as_policy(deterministic=True)
    starts = standing(ws, policy)
    with KartSimEnv(TRACK, mode="eval", engine="native", workspace=ws, auto_setup=False) as env:
        races = {case: drive(env, policy, case) for case in ("none", "left", "right")}
        rescues = {
            f"{case}-{n}": drive(env, policy, case, prefixes[case][:n]) for case, n in HANDOFFS
        }
    return {
        "checkpoint": str(path),
        "sha256": file_sha256(path),
        "official": races,
        "standing": starts,
        "handoffs": rescues,
    }


def study(
    out: Path = Path("runs/recovery-ppo-mini"),
    init: Path = Path("runs/pack-dagger/init.pt"),
    student: Path = Path("runs/colab-dagger-1218a/out/study/dagger-3.pt"),
):
    """Run the fixed three-arm comparison once, in a new output directory."""
    started = time.monotonic()
    torch.set_num_threads(1)
    if out.exists():
        raise FileExistsError(out)
    ws = runtime.workspace((TRACK,), auto_setup=False)
    if ws.upstream.commit != KARTSIM_COMMIT or Settings().mlflow:
        raise RuntimeError("requires pinned offline workspace and disabled tracking")
    plan = arms(init, out)
    manifest = {
        "track": TRACK,
        "pin": KARTSIM_COMMIT,
        "init_sha256": file_sha256(init),
        "student": str(student),
        "student_sha256": file_sha256(student),
        "trainer_sha256": file_sha256(Path(ppo.__file__)),
        "script_sha256": file_sha256(Path(__file__)),
        "configs": {k: asdict(preset(v.chain, **v.config_overrides)) for k, v in plan.items()},
        "decisions_per_arm": DECISIONS,
        "eval_seed": EVAL_SEED,
        "standing_seed": STANDING_SEED,
        "standing_count": STARTS,
        "handoffs": HANDOFFS,
        "intervention": "Override steering only at [100,108) for left/right.",
        "hit_100_ms": "First +100 m within 375 decisions after reset or handoff; null on miss.",
    }
    out.mkdir(parents=True)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    prefixes = student_prefixes(student)
    results = {"initial": evaluate(ws, init, prefixes)}
    for name, args in plan.items():
        summary = ppo.train(args)
        if summary["decisions"] != DECISIONS or summary["rounds"] != args.rounds:
            raise RuntimeError("training budget mismatch")
        row = evaluate(ws, args.out / "last.pt", prefixes)
        if row["standing"]["initial_sha256"] != results["initial"]["standing"]["initial_sha256"]:
            raise RuntimeError("unpaired standing starts")
        results[name] = row
    report = {"elapsed_s": time.monotonic() - started, "arms": results}
    (out / "study.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(out / "study.json", report["elapsed_s"], flush=True)


if __name__ == "__main__":
    tyro.cli(study)
