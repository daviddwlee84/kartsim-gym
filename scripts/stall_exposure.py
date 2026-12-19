"""Offline exposure check for the unchanged stall reward, not training or a policy comparison."""

from __future__ import annotations

import hashlib
import json
from contextlib import closing
from pathlib import Path

import numpy as np
from scripts import stall_penalty as sp

from kartsim_gym import KartSimVectorEnv, observation, runtime
from kartsim_gym.manifest import file_sha256

OUT = Path("runs/stall-exposure-mini")
SEED = 999
SPEED = observation.index("forward_speed")
CASES = ((None, 0), (12, 8), (12, 36), (50, 36), (200, 36), (600, 36))
BRAKE_LIMIT = 100
LOW_MPS = 1.25


def drive(env, policy, trigger, hold):
    """Brake straight to low forward speed, coast for hold decisions, then release."""
    obs, _ = env.reset(seed=SEED)
    initial = hashlib.sha256(obs.tobytes()).hexdigest()
    transitions, phases = [], []
    braking = coasting = 0
    progress = 0.0
    while True:
        phase = "teacher"
        if trigger is not None and (braking or coasting or progress >= trigger) and coasting < hold:
            if not coasting and braking < BRAKE_LIMIT and obs[0, SPEED] * 60 > LOW_MPS:
                phase = "brake"
                braking += 1
            else:
                phase = "coast"
                coasting += 1
        action = (
            policy(obs)
            if phase == "teacher"
            else np.array([[0, 2 if phase == "brake" else 0, 0, 0, 0]])
        )
        obs, reward, term, trunc, info = env.step(action)
        ended = term[0] or trunc[0]
        progress = float(info["progress"][0])
        phases.append(phase)
        transitions.append((reward, term, trunc, info, info["final_obs"] if ended else obs))
        if ended:
            return initial, phases, transitions


def score(phases, transitions):
    """Replay one complete episode after the race; event timing comes from StallReward."""
    transform = sp.StallReward(1, *sp.ARMS["penalty_bonus"])
    progress, raw, shaped, speeds = [], [], [], []
    window = bonus = None
    for step, transition in enumerate(transitions, 1):
        reward, _, _, info, obs = transition
        progress.append(float(info["progress"][0]))
        speeds.append(float(obs[0, SPEED]) * 60)
        raw.append(float(reward[0]))
        shaped.append(float(transform(*transition)[0]))
        if window is None and transform.counts["windows"]:
            segment = progress[-(sp.WINDOW + 1) :]
            window = {
                "step": step,
                "anchor_m": progress[-1],
                "min_m": min(segment),
                "span_m": max(segment) - min(segment),
            }
        if bonus is None and transform.counts["bonuses"] and window is not None:
            bonus = {
                "step": step,
                "phase": phases[step - 1],
                "progress_m": progress[-1],
                "age": step - window["step"],
                "gain_m": progress[-1] - window["anchor_m"],
            }
    forced = [i for i, phase in enumerate(phases) if phase != "teacher"]
    release = forced[-1] + 1 if forced else len(phases)
    row = {
        "first_override_step": forced[0] + 1 if forced else None,
        "teacher_resumes_step": release + 1 if release < len(phases) else None,
        "brake_steps": phases.count("brake"),
        "coast_steps": phases.count("coast"),
        "window": window,
        "bonus": bonus,
        "counts": transform.counts,
        "raw_return": sum(raw),
        "offline_return": sum(shaped),
        "outcome": str(info["episode"]["outcome"][0]),
        "final_progress_m": progress[-1],
        "race_s": float(info["race_time"][0]),
    }
    trace = {
        "phase": phases,
        "progress_m": progress,
        "forward_mps": speeds,
        "raw": raw,
        "offline": shaped,
    }
    return row, trace


def main():
    import torch

    from kartsim_gym.baselines import ppo

    torch.set_num_threads(1)
    ws = runtime.workspace((sp.TRACK,), auto_setup=False)
    if not ws.native_binary.is_file():
        raise RuntimeError("An existing native build is required")
    policy = ppo.load(sp.INIT)[0].as_policy(True)
    OUT.mkdir(exist_ok=False)
    rows = []
    report = {
        "command": "OMP_NUM_THREADS=1 UV_OFFLINE=1 uv run --no-sync python -m scripts.stall_exposure",
        "scope": "Artificial exposure only; deterministic specialist, no training. Shared clean control, not independent trials.",
        "track": sp.TRACK,
        "mode": "eval",
        "engine": "native",
        "vector_seed": SEED,
        "worker_seed": SEED * 100,
        "teacher": str(sp.INIT),
        "teacher_sha256": file_sha256(sp.INIT),
        "reward_sha256": file_sha256(Path(sp.__file__)),
        "simulator_commit": ws.upstream.commit,
        "protocol": f"1-based steps. After trigger: brake to <= {LOW_MPS} m/s forward or {BRAKE_LIMIT} steps, coast, hand back. Score penalty_bonus offline, including pre-reset terminal data.",
        "cases": rows,
    }
    env = KartSimVectorEnv(sp.TRACK, engine="native", mode="eval", workspace=ws, envs_per_worker=1)
    with closing(env):
        for trigger, hold in CASES:
            initial, phases, transitions = drive(env, policy, trigger, hold)
            row, trace = score(phases, transitions)
            observations = np.stack([t[-1] for t in transitions])
            if trigger is None:
                clean = observations
                report["initial_sha256"] = initial
            else:
                n = (row["first_override_step"] or len(phases) + 1) - 1
                if initial != report["initial_sha256"] or not np.array_equal(
                    clean[:n], observations[:n]
                ):
                    raise RuntimeError("Unmatched pre-intervention observations")
            filename = f"trace-{len(rows)}.npz"
            np.savez_compressed(OUT / filename, **trace)
            rows.append(dict(trigger_m=trigger, hold_steps=hold, trace=filename, **row))
            print(
                trigger,
                hold,
                row["window"],
                row["bonus"],
                row["outcome"],
                row["final_progress_m"],
                flush=True,
            )
            (OUT / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
