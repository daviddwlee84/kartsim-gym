"""Paired V6 takeover diagnostic only: no training, autonomous scores or recordings.

Run once per study with a fresh output directory. Check checkpoint hashes against
that study, not another seed's weights. Replaying its saved unassisted race at the
same reset seed checks consistency; it does not add an independent training seed.
"""

from __future__ import annotations

import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
import tyro
from distill import student_policy

from kartsim_gym import KARTSIM_COMMIT, EnvConfig, actions, observation
from kartsim_gym.baselines import ppo
from kartsim_gym.baselines.takeover import Takeover
from kartsim_gym.camera_rgb import TeacherCameraEnv
from kartsim_gym.manifest import file_sha256

SEED = 999
SPEED = observation.index("forward_speed")
WALL = observation.index("wall_contact")


@torch.no_grad()
def race(env, student, teacher, steer, *, guard=None):
    """Keep pre-action fingerprints in memory only, for the paired prefix check."""
    if guard is not None:
        guard.reset()
    frame, info = env.reset(seed=SEED)
    trace = []
    bursts = []
    forced = changed = effective = 0
    active = False
    first_effect = None
    limit = EnvConfig().eval_steps()
    for i in range(limit):
        if (info["decision_id"], info["sim_time_ms"]) != (i, 32 * i):
            raise RuntimeError(f"misaligned pre-action state at {i}")
        progress = info["progress"] if i else 0.0
        state = env.teacher_state()
        proposed = student(frame)
        requested = guard is not None and guard.request(
            progress_m=progress, forward_kmh=float(state[SPEED]) * 216, wall=bool(state[WALL])
        )
        choice = teacher(state[None])[0].copy() if requested else proposed.copy()
        # Compare against what the student alone would execute under the same disturbance.
        student_only = proposed.copy()
        if steer and 100 <= i < 108:
            forced += 1
            changed += int(choice[0] != steer)
            choice[0] = student_only[0] = steer
        if requested and not np.array_equal(choice, student_only):
            effective += 1
            if first_effect is None:
                first_effect = i
        trace.append(
            (
                sha256(frame).digest(),
                sha256(state).digest(),
                progress,
                tuple(proposed),
                tuple(choice),
            )
        )
        if requested and not active:
            bursts.append({"start": i, "steps": 0, "duration_ms": 0, "start_m": progress})
        active = requested
        frame, _, term, trunc, info = env.step(choice)
        if requested:
            burst = bursts[-1]
            burst["steps"] += 1
            burst["duration_ms"] += info["sim_time_ms"] - 32 * i
            burst["end_m"] = info["progress"]
        if term or trunc:
            result = {
                "outcome": info["outcome"],
                "progress_m": round(info["progress"], 3),
                "seconds": info["race_time"] if info["finished"] else None,
                "decisions": i + 1,
                "forced": forced,
                "changed": changed,
            }
            return (
                result,
                trace,
                {
                    "bursts": bursts,
                    "interventions": len(bursts),
                    "requested_steps": sum(b["steps"] for b in bursts),
                    "duration_ms": sum(b["duration_ms"] for b in bursts),
                    "first_request": bursts[0]["start"] if bursts else None,
                    "first_effect": first_effect,
                    "effective_steps": effective,
                },
            )
    raise RuntimeError(f"diagnostic did not terminate within {limit} decisions")


def perturbation_status(steer, unassisted, assisted):
    """Like summarize_dagger, count any changed steering input per race, not requests."""
    if not steer:
        return None
    if unassisted["changed"] and assisted["changed"]:
        return "effective"
    if unassisted["changed"] or assisted["changed"]:
        return "partial"
    return "no_op"


def pair(env, path, teacher, steer, saved):
    baseline, before, _ = race(env, student_policy(path), teacher, steer)
    if baseline != saved:
        raise RuntimeError(f"unassisted replay differs from saved V6: {baseline} vs {saved}")
    assisted, after, stats = race(env, student_policy(path), teacher, steer, guard=Takeover())
    # Include the first affected observation and proposal, but not its applied action.
    i = stats["first_effect"]
    if i is None:
        # A masked teacher choice can change the override counter without changing physics.
        same = before == after and all(
            baseline[k] == assisted[k] for k in baseline if k != "changed"
        )
    else:
        same = i < len(before) and before[:i] == after[:i] and before[i][:-1] == after[i][:-1]
    if not same:
        raise RuntimeError("paired trajectories differ before effective intervention")
    return {
        "unassisted": baseline,
        "assisted": assisted,
        "perturbation_status": perturbation_status(steer, baseline, assisted),
        "matches_saved": True,
        "verified_prefix_steps": len(before) if i is None else i,
        "delta_progress_m": round(assisted["progress_m"] - baseline["progress_m"], 3),
        **stats,
    }


def pilot(
    study: Path = Path("runs/colab-dagger-1218a/out/study"),
    teacher: Path = Path("runs/pack-dagger/init.pt"),
    data: Path = Path("runs/demos-v1"),
    out: Path = Path("runs/bounded-pilot"),
):
    """Run six sequential JS races using the specified study seed's final DAgger student."""
    summary = json.loads((study / "summary.json").read_text())
    local = json.loads((data / "dataset.json").read_text())
    base = summary["base"]
    track = summary["track"]
    if (
        summary["schema"] != "camera-dagger-v1"
        or type(summary.get("seed")) is not int
        or summary["seed"] < 0
        or len(summary["rounds"]) != 3
        or base["schema"] != "aligned-teacher-v1"
        or base["pin"] != KARTSIM_COMMIT
        or base["checkout"] != KARTSIM_COMMIT
        or base["track"] != track
        or any(
            base[k] != local[k] for k in ("schema", "track", "teacher_sha256", "pin", "checkout")
        )
    ):
        raise ValueError("incompatible study or demo manifest")
    final = summary["rounds"][-1]["dagger"]
    path = study / "dagger-3.pt"
    if (
        file_sha256(path) != final["fit"]["sha256"]
        or file_sha256(teacher) != base["teacher_sha256"]
    ):
        raise ValueError("checkpoint does not match saved study")
    torch.set_num_threads(1)
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if (saved["mode"], saved["history"], saved["shape"]) != ("camera_rgb", 4, (27, 48, 3)):
        raise ValueError("expected a four-frame 48x27 camera student")
    expert = ppo.load(teacher)[0].eval().as_policy(deterministic=True)
    report = {
        "schema": "camera-assisted-diagnostic-v1",
        "protocol": (
            "Diagnostic only, not autonomous scores. Greedy PPO on request; steering override "
            "last at 100..107. perturbation_status: null for clean; effective, partial or no_op "
            "if steering changed in both, one or neither race, independent of takeover effects."
        ),
        "track": track,
        "pin": KARTSIM_COMMIT,
        "study_seed": summary["seed"],
        "reset_seed": SEED,
        "student_sha256": final["fit"]["sha256"],
        "teacher_sha256": base["teacher_sha256"],
        "demo_manifest_matches": local == base,
        "pairs": {},
    }
    out.mkdir(parents=True, exist_ok=False)
    with TeacherCameraEnv(track, width=48, height=27, auto_setup=False) as env:
        if env.workspace.upstream.commit != KARTSIM_COMMIT:
            raise ValueError("simulator checkout changed")
        for steer, case in enumerate(("clean", "left", "right")):
            saved_race = final["races"][actions.STEER[steer]]
            result = pair(env, path, expert, steer, saved_race)
            report["pairs"][case] = result
            print(case, result, flush=True)
    (out / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    tyro.cli(pilot)
