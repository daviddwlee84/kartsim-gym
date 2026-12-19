"""Paired recovery probes on final DAgger trajectories; not student evaluation scores."""

from __future__ import annotations

import json
import time
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import torch
import tyro
from distill import student_policy

from kartsim_gym import KARTSIM_COMMIT, EnvConfig, actions, observation
from kartsim_gym.baselines import ppo
from kartsim_gym.camera_rgb import TeacherCameraEnv
from kartsim_gym.manifest import file_sha256

TRACK = "village_R01"
RESET = 999
LEFT = actions.STEER.index("left")
STEP_MS = 32
WINDOW_MS = 12_000


@dataclass(frozen=True)
class Decision:
    frame_hash: bytes
    state_hash: bytes
    progress: float
    wall: bool
    forward_kmh: float
    proposed: int
    student_action: int  # After any steering override, before a possible handoff.


def candidates(rows, terminal, left):
    """Select pre-action indices using only the failed control. Keep overlapping tags."""
    if terminal["outcome"] not in ("noProgress", "stuck", "fell"):
        return {}
    cuts = {}
    start = 108 if left else 1  # No handoff during a disturbance or at reset.
    wall = next((i for i, row in enumerate(rows) if row.wall), None)
    if wall is not None:
        for i, tag in ((wall, "first_wall"), (wall + 16, "wall_plus_16")):
            if start <= i < len(rows):
                cuts.setdefault(i, []).append(tag)
    late = len(rows) - 32
    if late >= start and terminal["progress"] - rows[late].progress <= 3:
        cuts.setdefault(late, []).append("late_stall")
    return cuts


def window(packets, cut):
    """Use simulator time, including a possible half-step terminal packet."""
    start = packets[cut]
    deadline = start["sim_time_ms"] + WINDOW_MS
    after = [
        p for p in packets[cut + 1 : cut + 1 + WINDOW_MS // STEP_MS] if p["sim_time_ms"] <= deadline
    ]
    end = after[-1] if after else start
    gains = [p["progress"] - start["progress"] for p in after]
    hit = next(
        (
            p["sim_time_ms"] - start["sim_time_ms"]
            for p, gain in zip(after, gains, strict=True)
            if gain >= 100
        ),
        None,
    )
    outcome = end.get("outcome")
    success = hit is not None or outcome == "finished"
    # An in-game failure is absorbing, unlike an administrative time limit.
    censored = not success and end["sim_time_ms"] < deadline and outcome in (None, "truncated")
    return {
        "success": None if censored else success,
        "outcome": outcome,
        "hit_100_ms": hit,
        "exposure_ms": end["sim_time_ms"] - start["sim_time_ms"],
        "steps": len(after),
        "max_gain_m": round(max(gains, default=0), 3),
        "end_gain_m": round(end["progress"] - start["progress"], 3),
    }


def paired(control, teacher):
    if control is None or teacher is None:
        return "censored"
    if control:
        return "both" if teacher else "harm"
    return "save" if teacher else "neither"


@torch.no_grad()
def drive(env, student, left, *, reference=None, cut=None, teacher=None):
    """Replay through the cut inclusively, switching policies BEFORE its action."""
    frame, info = env.reset(seed=RESET)
    rows, packets, ids = [], [info], []
    forced = changed = 0
    limit = EnvConfig().eval_steps() if cut is None else cut + WINDOW_MS // STEP_MS
    for i in range(limit):
        if (info["decision_id"], info["sim_time_ms"]) != (i, STEP_MS * i):
            raise RuntimeError("misaligned camera decision")
        state = env.teacher_state()
        if cut is None or i <= cut:
            choice = student(frame).copy()
            proposal = int(actions.encode(choice))
            if left and 100 <= i < 108:
                forced += 1
                changed += int(choice[0] != LEFT)
                choice[0] = LEFT
            row = Decision(
                sha256(frame).digest(),
                sha256(state).digest(),
                info["progress"] if i else 0.0,
                bool(state[observation.index("wall_contact")]),
                float(state[observation.index("forward_speed")]) * 216,
                proposal,
                int(actions.encode(choice)),
            )
            if cut is not None and row != reference[i]:
                raise RuntimeError(f"prefix mismatch at decision {i}")
            rows.append(row)
        if cut is not None and i >= cut:
            choice = teacher(state[None])[0]
            ids.append(int(actions.encode(choice)))
        frame, _, term, trunc, info = env.step(choice)
        packets.append(info)
        if term or trunc:
            if cut is not None and i < cut:
                raise RuntimeError("prefix terminated before handoff")
            break
    if cut is not None:
        return window(packets, cut), ids
    result = {
        "outcome": info["outcome"],
        "progress_m": round(info["progress"], 3),
        "seconds": info["race_time"] if info["finished"] else None,
        "decisions": len(rows),
        "forced": forced,
        "changed": changed,
    }
    return rows, packets, result


def probe(env, model, teacher, case, saved):
    left = case == "left"
    rows, packets, result = drive(env, student_policy(model), left)
    if result != saved:
        raise ValueError(f"control mismatch for {case}: {result} != {saved}")
    pairs = []
    for cut, tags in candidates(rows, packets[-1], left).items():
        control = window(packets, cut)
        expert, ids = drive(
            env, student_policy(model), left, reference=rows, cut=cut, teacher=teacher
        )
        row = rows[cut]
        pairs.append(
            {
                "decision": cut,
                "tags": tags,
                "verified_prefix_steps": cut,
                "matched_pre_action_states": cut + 1,
                "progress_m": row.progress,
                "wall": row.wall,
                "forward_kmh": round(row.forward_kmh, 3),
                "student_id": row.student_action,
                "teacher_first_ids": ids[:8],
                "control": control,
                "teacher": expert,
                "paired": paired(control["success"], expert["success"]),
            }
        )
    return {"case": case, "verified_control": result, "pairs": pairs}


def audit(
    study101: Path = Path("runs/colab-dagger-1218a/out/study"),
    study201: Path = Path("runs/replica-201a/out/study"),
    teacher: Path = Path("runs/pack-dagger/init.pt"),
    out: Path = Path("runs/audit-expanded"),
):
    """Audit 48x27 JS handoffs from two final students. Requires a fresh directory."""
    started = time.monotonic()
    torch.set_num_threads(1)
    out.mkdir(parents=True, exist_ok=False)
    digest = file_sha256(teacher)
    races = []
    with TeacherCameraEnv(TRACK, width=48, height=27, auto_setup=False) as env:
        if env.workspace.upstream.commit != KARTSIM_COMMIT:
            raise ValueError("simulator checkout changed")
        for seed, study in ((101, study101), (201, study201)):
            source = study / "summary.json"
            summary = json.loads(source.read_text())
            base = summary["base"]
            final = summary["rounds"][-1]["dagger"]
            model = study / "dagger-3.pt"
            if not (
                summary["schema"] == "camera-dagger-v1"
                and summary["seed"] == seed
                and len(summary["rounds"]) == 3
                and summary["track"] == base["track"] == TRACK
                and base["pin"] == base["checkout"] == KARTSIM_COMMIT
                and digest == base["teacher_sha256"]
                and file_sha256(model) == final["fit"]["sha256"]
            ):
                raise ValueError(f"incompatible study or checkpoint for seed {seed}")
            expert = ppo.load(teacher)[0].eval().as_policy(deterministic=True)
            for case in ("none", "left"):
                race = probe(env, model, expert, case, final["races"][case])
                race.update(
                    study_seed=seed,
                    study_sha256=file_sha256(source),
                    student_sha256=final["fit"]["sha256"],
                )
                races.append(race)
                print(seed, case, [(p["decision"], p["paired"]) for p in race["pairs"]], flush=True)
    pairs = [p for race in races for p in race["pairs"]]
    counts = Counter(p["paired"] for p in pairs)
    totals = {
        "verified_controls": len(races),
        "matched_pairs": len(pairs),
        "paired": {k: counts[k] for k in ("save", "harm", "both", "neither", "censored")},
        "control_steps": sum(r["verified_control"]["decisions"] for r in races),
        "verified_prefix_steps": sum(p["verified_prefix_steps"] for p in pairs),
        "teacher_steps": sum(p["teacher"]["steps"] for p in pairs),
        "elapsed_s": round(time.monotonic() - started, 2),
    }
    report = {
        "schema": "camera-recovery-audit-v1",
        "track": TRACK,
        "pin": KARTSIM_COMMIT,
        "teacher_sha256": digest,
        "reset_seed": RESET,
        "window_ms": WINDOW_MS,
        "protocol": "48x27 JS. Left forces steering at 100..107. Greedy PPO from pre-action cut.",
        "endpoint": "Gain >=100 m or finish within window. Early game failure absorbs; short incomplete observations are censored unless already successful.",
        "limits": "No manual rescue; simulator auto-rescue may contribute. Overlapping windows on failed trajectories, not independent races or completion scores.",
        "totals": totals,
        "races": races,
    }
    with (out / "summary.json").open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")
    print(json.dumps(totals))


if __name__ == "__main__":
    tyro.cli(audit)
