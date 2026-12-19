"""Collect aligned telemetry for the camera study, not a privileged student evaluation."""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path
from statistics import median

import torch
import tyro
from distill import student_policy

from kartsim_gym import KARTSIM_COMMIT, actions, observation
from kartsim_gym.baselines import ppo
from kartsim_gym.camera_rgb import TeacherCameraEnv
from kartsim_gym.manifest import file_sha256

SEED = 999
LIMIT = 4096
LEFT = actions.STEER.index("left")


def command(choice):
    steer, accel, *buttons = choice
    keys = [actions.STEER[steer], actions.ACCEL[accel]]
    keys.extend(k for k, on in zip(actions.HEAD_NAMES[2:], buttons, strict=True) if on)
    return "+".join(keys)


def sensors(state):
    s = dict(zip(observation.NAMES, state.tolist(), strict=True))
    return {
        "forward_kmh": round(s["forward_speed"] * 216, 2),
        "wall": int(s["wall_contact"]),
        "ahead_m": round(s["ray+0_distance"] * 80, 2),
        "ray_offset_m90_m": round(s["ray-90_distance"] * 80, 2),
        "ray_offset_p90_m": round(s["ray+90_distance"] * 80, 2),
        "gate_forward_m": round(s["gate0_forward"] * 100, 2),
        "gate_right_m": round(s["gate0_right"] * 100, 2),
    }


@torch.no_grad()
def trace(env, teacher, student, left):
    """Mirror distill.rollout; log the state BEFORE each action, including forced steps."""
    frame, info = env.reset(seed=SEED)
    rows = []
    changed = forced = 0
    for i in range(LIMIT):
        if (info["decision_id"], info["sim_time_ms"]) != (i, 32 * i):
            raise RuntimeError("misaligned pre-action state")
        state = env.teacher_state()
        advice = teacher(state[None])[0]
        proposed = student(frame) if student is not None else advice
        applied = proposed.copy()
        override = left and 100 <= i < 108
        if override:
            forced += 1
            changed += int(proposed[0] != LEFT)
            applied[0] = LEFT
        rows.append(
            {
                "decision": i,
                "sim_ms": info["sim_time_ms"],
                "progress_m": info.get("progress") if i else None,
                **sensors(state),
                "proposed": command(proposed),
                "forced": int(override),
                "applied": command(applied),
                "ppo": command(advice),
            }
        )
        frame, _, term, trunc, info = env.step(applied)
        if term or trunc:
            return rows, {
                "outcome": info["outcome"],
                "progress_m": info.get("progress"),
                "seconds": info["race_time"] if info["finished"] else None,
                "decisions": len(rows),
                "forced": forced,
                "changed": changed,
            }
    raise RuntimeError(f"replay exceeded {LIMIT} decisions")


def divergence(rows, reference):
    """First sustained 10 m separation at equal decision times, not equal locations."""
    streak = 0
    for i in range(1, min(len(rows), len(reference))):
        a, b = rows[i].get("progress_m"), reference[i].get("progress_m")
        streak = streak + 1 if a is not None and b is not None and abs(a - b) >= 10 else 0
        if streak == 8:
            return {"driver": rows[i - 7], "reference": reference[i - 7]}
    return None


def stall(rows, result):
    """Terminal suffix with <=3 m net gain in every sliding 32-decision window."""
    if len(rows) <= 32 or result["outcome"] == "finished":
        return None
    progress = [r.get("progress_m") for r in rows] + [result.get("progress_m")]
    start = len(rows) - 32
    # Never extend the suffix across a gap in the recorded telemetry.
    if None in progress[start:]:
        return None
    while start > 0 and progress[start] is not None and progress[start + 32] - progress[start] <= 3:
        start -= 1
    tail = rows[start + 1 :]
    if len(tail) < 32:
        return None
    return {
        "start": tail[0],
        "steps": len(tail),
        "gain_m": round(result["progress_m"] - tail[0]["progress_m"], 3),
        "wall_steps": sum(r["wall"] for r in tail),
        "median_forward_kmh": round(median(r["forward_kmh"] for r in tail), 2),
        **{
            key: {
                "steer": Counter(r[key].split("+")[0] for r in tail),
                "drift": sum("drift" in r[key] for r in tail),
                "forward": sum("forward" in r[key] for r in tail),
            }
            for key in ("applied", "ppo")
        },
    }


def describe(rows, result, saved):
    contacts = [r for r in rows if r["wall"]]
    recorded = (r for r in rows[1:] if r.get("progress_m") is not None)
    peak = max(recorded, key=lambda r: r["progress_m"], default=None)
    tail = rows[-32:]
    start, end = tail[0].get("progress_m"), result.get("progress_m")
    gain = round(end - start, 3) if start is not None and end is not None else None
    # Match distill.rollout's saved precision without quantizing the diagnostic inputs.
    study_result = {**result, "progress_m": round(end, 3) if end is not None else None}
    return {
        "result": study_result,
        "saved": saved,
        "matches_saved": study_result == saved if saved is not None else None,
        "first_wall": contacts[0] if contacts else None,
        "wall_steps": len(contacts),
        "pre_action_peak": peak,
        "stall": stall(rows, result),
        "last": rows[-1],
        "last_32": {
            "steps": len(tail),
            "gain_m": gain,
            "wall_steps": sum(r["wall"] for r in tail),
            "applied": Counter(r["applied"] for r in tail),
            "ppo": Counter(r["ppo"] for r in tail),
        },
    }


def diagnose(
    study: Path = Path("runs/colab-dagger-1218a/out/study"),
    teacher: Path = Path("runs/pack-dagger/init.pt"),
    data: Path = Path("runs/demos-v1"),
    out: Path = Path("runs/diagnose-student"),
):
    """Replay checkpoints into a new output directory; save no images."""
    if out.exists() or out.is_symlink():
        raise FileExistsError(f"diagnosis requires a new output directory: {out}")
    summary = json.loads((study / "summary.json").read_text())
    base = summary["base"]
    local = json.loads((data / "dataset.json").read_text())
    track = summary["track"]
    if (
        summary["schema"] != "camera-dagger-v1"
        or base["pin"] != KARTSIM_COMMIT
        or base["checkout"] != KARTSIM_COMMIT
        or base["track"] != track
        or any(base[k] != local[k] for k in ("track", "teacher_sha256", "pin", "checkout"))
    ):
        raise ValueError("incompatible study or demo manifest")
    final = summary["rounds"][2]
    paths = {"ppo": teacher, "initial": study / "initial.pt"}
    hashes = {"ppo": base["teacher_sha256"], "initial": summary["initial_sha256"]}
    saved = {"initial": summary["initial_races"]}
    for arm in ("teacher_only", "dagger"):
        paths[arm] = study / f"{arm}-3.pt"
        hashes[arm] = final[arm]["fit"]["sha256"]
        saved[arm] = final[arm]["races"]
    if any(file_sha256(path) != hashes[arm] for arm, path in paths.items()):
        raise ValueError("checkpoint does not match saved study")
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    policy = ppo.load(teacher)[0].eval().as_policy(True)
    races = {}
    traces = {}
    with TeacherCameraEnv(track, width=48, height=27, auto_setup=False) as env:
        if env.workspace.upstream.commit != KARTSIM_COMMIT:
            raise ValueError("simulator checkout changed")
        for arm, path in paths.items():
            races[arm] = {}
            for case in ("clean", "left"):
                left = case == "left"
                student = None if arm == "ppo" else student_policy(path)
                rows, result = trace(env, policy, student, left)
                traces[arm, case] = rows
                original = saved[arm][case if left else "none"] if arm in saved else None
                report = describe(rows, result, original)
                if arm != "ppo":
                    report["vs_ppo"] = divergence(rows, traces["ppo", case])
                if left:
                    report["vs_clean"] = divergence(rows, traces[arm, "clean"])
                races[arm][case] = report
                print(
                    arm,
                    case,
                    report["result"],
                    "matches_saved:",
                    report["matches_saved"],
                    flush=True,
                )
    report = {
        "schema": "camera-diagnosis-v1",
        "track": track,
        "seed": SEED,
        "checkpoint_sha256": hashes,
        "demo_manifest_matches": local == base,
        "protocol": "48x27 JS; left overrides only steering at decisions 100..107 inclusive.",
        "timing": "Pre-action; reset progress unavailable. Result includes the terminal step.",
        "divergence": "First of 8 consecutive decisions >=10 m apart at equal simulated time.",
        "stall": "Terminal suffix with <=3 m net gain per sliding 32 decisions, including regression.",
        "applied": "Commands sent to the simulator, not measurements of kart motion.",
        "ppo": "Greedy state policy. On student states, advice only; no intervention tested.",
        "races": races,
    }
    with (out / "trace.csv").open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["driver", "case", *traces["ppo", "clean"][0]])
        writer.writeheader()
        for (arm, case), rows in traces.items():
            writer.writerows({"driver": arm, "case": case, **row} for row in rows)
    with (out / "summary.json").open("x") as f:
        f.write(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    tyro.cli(diagnose)
