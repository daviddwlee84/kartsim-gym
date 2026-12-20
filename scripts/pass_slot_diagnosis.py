"""Replay the fixed R27 panel before separating crossing from held lead."""

from __future__ import annotations

import json
import resource
import tempfile
import time
from pathlib import Path

import same_base_opponent as r27
import torch
from handoff_control import diagnose
from novel_roads import freeze
from pass_feasibility import SLOTS, child_cpu, prepared_workspace
from pass_forks import HOLD, HORIZON, RESET
from peer_substitution import read

from kartsim_gym import KARTSIM_COMMIT, actions
from kartsim_gym.manifest import file_sha256
from kartsim_gym.pack_env import PackEnv

PROTOCOL = Path(__file__).resolve().parents[1] / "docs/research/pass-slot-diagnosis.md"
OUT = Path("runs/pass-slot-diagnosis")
ARCHIVE = "a3e214959a57608daf136dbe2e49726dbd72d534f7930aa76c3b4f5649dd2736"
BUDGET = 120


def archive(track_hash):
    contract = json.loads(PROTOCOL.read_text().split("```json\n", 1)[1].split("```", 1)[0])
    summary = read(r27.OUT / "summary.json", ARCHIVE)
    panel = read(r27.OUT / "panel.json", summary["panel_sha256"])
    plan = read(r27.OUT / "plan.json", panel["plan_sha256"])
    expected = {
        **r27.registration(),
        "track": r27.TRACK,
        "pin": KARTSIM_COMMIT,
        "track_sha256": track_hash,
        "expert": r27.PARENT,
        "single_141": r27.TRAINER,
        "reset": RESET,
        "slots": list(SLOTS),
        "hold": HOLD,
        "horizon": HORIZON,
    }
    if not plan.items() >= expected.items():
        raise ValueError("incompatible R27 inputs")
    histories, rows = panel["histories"], summary["rows"]
    counts = {
        "archive_sha256": ARCHIVE,
        "starts": len(histories),
        "approaches": len(rows),
        "non_triggers": sum(h["cut"] is None for h in histories),
    }
    result = r27.summarize(histories, plan["delays"], rows)
    if contract != counts or result != {k: summary[k] for k in result}:
        raise ValueError("unexpected R27 panel")
    tapes = []
    for h in histories:
        tape = read(r27.OUT / f"tape-{h['slot']}-{h['delay']}.json", h["tape_sha256"])
        if len(tape) != h["steps"]:
            raise ValueError("wrong tape length")
        tapes.append(tape)
    return {**counts, "source_plan": plan, "histories": histories, "rows": rows}, tapes


def reproduce(env, panel, tapes, expert, rival):
    rows, windows = [], []
    for case, tape in zip(panel["histories"], tapes, strict=True):
        h, race, contacts = r27.drive(env, expert, rival, case["slot"], case["delay"])
        if actions.encode(race.commands).tolist() != tape:
            raise ValueError("different two-seat actions")
        h["tape_sha256"] = case["tape_sha256"]
        if h != case:
            raise ValueError("different history, prefix or finish")
        cut = h["cut"]
        if cut is not None:
            rows.append(r27.verify(h, race, contacts, expert, rival))
            windows.append(race.frames[cut + 1 : cut + HORIZON + 1])
    if rows != panel["rows"]:
        raise ValueError("different R27 outcomes")
    return rows, windows


def classify(row, frames):
    result = diagnose(frames, row["natural"])
    return {
        "case": row["case"],
        **result,
        "min_final_lead_m": min(f.gap for f in frames[-HOLD:]),
        "min_crossing_distance_m": min(
            (f.distance for f in frames if abs(f.gap) <= 2), default=None
        ),
    }


def coverage(histories, rows):
    if [r["case"] for r in rows] != [h for h in histories if h["cut"] is not None]:
        raise ValueError("missing or reordered approach")
    groups = []
    for slot in SLOTS:
        starts = sum(h["slot"] == slot for h in histories)
        group = [r for r in rows if r["case"]["slot"] == slot]
        groups.append(
            {
                "slot": slot,
                "starts": starts,
                "no_setup": starts - len(group),
                "approaches": len(group),
                "both": sum(r["close"] and r["lead"] for r in group),
                "crossing_only": sum(r["close"] and not r["lead"] for r in group),
                "held_lead_only": sum(r["lead"] and not r["close"] for r in group),
                "neither": sum(not r["close"] and not r["lead"] for r in group),
                "clean": sum(r["clean_pass"] for r in group),
            }
        )
    return groups


@torch.inference_mode()
def run():
    soft, hard = resource.getrlimit(resource.RLIMIT_CPU)
    cap = min(x for x in (50, soft, hard) if x != resource.RLIM_INFINITY)
    resource.setrlimit(resource.RLIMIT_CPU, (cap, cap))
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    ws = prepared_workspace()
    panel, tapes = archive(file_sha256(ws.track_file(r27.TRACK)))
    plan = panel["source_plan"]
    expert = r27.solo(r27.checked(Path("runs/r2-state-a-send/init.pt"), r27.PARENT)).as_policy(True)
    rival = r27.exported(Path("runs/r17-challenge-a-send/trainer.pt"), r27.TRAINER)
    OUT.mkdir(parents=True, exist_ok=False)
    tempfile.tempdir = str(OUT.resolve())
    digest = freeze(
        OUT / "plan.json",
        {
            **panel,
            "budget_seconds": BUDGET,
            "cpu_cap_each": cap,
            "rule": "handoff_control.diagnose: independent close and lead after all R27 checks",
        },
    )
    with PackEnv(
        track=plan["track"],
        racers=2,
        collisions=plan["collisions"],
        slipstream=plan["slipstream"],
        max_steps=plan["max_steps"],
        workspace=ws,
    ) as env:
        env.reset(seed=RESET)
        if child_cpu() > 8:
            raise RuntimeError("setup exceeded CPU allowance")
        rows, windows = reproduce(env, panel, tapes, expert, rival)
    verified = freeze(
        OUT / "reproduced.json",
        {"plan_sha256": digest, "matched_tapes": len(tapes), "rows": rows},
    )
    details = [classify(r, f) for r, f in zip(rows, windows, strict=True)]
    groups = coverage(panel["histories"], details)
    cpu = time.process_time() + child_cpu()
    if cpu > BUDGET:
        raise RuntimeError("CPU budget exceeded")
    freeze(
        OUT / "summary.json",
        {"reproduced_sha256": verified, "cpu_seconds": cpu, "coverage": groups, "rows": details},
    )
    print(groups, f"CPU seconds {cpu:.2f}")


if __name__ == "__main__":
    run()
