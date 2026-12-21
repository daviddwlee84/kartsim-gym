"""Stress both sides of the R81 oracle timing without substituting new winners."""

from __future__ import annotations

import json
import time
from collections import Counter
from pathlib import Path

import assisted_conversion as search
import torch
import tyro
from ground_loss import RUNS
from novel_roads import freeze
from road_vote import cpu_seconds
from student_state_rehearsal import read
from transfer_wall_response import LOG, ReplayLedger, strict

from kartsim_gym.manifest import file_sha256

R81 = RUNS / "assisted-conversion-r81"
REPORT = "43ae724b8c3227e780dc0fa0c5002e42cc1df0e9edc2301bb824efc07583ed06"
OFFSETS = {"early": -8, "back": 0, "late": 8}
LIMIT = 480


def inputs():
    ws, actors, old, refs = search.inputs()
    source = read(R81 / "summary.json", REPORT)
    if read(R81 / "plan.json", source["plan_sha256"]) != json.loads(json.dumps(old)):
        raise ValueError("R81 plan drift")
    result = search.summarize(source["rows"], old["pairs"])
    if any(source[k] != v for k, v in result.items()):
        raise ValueError("R81 score drift")
    targets = result["scores"]["back"]["wins"]
    if len(targets) != 2 or len({t for _, t in targets}) != 2:
        raise ValueError("expected two distinct R81 winners")
    plan = {
        **old,
        "r81": REPORT,
        "targets": targets,
        "arms": ["live", *OFFSETS],
        "offsets": OFFSETS,
        "cpu_limit": LIMIT,
        "gate": "Both R81 Back winners must finish strictly with a changed command and release at all three timings on the same starts.",
    }
    return ws, actors, plan, refs, source["rows"]


def check_repeat(row, original):
    if any(row[k] != original[k] for k in ("model", "track", "cut", "prefix", "live", "back")):
        raise ValueError("R81 reference changed")


def summarize(rows, pairs, targets):
    if (
        not targets
        or [(r["model"], r["track"]) for r in rows] != pairs
        or len(set(pairs)) != len(pairs)
    ):
        raise ValueError("incomplete timing comparison")
    scores = {}
    for arm, offset in OFFSETS.items():
        wins = []
        short = 0
        for r in rows:
            run = r[arm]
            start = r["cut"] + offset
            if start < 0 or r["cut"] != search.cut_at(r["live"]["events"]):
                raise ValueError("wrong rescue clock")
            released = run["decisions"] > start + search.approach.DURATION
            short += int(not released)
            if released and run["changes"] and strict(run):
                wins.append([r["model"], r["track"]])
        scores[arm] = {
            "wins": wins,
            "rescues": sum(len(r[arm]["events"]) for r in rows),
            "noop": sum(not r[arm]["changes"] for r in rows),
            "short": short,
            "outcomes": dict(Counter(r[arm]["outcome"] for r in rows)),
        }
    if scores["back"]["wins"] != targets:
        raise ValueError("wrong center winners")
    retained = [p for p in targets if all(p in s["wins"] for s in scores.values())]
    return {"scores": scores, "retained": retained, "pass": retained == targets}


@torch.inference_mode()
def run(out: Path):
    torch.set_num_threads(1)
    start = time.monotonic()
    out = out.resolve()
    if out.parent != RUNS or not out.name.startswith("assisted-timing-") or out.exists():
        raise ValueError("use a fresh runs/assisted-timing-* directory")
    ws, actors, plan, refs, original = inputs()
    out.mkdir(exist_ok=False)
    digest = freeze(out / "plan.json", plan)
    ledger = ReplayLedger(out, plan["tracks"], ws, LIMIT)
    schedule = {name: ("back", offset) for name, offset in OFFSETS.items()}
    rows = []
    for (m, t), baseline in zip(plan["pairs"], original, strict=True):
        row = search.trial(ledger, m, t, actors[m], refs[m, t], shifts=schedule)
        check_repeat(row, baseline)
        rows.append(row)
    result = summarize(rows, plan["pairs"], plan["targets"])
    cpu = cpu_seconds()
    if cpu >= LIMIT or ledger.races != 40:
        raise RuntimeError("incomplete panel or CPU allowance exhausted")
    print(
        freeze(
            out / "summary.json",
            {
                "plan_sha256": digest,
                "counters_sha256": file_sha256(out / LOG),
                "rows": rows,
                **result,
                "cpu_s": cpu,
                "wall_s": time.monotonic() - start,
            },
        ),
        result["pass"],
    )


if __name__ == "__main__":
    tyro.cli(run)
