"""Audit strict coverage overlap across frozen students and two PPO families."""

from __future__ import annotations

import json
from collections import Counter
from itertools import product
from pathlib import Path

import panel_shift as shift
import student_development_coverage as census
import torch
import tyro
from ground_loss import RUNS
from novel_roads import freeze
from pass_forks import checked
from road_vote import cpu_seconds
from student_state_rehearsal import read

from kartsim_gym import KARTSIM_COMMIT

R68 = "2050066e97cb2f35235c665ce789bebdd81f4375e23d00bc4726cfd7b8c724e4"
ROOT = RUNS / "student-development-coverage-r68"
LIMIT = 30


def students():
    report = read(ROOT / "summary.json", R68)
    plan = read(ROOT / "plan.json", report["plan_sha256"])
    _, expected, _, controls = census.inputs()
    rows = report["rows"]
    if plan != expected or rows[:60] != controls or report["new_races"] != 117:
        raise ValueError("R68 control drift")
    scores = census.summarize(rows, plan)
    if any(report[k] != v for k, v in scores.items()):
        raise ValueError("R68 score drift")
    logs = checked(ROOT / census.wall.LOG, report["counters_sha256"]).read_bytes().splitlines()
    for row, line, (model, track) in zip(
        rows[60:], logs, product(census.wall.MODELS, plan["pending"]), strict=True
    ):
        if (row["model"], row["track"]) != (model, track):
            raise ValueError("R68 race order drift")
        tape = read(ROOT / f"{model}-{track}-live.json", row["tape_sha256"])
        if (
            len(tape) != row["decisions"]
            or census.wall.check_counter(json.loads(line), 0, len(tape)) != row["events"]
        ):
            raise ValueError("R68 counter drift")
    endpoints = [
        shift.record(
            "student",
            int(r["model"].split("-")[1]),
            r["track"],
            r["outcome"] == "finished",
            len(r["events"]),
        )
        for r in rows
    ]
    return plan, endpoints


def partition(counts, tracks):
    buckets = {key: [] for key in ("neither", "both", "student_only", "ppo_only")}
    repeats = {"student_only": [], "ppo_only": []}
    for t in tracks:
        road = counts[t]
        student = road["student"]
        # Two singleton PPO successes in different families are not a replication.
        ppo = max(road["eight"], road["sixteen"])
        if student and ppo:
            buckets["both"].append(t)
        elif not student and not ppo:
            buckets["neither"].append(t)
        else:
            key = "student_only" if student else "ppo_only"
            buckets[key].append(t)
            if max(student, ppo) >= 2:
                repeats[key].append(t)
    return {"groups": buckets, "replicated": repeats}


def score(rows, original, remaining):
    tracks = [*original, *remaining]
    if len(original) != 20 or len(remaining) != 39 or len(set(tracks)) != 59:
        raise ValueError("wrong direction split")
    expected = Counter(
        (f, s, t) for f, seeds in shift.FAMILIES.items() for s, t in product(seeds, tracks)
    )
    if Counter((r["family"], r["seed"], r["track"]) for r in rows) != expected:
        raise ValueError("incomplete or duplicate endpoint grid")
    counts = {t: dict.fromkeys(shift.FAMILIES, 0) for t in tracks}
    for row in rows:
        if (
            type(row["strict"]) is not bool
            or type(row["finished"]) is not bool
            or (row["strict"] and not row["finished"])
        ):
            raise ValueError("invalid endpoint")
        counts[row["track"]][row["family"]] += int(row["strict"])
    rest = partition(counts, remaining)
    return {
        "counts": counts,
        "original": partition(counts, original),
        "remaining": rest,
        "pass": all(rest["replicated"].values()),
    }


def run(out: Path):
    torch.set_num_threads(1)
    out = out.resolve()
    if out.parent != RUNS or not out.name.startswith("coverage-complement-") or out.exists():
        raise ValueError("use a fresh runs/coverage-complement-* directory")
    source, rows = students()
    original = [*source["first"], *source["second"]]
    remaining = list(source["pending"])
    out.mkdir(exist_ok=False)
    plan = freeze(
        out / "plan.json",
        {
            "pin": KARTSIM_COMMIT,
            "r68": R68,
            "r20": shift.R20,
            "r15": shift.R15_SHA256,
            "families": shift.FAMILIES,
            "original": original,
            "remaining": remaining,
            "cpu_limit": LIMIT,
            "gate": "On the remaining 39 directions require both Student-only and PPO-only strict coverage with at least two successful seeds within one family.",
        },
    )
    rows.extend(shift.ppo_rows(source["groups"], set(source["groups"])))
    result = score(rows, original, remaining)
    cpu = cpu_seconds()
    if cpu >= LIMIT:
        raise RuntimeError("CPU allowance exhausted")
    print(
        freeze(out / "summary.json", {"plan_sha256": plan, "rows": rows, **result, "cpu_s": cpu}),
        result["pass"],
    )


if __name__ == "__main__":
    tyro.cli(run)
