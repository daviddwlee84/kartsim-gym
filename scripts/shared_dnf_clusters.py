"""Locate same-outcome terminal progress windows across the three R69 families."""

from __future__ import annotations

import math
from collections import Counter
from itertools import product
from pathlib import Path

import coverage_complement as coverage
import panel_shift as shift
import torch
import tyro
from exposure_score import verify_reference
from ground_loss import RUNS
from novel_roads import freeze
from road_clusters import PRIMARY, SPANS
from road_vote import cpu_seconds
from student_state_rehearsal import read

from kartsim_gym import KARTSIM_COMMIT

R69 = "d98fac9123b6bbf8100684fdb36efd9edae3f0d099192f0398a8d06787e6b871"
LIMIT = 30
DRIVERS = tuple((f, s) for f, seeds in shift.FAMILIES.items() for s in seeds)


def inputs():
    root = RUNS / "coverage-complement-r69"
    report = read(root / "summary.json", R69)
    plan = read(root / "plan.json", report["plan_sha256"])
    source, students = coverage.students()
    if (
        plan["pin"] != KARTSIM_COMMIT
        or plan["r68"] != coverage.R68
        or plan["r15"] != shift.R15_SHA256
        or plan["r20"] != shift.R20
        or plan["original"] != [*source["first"], *source["second"]]
        or plan["remaining"] != list(source["pending"])
    ):
        raise ValueError("R69 panel drift")
    groups = source["groups"]
    endpoints = [*students, *shift.ppo_rows(groups, set(groups))]
    if endpoints != report["rows"]:
        raise ValueError("R69 endpoints changed")
    result = coverage.score(endpoints, plan["original"], plan["remaining"])
    if any(report[k] != v for k, v in result.items()):
        raise ValueError("R69 scores changed")
    finished = {r["track"] for r in endpoints if r["finished"]}
    tracks = sorted(set(groups) - finished)
    if len(tracks) != 18:
        raise ValueError("expected 18 directions without any finish")
    raw = []
    for r in read(coverage.ROOT / "summary.json", coverage.R68)["rows"]:
        if r["track"] in tracks:
            raw.append(endpoint("student", int(r["model"].split("-")[1]), r))
    for seed in shift.SEEDS:
        _, rows, _ = verify_reference(RUNS / f"r15-score/seed-{seed}", seed, groups)
        for r in rows:
            if r["track"] in tracks:
                raw.append(endpoint(shift.ARMS[r["model"]], seed, r))
    return tracks, raw


def endpoint(family, seed, row):
    distance = row["progress_m"]
    if (
        row["status"] != "evaluated"
        or row["outcome"] not in ("fell", "stuck", "noProgress", "timeout")
        or type(distance) not in (float, int)
        or not math.isfinite(distance)
        or type(row["decisions"]) is not int
        or row["decisions"] <= 0
    ):
        raise ValueError("invalid terminal observation")
    return {
        "family": family,
        "seed": seed,
        **{k: row[k] for k in ("track", "outcome", "progress_m", "decisions")},
    }


def window(rows, limit):
    """Check every observed left edge, never chain adjacent near-neighbours."""
    candidates = []
    for r in rows:
        start = r["progress_m"]
        members = [
            x
            for x in rows
            if x["outcome"] == r["outcome"] and 0 <= x["progress_m"] - start <= limit
        ]
        support = Counter(x["family"] for x in members)
        passed = all(support[f] >= 2 for f in shift.FAMILIES)
        end = max(x["progress_m"] for x in members)
        # Prefer qualifying windows before maximizing support. A large unbalanced
        # cluster must not hide a smaller window that meets the family rule.
        key = (not passed, -len(members), end - start, start, r["outcome"])
        candidates.append(
            (
                key,
                {
                    "pass": passed,
                    "outcome": r["outcome"],
                    "start_m": start,
                    "end_m": end,
                    "members": sorted(f"{x['family']}-{x['seed']}" for x in members),
                    "support": {f: support[f] for f in shift.FAMILIES},
                },
            )
        )
    return min(candidates, key=lambda pair: pair[0])[1]


def analyze(tracks, rows):
    if (
        len(set(tracks)) != 18
        or len(tracks) != 18
        or Counter((r["track"], r["family"], r["seed"]) for r in rows)
        != Counter((t, f, s) for t, (f, s) in product(tracks, DRIVERS))
    ):
        raise ValueError("incomplete or duplicate DNF grid")
    roads = {}
    for track in tracks:
        group = [r for r in rows if r["track"] == track]
        roads[track] = {
            "outcomes": dict(Counter(x["outcome"] for x in group)),
            "windows": {str(d): window(group, d) for d in SPANS},
        }
    qualifying = {str(d): [t for t in tracks if roads[t]["windows"][str(d)]["pass"]] for d in SPANS}
    return {"roads": roads, "qualifying": qualifying, "pass": bool(qualifying[str(PRIMARY)])}


def run(out: Path):
    out = out.resolve()
    if out.parent != RUNS or not out.name.startswith("shared-dnf-clusters-") or out.exists():
        raise ValueError("use a fresh runs/shared-dnf-clusters-* directory")
    torch.set_num_threads(1)
    out.mkdir(exist_ok=False)
    plan = freeze(
        out / "plan.json",
        {
            "pin": KARTSIM_COMMIT,
            "r69": R69,
            "r68": coverage.R68,
            "r15": shift.R15_SHA256,
            "drivers": DRIVERS,
            "primary_m": PRIMARY,
            "spans_m": SPANS,
            "cpu_limit": LIMIT,
            "gate": "At least one of 18 all-DNF directions with two seeds per family in the same closed 20 m window and the same outcome.",
        },
    )
    tracks, rows = inputs()
    result = analyze(tracks, rows)
    cpu = cpu_seconds()
    if cpu >= LIMIT:
        raise RuntimeError("CPU allowance exhausted")
    print(
        freeze(out / "summary.json", {"plan_sha256": plan, "rows": rows, **result, "cpu_s": cpu}),
        result["qualifying"],
    )


if __name__ == "__main__":
    tyro.cli(run)
