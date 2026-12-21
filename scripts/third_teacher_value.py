"""Measure the marginal strict coverage of a third teacher, not a deployed policy."""

from __future__ import annotations

from itertools import product
from pathlib import Path

import coverage_complement as coverage
import torch
import tyro
from ground_loss import RUNS
from novel_roads import freeze
from road_vote import cpu_seconds
from student_state_rehearsal import read

from kartsim_gym import KARTSIM_COMMIT

R69 = RUNS / "coverage-complement-r69"
REPORT = "d98fac9123b6bbf8100684fdb36efd9edae3f0d099192f0398a8d06787e6b871"
FAMILIES = coverage.shift.FAMILIES
LIMIT = 30


def inputs():
    report = read(R69 / "summary.json", REPORT)
    plan = read(R69 / "plan.json", report["plan_sha256"])
    source, rows = coverage.students()
    groups = source["groups"]
    rows.extend(coverage.shift.ppo_rows(groups, set(groups)))
    original = [*source["first"], *source["second"]]
    remaining = list(source["pending"])
    expected = {
        "pin": KARTSIM_COMMIT,
        "r68": coverage.R68,
        "r20": coverage.shift.R20,
        "families": {k: list(v) for k, v in FAMILIES.items()},
        "original": original,
        "remaining": remaining,
    }
    if any(plan[k] != v for k, v in expected.items()) or rows != report["rows"]:
        raise ValueError("R69 source mismatch")
    if any(report[k] != v for k, v in coverage.score(rows, original, remaining).items()):
        raise ValueError("R69 score mismatch")
    return rows, original, remaining, {t: g["fold"] for t, g in groups.items()}


def panel(success, tracks):
    drivers = {f: [(f, s) for s in seeds] for f, seeds in FAMILIES.items()}

    def gains(candidates, missing):
        return {f"{f}-{s}": len(success[f, s] & missing) for f, s in candidates}

    pairs = []
    for left, right in product(drivers["eight"], drivers["sixteen"]):
        base = (success[left] | success[right]) & tracks
        missing = tracks - base
        others = [d for d in drivers["eight"] + drivers["sixteen"] if d not in (left, right)]
        student = gains(drivers["student"], missing)
        ppo = gains(others, missing)
        # Compare means in twelfths of a direction so exact ties stay ties.
        diff = 4 * sum(student.values()) - 3 * sum(ppo.values())
        pairs.append(
            {
                "eight": left[1],
                "sixteen": right[1],
                "base": len(base),
                "student": student,
                "ppo": ppo,
                "delta12": diff,
            }
        )
    return {
        "directions": len(tracks),
        "pairs": pairs,
        "positive": sum(p["delta12"] > 0 for p in pairs),
        "base": sum(p["base"] for p in pairs) / 9,
        "student_gain": sum(sum(p["student"].values()) for p in pairs) / 27,
        "ppo_gain": sum(sum(p["ppo"].values()) for p in pairs) / 36,
        "delta": sum(p["delta12"] for p in pairs) / 108,
    }


def score(rows, original, remaining, folds):
    coverage.score(rows, original, remaining)
    if set(folds) != set(original + remaining) or {folds[t] for t in remaining} != set(range(1, 6)):
        raise ValueError("invalid development folds")
    success = {(f, s): set() for f, seeds in FAMILIES.items() for s in seeds}
    for r in rows:
        if r["strict"]:
            success[r["family"], r["seed"]].add(r["track"])
    primary = panel(success, set(remaining))
    omitted = {str(i): panel(success, {t for t in remaining if folds[t] != i}) for i in range(1, 6)}
    passed = (
        primary["delta"] >= 1
        and primary["positive"] >= 6
        and all(p["delta"] > 0 for p in omitted.values())
    )
    return {
        "remaining": primary,
        "original": panel(success, set(original)),
        "omit_fold": omitted,
        "pass": passed,
    }


def run(out: Path):
    torch.set_num_threads(1)
    out = out.resolve()
    if out.parent != RUNS or not out.name.startswith("third-teacher-value-") or out.exists():
        raise ValueError("use a fresh runs/third-teacher-value-* directory")
    rows, original, remaining, folds = inputs()
    out.mkdir(exist_ok=False)
    digest = freeze(
        out / "plan.json",
        {
            "pin": KARTSIM_COMMIT,
            "r69": REPORT,
            "original": original,
            "remaining": remaining,
            "folds": folds,
            "families": FAMILIES,
            "cpu_limit": LIMIT,
            "gate": "On the remaining 39, require Student minus PPO mean strict gain >= 1 direction, positive for >= 6/9 bases and positive mean after each fold omission.",
        },
    )
    result = score(rows, original, remaining, folds)
    cpu = cpu_seconds()
    if cpu >= LIMIT:
        raise RuntimeError("CPU allowance exhausted")
    print(
        freeze(out / "summary.json", {"plan_sha256": digest, **result, "cpu_s": cpu}),
        result["pass"],
    )


if __name__ == "__main__":
    tyro.cli(run)
