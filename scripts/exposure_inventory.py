"""Bind historical development records without reading layouts or certifying a reserve."""

from __future__ import annotations

import json
from collections import Counter
from itertools import product
from pathlib import Path

import tyro
from fold_audit import exposure
from ground_loss import RUNS
from novel_roads import freeze
from pace_grid import SCORES, checked
from road_vote import cpu_seconds
from scratch_lineage import ACTOR, BASE, DECISIONS, MANIFEST
from selection_audit import PLAN

from kartsim_gym import KARTSIM_COMMIT

ORIGIN = "ba26b27128ee8ef28114a511732b60963f5a8ae2ec38e4583ad5fbf01d968d1a"
FOLDS = "b418d6f3e6ef75bc75f7bbf0c259281e2cd97fb9c9a4c730eb6b5c62bf1de311"
UNRESOLVED = [
    "runtime kart identity",
    "complete inspection history",
    "layout independence",
    "reserve support",
]


def records():
    origin = json.loads(checked(RUNS / "scratch-lineage-r27/summary.json", ORIGIN))
    prefix, score_hash = SCORES["paired"]
    score = RUNS / f"{prefix}-score"
    summary = json.loads(checked(score / "summary.json", score_hash))
    plan = json.loads(checked(score / "plan.json", summary["plan_sha256"]))
    fold = json.loads(checked(RUNS / "fold-drive-a/plan.json", FOLDS))
    study = RUNS / f"{prefix}-a/out/study"
    registration = json.loads(checked(study / "plan.json", plan["study_plan"]))
    checked(study / "eight/manifest.json", MANIFEST)
    checked(study / "eight/actor.pt", ACTOR)
    if (
        origin["score"] != score_hash
        or origin["study_plan"] != plan["study_plan"]
        or origin["manifest_retrospective"] != MANIFEST
        or registration["hashes"] != origin["sources"]
        or plan["pin"] != KARTSIM_COMMIT
        or plan["checkpoints"]["eight"]["actor_sha256"] != ACTOR
        or plan["arms"] != {"parent": "single", "candidate": "eight"}
        or plan["fold_plan"] != FOLDS
        or fold["pin"] != KARTSIM_COMMIT
        or plan["schedule"] != "paired"
    ):
        raise ValueError("inconsistent historical identity")
    rows = json.loads(checked(score / "rows.json", summary["rows_sha256"]))
    prior = exposure(RUNS / "first-visits-b/plan.json")
    return origin, prior, fold["groups"], rows, summary["rows_sha256"]


def inventory(origin, prior, groups, rows):
    if (
        origin["actor"] != ACTOR
        or origin["pin"] != KARTSIM_COMMIT
        or origin["parent"] is not None
        or origin["seed"] != 143
        or origin["learner"] != DECISIONS
        or origin["warmup"] != 24000
        or set(origin["sources"]) != set(BASE)
        or origin["unverified"] != UNRESOLVED
        or origin["sealed_authorized"] is not False
    ):
        raise ValueError("invalid scratch evidence")
    if {k: len(set(v)) for k, v in prior.items()} != {
        "train": 16,
        "development": 5,
        "first_visit": 11,
        "overlap": 1,
        "blocked_scout": 3,
    }:
        raise ValueError("invalid history categories")
    earlier = set().union(*prior.values())
    if not set(BASE) <= set(prior["train"]) or earlier.intersection(groups):
        raise ValueError("scope mismatch")
    if len(groups) != 59 or len({x["proxy"] for x in groups.values()}) != 51:
        raise ValueError("different panel")
    if Counter((r["model"], r["track"]) for r in rows) != Counter(
        product(("parent", "candidate"), groups)
    ) or any(r["status"] != "evaluated" for r in rows):
        raise ValueError("incomplete or duplicate evaluation")
    entries = []
    for name in sorted(earlier | set(groups)):
        group = groups.get(name, {})
        entries.append(
            {
                "direction": name,
                "project_categories": sorted(k for k, v in prior.items() if name in v),
                "candidate_training": name in origin["sources"],
                "candidate_panel_evaluation": name in groups,
                "source_sha256": origin["sources"].get(name),
                "fold": group.get("fold"),
                "proxy": group.get("proxy"),
            }
        )
    return {
        "entries": entries,
        "counts": {
            "prior_unique": len(earlier),
            "development": len(groups),
            "training": len(BASE),
            "union": len(entries),
        },
        "unresolved": UNRESOLVED,
        "independent_attestation": None,
        "sealed_authorized": False,
    }


def run(out: Path):
    out = out.resolve()
    if out.parent != RUNS or not out.name.startswith("exposure-inventory"):
        raise ValueError("use a fresh exposure-inventory folder")
    out.mkdir(exist_ok=False)
    plan = freeze(
        out / "plan.json",
        {
            "pin": KARTSIM_COMMIT,
            "origin": ORIGIN,
            "prior": PLAN,
            "folds": FOLDS,
            "candidate": ACTOR,
            "scope": "Recorded project history, Eight 143 training and R14 development evaluation only. Never authorize sealed driving.",
        },
    )
    origin, prior, groups, rows, ledger = records()
    result = inventory(origin, prior, groups, rows)
    print(
        freeze(
            out / "summary.json",
            {"plan_sha256": plan, "rows_sha256": ledger, **result, "cpu_s": cpu_seconds()},
        ),
        result["counts"],
    )


if __name__ == "__main__":
    tyro.cli(run)
