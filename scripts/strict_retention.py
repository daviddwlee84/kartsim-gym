"""Recount paired zero-rescue changes across all R22 continuation seeds."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import tyro
from ground_loss import RUNS
from incentive_score import REBUILD_SHA256, audit, panel, validate_exports, verify_tape
from novel_roads import freeze
from rescue_coverage import score_pair
from rescue_free import verified
from rescue_incentive import SEEDS

REPORT = "c43afe10e3637fef7b2f8ea062a50b95f79bdb1c5568d325d0fe49cd8aeb93c8"


def classify(changes):
    if set(changes) != set(SEEDS) or any(
        type(v) is not int or v not in (-1, 0, 1) for v in changes.values()
    ):
        raise ValueError("expected one signed change per seed")
    positive = list(changes.values()).count(1)
    negative = list(changes.values()).count(-1)
    if positive and negative:
        return "mixed"
    if not positive and not negative:
        return "unchanged"
    count = positive or negative
    frequency = {1: "single", 2: "twice", 3: "unanimous"}[count]
    return frequency + ("_gain" if positive else "_loss")


def summarize(directions, wins):
    tracks = set(directions)
    if not tracks or set(wins) != set(SEEDS):
        raise ValueError("incomplete paired panel")
    for pair in wins.values():
        if set(pair) != {"parent", "candidate"} or any(not w <= tracks for w in pair.values()):
            raise ValueError("unexpected arm or direction")
    records = []
    for track in sorted(tracks):
        changes = {
            s: int(track in wins[s]["candidate"]) - int(track in wins[s]["parent"]) for s in SEEDS
        }
        records.append({"track": track, "changes": changes, "category": classify(changes)})
    counts = Counter(row["category"] for row in records)
    return {
        "directions": len(records),
        "categories": dict(counts),
        "rows": records,
        "arms": {
            arm: {
                "all": len(set.intersection(*(w[arm] for w in wins.values()))),
                "any": len(set.union(*(w[arm] for w in wins.values()))),
                "finishes": sum(len(w[arm]) for w in wins.values()),
            }
            for arm in ("parent", "candidate")
        },
    }


def run(out: Path):
    archive = json.loads(verified(RUNS / "r22-report-verified/summary.json", REPORT))
    if [p["seed"] for p in archive["pairs"]] != list(SEEDS) or archive[
        "rebuild_sha256"
    ] != REBUILD_SHA256:
        raise ValueError("unexpected R22 inventory")
    _, groups, _, hashes = panel(RUNS / "fold-screen-a", RUNS / "fold-drive-a")
    if len(groups) != 59:
        raise ValueError("unexpected development panel")
    plans = []
    wins = {}
    for pair in archive["pairs"]:
        seed = pair["seed"]
        folder = RUNS / f"r22-score/seed-{seed}"
        data = json.loads(verified(folder / "summary.json", pair["source"]))
        plan = json.loads(verified(folder / "plan.json", data["plan_sha256"]))
        batch = "b" if seed == 222 else "a"
        training, source, _ = audit(RUNS / f"r22-cost-{batch}/out/seed-{seed}", hashes)
        if (
            data["seed"] != seed
            or training["seed"] != seed
            or plan["training"] != training
            or plan["source"] != source
        ):
            raise ValueError("different training export")
        plans.append(plan)
        measured = data["measurements"]
        scores = score_pair(data["rows"], groups, measured)
        if any(json.loads(json.dumps(v)) != pair[k] for k, v in scores.items()):
            raise ValueError("different archived scores")
        for row in measured:
            verify_tape(folder, row)
        wins[seed] = {
            arm: {r["track"] for r in measured if r["model"] == arm and r["rescues"] == 0}
            for arm in ("parent", "candidate")
        }
    validate_exports(plans, archive["worker_evidence"])
    result = summarize(groups, wins)
    out.mkdir(parents=True, exist_ok=False)
    digest = freeze(out / "summary.json", {"report_sha256": REPORT, **result})
    print(result["categories"], result["arms"], digest)


if __name__ == "__main__":
    tyro.cli(run)
