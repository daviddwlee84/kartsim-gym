"""Recount R24 strict coverage per actor, never choosing a driver per kart."""

from __future__ import annotations

import json
from pathlib import Path

import tyro
from ground_loss import RUNS
from kart_diversity import ARMS, HELD, PANEL, SEEDS
from kart_diversity_score import KARTS, baseline_counts, parent_changes, summarize, verify_records
from novel_roads import freeze
from rescue_free import verified

REPORT = "1a2a4645f03b8fef0507e3b2129939a0f5eec0247e4aef7a7a23fdad844dbc85"


def coverage(rows, arm):
    group = [r for r in rows if r["arm"] == arm]
    keys = {(r["kart"], r["track"]) for r in group}
    if len(group) != len(keys) or keys != {(k, t) for k in KARTS for t in PANEL}:
        raise ValueError("incomplete actor grid")
    wins = {k: set() for k in KARTS}
    for row in group:
        if type(row["rescues"]) is not int or row["rescues"] < 0:
            raise ValueError("invalid rescue count")
        if row["outcome"] == "finished" and not row["rescues"]:
            wins[row["kart"]].add(row["track"])
    return {
        "all": sorted(set.intersection(*wins.values())),
        "any": sorted(set.union(*wins.values())),
        "both_held": sorted(set.intersection(*(wins[k] for k in HELD))),
    }


def compare(rows):
    arms = {a: coverage(rows, a) for a in ARMS}
    changes = {}
    for key in ("all", "any", "both_held"):
        before, after = (set(arms[a][key]) for a in ("practice", "mixed"))
        changes[key] = {
            "gained": sorted(after - before),
            "lost": sorted(before - after),
            "retained": sorted(before & after),
        }
    return {"arms": arms, "changes": changes}


def load_rows(folder, digest, seed):
    data = json.loads(verified(folder / "summary.json", digest))
    if data["seed"] != seed:
        raise ValueError("wrong seed")
    verified(folder / "plan.json", data["plan_sha256"])
    verify_records(folder, data["rows"])
    return data["rows"]


def run(out: Path):
    report = json.loads(verified(RUNS / "r24-report/summary.json", REPORT))
    if [p["seed"] for p in report["pairs"]] != list(SEEDS):
        raise ValueError("unexpected continuation seeds")
    parent = load_rows(RUNS / "r24-baseline", report["baseline_sha256"], 143)
    if json.loads(json.dumps(baseline_counts(parent)))["baseline"] != report["baseline"]:
        raise ValueError("different baseline scores")
    pairs = []
    for pair in report["pairs"]:
        seed = pair["seed"]
        rows = load_rows(RUNS / f"r24-score/seed-{seed}", pair["source"], seed)
        original = {**summarize(rows), "vs_parent": parent_changes(parent, rows)}
        if any(json.loads(json.dumps(v)) != pair[k] for k, v in original.items()):
            raise ValueError("different paired scores")
        pairs.append({"seed": seed, **compare(rows)})
    out.mkdir(parents=True, exist_ok=False)
    digest = freeze(
        out / "summary.json",
        {"report_sha256": REPORT, "baseline": coverage(parent, "baseline"), "pairs": pairs},
    )
    for pair in pairs:
        print(
            pair["seed"],
            {a: {k: len(v) for k, v in stats.items()} for a, stats in pair["arms"].items()},
            pair["changes"]["all"],
        )
    print("summary", digest)


if __name__ == "__main__":
    tyro.cli(run)
