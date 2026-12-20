"""Audit the R36 duration contrast without driving or loading any actor."""

from __future__ import annotations

import json
from pathlib import Path
from statistics import mean, median

import feedback_duration as duration
import tyro
from ground_loss import RUNS
from novel_roads import freeze
from pace_grid import checked
from road_vote import cpu_seconds

from kartsim_gym import KARTSIM_COMMIT

REFERENCE = "45bf5d5ac25880ebf6d76221c37ec47698e5ac4816e47e19d81a03dd95e374d5"
LIMIT = 40
RULE = (
    "Intersect changed roads within actor. Keep the inclusive donor decision deadline and "
    "censored frozen tails. Subtract 256 from 512 ms race times only for strict live "
    "finishes at both durations, including late finishes. Positive means slower."
)


def outcome(row):
    race = row["live"]
    strict = race["outcome"] == "finished" and not race["events"]
    # A final decision can take one tick rather than two. Do not time it as 32 ms.
    if race["outcome"] == "finished" and race["seconds"] != race["counter"]["ticks"] * 16 / 1000:
        raise ValueError("inconsistent finish clock")
    return {
        "live": race["outcome"],
        "rescues": len(race["events"]),
        "strict_s": race["seconds"] if strict else None,
        "steps_minus_deadline": race["steps"] - row["donor"]["steps"] if strict else None,
        "on_time": strict and race["steps"] <= row["donor"]["steps"],
        "frozen": row["frozen"]["outcome"],
    }


def matched(short_rows, long_rows, contrast):
    rows = []
    for a, b in zip(short_rows, long_rows, strict=True):
        if a["track"] != b["track"] or a["donor"] != b["donor"]:
            raise ValueError("unmatched road or donor")
        if a["status"] != "changed" or b["status"] != "changed":
            continue
        short, long = outcome(a), outcome(b)
        x, y = short["strict_s"], long["strict_s"]
        delta = round(y - x, 3) if x is not None and y is not None else None
        rows.append(
            {
                "track": a["track"],
                "deadline_steps": a["donor"]["steps"],
                "short": short,
                "long": long,
                "delta_s": delta,
            }
        )
    if (
        sorted(r["track"] for r in rows) != contrast["common"]
        or sorted(r["track"] for r in rows if r["delta_s"] is not None)
        != contrast["retained"]["eventual"]
    ):
        raise ValueError("different matched or paired denominator")
    return rows


def stats(rows):
    deltas = [r["delta_s"] for r in rows if r["delta_s"] is not None]
    return {
        "matched": len(rows),
        "paired": len(deltas),
        "faster": sum(d < 0 for d in deltas),
        "tied": deltas.count(0),
        "slower": sum(d > 0 for d in deltas),
        "mean_s": round(mean(deltas), 6) if deltas else None,
        "median_s": round(median(deltas), 6) if deltas else None,
    }


def audit():
    root = RUNS / "feedback-duration-r36"
    summary = json.loads(checked(root / "summary.json", REFERENCE))
    plan = json.loads(checked(root / "plan.json", summary["plan_sha256"]))
    tracks, actors = plan["tracks"], plan["actors"]
    if (
        plan["pin"] != KARTSIM_COMMIT
        or plan["reference"] != duration.REFERENCE
        or plan["hold"] != [400, 416]
        or (plan["kart"], plan["reset"]) != (0, 999)
        or tuple(plan["models"]) != duration.MODELS
        or set(summary["models"]) != set(duration.MODELS)
        or set(actors) != set(duration.MODELS)
        or len(set(tracks.values())) != 10
    ):
        raise ValueError("different R36 registration")
    prior = duration.prior_runs(tracks, actors)
    models = {}
    pooled = []
    for name, saved in summary["models"].items():
        old, digest, short = prior[name]
        new, report = root / name, saved["report"]
        long = duration.replication.verify(new, report, name, tracks, actors[name], release=416)
        duration.verify_donors(old, digest, new, report)
        contrast = duration.contrast(short, long)
        if short != saved["short"] or long != saved["long"] or contrast != saved["contrast"]:
            raise ValueError("different R36 scores or contrast")
        rows = matched(
            json.loads(checked(old / "summary.json", digest))["rows"],
            json.loads(checked(new / "summary.json", report))["rows"],
            contrast,
        )
        models[name] = {"contrast": contrast, "rows": rows, "stats": stats(rows)}
        pooled.extend(rows)
    if summary["pass"] is not all(m["long"]["pass"] for m in summary["models"].values()):
        raise ValueError("different R36 gate")
    return {
        "models": models,
        "by_road": {t: stats([r for r in pooled if r["track"] == t]) for t in tracks},
        "pooled": stats(pooled),
    }


def run(out: Path):
    out = out.resolve()
    if out.parent != RUNS or not out.name.startswith("recovery-time-cost"):
        raise ValueError("use a fresh runs/recovery-time-cost* directory")
    out.mkdir(exist_ok=False)
    plan = freeze(
        out / "plan.json",
        {"pin": KARTSIM_COMMIT, "reference": REFERENCE, "rule": RULE, "limit": LIMIT},
    )
    result = audit()
    cpu = cpu_seconds()
    if cpu >= LIMIT:
        raise TimeoutError("no partial timing score")
    digest = freeze(out / "summary.json", {"plan_sha256": plan, **result, "cpu_s": cpu})
    print(digest, result["pooled"], cpu)


if __name__ == "__main__":
    tyro.cli(run)
