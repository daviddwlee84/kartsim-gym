"""Compare final-round steering panels. Pair by training seed, time and direction, not state.

Repeat --pair STUDY PANEL for each study directory and its two steering_panel.py
reports (teacher_only.json and dagger.json). No simulation or model loading here.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import median

from kartsim_gym import KARTSIM_COMMIT
from kartsim_gym.manifest import file_sha256

if __package__:
    from .steering_panel import SEED, STARTS, WINDOW
    from .summarize_dagger import ARMS, checkpoint, count, require, summarize
else:
    from steering_panel import SEED, STARTS, WINDOW
    from summarize_dagger import ARMS, checkpoint, count, require, summarize

WINDOWS = tuple((start, side) for start in STARTS for side in ("left", "right"))
PRIMARY = 100


def check_primary(row, expected):
    for key in ("outcome", "decisions", "forced", "changed"):
        require(row.get(key, 0) == expected[key], f"primary mismatch: {key}")
    require(round(row["progress_m"], 3) == expected["progress_m"], "primary mismatch: progress")


def index_trials(report, races):
    """Validate the fixed grid and distinguish a non-intervention from a failed recovery."""
    require(report["schema"] == "camera-steering-panel-v1", "panel schema")
    require(report["seed"] == SEED and report["pin"] == KARTSIM_COMMIT, "panel seed or pin")
    require(report["track"] == "village_R01", "panel track")
    clean = report["clean"]
    check_primary(clean, races["none"])
    rows = {(r["start"], r["direction"]): r for r in report["trials"]}
    require(len(report["trials"]) == len(rows) and set(rows) == set(WINDOWS), "panel grid")
    for (start, side), row in rows.items():
        if start + WINDOW > clean["decisions"]:
            require(row["status"] == "unreachable", "unreachable window")
            continue
        forced = count(row["forced"], 1)
        changed = count(row["changed"])
        require(row["prefix_matched"] is True, "prefix mismatch")
        require(forced == min(WINDOW, row["decisions"] - start), "forced count")
        require(changed <= forced and row["no_op"] is (changed == 0), "changed count")
        require(row["status"] == ("complete" if forced == WINDOW else "partial"), "status")
        success = row["peak_gain_12s_m"] >= 100 or row["outcome"] == "finished"
        require(row["success"] is success, "local success")
        if start == PRIMARY:
            check_primary(row, races[side])
    return rows


def category(row):
    if row["status"] != "complete":
        return row["status"]
    return "no_op" if row["no_op"] else "effective"


def score(rows):
    return {
        "n": len(rows),
        "local_success": sum(r["success"] for r in rows),
        "finishes": sum(r["outcome"] == "finished" for r in rows),
        "median_terminal_m": median(r["progress_m"] for r in rows) if rows else None,
        "changed": sum(r["changed"] for r in rows),
    }


def compare(common):
    """Keep every jointly effective trial, even when one or both policies fail."""
    result = {}
    for arm, other in (ARMS, ARMS[::-1]):
        rows = [p[arm] for p in common]
        result[arm] = {
            **score(rows),
            "terminal_wins": sum(p[arm]["progress_m"] > p[other]["progress_m"] for p in common),
            "sole_success": sum(p[arm]["success"] and not p[other]["success"] for p in common),
        }
    return result


def aggregate(pairs):
    result = {}
    for arm in ARMS:
        rows = [p[arm] for p in pairs]
        result[arm] = {
            **score([r for r in rows if category(r) == "effective"]),
            "excluded": {
                reason: sum(category(r) == reason for r in rows)
                for reason in ("no_op", "partial", "unreachable")
            },
        }
    common = [p for p in pairs if all(category(p[a]) == "effective" for a in ARMS)]
    result["common"] = compare(common)
    extra = [p for p in common if p["start"] != PRIMARY]
    result["common_excluding_100"] = compare(extra)
    # Post-hoc sensitivity check only: both clean policies must clear the same local bar.
    # Never condition on the outcome of the forced run.
    result["posthoc_both_clean_excluding_100"] = compare(
        [p for p in extra if all(p[a]["clean_recovery"]["success"] for a in ARMS)]
    )
    return result


def analyze(inputs):
    audited = summarize([study for study, _ in inputs])
    settings = audited["settings"]
    require(settings["track"] == "village_R01" and settings["pin"] == KARTSIM_COMMIT, "study")
    # summarize sorts studies by seed; the input pairs need not be sorted.
    by_seed = {s["seed"]: s for s in audited["studies"]}
    studies, pooled = [], []
    for study, panel in inputs:
        seed = json.loads((study / "summary.json").read_text())["seed"]
        final = by_seed[seed]["rounds"][-1]
        indexed, sources = {}, {}
        for arm in ARMS:
            path = panel / f"{arm}.json"
            report = json.loads(path.read_text())
            digest = checkpoint(study / f"{arm}-3.pt", report["checkpoint_sha256"])
            indexed[arm] = index_trials(report, final[arm]["races"])
            sources[arm] = {"checkpoint_sha256": digest, "panel_sha256": file_sha256(path)}
        pairs = [
            {"start": key[0], "direction": key[1], **{a: indexed[a][key] for a in ARMS}}
            for key in WINDOWS
        ]
        pooled.extend(pairs)
        studies.append(
            {
                "seed": seed,
                "sources": sources,
                "primary": {arm: final[arm]["races"] for arm in ARMS},
                "scores": aggregate(pairs),
                "pairs": pairs,
            }
        )
    return {
        "schema": "camera-replica-panel-v1",
        "settings": settings,
        "evaluation_seed": SEED,
        "primary": audited["final"],
        "studies": studies,
        "pooled": aggregate(pooled),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair", nargs=2, type=Path, action="append", required=True)
    parser.add_argument("--out", type=Path, required=True, help="New JSON file; never overwritten")
    args = parser.parse_args()
    try:
        text = json.dumps(analyze(args.pair), indent=2, allow_nan=False)
        with args.out.open("x", encoding="utf-8") as stream:
            stream.write(text + "\n")
    except (OSError, KeyError, TypeError, ValueError) as exc:
        parser.exit(4, f"invalid panel comparison: {exc}\n")
