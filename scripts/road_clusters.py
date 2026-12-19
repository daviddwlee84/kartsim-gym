"""Locate shared terminal progress on the frozen first-visits development panel."""

from __future__ import annotations

import json
import math
from collections import Counter
from hashlib import sha256
from itertools import product
from pathlib import Path

import tyro

# Published in docs/research/first-visits.md. The summary binds both earlier files.
SUMMARY_SHA256 = "a65689524b5f89872d40547346be5fa392eb4f07175978f6aa5d0e982b980876"
PRIMARY = 20
SPANS = (5, PRIMARY, 50)


def load_panel(study: Path):
    def read(name):
        data = (study / f"{name}.json").read_bytes()
        return json.loads(data), sha256(data).hexdigest()

    plan, plan_hash = read("plan")
    screen, screen_hash = read("screen")
    summary, summary_hash = read("summary")
    if screen.get("plan_sha256") != plan_hash or summary.get("screen_sha256") != screen_hash:
        raise ValueError("broken plan / screen / summary hash chain")

    models = set(plan["policy_sha256"])
    eligible = [road["track"] for road in screen["roads"] if road["status"] == "eligible"]
    rows = summary["rows"]
    observed = Counter((row["track"], row["model"]) for row in rows)
    if (
        len(models) != 7
        or len(eligible) != 11
        or len(set(eligible)) != 11
        or any(row.get("status") != "evaluated" for row in rows)
        or observed != Counter(product(eligible, models))
    ):
        raise ValueError("expected one evaluated result per eligible road and model (11 x 7)")
    for row in rows:
        progress = row.get("progress_m")
        if type(progress) not in (float, int) or not math.isfinite(progress):
            raise ValueError("missing or invalid terminal progress")
    if summary_hash != SUMMARY_SHA256:
        raise ValueError("not the published first-visits summary")
    return rows


def counts(rows):
    arms = Counter(row["model"].partition("-")[0] for row in rows)
    return {
        "n": len(rows),
        "outcomes": Counter(row["outcome"] for row in rows),
        "distinct_arms": len(arms),
        "arms": arms,
    }


def tightest(rows, limit):
    """Maximize support, then minimize actual span, then take the earliest start."""
    ordered = sorted(rows, key=lambda row: row["progress_m"])
    # At most seven endpoints. For each start, only the full closed window can win.
    windows = []
    for left, row in enumerate(ordered):
        start = row["progress_m"]
        group = [r for r in ordered[left:] if r["progress_m"] - start <= limit]
        end = group[-1]["progress_m"]
        windows.append(((-len(group), end - start, start), group))
    (_, span, start), group = min(windows, key=lambda item: item[0])
    return {
        "limit_m": limit,
        "start_m": start,
        "end_m": group[-1]["progress_m"],
        "span_m": span,
        **counts(group),
    }


def analyze(rows):
    roads = []
    for track in sorted({row["track"] for row in rows}):
        group = [row for row in rows if row["track"] == track]
        if any(row["outcome"] == "finished" for row in group):
            continue
        windows = {str(limit): tightest(group, limit) for limit in SPANS}
        roads.append({"track": track, **counts(group), "windows": windows})
    return {
        "schema": "road-clusters-v1",
        "summary_sha256": SUMMARY_SHA256,
        "panel": counts(rows),
        "primary_limit_m": PRIMARY,
        "never_finished": roads,
    }


def run(study: Path, out: Path):
    """Read only the three frozen JSON files and write aggregate counts to a new directory."""
    report = analyze(load_panel(study))
    out.mkdir(parents=True, exist_ok=False)
    text = json.dumps(report, sort_keys=True, indent=2, allow_nan=False)
    (out / "summary.json").write_text(text + "\n", encoding="utf-8")
    for road in report["never_finished"]:
        print(road["track"], dict(road["outcomes"]))
        for window in road["windows"].values():
            print(
                f"  {window['limit_m']:2} m: {window['n']}/{road['n']} at "
                f"{window['start_m']:.2f}-{window['end_m']:.2f} m",
                dict(window["outcomes"]),
                dict(window["arms"]),
            )


if __name__ == "__main__":
    tyro.cli(run)
