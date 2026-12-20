"""Separate R77 rescues during paired exposure from events in unmatched tails."""

from __future__ import annotations

import json
from itertools import product
from pathlib import Path

import ray_retention as retention
import torch
import tyro
from ground_loss import RUNS
from novel_roads import freeze
from pass_forks import checked
from recovery_rescues import check_counter
from road_vote import cpu_seconds
from student_state_rehearsal import read

from kartsim_gym import KARTSIM_COMMIT

R77 = RUNS / "ray-retention-r77"
REPORT = "5393fe208314c088e3d51e5ef166a021da7806862f2745e9a55c37b5e6c81855"
ARMS = ("live", "ray")
LIMIT = 30


def split(row, counters):
    """Events are zero-indexed, but ticks is a count, including a partial last decision."""
    if len(counters) != 2:
        raise ValueError("expected two counter records")
    ticks = []
    events = []
    for arm, log in zip(ARMS, counters, strict=True):
        entry = row[arm]
        if (entry["model"], entry["track"]) != (row["model"], row["track"]):
            raise ValueError("wrong race identity")
        observed = check_counter(log, 0, entry["decisions"])
        if observed != entry["events"]:
            raise ValueError("counter history drift")
        ticks.append(log["ticks"])
        events.append(observed)
    stop = min(ticks)
    if stop <= 0:
        raise ValueError("empty exposure")
    cut = row["cut"]
    if cut is not None:
        start = 2 * cut
        if not 0 <= start < stop or [t for t in events[0] if t < start] != [
            t for t in events[1] if t < start
        ]:
            raise ValueError("invalid trigger prefix")
    if not row["changes"] and (ticks[0] != ticks[1] or events[0] != events[1]):
        raise ValueError("unmatched no-op")
    common = [sum(t < stop for t in history) for history in events]
    tails = [sum(t >= stop for t in history) for history in events]
    full = list(map(len, events))
    if [a + b for a, b in zip(common, tails, strict=True)] != full:
        raise ValueError("unreconciled events")
    return {
        "model": row["model"],
        "track": row["track"],
        "ticks": ticks,
        "stop": stop,
        "full": full,
        "common": common,
        "tail": tails,
        "outcomes": [row[a]["outcome"] for a in ARMS],
        "status": "miss" if cut is None else "changed" if row["changes"] else "noop",
    }


def totals(rows):
    sums = {
        k: [sum(r[k][i] for r in rows) for i in (0, 1)] for k in ("ticks", "full", "common", "tail")
    }
    return {
        **sums,
        "pairs": len(rows),
        "shared_ticks": sum(r["stop"] for r in rows),
        "fewer": sum(r["common"][1] < r["common"][0] for r in rows),
        "more": sum(r["common"][1] > r["common"][0] for r in rows),
        "pass": sums["common"][1] < sums["common"][0],
    }


def summarize(rows, panels):
    tracks = [t for panel in panels for t in panel]
    if (
        len(panels) != 2
        or any(len(p) != 10 for p in panels)
        or len(set(tracks)) != 20
        or [(r["model"], r["track"]) for r in rows] != list(product(retention.MODELS, tracks))
    ):
        raise ValueError("incomplete or reordered R77 grid")
    models = {m: totals([r for r in rows if r["model"] == m]) for m in retention.MODELS}
    by_panel = [totals([r for r in rows if r["track"] in panel]) for panel in panels]
    return {
        "all": totals(rows),
        "models": models,
        "panels": by_panel,
        "pass": all(x["pass"] for x in (*models.values(), *by_panel)),
    }


def inputs():
    report = read(R77 / "summary.json", REPORT)
    plan = read(R77 / "plan.json", report["plan_sha256"])
    _, expected, refs, _ = retention.inputs()
    if plan != expected or plan["pin"] != KARTSIM_COMMIT:
        raise ValueError("R77 registration drift")
    rows = report["rows"]
    scores = retention.summarize(rows, plan["panels"])
    if any(report[k] != v for k, v in scores.items()):
        raise ValueError("R77 score drift")
    logs = checked(R77 / retention.LOG, report["counters_sha256"]).read_bytes().splitlines()
    if len(logs) != 120:
        raise ValueError("incomplete R77 counter archive")
    pairs = []
    for i, r in enumerate(rows):
        name, track = r["model"], r["track"]
        for arm in ARMS:
            tape = read(R77 / f"{name}-{track}-{arm}.json", r[arm]["tape_sha256"])
            if len(tape) != r[arm]["decisions"]:
                raise ValueError("R77 action count drift")
            if arm == "live":
                retention.check_control(r[arm], tape, refs[name, track])
        pairs.append(split(r, [json.loads(line) for line in logs[2 * i : 2 * i + 2]]))
    return plan, report, pairs


def run(out: Path):
    torch.set_num_threads(1)
    out = out.resolve()
    if out.parent != RUNS or not out.name.startswith("ray-common-clock-") or out.exists():
        raise ValueError("use a fresh runs/ray-common-clock-* directory")
    out.mkdir(exist_ok=False)
    plan = freeze(
        out / "plan.json",
        {
            "pin": KARTSIM_COMMIT,
            "r77": REPORT,
            "arms": ARMS,
            "cpu_limit": LIMIT,
            "rule": "For each pair count zero-based events strictly below min(actual Live ticks, actual Ray ticks). Require fewer Ray events per seed and per panel.",
        },
    )
    source, report, pairs = inputs()
    result = summarize(pairs, source["panels"])
    for model, score in result["models"].items():
        if score["full"] != report["scores"][model]["rescues"]:
            raise ValueError("R77 rescue total drift")
    cpu = cpu_seconds()
    if cpu >= LIMIT:
        raise RuntimeError("CPU allowance exhausted")
    print(
        freeze(out / "summary.json", {"plan_sha256": plan, "rows": pairs, **result, "cpu_s": cpu}),
        result["all"],
        result["pass"],
    )


if __name__ == "__main__":
    tyro.cli(run)
