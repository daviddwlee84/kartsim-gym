"""Audit the first sustained route-order reversal per focal/rival pair in R79."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import set_grid_transfer as grid
import tyro
from ground_loss import RUNS
from novel_roads import freeze
from road_vote import cpu_seconds
from student_state_rehearsal import read

from kartsim_gym import KARTSIM_COMMIT

ROOT = RUNS / "set-grid-transfer-r79"
REPORT = "ebd72a704d4bbd5e8a2d9c5130e5462fdea06b2ab7258818603cccdb21d586aa"
GAP = 5
HOLD = 16
LIMIT = 30


def first(frames, slot, rival):
    """Use post-decision frames only. Include both endpoint holds in the cost."""
    lead = side = length = last = 0
    for i in range(1, len(frames)):
        f = frames[i]
        if not f["active"][slot] or not f["active"][rival]:
            break
        gap = f["route"][slot] - f["route"][rival]
        current = 1 if gap >= GAP else -1 if gap <= -GAP else 0
        length = length + 1 if current == side else 1
        side = current
        if not side or length < HOLD:
            continue
        if lead and lead != side:
            start = last - HOLD + 1
            before = frames[start - 1]
            hits = sum(f["hits"][s] - before["hits"][s] for s in (slot, rival))
            rescues = sum(f["rescues"][s] - before["rescues"][s] for s in (slot, rival))
            return {
                "kind": "gain" if side == 1 else "loss",
                "start": start,
                "end": i,
                "impact_count": hits,
                "rescues": rescues,
                "clean": not hits and not rescues,
            }
        lead, last = side, i
    return {"kind": "none", "clean": False}


def verify(record, row):
    n, slot = row["size"], row["slot"]
    if not row["verified"] or any(row[k] != v for k, v in grid.classify(record, n, slot).items()):
        raise ValueError("R79 race mismatch")
    previous = None
    for i, f in enumerate(record["frames"]):
        if (
            any(len(f[k]) != n for k in ("active", "hits", "rescues", "route"))
            or sum(f["hits"]) != 2 * f["contacts"]
        ):
            raise ValueError("invalid counter inventory")
        if f["tick"] != 2 * i and not (i == row["decisions"] and f["tick"] == 2 * i - 1):
            raise ValueError("unexpected race clock")
        if previous and (
            any(f[k][s] < previous[k][s] for k in ("hits", "rescues") for s in range(n))
            or any(f["active"][s] and not previous["active"][s] for s in range(n))
        ):
            raise ValueError("nonmonotonic race history")
        previous = f


def inputs():
    report = read(ROOT / "summary.json", REPORT)
    plan = read(ROOT / "plan.json", report["plan_sha256"])
    if (
        plan["pin"] != KARTSIM_COMMIT
        or plan["pilot"] != grid.REPORT
        or plan["schedule"] != [list(p) for p in grid.schedule()]
        or plan["reset"] != 999
    ):
        raise ValueError("unexpected R79 plan")
    if any(report[k] != v for k, v in grid.summarize(report["rows"]).items()):
        raise ValueError("R79 score drift")
    return plan, report["rows"]


def audit(row):
    n, i, a = row["size"], row["slot"], row["arm"]
    record = read(ROOT / f"{n}-{i}-{a}.json", row["sha256"])
    verify(record, row)
    events = [{"rival": j, **first(record["frames"], i, j)} for j in range(n) if j != i]
    return {"size": n, "slot": i, "arm": a, "contacts": row["contacts"], "events": events}


def summarize(rows):
    if [(r["size"], r["slot"], r["arm"]) for r in rows] != grid.schedule():
        raise ValueError("incomplete R79 grid")
    scores = {}
    for n in grid.SIZES:
        totals = {}
        for arm in grid.ARMS:
            runs = [r for r in rows if r["size"] == n and r["arm"] == arm]
            for r in runs:
                if [e["rival"] for e in r["events"]] != [j for j in range(n) if j != r["slot"]]:
                    raise ValueError("missing rival")
            events = [e for r in runs for e in r["events"]]
            clean = Counter(e["kind"] for e in events if e["clean"])
            totals[arm] = {
                "opportunities": len(events),
                "counts": dict(Counter(e["kind"] for e in events)),
                "clean_gain": clean["gain"],
                "clean_loss": clean["loss"],
                "by_slot": [
                    sum(e["kind"] == "gain" and e["clean"] for e in r["events"]) for r in runs
                ],
                "contacts": sum(r["contacts"] for r in runs),
            }
        flat, pooled = totals["flat"], totals["set"]
        diff = [s - f for s, f in zip(pooled["by_slot"], flat["by_slot"], strict=True)]
        better = sum(x > 0 for x in diff)
        worse = sum(x < 0 for x in diff)
        scores[str(n)] = {
            **totals,
            "better": better,
            "worse": worse,
            "ties": diff.count(0),
            "pass": better > worse
            and pooled["clean_loss"] <= flat["clean_loss"]
            and pooled["contacts"] <= flat["contacts"],
        }
    return {"scores": scores, "pass": all(s["pass"] for s in scores.values())}


def run(out: Path):
    out = out.resolve()
    if out.parent != RUNS or not out.name.startswith("grid-position-change-") or out.exists():
        raise ValueError("use a fresh runs/grid-position-change-* directory")
    old, source = inputs()
    out.mkdir(exist_ok=False)
    digest = freeze(
        out / "plan.json",
        {
            "pin": KARTSIM_COMMIT,
            "r79": REPORT,
            "track": old["track"],
            "schedule": old["schedule"],
            "gap_m": GAP,
            "hold": HOLD,
            "cpu_limit": LIMIT,
            "gate": "First sustained reversal only. More paired slots with additional clean Set gains than fewer, no more clean losses or field contacts at each size.",
        },
    )
    rows = [audit(r) for r in source]
    result = summarize(rows)
    cpu = cpu_seconds()
    if cpu >= LIMIT:
        raise RuntimeError("CPU allowance exhausted")
    print(
        freeze(out / "summary.json", {"plan_sha256": digest, "rows": rows, **result, "cpu_s": cpu}),
        result["pass"],
    )


if __name__ == "__main__":
    tyro.cli(run)
