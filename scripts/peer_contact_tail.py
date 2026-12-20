"""Audit contact concentration in the frozen R22 transfer pairs, without replay."""

from __future__ import annotations

import resource
import time
from collections import Counter
from pathlib import Path

import tyro
from novel_roads import freeze
from pace_score import RIVALS
from peer_substitution import MODES, read, totals
from same_base_transfer import SLOTS, recount, transfer_pass

R22 = Path("runs/r22-same-transfer")
REFERENCE = "f490435e6db2abf7034290d7982de31620cae4e8ac2c8c6cdf38c28706e8fee5"
OUT = Path("runs/peer-contact-tail")
BUDGET = 90


def archive(root=R22):
    source = read(root / "summary.json", REFERENCE)
    # Verify the plan, pin, rival panels, controls, complete seed grids and gate.
    recount(root)
    rows = []
    starts = 0
    for rival in RIVALS:
        data = read(root / rival / "summary.json", source["sources"][rival])
        panel = read(root / rival / "panel.json", data["panel_sha256"])
        starts += len(panel["histories"])
        cases = [h for h in panel["histories"] if h["cut"] is not None]
        delays = {h["prefix_sha256"]: h["delay"] for h in cases}
        for row in data["rows"]:
            rows.append({**row, "rival": rival, "delay": delays[row["prefix_sha256"]]})
    return source, starts, rows


def binary(rows, hit):
    """Use pass_spacing.compare's paired counts without requiring R23-only flags."""
    pairs = [(hit(r["visible"]), hit(r["masked"])) for r in rows]
    visible = sum(v for v, _ in pairs)
    masked = sum(m for _, m in pairs)
    both = sum(v and m for v, m in pairs)
    return {
        "visible": visible,
        "masked": masked,
        "both": both,
        "visible_only": visible - both,
        "masked_only": masked - both,
        "neither": len(rows) - visible - masked + both,
    }


def compare(rows):
    ticks = [(r["visible"]["contacts"], r["masked"]["contacts"]) for r in rows]
    contact = binary(rows, lambda a: a["contacts"] > 0)
    return {
        "pairs": len(rows),
        "contact_ticks": {
            "visible": sum(v for v, _ in ticks),
            "masked": sum(m for _, m in ticks),
            "visible_fewer": sum(v < m for v, m in ticks),
            "visible_more": sum(v > m for v, m in ticks),
            "equal": sum(v == m for v, m in ticks),
        },
        "contact": contact,
        "any_contact_rate": {m: contact[m] / len(rows) if rows else None for m in MODES},
        "interrupted": binary(rows, lambda a: a["status"] == "interrupted"),
        "clean_pass": binary(rows, lambda a: a["clean_pass"]),
        "held_lead": "unmeasured",
    }


def panel(rows):
    reports = {}
    cells = []
    for rival in RIVALS:
        slots = []
        for slot in SLOTS:
            group = [r for r in rows if r["rival"] == rival and r["slot"] == slot]
            score = totals(group)
            slots.append({"slot": slot, **score})
            cells.append({"rival": rival, "slot": slot, "pass": score["better"], **compare(group)})
        reports[rival] = {"slots": slots}
    return {"pass": transfer_pass(reports), "cells": cells, "overall": compare(rows)}


def analyze(rows):
    primary = panel(rows)
    # A packet digest can in principle recur across rivals. Omit all its uses together.
    prefixes = sorted({r["prefix_sha256"] for r in rows})
    folds = []
    for prefix in prefixes:
        kept = [r for r in rows if r["prefix_sha256"] != prefix]
        folds.append({"omitted": prefix, "removed_pairs": len(rows) - len(kept), **panel(kept)})
    return {"primary": primary, "distinct_prefixes": len(prefixes), "leave_one_out": folds}


def run(out: Path = OUT):
    soft, hard = resource.getrlimit(resource.RLIMIT_CPU)
    cap = min(x for x in (BUDGET - 10, soft, hard) if x != resource.RLIM_INFINITY)
    resource.setrlimit(resource.RLIMIT_CPU, (cap, cap))
    source, starts, rows = archive()
    result = analyze(rows)
    if result["primary"]["pass"] != source["pass"]:
        raise ValueError("changed transfer decision")
    setups = len({(r["rival"], r["prefix_sha256"]) for r in rows})
    out.mkdir(parents=True, exist_ok=False)
    plan = freeze(
        out / "plan.json",
        {
            "r22_sha256": REFERENCE,
            "r22_plan_sha256": source["plan_sha256"],
            "budget_seconds": BUDGET,
            "gate": "R22 transfer_pass on all pairs; omissions are diagnostic only",
            "omission_unit": "prefix_sha256 across all seeds, slots and rivals",
        },
    )
    ledger = freeze(out / "pairs.json", rows)
    result.update(
        plan_sha256=plan,
        pairs_sha256=ledger,
        starts=starts,
        setups=setups,
        no_setup=starts - setups,
        cpu_seconds=time.process_time(),
    )
    digest = freeze(out / "summary.json", result)
    print(starts, "starts", setups, "setups", result["distinct_prefixes"], "distinct prefixes")
    print(result["primary"]["overall"])
    for cell in result["primary"]["cells"]:
        print(cell["rival"], cell["slot"], cell["pass"], cell["contact"], cell["contact_ticks"])
    for r in rows:
        if r["visible"] != r["masked"]:
            print(r)
    folds = result["leave_one_out"]
    for key in ("contact_ticks", "contact", "interrupted", "clean_pass"):
        values = [f["overall"][key] for f in folds]
        print(key, "V-M", Counter(v["visible"] - v["masked"] for v in values))
    print("gate", result["primary"]["pass"], "fold passes", sum(f["pass"] for f in folds))
    print("CPU seconds", result["cpu_seconds"], "summary SHA256", digest)


if __name__ == "__main__":
    tyro.cli(run)
