"""Score contact-free following on verified R33 samples, without running KartSim."""

from __future__ import annotations

import json
import resource
from pathlib import Path

import numpy as np
import transfer_motion_timing as r33
import tyro
from novel_roads import freeze
from pass_forks import HORIZON
from peer_contact_tail import binary
from peer_substitution import MODES, read
from road_vote import cpu_seconds

PROTOCOL = Path(__file__).resolve().parents[1] / "docs/research/transfer-following.md"
OUT = Path("runs/transfer-following")
REFERENCE = "884d34ee1f0f641b06eac4b488fd44459f2b720d332277f16fd26bc37d76e587"
MIN_GAP, MAX_GAP, MAX_DISTANCE, STREAK = 5, 20, 22, 16


def registration():
    spec = json.loads(PROTOCOL.read_text().split("```json\n", 1)[1].split("```", 1)[0])
    if (
        spec["r33_sha256"] != REFERENCE
        or (spec["pairs"], spec["budget_cpu_s"]) != (180, 50)
        or spec["cell_pairs"] != [36, 27, 27, 39, 36, 15]
        or spec["horizon"] != HORIZON
        or spec["exclude_cut"] is not True
        or spec["behind_route_m"] != [MIN_GAP, MAX_GAP]
        or (spec["max_distance_m"], spec["consecutive"]) != (MAX_DISTANCE, STREAK)
    ):
        raise ValueError("changed following registration")
    return spec


def archive(spec):
    saved = read(r33.OUT / "summary.json", spec["r33_sha256"])
    frozen = read(r33.OUT / "plan.json", saved["plan_sha256"])
    contract = r33.registration()
    plan, panels, ledger, original = r33.archive(contract)
    if frozen != {**contract, "r22": plan}:
        raise ValueError("R33 plan mismatch")
    replay = read(r33.OUT / "replay.json", saved["replay_sha256"])
    timing = r33.analyze(replay, ledger, panels, original)
    if (
        timing != {key: saved[key] for key in timing}
        or timing["overall"]["pairs"] != spec["pairs"]
        or [c["pairs"] for c in timing["cells"]] != spec["cell_pairs"]
    ):
        raise ValueError("R33 timing or grid mismatch")
    return replay, timing


def score(arm, slot):
    """R33 already checked clocks, contact deltas and flags through decision 96."""
    result = arm["result"]
    streak = longest = 0
    for sample in arm["samples"][1:]:
        route = np.asarray(sample["route_m"], dtype=np.float32)
        behind = float(route[1 - slot] - route[slot])
        if MIN_GAP <= behind <= MAX_GAP and sample["distance"] <= MAX_DISTANCE:
            streak += 1
            longest = max(longest, streak)
        else:
            streak = 0
    interrupted = result["first_interruption"] is not None
    clear = not interrupted and result["contacts"] == 0
    return {
        "streak": longest >= STREAK,
        "clear": clear,
        "following": clear and longest >= STREAK,
        "interrupted": interrupted,
        "contacts": result["contacts"],
        "clean": result["clean_pass"],
    }


def summarize(rows):
    return {
        "pairs": len(rows),
        "following": binary(rows, lambda a: a["following"]),
        **{
            key: {mode: sum(r[mode][key] for r in rows) for mode in MODES}
            for key in ("streak", "clear", "interrupted", "contacts", "clean")
        },
    }


def cell_result(rows, parent):
    counts = summarize(rows)
    ticks = counts["contacts"]
    safe = ticks["visible"] <= ticks["masked"]
    following = counts["following"]
    clean = counts["clean"]
    clean_pass = safe and clean["visible"] > clean["masked"]
    if counts["pairs"] != parent["pairs"] or clean_pass != parent["pass"]:
        raise ValueError("changed cell denominator or original clean-pass gate")
    return {
        "rival": parent["rival"],
        "slot": parent["slot"],
        "pass": safe and following["visible"] > following["masked"],
        "clean_pass": clean_pass,
        **counts,
    }


def recount(spec):
    replay, timing = archive(spec)
    cells, rows = [], []
    for parent in timing["cells"]:
        slot = parent["slot"]
        group = [
            {m: score(row[m], slot) for m in MODES}
            for row in replay[parent["rival"]]["rows"]
            if row["slot"] == slot
        ]
        cells.append(cell_result(group, parent))
        rows.extend(group)
    return {
        "pass": all(cell["pass"] for cell in cells),
        "clean_pass": timing["pass"],
        "overall": summarize(rows),
        "cells": cells,
    }


def run(out: Path = OUT):
    spec = registration()
    limits = (*resource.getrlimit(resource.RLIMIT_CPU), spec["budget_cpu_s"] - 1)
    cap = min(x for x in limits if x != resource.RLIM_INFINITY)
    resource.setrlimit(resource.RLIMIT_CPU, (cap, cap))
    out.mkdir(exist_ok=False)
    plan = freeze(out / "plan.json", spec)
    result = recount(spec)
    cpu = cpu_seconds()
    if cpu > spec["budget_cpu_s"]:
        raise RuntimeError("following CPU allowance exhausted")
    digest = freeze(out / "summary.json", {"plan_sha256": plan, "cpu_s": cpu, **result})
    for cell in result["cells"]:
        print(cell)
    print(result["overall"])
    print("following gate", result["pass"], "clean-pass gate", result["clean_pass"])
    print("CPU seconds", cpu, "summary SHA256", digest)


if __name__ == "__main__":
    tyro.cli(run)
