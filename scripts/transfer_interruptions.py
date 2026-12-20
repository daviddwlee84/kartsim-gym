"""Recount first motion flags in the fixed R31 archive without rerunning a race."""

from __future__ import annotations

import json
import resource
from collections import Counter
from pathlib import Path

import pass_interruptions
import transfer_lead
import tyro
from novel_roads import freeze
from pass_forks import HOLD, HORIZON
from peer_substitution import MODES, read
from road_vote import cpu_seconds

PROTOCOL = Path(__file__).resolve().parents[1] / "docs/research/transfer-interruptions.md"
REFERENCE = "e4813b98438f2fd266bce5743c3e8c2a44c1c8c3cc904de6da1daa4a19c6b68a"
OUT = Path("runs/transfer-interruptions")
FIRST_HOLD = HORIZON - HOLD + 1
DRIVERS = ("ego", "rival", "tie")
FLAGS = {
    f"{seat}_{kind}": seat for seat in pass_interruptions.SEATS for kind in ("progress", "rescue")
}


def registration():
    spec = json.loads(PROTOCOL.read_text().split("```json\n", 1)[1].split("```", 1)[0])
    if (
        spec["r31_sha256"] != REFERENCE
        or (spec["pairs"], spec["budget_cpu_s"], spec["first_hold_step"]) != (180, 50, FIRST_HOLD)
        or len(spec["cell_pairs"]) != 6
        or sum(spec["cell_pairs"]) != spec["pairs"]
    ):
        raise ValueError("changed interruption registration")
    return spec


def archive(spec):
    root = transfer_lead.OUT
    saved = read(root / "summary.json", spec["r31_sha256"])
    frozen = read(root / "plan.json", saved["plan_sha256"])
    ledger = read(root / "replay.json", saved["replay_sha256"])
    contract = transfer_lead.registration()
    source, plan, panels = transfer_lead.inputs(contract)
    if frozen != {**contract, "r22_plan_sha256": source["plan_sha256"], "r22": plan}:
        raise ValueError("R31 plan mismatch")
    result = transfer_lead.analyze(source, panels, ledger)
    if (
        result != {key: saved[key] for key in ("pass", "overall", "cells")}
        or [c["pairs"] for c in result["cells"]] != spec["cell_pairs"]
        or result["overall"]["pairs"] != spec["pairs"]
        or sum(len(r["rows"]) for r in ledger.values()) != spec["pairs"]
    ):
        raise ValueError("R31 counts or gate mismatch")
    return result, ledger


def driver(arm):
    """Use only simultaneous first flags, not later rescues or final positions."""
    event = arm["first_interruption"]
    if event is None:
        return "uninterrupted"
    flags = event["flags"]
    if not 1 <= event["step"] <= HORIZON or not flags or not set(flags) <= FLAGS.keys():
        raise ValueError("invalid first interruption")
    seats = {FLAGS[flag] for flag in flags}
    return "tie" if len(seats) == 2 else seats.pop()


def breakdown(arms):
    counts = dict.fromkeys((*DRIVERS, "uninterrupted"), 0)
    before = dict.fromkeys(DRIVERS, 0)
    during = dict.fromkeys(DRIVERS, 0)
    for arm in arms:
        who = driver(arm)
        counts[who] += 1
        if who != "uninterrupted":
            phase = before if arm["first_interruption"]["step"] < FIRST_HOLD else during
            phase[who] += 1
    return {
        **pass_interruptions.breakdown(arms),
        "driver": counts,
        "before_step_81": before,
        "steps_81_96": during,
    }


def attribute(rows):
    paired = Counter((driver(r["visible"]), driver(r["masked"])) for r in rows)
    result = {"pairs": len(rows), "visible_masked": {f"{v}/{m}": n for (v, m), n in paired.items()}}
    for mode in MODES:
        arms = [r[mode] for r in rows]
        result[mode] = {
            "all": breakdown(arms),
            "held_lead": breakdown([a for a in arms if a["lead"]]),
        }
    return result


def recount(spec):
    original, ledger = archive(spec)
    cells = []
    for cell in original["cells"]:
        name, slot = cell["rival"], cell["slot"]
        rows = [r for r in ledger[name]["rows"] if r["slot"] == slot]
        cells.append({"rival": name, "slot": slot, "pass": cell["pass"], **attribute(rows)})
    overall = attribute([r for panel in ledger.values() for r in panel["rows"]])
    return {"pass": original["pass"], "overall": overall, "cells": cells}


def run(out: Path = OUT):
    spec = registration()
    limits = (*resource.getrlimit(resource.RLIMIT_CPU), spec["budget_cpu_s"] - 1)
    cap = min(x for x in limits if x != resource.RLIM_INFINITY)
    resource.setrlimit(resource.RLIMIT_CPU, (cap, cap))
    result = recount(spec)
    out.mkdir(exist_ok=False)
    digest = freeze(out / "plan.json", spec)
    cpu = cpu_seconds()
    if cpu > spec["budget_cpu_s"]:
        raise RuntimeError("interruption CPU allowance exhausted")
    summary = freeze(out / "summary.json", {"plan_sha256": digest, "cpu_s": cpu, **result})
    print(result["overall"])
    for cell in result["cells"]:
        print(cell["rival"], cell["slot"], *(cell[m]["all"]["driver"] for m in MODES))
    print("gate", result["pass"], "CPU seconds", cpu, "summary SHA256", summary)


if __name__ == "__main__":
    tyro.cli(run)
