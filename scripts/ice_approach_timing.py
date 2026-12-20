"""Test neighboring Back pulse timings on the original Live 140 m clock."""

from __future__ import annotations

import time
from collections import Counter
from itertools import product
from pathlib import Path

import ice_approach as approach
import ice_stall_trace as ice
import torch
import tyro
from ground_loss import RUNS
from novel_roads import freeze
from road_vote import cpu_seconds
from student_recovery_coverage import prefix
from student_state_rehearsal import read
from transfer_wall_response import LOG, ReplayLedger, strict

from kartsim_gym import KARTSIM_COMMIT
from kartsim_gym.manifest import file_sha256

R74 = RUNS / "ice-approach-r74"
REPORT = "a9e5e652579fa269e732fb3b0c59d5e3d356ee6c6ddd90b07a02800fded81fd1"
DISTANCES = {"live": 140, "back": 140, "early": 130, "late": 150}
NEIGHBORS = ("early", "late")
TARGET = "eight-151"
LIMIT = 240


def cuts_for(progress, clock):
    cuts = {arm: approach.crossing(progress, d) for arm, d in DISTANCES.items()}
    if any(c is None for c in cuts.values()) or not (
        cuts["early"] < clock == cuts["live"] == cuts["back"] < cuts["late"]
    ):
        raise ValueError("unmatched approach crossings")
    if cuts["late"] + approach.DURATION > clock + approach.WINDOW[0] or clock + approach.WINDOW[
        1
    ] >= len(progress):
        raise ValueError("incomplete live window")
    return cuts


def inputs():
    stock, actors, registration, histories, _, clocks = approach.inputs()
    prior = read(R74 / "summary.json", REPORT)
    plan = read(R74 / "plan.json", prior["plan_sha256"])
    expected = {
        "pin": KARTSIM_COMMIT,
        "r73": approach.REPORT,
        "models": registration["models"],
        "tracks": {ice.TRACK: registration["track_sha256"]},
        "cuts": clocks,
        "duration": 16,
        "accel": approach.ACCEL,
        "start_m": 140,
        "window": [97, 112],
        "clear_m": 224,
        "kart": 0,
        "reset": 999,
    }
    if any(plan[k] != v for k, v in expected.items()) or (
        approach.DURATION,
        approach.WINDOW,
        approach.CLEAR_M,
    ) != (16, (97, 112), 224):
        raise ValueError("R74 registration drift")
    result = approach.summarize(prior["rows"])
    if any(prior[k] != v for k, v in result.items()) or result["scores"]["back"]["gains"] != [
        TARGET
    ]:
        raise ValueError("R74 score drift")
    refs = {(r["model"], r["arm"]): r for r in prior["rows"] if r["arm"] in ("live", "back")}
    cuts = {
        name: cuts_for([s["progress_m"] for s in histories[name]], clocks[name])
        for name in ice.NAMES
    }
    return stock, actors, plan, refs, cuts


def summarize(rows):
    if [(r["model"], r["arm"]) for r in rows] != list(product(ice.NAMES, DISTANCES)):
        raise ValueError("incomplete timing grid")
    bases = {r["model"]: r for r in rows if r["arm"] == "live"}
    scores = {}
    for arm in NEIGHBORS:
        group = [r for r in rows if r["arm"] == arm]
        gains, losses = [], []
        for r in group:
            name = r["model"]
            base = bases[name]
            if r["clock"] != base["cut"] or r["prefix"] != base["prefixes"][arm]:
                raise ValueError("unmatched clock or prefix")
            if r["changes"] and r["clear"] and not base["clear"]:
                gains.append(name)
            if base["clear"] and not r["clear"]:
                losses.append(name)
        families = Counter(name.partition("-")[0] for name in gains)
        scores[arm] = {
            "gains": gains,
            "losses": losses,
            "retained": TARGET in gains,
            "short": sum(r["short"] for r in group),
            "noops": sum(not r["changes"] for r in group),
            "assisted": sum(r["rescues_through"] > 0 for r in group),
            "strict_finishes": [r["model"] for r in group if strict(r)],
            "pass": TARGET in gains
            and not losses
            and all(families[f] >= 2 for f in ice.clusters.shift.FAMILIES),
        }
    return {"scores": scores, "pass": all(s["pass"] for s in scores.values())}


def trial(ledger, name, policy, refs, cuts, out):
    rows = []
    live_tape = None
    clock = cuts["live"]
    for arm, distance in DISTANCES.items():
        cut = cuts[arm]
        pulse = None if arm == "live" else approach.Approach(policy, cut, "back")
        row, packets, tape, _ = ledger.drive(
            ice.TRACK, name, policy if pulse is None else pulse, arm
        )
        progress = [p for _, _, p in packets]
        proposals = [] if pulse is None else pulse.proposals
        changes = [] if pulse is None else approach.check_pulse(tape, proposals, cut, "back")
        row.update(
            arm=arm,
            cut=cut,
            prefix=prefix(packets, cut),
            proposals=proposals,
            changes=changes,
            progress_sha256=freeze(out / f"{name}-{arm}-progress.json", progress),
            **approach.measure(progress, row["events"], cut, start_m=distance, clock=clock),
        )
        if arm in ("live", "back") and row != refs[name, arm]:
            raise ValueError(f"R74 {arm} drift for {name}")
        row["clock"] = clock
        if pulse is None:
            live_tape = tape
            row["prefixes"] = {k: prefix(packets, c) for k, c in cuts.items()}
        else:
            if live_tape is None:
                raise ValueError("missing Live control")
            base = rows[0]
            if row["prefix"] != base["prefixes"][arm] or [
                t for t in row["events"] if t < 2 * cut
            ] != [t for t in base["events"] if t < 2 * cut]:
                raise ValueError("timing history drift")
            if changes:
                first = changes[0]
                if tape[:first] != live_tape[:first] or proposals[first - cut] != live_tape[first]:
                    raise ValueError("first divergence drift")
            elif tape != live_tape or row["events"] != base["events"]:
                raise ValueError("no-op drift")
        rows.append(row)
    return rows


@torch.inference_mode()
def run(out: Path):
    torch.set_num_threads(1)
    start = time.monotonic()
    out = out.resolve()
    if out.parent != RUNS or not out.name.startswith("ice-approach-timing-") or out.exists():
        raise ValueError("use a fresh runs/ice-approach-timing-* directory")
    stock, actors, old, refs, cuts = inputs()
    out.mkdir(exist_ok=False)
    plan = freeze(
        out / "plan.json",
        {
            "pin": KARTSIM_COMMIT,
            "r74": REPORT,
            "models": old["models"],
            "tracks": old["tracks"],
            "reset": 999,
            "kart": 0,
            "cuts": cuts,
            "distances": DISTANCES,
            "clock": "live-140",
            "duration": approach.DURATION,
            "window": approach.WINDOW,
            "clear_m": approach.CLEAR_M,
            "cpu_limit": LIMIT,
            "gate": "Both neighbors must retain Eight 151 and gain two unassisted clearances per family without losses using the original Live clock.",
        },
    )
    ledger = ReplayLedger(out, old["tracks"], stock, LIMIT)
    rows = []
    for name in ice.NAMES:
        rows.extend(trial(ledger, name, actors[name], refs, cuts[name], out))
    result = summarize(rows)
    cpu = cpu_seconds()
    if ledger.races != 36 or cpu >= LIMIT:
        raise RuntimeError("incomplete grid or CPU limit")
    print(
        freeze(
            out / "summary.json",
            {
                "plan_sha256": plan,
                "counters_sha256": file_sha256(out / LOG),
                "rows": rows,
                **result,
                "cpu_s": cpu,
                "wall_s": time.monotonic() - start,
            },
        ),
        result,
    )


if __name__ == "__main__":
    tyro.cli(run)
