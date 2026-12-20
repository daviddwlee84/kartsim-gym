"""Retrospective section 3 stall check on the nine frozen R71 histories."""

from __future__ import annotations

from pathlib import Path

import ice_stall_trace as ice
import numpy as np
import tyro
from ground_loss import RUNS
from novel_roads import freeze
from road_vote import cpu_seconds
from student_state_rehearsal import read

from kartsim_gym import KARTSIM_COMMIT

R71 = RUNS / "ice-stall-trace-r71"
REPORT = "fd41c3cd5adca250ec2acc3c6384ca1ead2fff7e3d965bfbb4f2812ffedac3b2"
SECTION = (1, 3)
LIMIT = 30


def inputs():
    report = read(R71 / "summary.json", REPORT)
    plan = read(R71 / "plan.json", report["plan_sha256"])
    if (plan["pin"], plan["track"], plan["r70"]) != (KARTSIM_COMMIT, ice.TRACK, ice.R70):
        raise ValueError("R71 lineage mismatch")
    path = (
        RUNS
        / "fold-screen-a/workspace/webclone/KartSim-src/client"
        / f"{ice.TRACK}-kartsim-gym-map.json"
    )
    geometry = read(path, plan["map_sha256"])
    walls = np.asarray(geometry["wall"], dtype=float).reshape(-1, 3, 2)
    if (
        geometry["track"] != ice.TRACK
        or geometry["format"] != "kartsim-gym-map-v1"
        or not len(walls)
        or not np.isfinite(walls).all()
    ):
        raise ValueError("invalid R71 geometry")
    drivers = report["drivers"]
    if ice.compare(drivers) != {"matched": report["matched"], "pass": report["pass"]}:
        raise ValueError("R71 score drift")
    histories = {}
    for name in ice.NAMES:
        saved = drivers[name]
        samples = read(R71 / f"{name}.json", saved["samples_sha256"])
        if (
            not samples
            or [p["step"] for p in samples] != list(range(len(samples)))
            or {**ice.describe(samples, walls), "samples_sha256": saved["samples_sha256"]} != saved
        ):
            raise ValueError("R71 trajectory drift")
        histories[name] = samples
    return histories, walls, plan


def describe(samples, walls):
    first = ice.trace.first_stall(samples)
    stall = ice.trace.first_stall(samples, onset_section=SECTION)
    if stall is not None:
        stall["wall_ids"] = ice.trace.wall_ids(stall, walls)
    earlier = bool(
        first
        and stall
        and first["lap"] == 1
        and first["section"] == 1
        and first["step"] < stall["step"]
    )
    return {
        "first_section": first["section"] if first else None,
        "earlier": earlier,
        "stall": stall,
    }


def compare(drivers):
    compatible = ice.compare(drivers)["matched"]
    matched = [
        group for group in compatible if any(drivers[name]["earlier"] for name in group["drivers"])
    ]
    return {"compatible": len(compatible), "matched": matched, "pass": bool(matched)}


def run(out: Path):
    out = out.resolve()
    if out.parent != RUNS or not out.name.startswith("ice-section-stall-") or out.exists():
        raise ValueError("use a fresh runs/ice-section-stall-* directory")
    out.mkdir(exist_ok=False)
    plan = freeze(
        out / "plan.json",
        {
            "pin": KARTSIM_COMMIT,
            "r71": REPORT,
            "track": ice.TRACK,
            "onset_section": SECTION,
            "cpu_limit": LIMIT,
            "gate": "Require a compatible unassisted sextet, two seeds per family, including a previous section 1 stall. Keep all earlier records and rescue counts.",
        },
    )
    histories, walls, _ = inputs()
    drivers = {name: describe(samples, walls) for name, samples in histories.items()}
    result = compare(drivers)
    cpu = cpu_seconds()
    if cpu >= LIMIT:
        raise RuntimeError("CPU allowance exhausted")
    print(
        freeze(
            out / "summary.json", {"plan_sha256": plan, "drivers": drivers, **result, "cpu_s": cpu}
        ),
        len(result["matched"]),
    )


if __name__ == "__main__":
    tyro.cli(run)
