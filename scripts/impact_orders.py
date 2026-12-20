"""Repeat the live-impact test on two predeclared slot-balanced permutations."""

from __future__ import annotations

import json
import time
from functools import partial
from pathlib import Path

import torch
import tyro
from ground_loss import RUNS
from live_impact_entry import CLEAR, GRID_PLAN, HOLD, HORIZON, SEARCH, compare, select, summarize
from novel_roads import freeze
from pack_mixed_grid import ROSTER, SEATS, TRACK, choose, classify, controllers, drive
from pass_feasibility import prepared_workspace
from pass_forks import checked
from road_vote import cpu_seconds

from kartsim_gym import KARTSIM_COMMIT
from kartsim_gym.manifest import file_sha256
from kartsim_gym.pack_env import PackEnv

STRIDES = (3, 5)
LIMIT = 490


def grids(stride):
    if stride not in STRIDES:
        raise ValueError("unregistered order")
    return [tuple(ROSTER[(j - i) * stride % SEATS] for j in range(SEATS)) for i in range(SEATS)]


def check_budget(start, cost):
    if cost + time.monotonic() - start >= LIMIT - 25:
        raise RuntimeError("insufficient headroom")


def restore(out, original, stride, inventory):
    if len(inventory) != SEATS:
        raise ValueError("incomplete recorded inventory")
    for slot, roster in enumerate(grids(stride)):
        row = inventory[slot]
        name = f"{slot}-visible.json"
        data = json.loads(checked(original / str(stride) / name, row["sha256"]).read_bytes())
        if row != {
            **select(data["frames"], slot),
            "sha256": row["sha256"],
            "drivers": classify(data, roster),
        }:
            raise ValueError("recorded cut changed")
        if freeze(out / name, data) != row["sha256"]:
            raise ValueError("recorded grid changed")
    return inventory


def panel(out, ws, actors, adapter, stride, original=None, inventory=None):
    out.mkdir(exist_ok=False)
    if original is not None:
        cuts = restore(out, original, stride, inventory)
    else:
        cuts = record(out, ws, actors, adapter, stride)
    cost, start = cpu_seconds(), time.monotonic()
    with PackEnv(track=TRACK, racers=SEATS, workspace=ws) as env:
        for row in cuts:
            check_budget(start, cost)
            path = out / "{slot}-visible.json".format(**row)
            data = json.loads(checked(path, row["sha256"]).read_bytes())
            if drive(env, tape=data["commands"]) != data:
                raise ValueError("new live grid diverged")
    return cuts


def record(out, ws, actors, adapter, stride):
    cuts = []
    cost, start = cpu_seconds(), time.monotonic()
    with PackEnv(track=TRACK, racers=SEATS, workspace=ws) as env:
        for slot, roster in enumerate(grids(stride)):
            check_budget(start, cost)
            act = partial(choose, roster=roster, mode="visible", policies=actors, adapter=adapter)
            race = drive(env, controller=act)
            drivers = classify(race, roster)
            sha = freeze(out / f"{slot}-visible.json", race)
            cuts.append({**select(race["frames"], slot), "sha256": sha, "drivers": drivers})
    return cuts


@torch.inference_mode()
def run(out: Path, resume_from: Path | None = None, cuts_sha256: str | None = None):
    if (resume_from is None) != (cuts_sha256 is None):
        raise ValueError("provide both the interrupted archive and its cuts digest")
    torch.set_num_threads(1)
    out = out.resolve()
    if out.parent != RUNS or not out.name.startswith("impact-orders"):
        raise ValueError("use a fresh impact-orders directory")
    ws = prepared_workspace()
    track = file_sha256(ws.track_file(TRACK))
    actors, adapter, weights = controllers(track)
    original = json.loads(
        checked(RUNS / "pack-mixed-grid-r38-resumed/plan.json", GRID_PLAN).read_bytes()
    )
    if (original["pin"], original["track_sha256"], original["weights"]) != (
        KARTSIM_COMMIT,
        track,
        weights,
    ):
        raise ValueError("R38 roster changed")
    out.mkdir(exist_ok=False)
    plan = freeze(
        out / "plan.json",
        {
            "grid": GRID_PLAN,
            "pin": KARTSIM_COMMIT,
            "orders": {s: grids(s) for s in STRIDES},
            "hold": HOLD,
            "horizon": HORIZON,
            "first_after": SEARCH,
            "clear": CLEAR,
            "cpu_limit": LIMIT,
            "gate": "Each order must separately pass the original live-impact test: four changed cases, two route bands, more distance gains than losses, no increased impact total or ineligible branches.",
        },
    )
    saved = {}
    if resume_from is not None:
        checked(resume_from / "plan.json", plan)
        saved = json.loads(checked(resume_from / "cuts.json", cuts_sha256).read_bytes())
        if set(saved) != {str(s) for s in STRIDES} or (resume_from / "summary.json").exists():
            raise ValueError("expected two interrupted orders")
    cuts = {
        s: panel(out / str(s), ws, actors, adapter, s, resume_from, saved.get(str(s)))
        for s in STRIDES
    }
    registration = freeze(out / "cuts.json", cuts)
    scores = {}
    rows = {}
    cost, start = cpu_seconds(), time.monotonic()
    with PackEnv(track=TRACK, racers=SEATS, workspace=ws) as env:
        for s in STRIDES:
            rows[s] = []
            for row in cuts[s]:
                check_budget(start, cost)
                result = (
                    compare(env, adapter, row, archive=out / str(s), limit=LIMIT)
                    if row["status"] == "ready"
                    else row
                )
                rows[s].append(result)
            scores[s] = summarize(rows[s])
    if cpu_seconds() >= LIMIT:
        raise RuntimeError("CPU limit")
    print(
        freeze(
            out / "summary.json",
            {
                "plan_sha256": plan,
                "resumed_cuts": cuts_sha256,
                "cuts_sha256": registration,
                "rows": rows,
                "scores": scores,
                "pass": all(r["pass"] for r in scores.values()),
                "cpu_s": cpu_seconds(),
            },
        ),
        scores,
    )


if __name__ == "__main__":
    tyro.cli(run)
