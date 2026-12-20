"""Verify R15 Sixteen demonstrations on the eight additional training roads."""

from __future__ import annotations

from pathlib import Path

import torch
import tyro
from anchor_transfer import ARCHIVE, R29, archive, validate_panel
from exposure_score import R15_SHA256
from ground_loss import RUNS
from novel_roads import freeze
from recovery_rescues import PROFILES, build
from road_diversity import ADDED, BASE
from road_vote import cpu_seconds
from scale_score import SEEDS, panel
from teacher_gaps import teachers
from verified_teachers import collect_grid, inventory

from kartsim_gym import KARTSIM_COMMIT, EnvConfig, evaluate

ACTORS = tuple(f"sixteen-{seed}" for seed in SEEDS)
LIMIT = 240


def validate_split(hashes, excluded, development):
    if (
        len(ADDED) != 8
        or len(set(BASE + ADDED)) != 16
        or set(hashes) != set(BASE + ADDED)
        or hashes != excluded
        or len(set(hashes.values())) != 16
        or not all(hashes.values())
        or set(hashes) & set(development)
        or set(hashes.values()) & set(development.values())
    ):
        raise ValueError("source lineage or development split mismatch")


def selection(rows):
    eligible = inventory(rows, ACTORS, ADDED)
    # Selection must not depend on finish time or the order of evaluation.
    selected = {
        track: min(names, key=lambda n: int(n.split("-")[1]))
        for track, names in eligible.items()
        if names
    }
    return {"eligible": eligible, "selected": selected, "pass": len(selected) >= 2}


def run(out: Path):
    torch.set_num_threads(1)
    out = out.resolve()
    if out.parent != RUNS or not out.name.startswith("expanded-teachers"):
        raise ValueError("use a fresh runs/expanded-teachers* directory")
    roads, groups, _, hashes = panel(RUNS / "fold-screen-a", RUNS / "fold-drive-a")
    _, registered = archive(R29, ARCHIVE)
    validate_panel(registered["tracks"], registered["groups"])
    validate_split(hashes, registered["excluded"], registered["tracks"])
    paths, actors = teachers(groups, hashes)
    weights = {name: actors[name] for name in ACTORS}
    if (
        SEEDS != (151, 152, 153)
        or len(set(weights.values())) != 3
        or (evaluate.EVAL_SEED, EnvConfig().kart, EnvConfig().repeat) != (999, 0, 2)
    ):
        raise ValueError("unexpected teacher protocol")
    tracks = {t: hashes[t] for t in ADDED}
    out.mkdir(exist_ok=False)
    plan = freeze(
        out / "plan.json",
        {
            "pin": KARTSIM_COMMIT,
            "tracks": tracks,
            "lineage": hashes,
            "teachers": weights,
            "training": R15_SHA256,
            "panel": ARCHIVE,
            "profiles": PROFILES,
            "seed": 999,
            "kart": 0,
            "cpu_limit": LIMIT,
            "gate": "All three Sixteen actors on all eight additional sources. Select the lowest seed with a stock-replayed zero-rescue finish per road. Require two roads.",
        },
    )
    ws = build(out, tracks, roads=roads)
    rows = collect_grid(roads, ws, out, paths, weights, ADDED, LIMIT)
    results = selection(rows)
    if cpu_seconds() >= LIMIT:
        raise RuntimeError("CPU budget exhausted")
    print(
        freeze(
            out / "summary.json",
            {"plan_sha256": plan, "rows": rows, **results, "cpu_s": cpu_seconds()},
        ),
        results,
    )


if __name__ == "__main__":
    tyro.cli(run)
