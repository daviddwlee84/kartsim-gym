"""Check the three missing R25 source roads with all six frozen R15 actors."""

from __future__ import annotations

import json
from pathlib import Path

import torch
import tyro
from exposure_score import R15_SHA256, verify_reference
from ground_loss import RUNS
from novel_roads import freeze
from pace_grid import checked
from recovery_rescues import PROFILES, build
from road_vote import cpu_seconds
from scale_score import BASE, SEEDS, SOURCES, audit, panel
from source_distill import BANK
from verified_teachers import collect_grid, inventory

from kartsim_gym import KARTSIM_COMMIT, evaluate

GAPS = ("village_R03", "desert_R01", "forest_R04")
LIMIT = 180


def missing_sources(previous):
    eligible = inventory(previous["rows"])
    missing = tuple(t for t in BASE if not eligible[t])
    if eligible != previous["eligible"] or missing != GAPS:
        raise ValueError("changed source gaps")
    if any(not set(missing).issubset(sources) for sources in SOURCES.values()):
        raise ValueError("not a training source for every teacher")
    return missing


def teachers(groups, hashes):
    paths, weights = {}, {}
    for seed in SEEDS:
        folder = RUNS / f"r15-score/seed-{seed}"
        ref, _, _ = verify_reference(folder, seed, groups)
        summary = json.loads(checked(folder / "summary.json", ref))
        registration = json.loads(checked(folder / "plan.json", summary["plan_sha256"]))
        batch = "b" if seed == 152 else "a"
        study = RUNS / f"r15-scale-{batch}/out/seed-{seed}"
        actual, report, _ = audit(study, hashes)
        if actual != seed or report != registration["checkpoints"]:
            raise ValueError("unexpected training export")
        for arm in SOURCES:
            name = f"{arm}-{seed}"
            paths[name] = study / arm / "actor.pt"
            weights[name] = report[arm]["actor_sha256"]
    if len(set(weights.values())) != 6:
        raise ValueError("expected six distinct actors")
    return paths, weights


def run(out: Path):
    torch.set_num_threads(1)
    out = out.resolve()
    if out.parent != RUNS or not out.name.startswith("teacher-gaps"):
        raise ValueError("use a fresh runs/teacher-gaps* directory")
    bank = RUNS / "verified-teachers-r25"
    previous = json.loads(checked(bank / "summary.json", BANK))
    old = json.loads(checked(bank / "plan.json", previous["plan_sha256"]))
    gaps = missing_sources(previous)
    roads, groups, _, hashes = panel(RUNS / "fold-screen-a", RUNS / "fold-drive-a")
    if (
        old["pin"] != KARTSIM_COMMIT
        or old["tracks"] != {t: hashes[t] for t in BASE}
        or old["kart"] != 0
        or old["profiles"] != PROFILES
        or old["seed"] != evaluate.EVAL_SEED
        or set(gaps).intersection(groups)
    ):
        raise ValueError("changed simulator or split")
    paths, weights = teachers(groups, hashes)
    if set(weights.values()).intersection(old["teachers"].values()):
        raise ValueError("reused original teacher")
    selected = {t: hashes[t] for t in gaps}
    out.mkdir(exist_ok=False)
    registration = freeze(
        out / "plan.json",
        {
            "pin": KARTSIM_COMMIT,
            "tracks": selected,
            "teachers": weights,
            "prior_bank": BANK,
            "training": R15_SHA256,
            "seed": evaluate.EVAL_SEED,
            "kart": 0,
            "profiles": PROFILES,
            "cpu_limit": LIMIT,
            "rule": "one greedy official start per actor and gap, only stock-replayed zero-rescue examples",
        },
    )
    ws = build(out, selected, roads=roads)
    rows = collect_grid(roads, ws, out, paths, weights, gaps, LIMIT)
    eligible = inventory(rows, tuple(weights), gaps)
    if cpu_seconds() >= LIMIT:
        raise RuntimeError("budget exhausted; do not score incomplete data")
    digest = freeze(
        out / "summary.json",
        {"plan_sha256": registration, "rows": rows, "eligible": eligible, "cpu_s": cpu_seconds()},
    )
    print(eligible, digest)


if __name__ == "__main__":
    tyro.cli(run)
