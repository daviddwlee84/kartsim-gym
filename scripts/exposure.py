"""Match the eight-road per-source budget by doubling sixteen-road PPO rounds."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import tyro
from fresh_driver import export, training_inputs
from source_scale import BUDGET, ROUNDS, configs

from kartsim_gym import KARTSIM_COMMIT


def settings(seed, out, tracks):
    return replace(configs(seed, out, tracks)["sixteen"], rounds=2 * ROUNDS)


def run(out: Path, seed: int):
    from road_diversity import ADDED, BASE

    from kartsim_gym.baselines import ppo

    tracks = BASE + ADDED
    args = settings(seed, out, tracks)
    plan = {
        "schema": "exposure-v1",
        "pin": KARTSIM_COMMIT,
        "seed": seed,
        "rounds": args.rounds,
        "tracks": tracks,
        "hashes": training_inputs(tracks),
        "parent": None,
    }
    out.mkdir(parents=True, exist_ok=False)
    (out / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    totals = ppo.train(args, transfer_controls=True)
    report = {"sixteen": export(args.out, totals, tracks, 2 * BUDGET)}
    (out / "summary.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    tyro.cli(run)
