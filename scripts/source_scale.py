"""Vary source diversity at fixed worker topology and decision budget, from scratch."""

from __future__ import annotations

import json
from pathlib import Path

import tyro
from fresh_driver import export, training_inputs

from kartsim_gym import KARTSIM_COMMIT
from kartsim_gym.baselines.args import PpoArgs

SEEDS = (151, 152, 153)
ROUNDS = 128
WORKERS = 16
SLOTS = 10
ROLLOUT = 256
BUDGET = ROUNDS * WORKERS * SLOTS * ROLLOUT


def configs(seed, out, tracks):
    if seed not in SEEDS or len(set(tracks)) != 16 or len(tracks) != 16:
        raise ValueError("expected registered seed and 16 unique sources")
    arms = (("eight", 8), ("sixteen", 16))
    return {
        name: PpoArgs(
            track=tracks[0],
            extra_tracks=tuple(tracks[1:size]),
            init=None,
            out=out / name,
            engine="native",
            chain="race",
            num_workers=WORKERS,
            envs_per_worker=SLOTS,
            rollout=ROLLOUT,
            lr=3e-4,
            threads=2,
            seed=seed,
            rounds=ROUNDS,
            max_kl=0.0,
            eval_every=16,
        )
        for name, size in (arms if seed % 2 else arms[::-1])
    }


def run(out: Path, seed: int):
    from road_diversity import ADDED, BASE

    from kartsim_gym.baselines import ppo

    tracks = BASE + ADDED
    arms = configs(seed, out, tracks)
    sources = {name: (args.track, *args.extra_tracks) for name, args in arms.items()}
    plan = {
        "schema": "source-scale-v1",
        "pin": KARTSIM_COMMIT,
        "seed": seed,
        "rounds": ROUNDS,
        "sources": sources,
        "hashes": training_inputs(tracks),
        "parent": None,
        "workers": WORKERS,
        "slots": SLOTS,
        "rollout": ROLLOUT,
    }
    out.mkdir(parents=True, exist_ok=False)
    (out / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    results = {}
    for name, args in arms.items():
        totals = ppo.train(args, transfer_controls=True)
        results[name] = export(args.out, totals, sources[name], BUDGET)
        (out / "summary.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    tyro.cli(run)
