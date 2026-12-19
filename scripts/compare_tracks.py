"""Controlled training comparisons with fixed PPO budgets and benchmark seeds."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

import torch
import tyro

from kartsim_gym import benchmark
from kartsim_gym.baselines import ppo
from kartsim_gym.cli.commands import Benchmark

EXTRA = ("village_R03", "forest_R02", "desert_R01")


EXPANDED = (*EXTRA, "village_R04", "forest_R04", "desert_R02", "forest_R05")
Study = Literal["paired", "scale", "strategy", "rehearsal"]
ARMS = {
    "paired": ("single", "mixed"),
    "scale": ("four", "eight"),
    "strategy": ("curriculum", "scratch"),
    "rehearsal": ("rehearsal",),
}


def plan(
    init: Path, out: Path, study: Study, rounds: int, seed: int, threads: int
) -> dict[str, ppo.Args]:
    """Keep a constant rollout batch within each study and across all expanded studies."""
    runs = {}
    for arm in ARMS[study]:
        extra = {"single": (), "mixed": EXTRA, "four": EXTRA}.get(arm, EXPANDED)
        if {benchmark.HOME_TRACK, *extra}.intersection(benchmark.ZERO_SHOT_TRACKS):
            raise ValueError("benchmark tracks must not be used for training")
        workers = 4 if study == "paired" else (10 if arm == "rehearsal" else 8)
        runs[arm] = ppo.Args(
            track=benchmark.HOME_TRACK,
            extra_tracks=extra,
            init=None if arm == "scratch" else init,
            out=out / arm,
            engine="native",
            chain="kartsim" if study == "strategy" else "race",
            rounds=rounds,
            seed=seed,
            num_workers=workers,
            envs_per_worker=(128 if study == "paired" else 160) // workers,
            home_weight=3 if arm == "rehearsal" else 1,
            threads=threads,
            lr=1e-4,
            eval_every=16,
        )
    return runs


def compare(
    init: Path,
    out: Path,
    rounds: int = 64,
    seed: int = 1,
    threads: int = 2,
    study: Study = "paired",
) -> None:
    """Run a fixed-budget study and test only the initial and final policies."""
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"choose a fresh output directory: {out}")
    if not init.is_file():
        raise FileNotFoundError(init)
    checkpoints = {"initial": init}
    for arm, args in plan(init, out, study, rounds, seed, threads).items():
        print(f"Training {arm} (seed {seed}, {rounds} rounds)", flush=True)
        summary = ppo.train(args)
        expected = rounds * args.num_workers * args.envs_per_worker * args.rollout
        unit = expected // (args.home_weight + len(args.extra_tracks))
        split = {args.track: unit * args.home_weight, **dict.fromkeys(args.extra_tracks, unit)}
        if summary["decisions"] != expected or summary["decisions_by_track"] != split:
            raise RuntimeError(f"unexpected training budget for {arm}")
        checkpoints[arm] = args.out / "last.pt"

    torch.set_num_threads(1)
    results = {}
    for name, checkpoint in checkpoints.items():
        folder = out / name / "evaluation"
        job = Benchmark(
            checkpoint=str(checkpoint), engine="native", tasks=("official", "track"), out=folder
        )
        if job.run() != 0:
            raise RuntimeError(f"benchmark failed for {name}")
        document = json.loads((folder / "benchmark.json").read_text())
        if errors := benchmark.validate(document):
            raise ValueError(errors)
        results[name] = {key: task["stats"] for key, task in document["tasks"].items()}
    (out / "comparison.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    tyro.cli(compare)
