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
from kartsim_gym.manifest import file_sha256

EXTRA = ("village_R03", "forest_R02", "desert_R01")


EXPANDED = (*EXTRA, "village_R04", "forest_R04", "desert_R02", "forest_R05")
Study = Literal["paired", "scale", "strategy", "rehearsal", "expert", "karts"]
ARMS = {
    "expert": ("single", "eight"),
    "karts": ("practice", "mixed_karts"),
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
        if study == "karts":
            workers = 24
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
            envs_per_worker=4
            if study == "karts"
            else (128 if study == "paired" else 160) // workers,
            extra_karts=(1398, 83) if arm == "mixed_karts" else (),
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
    parent = file_sha256(init)
    arms = {}
    for arm, args in plan(init, out, study, rounds, seed, threads).items():
        if not parent or file_sha256(init) != parent:
            raise RuntimeError("initial checkpoint changed")
        print(f"Training {arm} (seed {seed}, {rounds} rounds)", flush=True)
        summary = ppo.train(args)
        expected = rounds * args.num_workers * args.envs_per_worker * args.rollout
        unit = expected // (args.home_weight + len(args.extra_tracks))
        split = {args.track: unit * args.home_weight, **dict.fromkeys(args.extra_tracks, unit)}
        if summary["decisions"] != expected or summary["decisions_by_track"] != split:
            raise RuntimeError(f"unexpected training budget for {arm}")
        checkpoints[arm] = args.out / "last.pt"
        arms[arm] = {
            "parent_sha256": parent if args.init else None,
            "last_sha256": file_sha256(checkpoints[arm]),
            "decisions_by_track": split,
            "training_karts": [args.kart or 0, *args.extra_karts],
        }
    if file_sha256(init) != parent:
        raise RuntimeError("initial checkpoint changed")
    lineage = {"study": study, "seed": seed, "initial_sha256": parent, "arms": arms}
    (out / "lineage.json").write_text(json.dumps(lineage, indent=2) + "\n")

    torch.set_num_threads(1)
    results = {}
    for name, checkpoint in checkpoints.items():
        folder = out / name / "evaluation"
        job = Benchmark(
            checkpoint=str(checkpoint),
            engine="native",
            tasks=("official", "track", "kart") if study == "karts" else ("official", "track"),
            out=folder,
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
