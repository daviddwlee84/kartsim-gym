"""Pair clean and delayed PPO rollouts. No lag signal or external correction at test."""

from __future__ import annotations

import json
from pathlib import Path

import tyro
from fresh_driver import export, training_inputs

from kartsim_gym import KARTSIM_COMMIT
from kartsim_gym.manifest import file_sha256

SEEDS = (131, 132)


def run(init: Path, out: Path):
    from road_diversity import BASE, PARENT

    from kartsim_gym.baselines import ppo

    if file_sha256(init) != PARENT:
        raise ValueError("unexpected initial weights")
    plan = {
        "schema": "lag-rollout-v1",
        "seeds": SEEDS,
        "pin": KARTSIM_COMMIT,
        "parent": PARENT,
        "tracks": BASE,
        "rounds": 64,
        "hashes": training_inputs(BASE),
    }
    out.mkdir(parents=True, exist_ok=False)
    (out / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    results = {}
    for seed in SEEDS:
        for arm in ("clean", "delay") if seed % 2 else ("delay", "clean"):
            if file_sha256(init) != PARENT:
                raise ValueError("changed parent")
            name = f"{seed}-{arm}"
            args = ppo.Args(
                track=BASE[0],
                extra_tracks=BASE[1:],
                init=init,
                out=out / name,
                engine="native",
                chain="race",
                num_workers=8,
                envs_per_worker=8,
                rollout=128,
                lr=1e-4,
                threads=2,
                seed=seed,
                rounds=64,
                max_kl=0.0,
                eval_every=16,
            )
            totals = ppo.train(args, transfer_controls=True, delay_rollout=arm == "delay")
            rollout = totals.get("delayed_training")
            if arm == "delay" and (
                not rollout
                or sum(rollout["ages"]) != 524288
                or not rollout["changed"]
                or not rollout["switches"]
            ):
                raise RuntimeError("missing actuator exposure")
            results[name] = {**export(args.out, totals, BASE, 524288), "rollout": rollout}
            (out / "summary.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    tyro.cli(run)
