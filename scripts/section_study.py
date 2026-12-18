"""Paired hard-section fine-tuning pilot. The target track is no longer held out."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import tyro
from recovery import WALL, check_official

from kartsim_gym import EnvConfig, actions, runtime
from kartsim_gym.backend import KRL1Process
from kartsim_gym.baselines import ppo
from kartsim_gym.evaluate import race
from kartsim_gym.manifest import file_sha256

TARGET = "village_R01_rvs"
HOME = "village_R01"
SECTIONS = (4, 5, 6, 7)
SLOTS = 16


def measure(proc, policy):
    """A first passage test. A collision only counts if it happened before clearance."""
    obs = proc.reset()
    active = np.ones(len(obs), dtype=bool)
    hit = np.zeros_like(active)
    passed = np.zeros_like(active)
    while active.any():
        block = proc.step(actions.encode(policy(obs)))
        ended = block.done != 0
        obs = np.where(ended[:, None], block.final_obs, block.obs)
        hit |= active & (obs[:, WALL] > 0)
        passed |= active & ((block.progress >= 100) | (ended & (block.outcome == 1)))
        active &= ~(ended | passed)
    return {
        "starts": len(obs),
        "clear": int(passed.sum()),
        "wall": int(hit.sum()),
        "clear_after_wall": int((passed & hit).sum()),
        "clear_without_wall": int((passed & ~hit).sum()),
    }


def evaluate(ws, path, seed):
    model, _ = ppo.load(path)
    policy = model.as_policy(True)
    scores = {}
    for section in SECTIONS:
        for flying in (False, True):
            config = EnvConfig(
                official=0, laps=1, start_section=section, flying_start=flying, episode_steps=375
            )
            with KRL1Process(ws, TARGET, SLOTS, seed + section, config, engine="native") as proc:
                scores[f"{section}-{'flying' if flying else 'standing'}"] = measure(proc, policy)
    report = {"sha256": file_sha256(path), "sections": scores, "official": {}}
    for track in (HOME, TARGET):
        result = race(policy, ws, track, engine="native")
        report["official"][track] = {
            "outcome": result.outcome,
            "seconds": result.seconds,
            "progress_m": result.progress,
        }
    return report


def study(init: Path, out: Path, rounds: int = 32, seed: int = 7, eval_seed: int = 42000):
    """Compare uniform vs section-4 practice; no manual rescue or reward changes."""
    if rounds < 1:
        raise ValueError("rounds must be positive")
    if out.exists():
        raise FileExistsError(out)
    torch.set_num_threads(1)
    ws = runtime.workspace((HOME, TARGET), auto_setup=False)
    policy, _ = ppo.load(init)
    valid, _ = check_official(policy.as_policy(True), ws, TARGET)
    if not set(SECTIONS).issubset(valid):
        raise ValueError("requested practice section unavailable; refusing random fallback")
    out.mkdir(parents=True)
    report = {
        "target": TARGET,
        "seed": seed,
        "eval_seed": eval_seed,
        "rounds": rounds,
        "decisions_per_arm": rounds * 4096,
        "arms": {},
    }
    for arm, start in (("initial", None), ("uniform", -1), ("focused", 4)):
        path = init
        if start is not None:
            args = ppo.Args(
                track=TARGET,
                init=init,
                out=out / arm,
                engine="native",
                chain="polish",
                num_workers=1,
                envs_per_worker=32,
                threads=1,
                rollout=128,
                minibatch=1024,
                rounds=rounds,
                eval_every=rounds,
                seed=seed,
                lr=2e-4,
                config_overrides={"official": 0.25, "weak_start": 0.0, "start_section": start},
            )
            summary = ppo.train(args)
            if summary["decisions"] != report["decisions_per_arm"]:
                raise RuntimeError("training budget mismatch")
            path = args.out / "last.pt"
        report["arms"][arm] = evaluate(ws, path, eval_seed)
        (out / "study.json").write_text(json.dumps(report, indent=2) + "\n")
        print(arm, report["arms"][arm]["official"], flush=True)


if __name__ == "__main__":
    tyro.cli(study)
