"""Train visible and blind adapters on the same unrelated solo opponent."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import tyro
from pack_ppo import train

from kartsim_gym import KARTSIM_COMMIT
from kartsim_gym.baselines.ppo import Policy
from kartsim_gym.manifest import file_sha256

BASE = "21dde271e45151718b3c724c92588902dd96af9e43d3aef69116246b1b4145d7"
TRAINER = "76be72ecc5db9417afec9e0d12045b34ea7deeee149d5ec75322a4160d945f2c"
SEEDS = (161, 162, 163)


def wrap(source, digest, dest):
    if file_sha256(source) != digest:
        raise ValueError("unexpected scratch source")
    state = torch.load(source, map_location="cpu", weights_only=True)
    policy = Policy()
    policy.load_state_dict(state, strict=True)
    if not all(torch.isfinite(t).all() for t in state.values()):
        raise ValueError("invalid scratch source")
    torch.save({"policy": state}, dest)
    return file_sha256(dest)


def run(init: Path, trainer: Path, out: Path):
    torch.set_num_threads(1)
    out.mkdir(parents=True, exist_ok=False)
    with TemporaryDirectory() as directory:
        left, right = Path(directory) / "base.pt", Path(directory) / "trainer.pt"
        parent = wrap(init, BASE, left)
        rival = wrap(trainer, TRAINER, right)
        plan = {
            "schema": "pace-train-v1",
            "seeds": SEEDS,
            "pin": KARTSIM_COMMIT,
            "base": BASE,
            "trainer": TRAINER,
            "wrapped": [parent, rival],
            "rounds": 128,
            "reward": "own",
            "input_scale": 1.0,
        }
        (out / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
        hashes = {}
        for seed in SEEDS:
            for blind in (False, True) if seed % 2 else (True, False):
                name = f"{seed}-{'blind' if blind else 'visible'}"
                meta = train(
                    left,
                    out / name,
                    racers=2,
                    opponents=(right,),
                    blind=blind,
                    rounds=128,
                    rollout=128,
                    seed=seed,
                )
                if (
                    meta["parent_sha256"] != parent
                    or meta["opponents_sha256"] != [rival]
                    or meta["active_decisions"] != 16384
                    or meta["updates"] != 512
                    or meta["reward_scale"] != 1.0
                ):
                    raise RuntimeError("invalid training run")
                hashes[name] = meta["last_sha256"]
                (out / "summary.json").write_text(json.dumps(hashes, indent=2) + "\n")


if __name__ == "__main__":
    tyro.cli(run)
