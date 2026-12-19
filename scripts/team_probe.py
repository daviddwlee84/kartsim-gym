"""Score four frozen, teammate-blind drivers; no shared-gauge dynamics."""

from __future__ import annotations

import json
from itertools import combinations
from pathlib import Path

import numpy as np
import tyro

from kartsim_gym import KARTSIM_COMMIT
from kartsim_gym.manifest import file_sha256
from kartsim_gym.pack_env import PackEnv


def score(times, first):
    """Slot order stands in for the server's stable loaded order on identical times."""
    if (
        len(times) != 4
        or len(first) != 2
        or len(set(first)) != 2
        or not set(first) <= set(range(4))
    ):
        raise ValueError("need four racers and two distinct first-team slots")
    ranked = sorted((ms, slot) for slot, ms in enumerate(times) if ms is not None)
    totals = [0, 0]
    for rank, (_, slot) in enumerate(ranked):
        totals[int(slot not in first)] += 10 - 2 * rank
    field = 1 if totals[0] >= totals[1] else 2
    return {
        "first_team_slots": list(first),
        "points": totals,
        "snapshot_winner": field,
        "winner": None if totals[0] == totals[1] else field,
    }


def probe(expert: Path, generalist: Path, out: Path):
    """Trusted local PPO checkpoints. Rescore the same race under all six team assignments."""
    import torch

    from kartsim_gym.baselines import ppo

    torch.set_num_threads(1)
    out.mkdir(parents=True, exist_ok=False)
    policies = [ppo.load(path)[0].eval().as_policy(True) for path in (expert, generalist)]
    rows = []
    with PackEnv(racers=4) as env:
        for expert_slots in ((0, 2), (1, 3)):
            obs, info = env.reset(seed=999)
            while obs["active"].any():
                actions = np.zeros((4, 5), dtype=np.int64)
                for model, policy in enumerate(policies):
                    slots = [
                        i for i in range(4) if obs["active"][i] and (i not in expert_slots) == model
                    ]
                    if slots:
                        actions[slots] = policy(obs["state"][slots])
                obs, _, _, _, info = env.step(actions)
            times = [
                int(ms) if done else None
                for done, ms in zip(info["finished"], info["race_ms"], strict=True)
            ]
            rows.append(
                {
                    "expert_slots": expert_slots,
                    "finish_ms": times,
                    "contacts": info["contacts"],
                    "scores": [score(times, pair) for pair in combinations(range(4), 2)],
                }
            )
    report = {
        "schema": "team-rescore-v1",
        "pin": KARTSIM_COMMIT,
        "track": "village_R01",
        "expert": file_sha256(expert),
        "generalist": file_sha256(generalist),
        "shared_gauge": False,
        "teammate_observation": False,
        "grids": rows,
    }
    (out / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    tyro.cli(probe)
