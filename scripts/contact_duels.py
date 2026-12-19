"""Matched progress-reward and contact-penalty pairs, one pair per seed."""

from __future__ import annotations

import json
from pathlib import Path

import tyro
from matched_duels import study

SEEDS = (121, 122, 123)


def run(init: Path, trainer: Path, rivals: Path, out: Path, seed: int):
    if seed not in SEEDS:
        raise ValueError("unexpected training seed")
    out.mkdir(parents=True, exist_ok=False)
    order = ("own", "contact") if seed % 2 else ("contact", "own")
    plan = {
        "schema": "contact-pair-v1",
        "seed": seed,
        "order": order,
        "rounds": 128,
        "rollout": 128,
    }
    (out / "protocol.json").write_text(json.dumps(plan, indent=2) + "\n")
    for arm in order:
        study(
            init,
            trainer,
            rivals,
            out / arm,
            contact_cost=0.05 if arm == "contact" else 0.0,
            seeds=(seed,),
        )


if __name__ == "__main__":
    tyro.cli(run)
