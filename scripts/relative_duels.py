"""Matched progress-reward and live-relative-reward pairs, one pair per seed."""

from __future__ import annotations

import json
from pathlib import Path

import tyro
from matched_duels import study

SEEDS = (111, 112, 113)


def run(init: Path, trainer: Path, rivals: Path, out: Path, seed: int):
    if seed not in SEEDS:
        raise ValueError("unexpected training seed")
    out.mkdir(parents=True, exist_ok=False)
    order = ("own", "relative") if seed % 2 else ("relative", "own")
    plan = {
        "schema": "relative-pair-v1",
        "seed": seed,
        "order": order,
        "rounds": 128,
        "rollout": 128,
    }
    (out / "protocol.json").write_text(json.dumps(plan, indent=2) + "\n")
    for arm in order:
        study(init, trainer, rivals, out / arm, relative=arm == "relative", seeds=(seed,))


if __name__ == "__main__":
    tyro.cli(run)
