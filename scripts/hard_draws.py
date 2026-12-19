"""Probe stochastic feasibility on the four hardest registered directions, no retries."""

from __future__ import annotations

import io
from pathlib import Path

import torch
import tyro
from novel_roads import drive, freeze
from scale_score import SOURCES, audit, panel

from kartsim_gym import KARTSIM_COMMIT
from kartsim_gym.baselines.ppo import Policy

DRAWS = tuple(range(7110, 7118))


def select(groups, roads):
    chosen = [r for r in roads if groups[r["track"]]["code"] in ("5", "6")]
    if len(chosen) != 4 or len({r["track"] for r in chosen}) != 4:
        raise ValueError("expected four hard directions")
    return chosen


def run(study: Path, baseline: Path, screened: Path, out: Path):
    torch.set_num_threads(1)
    ws, groups, roads, hashes = panel(screened, baseline)
    seed, report, actors = audit(study, hashes)
    chosen = select(groups, roads)
    out.mkdir(parents=True, exist_ok=False)
    freeze(
        out / "plan.json",
        {
            "pin": KARTSIM_COMMIT,
            "training_seed": seed,
            "action_seeds": DRAWS,
            "weights": report,
            "directions": [r["track"] for r in chosen],
        },
    )
    rows = []
    for name in SOURCES:
        model = Policy()
        model.load_state_dict(
            torch.load(io.BytesIO(actors[name]), weights_only=True, map_location="cpu")
        )
        if not all(torch.isfinite(t).all() for t in model.state_dict().values()):
            raise ValueError("nonfinite weights")
        act = model.eval().as_policy(False)
        for road in chosen:
            for draw in DRAWS:
                torch.manual_seed(draw)
                (result,) = drive(ws, [road], {f"{name}-{draw}": act}, out)
                if result["status"] != "evaluated":
                    raise RuntimeError("incomplete attempt")
                rows.append({**result, "arm": name, "draw": draw})
    freeze(out / "summary.json", {"rows": rows})


if __name__ == "__main__":
    tyro.cli(run)
