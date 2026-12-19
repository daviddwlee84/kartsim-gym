"""Read the clocks of a completed single-driver PPO run without loading a model."""

from __future__ import annotations

import json
import math
from pathlib import Path

import tyro

from kartsim_gym import manifest
from kartsim_gym.config import TICK_S


def count(value, field):
    if type(value) is not int or value <= 0:
        raise ValueError(f"expected positive integer {field}")
    return value


def clock(document, target_decisions=None):
    if "format" in document or "kind" in document:
        if document.get("format") != manifest.FORMAT or document.get("kind") != "train-ppo":
            raise ValueError("expected a train-ppo manifest")
        summary = document["results"]
        if document["totals"] != summary["totals"]:
            raise ValueError("manifest and summary totals disagree")
    else:
        summary = document
    totals = summary["totals"]
    wall = totals["wall_clock_s"]
    if type(wall) not in (float, int) or not math.isfinite(wall) or wall <= 0:
        raise ValueError("need a positive finite wall clock")
    train = count(summary["decisions"], "training decisions")
    slots = count(summary["envs"], "envs")
    rounds = count(summary["rounds"], "rounds")
    all_steps = count(totals["decisions"], "total decisions")
    ticks = count(totals["physics_ticks"], "physics_ticks")
    repeat, remainder = divmod(ticks, all_steps)
    warm = all_steps - train
    if (
        not repeat
        or remainder
        or warm < 0
        or train % (rounds * slots)
        or count(totals["env_steps"], "env_steps") * slots != all_steps
    ):
        raise ValueError("inconsistent PPO counters or variable repeat")
    if summary is not document:
        repeats = {e["action_repeat"] for e in document["envs"] if e["mode"] == "train"}
        if repeats != {repeat}:
            raise ValueError("training repeat disagrees with ticks")
    if not math.isclose(totals["simulated_s"], ticks * TICK_S, rel_tol=0, abs_tol=0.0005):
        raise ValueError("inconsistent simulated seconds")
    batch = train // rounds
    result = {
        "schema": "training-clock-v1",
        "wall_clock_s": wall,
        "envs": slots,
        "repeat": repeat,
        "decisions_per_round": batch,
        "train_decisions": train,
        "warmup_decisions": warm,
        "eval_decisions_separate": totals["eval_decisions"],
        "train_nominal_s": round(train * repeat * TICK_S, 3),
        "warmup_nominal_s": round(warm * repeat * TICK_S, 3),
        "aggregate_nominal_s": totals["simulated_s"],
        "aggregate_nominal_h": round(totals["simulated_s"] / 3600, 6),
        "per_slot_nominal_s": round(totals["simulated_s"] / slots, 3),
        "aggregate_x_real_time": totals["x_real_time"],
        "all_decisions_per_s": totals["decisions_per_s"],
        "train_decisions_per_wall_s": round(train / wall, 2),
    }
    if target_decisions is not None:
        target = count(target_decisions, "target_decisions")
        target_rounds = (target + batch - 1) // batch
        result["projection"] = {
            "requested_train_decisions": target,
            "rounds": target_rounds,
            "train_decisions": batch * target_rounds,
            "train_nominal_s": round(batch * target_rounds * repeat * TICK_S, 3),
            "estimated_wall_s": round(wall * target_rounds / rounds, 3),
        }
    return result


def main(report: Path, target_decisions: int | None = None):
    """Read a PPO summary or manifest and optionally project a total training budget."""
    try:
        result = clock(json.loads(report.read_text()), target_decisions)
        print(json.dumps(result, indent=2, allow_nan=False))
    except (OSError, KeyError, TypeError, ValueError, AttributeError) as exc:
        raise SystemExit(f"invalid PPO report or budget: {exc}") from None


if __name__ == "__main__":
    tyro.cli(main)
