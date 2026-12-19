"""A simple bearing controller, not a port of a continuous pure-pursuit controller."""

from __future__ import annotations

import json
import math
from pathlib import Path

import torch
import tyro
from recovery import WALL

from kartsim_gym import KartSimEnv, observation
from kartsim_gym.baselines import ppo
from kartsim_gym.evaluate import EVAL_SEED
from kartsim_gym.manifest import file_sha256


def gate_action(obs):
    """Steer toward a visible route gate; no map ID, extra physics inputs or R."""
    x, y = obs[observation.index("gate0_forward")], obs[observation.index("gate0_right")]
    if math.hypot(x, y) < 0.12:  # gate coordinates use units of 100 m
        x, y = obs[observation.index("gate1_forward")], obs[observation.index("gate1_right")]
    angle = math.atan2(y, x)
    steer = 1 if angle < -0.12 else 2 if angle > 0.12 else 0
    return [steer, 1, 0, 0, 0]


def drive(env, policy, assist):
    obs, _ = env.reset(seed=EVAL_SEED)
    contact = trigger = None
    furthest = None
    prefix = []
    step = 0
    info = {"progress": 0.0}
    while True:
        if contact is None and obs[WALL]:
            contact = step
        if contact is not None and step == contact + 16:
            trigger = {"step": step, "progress_m": info["progress"]}
            furthest = info["progress"]
        if assist and trigger is not None and step < trigger["step"] + 64:
            choice = gate_action(obs)
        else:
            choice = policy(obs[None])[0].tolist()
        if trigger is None:
            prefix.append(choice)
        obs, _, terminated, truncated, info = env.step(choice)
        step += 1
        if trigger is not None and step <= trigger["step"] + 375:
            furthest = max(furthest, info["progress"])
        if terminated or truncated:
            return {
                "trigger": trigger,
                "max_gain_12s_m": None if trigger is None else furthest - trigger["progress_m"],
                "outcome": info["outcome"],
                "end_m": info["progress"],
                "seconds": info["race_time"] if info["finished"] else None,
            }, prefix


def compare(checkpoint: Path, out: Path) -> None:
    """One deterministic paired trial per track on the native simulator."""
    if out.exists():
        raise FileExistsError(out)
    torch.set_num_threads(1)
    model, _ = ppo.load(checkpoint)
    policy = model.as_policy(True)
    results = {}
    for track in ("village_R01", "village_R01_rvs", "village_R12"):
        with KartSimEnv(track, mode="eval", engine="native", auto_setup=False) as env:
            control, prefix = drive(env, policy, False)
            results[track] = {"control": control}
            if control["trigger"] is not None:
                assisted, replay = drive(env, policy, True)
                if replay != prefix or assisted["trigger"] != control["trigger"]:
                    raise RuntimeError("pre-intervention divergence")
                results[track]["assisted"] = assisted
        print(track, results[track])
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps({"checkpoint": file_sha256(checkpoint), "results": results}, indent=2) + "\n"
    )


if __name__ == "__main__":
    tyro.cli(compare)
