"""Paired native practice pilot: deterministic PPO vs slow ray-guided gate following."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import tyro

from kartsim_gym import EnvConfig, actions, observation, runtime
from kartsim_gym.backend import KRL1Process
from kartsim_gym.manifest import file_sha256
from kartsim_gym.protocol import OUTCOMES

TARGET = "village_R01_rvs"
SECTIONS = (4, 5, 6, 7)
SLOTS = 4
STEPS = 375  # 12 s at repeat=2
GOAL = 100
SPEED = observation.index("forward_speed")
WALL = observation.index("wall_contact")
ANGLES = np.array(observation.RAY_DEGREES)
RAYS = [observation.index(f"ray{d:+d}_distance") for d in ANGLES]
GATES = [[observation.index(f"gate{g}_{axis}") for axis in ("forward", "right")] for g in (0, 1)]


def follow(obs):
    """Prefer open rays near the gate bearing; brake above target, coast near it."""
    near, far = obs[:, GATES[0]], obs[:, GATES[1]]
    aim = np.where(np.linalg.norm(near, axis=1)[:, None] < 0.12, far, near)
    bearing = np.degrees(np.arctan2(aim[:, 1], aim[:, 0]))
    free = obs[:, RAYS] * 80
    score = np.minimum(free, 32) - 0.25 * np.abs(ANGLES - bearing[:, None])
    turn = ANGLES[score.argmax(axis=1)]
    target = np.where(free[:, ANGLES == 0].ravel() < 12, 10, 15)
    speed = obs[:, SPEED] * 60
    choice = np.zeros((len(obs), 5), dtype=int)
    choice[:, 0] = np.select([turn < 0, turn > 0], [1, 2])
    choice[:, 1] = np.select([speed < target, speed > target + 1], [1, 2])
    return choice


def measure(proc, policy, initial):
    """Stop scoring each slot at its first 100 m crossing, episode end or deadline."""
    obs = initial
    active = np.ones(len(obs), dtype=bool)
    rows = [{"peak_m": 0.0, "first_wall": None} for _ in obs]
    for step in range(1, STEPS + 1):
        block = proc.step(actions.encode(policy(obs)))
        ended = block.done != 0
        contact = np.where(ended, block.final_obs[:, WALL], block.obs[:, WALL]) > 0
        for i in np.flatnonzero(active):
            row = rows[i]
            row["peak_m"] = max(row["peak_m"], float(block.progress[i]))
            if contact[i] and row["first_wall"] is None:
                row["first_wall"] = {
                    "step": step,
                    "progress_m": float(block.progress[i]),
                    "pre_speed_mps": float(obs[i, SPEED] * 60),
                    "pre_gate_m": float(np.linalg.norm(obs[i, GATES[0]]) * 100),
                    "pre_longest_ray_m": float(obs[i, RAYS].max() * 80),
                }
            clear = bool(block.progress[i] >= GOAL)
            if clear or ended[i] or step == STEPS:
                row.update(clear=clear, steps=step, outcome=OUTCOMES[block.outcome[i]])
                active[i] = False
        if not active.any():
            break
        obs = block.obs
    return rows


def paired(ws, policy, section, flying, seed):
    config = EnvConfig(
        official=0,
        laps=1,
        start_section=section,
        flying_start=flying,
        repeat=2,
        episode_steps=STEPS,
    )
    result = {"section": section, "flying": flying, "seed": seed}
    initial = None
    for name, driver in (("ppo", policy), ("slow", follow)):
        with KRL1Process(ws, TARGET, SLOTS, seed, config, engine="native") as proc:
            obs = proc.reset()
            if initial is None:
                initial = obs.copy()
            elif not np.array_equal(initial, obs):
                raise RuntimeError("unpaired initial observations")
            result[name] = measure(proc, driver, obs)
    return result


def probe(checkpoint: Path, out: Path = Path("runs/clearance/result.json")) -> None:
    """Check the loaded simulator for valid start sections before running paired trials."""
    import torch

    from kartsim_gym.baselines import ppo

    if out.exists():
        raise FileExistsError(out)
    digest = file_sha256(checkpoint)
    torch.set_num_threads(1)
    model, _ = ppo.load(checkpoint)
    policy = model.as_policy(True)
    ws = runtime.workspace((TARGET,), auto_setup=False)
    from recovery import check_official

    valid, _ = check_official(policy, ws, TARGET)
    if not set(SECTIONS).issubset(valid):
        raise ValueError("required section unavailable; refusing random fallback")
    cases = []
    for section in SECTIONS:
        for flying in (False, True):
            case = paired(ws, policy, section, flying, 42000 + section)
            cases.append(case)
            print(section, flying, {k: sum(r["clear"] for r in case[k]) for k in ("ppo", "slow")})
    report = {
        "checkpoint_sha256": digest,
        "simulator_commit": ws.upstream.commit,
        "track": TARGET,
        "goal_m": GOAL,
        "limit_steps": STEPS,
        "decision_s": EnvConfig(repeat=2).decision_seconds(),
        "cases": cases,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    tyro.cli(probe)
