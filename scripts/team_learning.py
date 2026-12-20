"""Four-seat PPO with a gap-only proxy or a shared-gauge team environment."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch
import tyro
from pack_ppo import PackPolicy, distribution, update
from team_probe import score

from kartsim_gym import KARTSIM_COMMIT, actions
from kartsim_gym.baselines import ppo
from kartsim_gym.manifest import file_sha256
from kartsim_gym.pack_env import MAX_PEERS, PEER_DIM, PackEnv, TeamRaceEnv

GRIDS = ((0, 2), (1, 3))
ROLLOUT = 128
EPOCHS = 4
LR = 3e-4


def context(obs, info, team, show):
    """Select the learner rows and append a separate, marked team radio channel."""
    seats = list(team)
    own = {key: a[seats] for key, a in obs.items()}
    # The ordinary nearest-first peer rows never identify the teammate.
    radio = np.zeros((2, 1, PEER_DIM), dtype=np.float32)
    if show:
        delta = (float(info["route_m"][team[1]]) - float(info["route_m"][team[0]])) / 30
        radio[:, 0, 0] = delta, -delta
    present = np.full((2, 1), show and own["active"].all(), dtype=bool)
    own["peers"] = np.concatenate((own["peers"], radio * present[..., None]), axis=1)
    own["mask"] = np.concatenate((own["mask"], present), axis=1)
    if "teammates" in own:
        # A dedicated row of teammate flags matches the seven sorted peer rows.
        # Unlike the gap signal, own gauge/slots stay visible after a teammate retires.
        extra = np.zeros((2, 2, PEER_DIM), dtype=np.float32)
        valid = np.zeros((2, 2), dtype=bool)
        if show:
            extra[:, 0, :MAX_PEERS] = own["teammates"]
            extra[:, 1, 0] = own["team_gauge"]
            extra[:, 1, 1] = own["blue_slots"]
            extra[:, 1, 2] = own["blue_locked"]
            valid[:] = own["active"][:, None]
        own["peers"] = np.concatenate((own["peers"], extra), axis=1)
        own["mask"] = np.concatenate((own["mask"], valid), axis=1)
    return own


def standings(info, team):
    times = [
        int(t) if ok else None for t, ok in zip(info["race_ms"], info["finished"], strict=True)
    ]
    return {**score(times, team), "finish_ms": times, "contacts": info["contacts"]}


def shared_reward(raw, team, old_points, new_points, active):
    """Team mean route reward plus one raw unit per newly earned rank point."""
    reward = float(raw[list(team)].sum()) / 2 + new_points - old_points
    return active.float() * reward


def train(
    env,
    base,
    rival,
    show,
    rounds,
    scale,
    seed,
    dest,
    *,
    rank_credit=True,
    observer=None,
    after_round=None,
):
    torch.manual_seed(seed)
    model = PackPolicy(base, (MAX_PEERS + (3 if isinstance(env, TeamRaceEnv) else 1), PEER_DIM))
    optimizer = torch.optim.Adam(model.adapter.parameters(), lr=LR, eps=1e-5)
    team = GRIDS[0]
    obs, info = env.reset(seed=seed)
    logs, grids = [], []
    for _ in range(rounds):
        batch = []
        for _ in range(ROLLOUT):
            if not obs["active"][list(team)].any():
                # Both learners are retired; no future team points can be earned.
                grids.append({"learner_points": standings(info, team)["points"][0]})
                team = GRIDS[len(grids) % 2]
                obs, info = env.reset(seed=seed + len(grids))
            with torch.no_grad():
                own = context(obs, info, team, show)
                active = torch.as_tensor(own["active"])
                x = model.encode(own)
                chosen = torch.zeros((2, len(actions.HEADS)), dtype=torch.long)
                logp, values = torch.zeros(2), torch.zeros(2)
                logits, values[active] = model(x[active])
                chosen[active], logp[active], _ = distribution(logits)
                commands = rival(obs["state"]).copy()
                commands[list(team)] = chosen.numpy()
                commands[~obs["active"]] = 0
                old = standings(info, team)["points"][0]
                obs, raw, term, trunc, info = env.step(commands)
                points = standings(info, team)["points"][0]
                if observer is not None:
                    observer(team, commands, obs, info, old, points, active)
                reward = (
                    shared_reward(
                        raw, team, old if rank_credit else 0, points if rank_credit else 0, active
                    )
                    / scale
                )
                ended = torch.as_tensor((term | trunc)[list(team)])
                keep = active & ~torch.as_tensor(term[list(team)])
                bootstrap = torch.zeros_like(values)
                if keep.any():
                    after = context(obs, info, team, show)
                    _, bootstrap[keep] = model(model.encode(after)[keep])
                batch.append((x, chosen, logp, values, reward, bootstrap, active, ended))
        logs.append(update(model, optimizer, batch, EPOCHS))
        if after_round is not None:
            after_round(len(logs), model.adapter)
    torch.save(model.adapter.state_dict(), dest)
    return model.eval(), {
        "adapter_sha256": file_sha256(dest),
        "active_samples": sum(row["samples"] for row in logs),
        "retired_teams_before_reset": grids,
        "updates": rounds * EPOCHS,
        "training": logs,
    }


@torch.no_grad()
def evaluate(env, rival, model, team, show):
    obs, info = env.reset(seed=999)
    exposed = changed = 0
    while obs["active"].any():
        commands = rival(obs["state"]).copy()
        if model is not None and obs["active"][list(team)].any():
            masked = model.greedy(context(obs, info, team, False))
            full = model.greedy(context(obs, info, team, show))
            if show and obs["active"][list(team)].all():
                exposed += 2
                changed += int((masked != full).any(axis=1).sum())
            commands[list(team)] = full
        commands[~obs["active"]] = 0
        obs, _, _, _, info = env.step(commands)
    return {
        **standings(info, team),
        "radio_changes": changed,
        "radio_exposures": exposed,
        "kart_impacts": info["kart_impacts"].tolist(),
        **(
            {"team_fills": info["team_fills"].tolist(), "blue_uses": info["blue_uses"].tolist()}
            if "team_fills" in info
            else {}
        ),
    }


def study(init: Path, out: Path, seed: int = 11, rounds: int = 32, shared_gauge: bool = False):
    """Compare masked and visible team signals under matching physics."""
    if rounds < 1 or seed < 0:
        raise ValueError("require positive rounds and nonnegative seed")
    torch.set_num_threads(1)
    base, ckpt = ppo.load(init)
    scale = math.sqrt(float(ckpt.get("state", {}).get("ret_var", 1)))
    if not 0 < scale < math.inf:
        raise ValueError("invalid reward scale")
    rival = base.eval().as_policy(True)
    out.mkdir(parents=True, exist_ok=False)
    training, evaluation = {}, {}
    with TeamRaceEnv() if shared_gauge else PackEnv(racers=4) as env:
        evaluation["parent"] = [evaluate(env, rival, None, team, False) for team in GRIDS]
        for name, show in (("blind", False), ("radio", True)):
            model, training[name] = train(
                env, base, rival, show, rounds, scale, seed, out / f"{name}.pt"
            )
            evaluation[name] = [evaluate(env, rival, model, team, show) for team in GRIDS]
            if show:
                evaluation["masked"] = [evaluate(env, rival, model, team, False) for team in GRIDS]
    report = {
        "schema": "team-gauge-learning-v1" if shared_gauge else "team-learning-v1",
        "pin": KARTSIM_COMMIT,
        "track": "village_R01",
        "parent_sha256": file_sha256(init),
        "seed": seed,
        "rounds": rounds,
        "world_steps_per_arm": ROLLOUT * rounds,
        "lr": LR,
        "reward_scale": scale,
        "shared_gauge": shared_gauge,
        "training": training,
        "evaluation": evaluation,
    }
    (out / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(evaluation))


if __name__ == "__main__":
    tyro.cli(study)
