"""Paired local vs central value learning in the shared-gauge four-kart environment."""

from __future__ import annotations

import json
import math
from pathlib import Path

import torch
import tyro
from pack_ppo import PackPolicy, distribution, update
from team_learning import EPOCHS, GRIDS, LR, ROLLOUT, context, evaluate, shared_reward, standings
from torch import nn

from kartsim_gym import KARTSIM_COMMIT, actions
from kartsim_gym.baselines import ppo
from kartsim_gym.manifest import file_sha256
from kartsim_gym.pack_env import MAX_PEERS, PEER_DIM, TeamRaceEnv
from kartsim_gym.protocol import OBS_DIM

PEER_SHAPE = (MAX_PEERS + 3, PEER_DIM)
LOCAL = OBS_DIM + PEER_SHAPE[0] * (PEER_DIM + 1)
GLOBAL = 4 * (OBS_DIM + 2)  # Normalized car features, activity and team membership per seat.


class Learner(nn.Module):
    """Only the local prefix goes to the actor; no trainable trunk is shared."""

    def __init__(self, base, central):
        super().__init__()
        self.central = central
        self.actor = PackPolicy(base, PEER_SHAPE)
        self.value = nn.Sequential(nn.Linear(LOCAL + GLOBAL, 64), nn.Tanh(), nn.Linear(64, 1))
        nn.init.zeros_(self.value[-1].weight)
        nn.init.zeros_(self.value[-1].bias)

    @property
    def adapter(self):
        # The shared PPO update clips both trainable heads, never the frozen parent.
        return nn.ModuleList([self.actor.adapter, self.value])

    def features(self, obs, info, team):
        local = self.actor.encode(context(obs, info, team, True))
        if not self.central:
            return torch.cat((local, local.new_zeros((len(team), GLOBAL))), dim=1)
        state = self.actor.base.norm(torch.as_tensor(obs["state"], dtype=torch.float32))
        active = torch.as_tensor(obs["active"], dtype=torch.bool)[:, None]
        member = torch.tensor([i in team for i in range(4)])[:, None]
        world = torch.cat((state.masked_fill(~active, 0), active.float(), member.float()), dim=1)
        return torch.cat((local, world.reshape(1, -1).expand(len(team), -1)), dim=1).detach()

    def forward(self, x):
        local = x[:, :LOCAL]
        logits, _ = self.actor(local)
        inputs = x if self.central else torch.cat((local, torch.zeros_like(x[:, LOCAL:])), 1)
        v = self.actor.base.critic(local[:, :OBS_DIM]) + self.value(inputs)
        return logits, v.squeeze(-1)


def fit(env, base, rival, central, rounds, seed, scale, path):
    torch.manual_seed(seed)
    model = Learner(base, central)
    optimizer = torch.optim.Adam(model.adapter.parameters(), lr=LR, eps=1e-5)
    team = GRIDS[0]
    obs, info = env.reset(seed=seed)
    logs = []
    resets = finishes = 0
    for _ in range(rounds):
        batch = []
        with torch.no_grad():
            for _ in range(ROLLOUT):
                if not obs["active"][list(team)].any():
                    resets += 1
                    team = GRIDS[resets % len(GRIDS)]
                    obs, info = env.reset(seed=seed + resets)
                active = torch.as_tensor(obs["active"][list(team)])
                x = model.features(obs, info, team)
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
                reward = shared_reward(raw, team, old, points, active) / scale
                finishes += int((torch.as_tensor(info["finished"][list(team)]) & active).sum())
                ended = torch.as_tensor((term | trunc)[list(team)])
                keep = active & ~torch.as_tensor(term[list(team)])
                bootstrap = torch.zeros_like(values)
                if keep.any():
                    _, bootstrap[keep] = model(model.features(obs, info, team)[keep])
                batch.append((x, chosen, logp, values, reward, bootstrap, active, ended))
        logs.append(update(model, optimizer, batch, EPOCHS))
    # Deploy the actor adapter only. No trainer, central weights or global observations.
    torch.save(model.actor.adapter.state_dict(), path)
    return {
        "actor_sha256": file_sha256(path),
        "active_samples": sum(row["samples"] for row in logs),
        "training_finishes": finishes,
        "training": logs,
    }


def study(init: Path, out: Path, rounds: int = 16, seed: int = 11):
    """Trusted local PPO parent. Freeze and reload both actors before scoring either."""
    if rounds < 1 or seed < 0:
        raise ValueError("require positive rounds and nonnegative seed")
    torch.set_num_threads(1)
    base, ckpt = ppo.load(init)
    scale = math.sqrt(float(ckpt.get("state", {}).get("ret_var", 1)))
    if not 0 < scale < math.inf:
        raise ValueError("invalid parent reward scale")
    rival = base.eval().as_policy(True)
    out.mkdir(parents=True, exist_ok=False)
    training, evaluation = {}, {}
    with TeamRaceEnv() as env:
        for arm in ("local", "central"):
            training[arm] = fit(
                env, base, rival, arm == "central", rounds, seed, scale, out / f"{arm}.pt"
            )
        for arm in training:
            actor = PackPolicy(base, PEER_SHAPE).eval()
            state = torch.load(out / f"{arm}.pt", map_location="cpu", weights_only=True)
            actor.adapter.load_state_dict(state)
            evaluation[arm] = [evaluate(env, rival, actor, team, True) for team in GRIDS]
    report = {
        "schema": "team-mappo-v1",
        "pin": KARTSIM_COMMIT,
        "track": "village_R01",
        "shared_gauge": True,
        "parent_sha256": file_sha256(init),
        "seed": seed,
        "rounds": rounds,
        "world_steps_per_arm": rounds * ROLLOUT,
        "updates_per_arm": rounds * EPOCHS,
        "lr": LR,
        "reward_scale": scale,
        "training": training,
        "evaluation": evaluation,
    }
    (out / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(evaluation))


if __name__ == "__main__":
    tyro.cli(study)
