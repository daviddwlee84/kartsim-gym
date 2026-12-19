"""Shared-parameter independent PPO on a synchronous pack, not eight independent races."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch
import tyro
from torch import nn
from torch.distributions import Categorical

from kartsim_gym import KARTSIM_COMMIT, actions
from kartsim_gym.baselines import ppo
from kartsim_gym.manifest import file_sha256
from kartsim_gym.protocol import OBS_DIM

GAMMA = 0.997
LAMBDA = 0.95


class PackPolicy(nn.Module):
    """One frozen solo driver plus a shared residual actor and critic for all slots."""

    def __init__(self, base, peer_shape, blind=False):
        super().__init__()
        if tuple(base.heads) != actions.HEADS:
            raise ValueError("incompatible action heads")
        self.base = base.requires_grad_(False)
        self.blind = blind
        slots, features = peer_shape
        self.adapter = nn.Sequential(
            nn.Linear(OBS_DIM + slots * (features + 1), 64),
            nn.Tanh(),
            nn.Linear(64, sum(actions.HEADS) + 1),
        )
        nn.init.zeros_(self.adapter[-1].weight)
        nn.init.zeros_(self.adapter[-1].bias)

    def encode(self, obs):
        ego = self.base.norm(torch.as_tensor(obs["state"], dtype=torch.float32))
        peers = torch.as_tensor(obs["peers"], dtype=torch.float32)
        mask = torch.as_tensor(obs["mask"], dtype=torch.bool).unsqueeze(-1)
        # Never expose even the number of rivals to the opponent-blind control.
        if self.blind:
            mask = torch.zeros_like(mask)
        visible = peers.masked_fill(~mask, 0).asinh()
        context = torch.cat((visible, mask.float()), -1).flatten(1)
        return torch.cat((ego, context), 1).detach()

    def forward(self, x):
        ego = x[:, :OBS_DIM]
        delta = self.adapter(x)
        logits = self.base.actor(ego) + delta[:, :-1]
        values = self.base.critic(ego).squeeze(-1) + delta[:, -1]
        return logits, values

    @torch.no_grad()
    def greedy(self, obs):
        logits, _ = self(self.encode(obs))
        picks = torch.stack([p.argmax(-1) for p in logits.split(actions.HEADS, -1)], 1)
        picks[~torch.as_tensor(obs["active"], dtype=torch.bool)] = 0
        return picks.numpy()


def distribution(logits, action=None):
    heads = [Categorical(logits=p) for p in logits.split(actions.HEADS, -1)]
    if action is None:
        action = torch.stack([d.sample() for d in heads], 1)
    logp = sum(d.log_prob(a) for d, a in zip(heads, action.T, strict=True))
    return action, logp, sum(d.entropy() for d in heads)


def advantages(rewards, values, bootstrap, active, ended):
    """Trace along time only. Bootstrap a timeout once but never across a reset."""
    delta = rewards + GAMMA * bootstrap - values
    result = torch.zeros_like(delta)
    trace = torch.zeros_like(delta[0])
    for t in reversed(range(len(delta))):
        trace = delta[t] + GAMMA * LAMBDA * trace.masked_fill(ended[t], 0)
        trace = trace.masked_fill(~active[t], 0)
        result[t] = trace
    return result


def update(model, optimizer, batch, epochs):
    x, actions_taken, old_logp, value, reward, bootstrap, active, ended = map(
        torch.stack, zip(*batch, strict=True)
    )
    adv = advantages(reward, value, bootstrap, active, ended)
    target = (value + adv)[active]
    a = adv[active]
    a = (a - a.mean()) / (a.std(unbiased=False) + 1e-8)
    x, chosen, old = x[active], actions_taken[active], old_logp[active]
    for _ in range(epochs):
        logits, v = model(x)
        _, logp, entropy = distribution(logits, chosen)
        ratio = (logp - old).exp()
        policy_loss = -torch.minimum(ratio * a, ratio.clamp(0.8, 1.2) * a).mean()
        value_loss = (v - target).square().mean()
        loss = policy_loss + 0.5 * value_loss - 0.01 * entropy.mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        norm = nn.utils.clip_grad_norm_(model.adapter.parameters(), 0.5, error_if_nonfinite=True)
        optimizer.step()
    return {
        "samples": len(x),
        "samples_per_slot": active.sum(0).tolist(),
        "loss": loss.item(),
        "policy_loss": policy_loss.item(),
        "value_loss": value_loss.item(),
        "entropy": entropy.mean().item(),
        "grad_norm": norm.item(),
    }


def learner_mask(racers, opponents, grid):
    """Rotate the fixed seats, keeping at least one learner on every grid."""
    if not 0 <= opponents < racers:
        raise ValueError("the grid must have at least one learner")
    return torch.tensor([(i - grid) % racers >= opponents for i in range(racers)])


def duel_rewards(rewards, active):
    """Subtract the rival's same-step progress only while both were live."""
    if rewards.shape != (2,) or active.shape != (2,):
        raise ValueError("relative progress requires two seats")
    return rewards - rewards.flip(0) if active.all() else rewards


def contact_penalty(current, previous, cost):
    ticks = int(current) - previous
    if not 0 <= ticks <= 2:
        raise ValueError("expected at most two joint contact ticks per duel decision")
    return ticks * cost


def train(
    init: Path,
    out: Path,
    racers: int = 8,
    rounds: int = 2,
    rollout: int = 128,
    seed: int = 1,
    track: str = "village_R01",
    blind: bool = False,
    epochs: int = 4,
    lr: float = 3e-4,
    opponents: tuple[Path, ...] = (),
    relative: bool = False,
    contact_cost: float = 0.0,
):
    """Train on fixed world decisions from a trusted local solo checkpoint. No evaluation."""
    if not 2 <= racers <= 8 or min(rounds, rollout, epochs) < 1 or not 0 < lr < math.inf:
        raise ValueError("need 2-8 racers and positive budgets and learning rate")
    from kartsim_gym.pack_env import PackEnv

    if contact_cost and (
        not 0 < contact_cost < math.inf or relative or racers != 2 or len(opponents) != 1
    ):
        raise ValueError("contact cost requires a duel, one rival and own reward")
    if relative and (racers != 2 or len(opponents) != 1):
        raise ValueError("relative progress requires one fixed rival in a duel")
    seats = learner_mask(racers, len(opponents), 0)
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    base, checkpoint = ppo.load(init)
    scale = math.sqrt(float(checkpoint.get("state", {}).get("ret_var", 1)))
    if not 0 < scale < math.inf:
        raise ValueError("invalid parent reward scale")
    with torch.random.fork_rng(devices=[]):
        fixed = [ppo.load(path)[0].eval().as_policy(True) for path in opponents]
    out.mkdir(parents=True, exist_ok=False)
    logs = []
    resets = finishes = contacts = 0
    with PackEnv(track=track, racers=racers, collisions=True, slipstream=True) as env:
        obs, _ = env.reset(seed=seed)
        shape = tuple(obs["peers"].shape[1:])
        model = PackPolicy(base, shape, blind)
        optimizer = torch.optim.Adam(model.adapter.parameters(), lr=lr, eps=1e-5)
        seen_contacts = 0
        for index in range(rounds):
            batch = []
            for _ in range(rollout):
                active = torch.tensor(obs["active"], dtype=torch.bool)
                if not (active & seats).any():
                    resets += 1
                    seats = learner_mask(racers, len(fixed), resets)
                    obs, _ = env.reset(seed=seed + resets)
                    active = torch.tensor(obs["active"], dtype=torch.bool)
                    seen_contacts = 0
                with torch.no_grad():
                    x = model.encode(obs)
                    action = torch.zeros((racers, len(actions.HEADS)), dtype=torch.long)
                    logp, values = torch.zeros(racers), torch.zeros(racers)
                    learning = active & seats
                    logits, values[learning] = model(x[learning])
                    action[learning], logp[learning], _ = distribution(logits)
                    for i, drive in enumerate(fixed):
                        seat = (i + resets) % racers
                        if active[seat]:
                            action[seat] = torch.as_tensor(drive(obs["state"][seat : seat + 1])[0])
                    obs, raw, term, trunc, info = env.step(action.numpy().copy())
                    terminal = torch.as_tensor(term, dtype=torch.bool)
                    ended = terminal | torch.as_tensor(trunc, dtype=torch.bool)
                    if not torch.equal(torch.as_tensor(obs["active"]).bool(), active & ~ended):
                        raise RuntimeError("expected per-slot retirement without auto-reset")
                    # PackEnv returns the final observation, never a reset state, on timeout.
                    bootstrap = torch.zeros_like(values)
                    keep = learning & ~terminal
                    if keep.any():
                        _, bootstrap[keep] = model(model.encode(obs)[keep])
                    rewards = torch.as_tensor(raw, dtype=torch.float32) / scale
                    if contact_cost:
                        rewards[learning] -= (
                            contact_penalty(info["contacts"], seen_contacts, contact_cost) / scale
                        )
                    if relative:
                        rewards = duel_rewards(rewards, active)
                    batch.append((x, action, logp, values, rewards, bootstrap, learning, ended))
                finishes += int((learning & torch.as_tensor(info["finished"]).bool()).sum())
                contacts += int(info["contacts"]) - seen_contacts
                seen_contacts = int(info["contacts"])
            row = update(model, optimizer, batch, epochs)
            row.update(round=index + 1, progress_m=np.asarray(info["progress"]).tolist())
            logs.append(row)
            print(json.dumps(row, allow_nan=False), flush=True)

    settings = {
        "schema": "pack-ppo-v1",
        "relative": relative,
        "contact_cost": contact_cost,
        "pin": KARTSIM_COMMIT,
        "track": track,
        "racers": racers,
        "seed": seed,
        "peer_shape": shape,
        "blind": blind,
        "parent_sha256": file_sha256(init),
        "opponents_sha256": [file_sha256(p) for p in opponents],
        "reward_scale": scale,
        "rollout": rollout,
        "rounds": rounds,
        "epochs": epochs,
        "lr": lr,
    }
    last = out / "last.pt"
    torch.save({**settings, "model": model.state_dict()}, last)
    summary = {
        **settings,
        "last_sha256": file_sha256(last),
        "world_steps": rounds * rollout,
        "active_decisions": sum(row["samples"] for row in logs),
        "updates": rounds * epochs,
        "race_starts": 1 + resets,
        "training_finishes": finishes,
        "contacts": contacts,
        "training": logs,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    return summary


if __name__ == "__main__":
    tyro.cli(train)
