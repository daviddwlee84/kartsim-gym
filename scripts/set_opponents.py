"""Paired four-seat PPO pilot: flat rival rows versus a symmetric learned sum."""

from __future__ import annotations

import json
import math
from pathlib import Path

import torch
import tyro
from pack_eval import play
from pack_ppo import PackPolicy, distribution, update
from torch import nn

from kartsim_gym import KARTSIM_COMMIT, actions
from kartsim_gym.baselines import ppo
from kartsim_gym.manifest import file_sha256
from kartsim_gym.pack_env import MAX_PEERS, PEER_DIM, PackEnv
from kartsim_gym.protocol import OBS_DIM

TRACK = "village_R01"
SHAPE = (MAX_PEERS, PEER_DIM)
RACERS = 4
ROUNDS = 8
ROLLOUT = 128
EPOCHS = 4
LR = 3e-4


class SetAdapter(nn.Module):
    """Apply phi inside the update graph; masking after phi removes even its bias."""

    def __init__(self):
        super().__init__()
        self.phi = nn.Sequential(nn.Linear(PEER_DIM, 54), nn.Tanh())
        self.readout = nn.Sequential(
            nn.Linear(OBS_DIM + 54 + 1, 64), nn.Tanh(), nn.Linear(64, sum(actions.HEADS) + 1)
        )
        nn.init.zeros_(self.readout[-1].weight)
        nn.init.zeros_(self.readout[-1].bias)

    def forward(self, x):
        peers = x[:, OBS_DIM:].reshape(-1, MAX_PEERS, PEER_DIM + 1)
        valid = peers[:, :, -1:].bool()
        encoded = self.phi(peers[:, :, :-1].masked_fill(~valid, 0)).masked_fill(~valid, 0)
        # Accumulate up to seven float32 embeddings in double precision before rounding.
        pooled = encoded.sum(1, dtype=torch.float64).to(x.dtype)
        return self.readout(torch.cat((x[:, :OBS_DIM], pooled, valid.sum(1).to(x.dtype)), 1))


@torch.no_grad()
def order_control(model, x):
    """Reverse valid rows, then reverse all rows, moving each mask with its features."""
    rows = x[:, OBS_DIM:].reshape(-1, MAX_PEERS, PEER_DIM + 1)
    if not (rows[:, :, -1].sum(1) == RACERS - 1).all():
        raise ValueError("expected a complete four-seat grid")
    logits, values = model(x)

    def greedy(z):
        return torch.stack([part.argmax(1) for part in z.split(actions.HEADS, -1)], 1)

    result = {}
    for name, shuffled in (
        ("valid", torch.cat((rows[:, :3].flip(1), rows[:, 3:]), 1)),
        ("all", rows.flip(1)),
    ):
        alt, v = model(torch.cat((x[:, :OBS_DIM], shuffled.flatten(1)), 1))
        result[name] = {
            "max_logit_delta": (alt - logits).abs().max().item(),
            "max_value_delta": (v - values).abs().max().item(),
            "changed": (greedy(alt) != greedy(logits)).any(1).sum().item(),
            "samples": len(x),
        }
    return result


def fit(env, base, use_set, scale, seed):
    torch.manual_seed(seed)
    model = PackPolicy(base, SHAPE)
    if use_set:
        model.adapter = SetAdapter()
    optimizer = torch.optim.Adam(model.adapter.parameters(), lr=LR, eps=1e-5)
    torch.manual_seed(seed + 1)  # isolate policy sampling from network construction
    obs, _ = env.reset(seed=seed)
    logs, prefix = [], []
    for step in range(ROUNDS):
        batch = []
        with torch.no_grad():
            for _ in range(ROLLOUT):
                active = torch.tensor(obs["active"])
                x = model.encode(obs)
                logits, value = model(x)
                choice, logp, _ = distribution(logits)
                obs, raw, term, trunc, _ = env.step(choice.numpy())
                ended = torch.as_tensor(term | trunc)
                if not active.all() or ended.any():
                    raise RuntimeError("short pilot requires all seats active throughout")
                _, bootstrap = model(model.encode(obs))
                reward = torch.as_tensor(raw, dtype=torch.float32) / scale
                batch.append((x, choice, logp, value, reward, bootstrap, active, ended))
                if step == 0:
                    prefix.append(x)
        logs.append(update(model, optimizer, batch, EPOCHS))
    return model.eval(), torch.cat(prefix), logs


def study(init: Path, out: Path, seed: int = 41):
    """Use a trusted local expert as both parent and fixed evaluation rival."""
    torch.set_num_threads(1)
    base, saved = ppo.load(init)
    scale = math.sqrt(float(saved.get("state", {}).get("ret_var", 1)))
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("invalid reward scale")
    out.mkdir(parents=True, exist_ok=False)
    rival = base.eval().as_policy(True)
    report = {
        "schema": "set-opponents-v1",
        "parent_sha256": file_sha256(init),
        "pin": KARTSIM_COMMIT,
        "track": TRACK,
        "seed": seed,
        "sample_seed": seed + 1,
        "eval_seed": 999,
        "racers": RACERS,
        "rounds": ROUNDS,
        "rollout": ROLLOUT,
        "epochs": EPOCHS,
        "lr": LR,
        "reward_scale": scale,
    }
    models, arms = {}, {}
    common = None
    with PackEnv(track=TRACK, racers=RACERS) as env:
        for name in ("flat", "set"):
            model, prefix, logs = fit(env, base, name == "set", scale, seed)
            if common is not None and not torch.equal(common, prefix):
                raise RuntimeError("initial rollout diverged before first update")
            common = prefix
            models[name] = model.requires_grad_(False)
            path = out / f"{name}.pt"
            torch.save(model.adapter.state_dict(), path)
            arms[name] = {
                "adapter_sha256": file_sha256(path),
                "adapter_parameters": sum(p.numel() for p in model.adapter.parameters()),
                "training": logs,
                "permutation": order_control(model, prefix),
            }
    with PackEnv(track=TRACK, racers=2) as env:
        for name, model in models.items():
            arms[name]["duels"] = [play(env, model, rival, i, "visible") for i in (0, 1)]
            print(name, arms[name]["permutation"], arms[name]["duels"], flush=True)
    (out / "summary.json").write_text(
        json.dumps({**report, "arms": arms}, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    tyro.cli(study)
