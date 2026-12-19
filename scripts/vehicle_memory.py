"""Identify stock kart and fixed delay from causal prefixes, not from race metadata."""

from __future__ import annotations

import json
import time
from hashlib import sha256
from itertools import product
from pathlib import Path

import numpy as np
import torch
import tyro
from torch import nn
from torch.nn import functional as F

from kartsim_gym import (
    KARTSIM_COMMIT,
    EnvConfig,
    KartSimEnv,
    actions,
    benchmark,
    observation,
    runtime,
)
from kartsim_gym.baselines import ppo
from kartsim_gym.manifest import file_sha256
from kartsim_gym.protocol import OBS_DIM
from kartsim_gym.wrappers import DelayedActions

PARENT = "36b5a5e11e9814f1c701bd58d2167f92fe802080635f3359d42aafb6ea00baa7"
SOURCES = (
    "village_R01",
    "village_R03",
    "forest_R02",
    "desert_R01",
    "village_R04",
    "forest_R04",
    "desert_R02",
    "forest_R05",
)
SPLITS = {
    "fit": (SOURCES, (401, 402)),
    "seen": (SOURCES, (403,)),
    "development": (benchmark.ZERO_SHOT_TRACKS, (403,)),
}
KARTS, DELAYS = (0, 1398, 83), (0, 2, 4)
STEPS, WINDOW, STRIDE = 128, 16, 8
EPOCHS, BATCH, LR = 16, 128, 0.003
PREV = observation.index("prev_steer")
MODES = ("mlp", "gru", "gru_no_echo")


def episode(env, policy, seed):
    """Each post-step observation is paired with the proposal that preceded it."""
    obs, _ = env.reset(seed=seed)
    torch.manual_seed(seed)
    rows = []
    for _ in range(STEPS):
        proposal = policy(obs[None])[0].copy()
        obs, _, term, trunc, _ = env.step(proposal)
        if term or trunc:
            raise RuntimeError("prefix ended early; refuse an unbalanced dataset")
        command = np.concatenate(
            [np.eye(h, dtype=np.float32)[a] for h, a in zip(actions.HEADS, proposal, strict=True)]
        )
        rows.append(np.concatenate((obs, command)))
    return torch.from_numpy(np.stack(rows))


def collect(ws, policy):
    splits, log, history = {}, [], set()
    for split, (tracks, seeds) in SPLITS.items():
        x, y = [], []
        for track, kart, delay, seed in product(tracks, KARTS, DELAYS, seeds):
            with KartSimEnv(
                track,
                mode="eval",
                config=EnvConfig(kart=kart),
                workspace=ws,
                engine="native",
                engine_fallback=False,
                auto_setup=False,
            ) as base:
                rows = episode(DelayedActions(base, delay), policy, seed)
            digest = sha256(rows.numpy().tobytes()).hexdigest()
            if digest in history:
                raise ValueError("repeated trajectory prefix")
            history.add(digest)
            x.append(rows)
            y.append((KARTS.index(kart), DELAYS.index(delay)))
            log.append(
                {
                    "split": split,
                    "track": track,
                    "kart": kart,
                    "delay": delay,
                    "seed": seed,
                    "sha256": digest,
                }
            )
        splits[split] = torch.stack(x), torch.tensor(y)
        print(split, len(x), flush=True)
    return splits, log


def inputs(x, mode):
    """Unfold within each race. Every model predicts at identical endpoints."""
    windows = x.unfold(1, WINDOW, STRIDE).transpose(-2, -1)
    if mode == "mlp":
        return windows[:, :, -1:, :]
    if mode == "gru_no_echo":
        windows = windows.clone()
        windows[..., PREV : PREV + 5] = 0
    return windows


class Probe(nn.Module):
    def __init__(self, mode):
        super().__init__()
        features = OBS_DIM + sum(actions.HEADS)
        if mode == "mlp":
            self.encoder = nn.Sequential(nn.Linear(features, 128), nn.Tanh())
            self.head = nn.Linear(128, 6)
        else:
            self.encoder = nn.GRU(features, 32, batch_first=True)
            self.head = nn.Linear(32, 6)

    def forward(self, x):
        if isinstance(self.encoder, nn.GRU):
            x, _ = self.encoder(x)
        else:
            x = self.encoder(x)
        return self.head(x[:, -1]).reshape(-1, 2, 3)


@torch.no_grad()
def score(model, x, y):
    logits = model(x.flatten(0, 1)).reshape(len(y), x.shape[1], 2, 3)
    correct = logits.argmax(-1) == y[:, None]
    return {
        "episodes": len(y),
        "windows": x.shape[1],
        "correct_by_window": correct.sum(0).tolist(),
        "accuracy": correct.float().mean((0, 1)).tolist(),
        "joint": correct.all(-1).float().mean().item(),
        "last_correct": correct[:, -1].sum(0).tolist(),
    }


def fit(splits, mode, seed):
    train = splits["fit"][0]
    mean = train.mean((0, 1))
    std = train.std((0, 1), unbiased=False).clamp_min(1e-3)
    data = {
        key: (inputs(((x - mean) / std).clamp(-8, 8), mode), y) for key, (x, y) in splits.items()
    }
    x, y = data["fit"]
    y = y.repeat_interleave(x.shape[1], dim=0)
    x = x.flatten(0, 1)
    torch.manual_seed(seed)
    shuffle = torch.Generator().manual_seed(seed)
    model = Probe(mode)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    updates = 0
    for _ in range(EPOCHS):
        for ids in torch.randperm(len(y), generator=shuffle).split(BATCH):
            loss = F.cross_entropy(model(x[ids]).flatten(0, 1), y[ids].flatten())
            if not torch.isfinite(loss):
                raise RuntimeError("non-finite loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            updates += 1
    model.eval()
    return {
        "mode": mode,
        "seed": seed,
        "updates": updates,
        "parameters": sum(p.numel() for p in model.parameters()),
        "scores": {name: score(model, *split) for name, split in data.items()},
    }


def run(checkpoint: Path, out: Path):
    """Run an offline supervised diagnostic with the trusted, compact eight-track parent."""
    if file_sha256(checkpoint) != PARENT:
        raise ValueError("unexpected eight-track policy")
    if out.exists():
        raise FileExistsError(out)
    torch.set_num_threads(1)
    start = time.monotonic()
    tracks = (*SOURCES, *benchmark.ZERO_SHOT_TRACKS)
    ws = runtime.workspace(tracks, auto_setup=False, allow_node_download=False)
    if ws.upstream.commit != KARTSIM_COMMIT:
        raise ValueError("wrong simulator")
    profiles = ws.client / "kart-profiles.json"
    if not all(str(kart) in json.loads(profiles.read_text())["profiles"] for kart in KARTS):
        raise ValueError("prepare all profiles first")
    policy = ppo.load(checkpoint)[0].eval().as_policy(deterministic=False)
    splits, records = collect(ws, policy)
    trials = [fit(splits, mode, seed) for seed, mode in product((11, 21), MODES)]
    report = {
        "schema": "vehicle-memory-v1",
        "pin": KARTSIM_COMMIT,
        "policy": PARENT,
        "torch": str(torch.__version__),
        "track_sha256": {t: file_sha256(ws.track_file(t)) for t in tracks},
        "profiles_sha256": file_sha256(profiles),
        "engine": "native",
        "steps": STEPS,
        "window": WINDOW,
        "stride": STRIDE,
        "epochs": EPOCHS,
        "batch": BATCH,
        "lr": LR,
        "karts": KARTS,
        "delays": DELAYS,
        "records": records,
        "trials": trials,
        "seconds": time.monotonic() - start,
    }
    out.mkdir(parents=True, exist_ok=False)
    (out / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"{len(records)} prefixes in {report['seconds']:.1f} s")


if __name__ == "__main__":
    tyro.cli(run)
