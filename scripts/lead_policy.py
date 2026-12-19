"""Learn an action lead from a single clean training-road demonstration."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import tyro
from learned_delay import ad, cpu_seconds, race
from novel_roads import freeze
from torch import nn

from kartsim_gym import KARTSIM_COMMIT, EnvConfig, KartSimEnv, evaluate, runtime
from kartsim_gym.baselines import ppo
from kartsim_gym.manifest import file_sha256

SEED = 41215
HOME = "village_R01"
PROFILES = {
    "clean": ((0, 0),),
    "ramp": ((0, 1), (431, 2), (821, 3), (1409, 4)),
    "return": ((0, 0), (377, 4), (1087, 1), (1883, 0)),
}


def targets(length, rng):
    if length <= 6:
        raise ValueError("short donor")
    index = torch.randint(length - 6, (128,), generator=rng)
    lag = torch.randint(1, 7, (128,), generator=rng)
    return index, lag, index + lag


class Lead(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(83, 64), nn.Tanh(), nn.Linear(64, 13))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x, lag):
        fraction = lag[:, None] / 6
        return fraction * self.net(torch.cat([x, fraction], 1))


def fit(parent, states):
    torch.manual_seed(SEED)
    rng = torch.Generator().manual_seed(SEED)
    model = Lead()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    with torch.no_grad():
        x = parent.norm(states)
        original = parent.actor(x)
    for _ in range(500):
        i, lag, j = targets(len(x), rng)
        pred = original[i] + model(x[i], lag)
        loss = sum(
            nn.functional.kl_div(a.log_softmax(-1), b.softmax(-1), reduction="batchmean")
            for a, b in zip(
                pred.split(parent.heads, -1), original[j].split(parent.heads, -1), strict=True
            )
        )
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
    return model.eval().requires_grad_(False)


def run(init: Path, out: Path):
    if file_sha256(init) != ad.PARENT:
        raise ValueError("unexpected parent")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    tracks = tuple(dict.fromkeys(t for t, k in ad.PAIRS))
    ws = runtime.workspace(tracks, auto_setup=False, allow_node_download=False)
    if ws.upstream.commit != KARTSIM_COMMIT:
        raise ValueError("wrong pin")
    out.mkdir(parents=True, exist_ok=False)
    freeze(
        out / "plan.json",
        {
            "pin": KARTSIM_COMMIT,
            "parent": ad.PARENT,
            "seed": SEED,
            "donor": HOME,
            "pairs": ad.PAIRS,
            "profiles": PROFILES,
            "updates": 500,
            "gate": "more finishes than both controls on each switching profile, clean identical",
        },
    )
    parent = ppo.load(init)[0].eval().requires_grad_(False)
    policy = parent.as_policy(True)
    samples = []

    def record(obs):
        samples.append(obs.copy())
        return policy(obs)

    donor = evaluate.race(record, ws, HOME, engine="native")
    if donor.seconds != 109.536 or donor.decisions != len(samples):
        raise RuntimeError("parent demonstration mismatch")
    model = fit(parent, torch.from_numpy(np.concatenate(samples)))
    torch.save(model.state_dict(), out / "lead.pt")

    @torch.inference_mode()
    def apply(batch, lag):
        x = parent.norm(torch.as_tensor(batch))
        logits = parent.actor(x) + model(x, torch.tensor([lag]))
        return torch.stack([h.argmax(-1) for h in logits.split(parent.heads, -1)], 1).numpy()

    rows = []
    for track, kart in ad.PAIRS:
        for key, profile in PROFILES.items():
            scores = {}
            for mode in ("raw", "adaptive", "lead"):
                with KartSimEnv(
                    track,
                    config=EnvConfig(kart=kart),
                    mode="eval",
                    engine="native",
                    engine_fallback=False,
                    workspace=ws,
                    auto_setup=False,
                ) as env:
                    scores[mode] = race(
                        env,
                        policy,
                        "adaptive" if mode == "lead" else mode,
                        None,
                        profile,
                        lead=apply if mode == "lead" else None,
                    )
            if key == "clean" and len({s["trace_sha256"] for s in scores.values()}) != 1:
                raise RuntimeError("clean traces diverged")
            rows.append({"track": track, "kart": kart, "profile": key, "results": scores})
    freeze(
        out / "summary.json",
        {"rows": rows, "cpu_s": cpu_seconds(), "donor_decisions": donor.decisions},
    )
    for key in PROFILES:
        print(
            key,
            {
                mode: sum(
                    x["results"][mode]["outcome"] == "finished" for x in rows if x["profile"] == key
                )
                for mode in ("raw", "adaptive", "lead")
            },
        )


if __name__ == "__main__":
    tyro.cli(run)
