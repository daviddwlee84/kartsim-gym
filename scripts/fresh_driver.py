"""Train two unrelated scratch opponents without any evaluation-road inputs."""

from __future__ import annotations

import json
from pathlib import Path

import tyro

from kartsim_gym import KARTSIM_COMMIT, runtime
from kartsim_gym.manifest import file_sha256

SEEDS = {"single": 141, "eight": 142}
SCHEDULES = {
    "original": SEEDS,
    "counterpart": {"single": 142, "eight": 141},
    "paired": {"single": 143, "eight": 143},
}


def export(folder, totals, tracks, expected):
    import torch

    from kartsim_gym.baselines import ppo

    if totals["decisions"] != expected or totals["decisions_by_track"] != dict.fromkeys(
        tracks, expected // len(tracks)
    ):
        raise RuntimeError("unbalanced training")
    last = folder / "last.pt"
    net = ppo.load(last)[0].eval()
    if not all(torch.isfinite(v).all() for v in net.state_dict().values()):
        raise ValueError("invalid model")
    actor = folder / "actor.pt"
    torch.save(net.state_dict(), actor)
    return {"actor_sha256": file_sha256(actor), "sha256": file_sha256(last), "decisions": expected}


def training_inputs(tracks):
    ws = runtime.workspace(tracks, auto_setup=False, allow_node_download=False)
    hashes = {t: file_sha256(ws.track_file(t)) for t in tracks}
    if (
        ws.upstream.commit != KARTSIM_COMMIT
        or None in hashes.values()
        or len(set(hashes.values())) != len(tracks)
    ):
        raise ValueError("pin or track inventory mismatch")
    return hashes


def run(out: Path, schedule: str = "original"):
    from road_diversity import BASE

    from kartsim_gym.baselines import ppo

    if schedule not in SCHEDULES:
        raise ValueError("unexpected schedule")
    seeds = SCHEDULES[schedule]
    sources = {"single": BASE[:1], "eight": BASE}
    plan = {
        "schema": "scratch-pair-v1",
        "pin": KARTSIM_COMMIT,
        "rounds": 128,
        "seeds": seeds,
        "sources": sources,
        "hashes": training_inputs(BASE),
        "parent": None,
    }
    out.mkdir(parents=True, exist_ok=False)
    (out / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    results = {}
    for name, tracks in sources.items():
        args = ppo.Args(
            track=tracks[0],
            extra_tracks=tracks[1:],
            init=None,
            out=out / name,
            engine="native",
            chain="race",
            num_workers=8,
            envs_per_worker=20,
            rollout=256,
            lr=3e-4,
            threads=2,
            seed=seeds[name],
            rounds=128,
            max_kl=0.0,
            eval_every=16,
        )
        totals = ppo.train(args, transfer_controls=True)
        results[name] = export(args.out, totals, tracks, 5242880)
        (out / "summary.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    tyro.cli(run)
