"""Matched Eight 143 continuations with two training-only rescue charges."""

from __future__ import annotations

import hashlib
import io
import json
import os
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import tyro
from rescue_worker import EXTRA, build, dispatch

from kartsim_gym import KARTSIM_COMMIT, runtime
from kartsim_gym.baselines import ppo
from kartsim_gym.baselines.args import PpoArgs
from kartsim_gym.build import Workspace
from kartsim_gym.manifest import file_sha256

PARENT = "3e5e2cbb91a96725500922e658cf0287a58e5e41fa7d7c7f140147b85a357c28"
TRACKS = (
    "village_R01",
    "village_R03",
    "forest_R02",
    "desert_R01",
    "village_R04",
    "forest_R04",
    "desert_R02",
    "forest_R05",
)
SEEDS = (221, 222, 223)
ARMS = {"control": 0.0, "extra": EXTRA}
ROUNDS, SLOTS, STEPS = 32, 8, 256
GATE = "each pair: more zero-rescue finishes, no fewer standard finishes, no lower weakest strict or standard fold"


def save(path, data):
    with path.open("x") as f:
        json.dump(data, f, indent=2, allow_nan=False)


def settings(folder, init, seed, rounds):
    return PpoArgs(
        track=TRACKS[0],
        extra_tracks=TRACKS[1:],
        out=folder,
        init=init,
        seed=seed,
        rounds=rounds,
        chain="base",
        num_workers=len(TRACKS),
        envs_per_worker=SLOTS,
        rollout=STEPS,
        epochs=4,
        minibatch=1024,
        lr=1e-4,
        entropy=0.01,
        max_kl=0.0,
        threads=1,
        engine="js",
        eval_every=rounds,
        mlflow=False,
    )


def event_counts(logs, rounds):
    counts = [0, 0]
    if len(logs) > len(TRACKS):
        raise ValueError("unexpected workers")
    for path in logs:
        prev = -1
        for line in path.read_text().splitlines():
            h = json.loads(line)
            i, n = h["index"], h["delta"]
            if (
                type(i) is not int
                or not prev < i < (150 + rounds * STEPS) * SLOTS
                or type(n) is not int
                or n <= 0
            ):
                raise ValueError("invalid training event")
            counts[int(i >= 150 * SLOTS)] += n
            prev = i
    return {"warmup": counts[0], "learner": counts[1]}


def train_arm(seed, arm, rounds, out, init, home, compiler):
    folder = out / arm
    folder.mkdir()
    env = {
        "KARTSIM_GYM_HOME": str(home),
        "KARTSIM_ROOT": str(compiler.upstream.root),
        "KARTSIM_GYM_STRICT_UPSTREAM": "1",
        "KARTSIM_GYM_MLFLOW": "0",
        "KARTSIM_EXTRA_RESCUE_COST": str(ARMS[arm]),
        "KARTSIM_RESCUE_LOG": str(folder / "hits-{worker}.jsonl"),
    }
    with patch.dict(os.environ, env):
        summary = ppo.train(settings(folder, init, seed, rounds), transfer_controls=True)
    expected = rounds * SLOTS * STEPS
    if (
        summary["decisions_by_track"] != dict.fromkeys(TRACKS, expected)
        or summary["decisions"] != len(TRACKS) * expected
    ):
        raise ValueError("unbalanced continuation")
    with torch.serialization.safe_globals(
        [np._core.multiarray.scalar, np.dtype, np.dtypes.Float64DType]
    ):
        state = torch.load(folder / "last.pt", weights_only=True, map_location="cpu")["policy"]
    if any(not torch.isfinite(v).all() for v in state.values()):
        raise ValueError("nonfinite export")
    torch.save(state, folder / "actor.pt")
    return {
        "extra": ARMS[arm],
        "events": event_counts(sorted(folder.glob("hits-*.jsonl")), rounds),
        "files": {
            name: file_sha256(folder / name)
            for name in ("actor.pt", "summary.json", "manifest.json")
        },
    }


def run(parent: Path, out: Path, seed: int, smoke: bool = False, prepared: Path | None = None):
    if seed not in SEEDS:
        raise ValueError("unregistered seed")
    torch.set_num_threads(1)
    data = parent.read_bytes()
    if hashlib.sha256(data).hexdigest() != PARENT:
        raise ValueError("wrong frozen actor")
    state = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
    ppo.Policy().load_state_dict(state, strict=True)
    compiler = runtime.workspace(auto_setup=False, allow_node_download=False)
    source = (
        compiler
        if prepared is None
        else Workspace(compiler.upstream, prepared.resolve(), compiler.node_bin)
    )
    if compiler.upstream.commit != KARTSIM_COMMIT or not all(source.is_ready(t) for t in TRACKS):
        raise ValueError("unprepared training roads")
    out = out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    rounds = 1 if smoke else ROUNDS
    with tempfile.TemporaryDirectory(prefix="incentive-") as tmp:
        work = Path(tmp).resolve()
        init = work / "init.pt"
        torch.save({"policy": state}, init)
        ws = build(source, compiler, work, TRACKS)
        home = work / "home"
        training = dispatch(ws, source, home)
        plan = {
            "pin": KARTSIM_COMMIT,
            "parent": PARENT,
            "init": file_sha256(init),
            "seed": seed,
            "rounds": rounds,
            "training": file_sha256(training),
            "stock": file_sha256(source.client / "env-server.mjs"),
            "tracks": {t: file_sha256(ws.track_file(t)) for t in TRACKS},
            "charges": ARMS,
            "gate": GATE,
            "smoke": smoke,
        }
        save(out / "plan.json", plan)
        results = {arm: train_arm(seed, arm, rounds, out, init, home, compiler) for arm in ARMS}
        save(out / "pair.json", {"plan_sha256": file_sha256(out / "plan.json"), "arms": results})
        print({k: r["events"] for k, r in results.items()})


if __name__ == "__main__":
    tyro.cli(run)
