"""Practice-only vs two-kart PPO continuation with equal road and worker exposure."""

from __future__ import annotations

import hashlib
import io
import json
import os
import tempfile
from collections import Counter
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import tyro
from rescue_incentive import PARENT, ROUNDS, STEPS, TRACKS, save, settings
from rescue_worker import build, dispatch

from kartsim_gym import KARTSIM_COMMIT, runtime
from kartsim_gym.baselines import ppo
from kartsim_gym.build import Workspace
from kartsim_gym.manifest import file_sha256

SEEDS = (241, 242, 243)
ARMS = {"practice": (0, 0), "mixed": (0, 354)}
HELD = (83, 1398)
SLOTS = 4
WORKERS = 2 * len(TRACKS)
GATE = "More pooled strict held-kart finishes per seed, no loss on either held kart or practice, and no loss of standard practice finishes."


PANEL = (
    "xyy_R01",
    "china_R03_rvs",
    "factory_R03",
    "wkc_R01",
    "gold_R03",
    "gold_R02",
    "china_R10",
    "fairy_R02",
    "china_R02_rvs",
    "ice_R05",
    "factory_R02",
    "ice_I01_rvs",
    "china_R04_rvs",
    "china_R12",
    "china_R11",
)


def worker_hash(blob, label):
    marker = b"// " + label.encode() + b"\n"
    lines = blob.splitlines(keepends=True)
    if lines.count(marker) != 1:
        raise ValueError("missing unique observer entry comment")
    lines[lines.index(marker)] = b"// kartsim-gym-kart-check.ts\n"
    return hashlib.sha256(b"".join(lines)).hexdigest()


def profile_hashes(ws, karts):
    profiles = json.loads((ws.client / "kart-profiles.json").read_bytes())["profiles"]
    digests = {}
    for k in karts:
        profile = profiles[str(k)]
        if profile["itemId"] != k:
            raise ValueError("wrong kart profile")
        body = profile["body"]
        physical = [
            float(body[key]) for key in ("ForwardAccelForce", "DragFactor", "SteerConstraint")
        ]
        digests[str(k)] = hashlib.sha256(json.dumps(physical, allow_nan=False).encode()).hexdigest()
    if len(set(digests.values())) != len(karts):
        raise ValueError("indistinguishable kart profiles")
    return digests


def config(folder, init, seed, rounds, arm):
    return replace(
        settings(folder, init, seed, rounds),
        num_workers=WORKERS,
        envs_per_worker=SLOTS,
        extra_karts=() if arm == "practice" else (354,),
    )


def verify_workers(logs, arm, seed):
    expected = {
        seed * 100000 + i: (t + "-track.1s", ARMS[arm][i // len(TRACKS)])
        for i, t in enumerate(TRACKS * 2)
    }
    workers = {}
    for log in logs:
        if len(log) != SLOTS or any(row != log[0] for row in log):
            raise ValueError("missing or inconsistent slot identities")
        row = log[0]
        key = row["seed"]
        if (
            key in workers
            or row["requested"] != row["actual"]
            or expected.get(key) != (row["track"], row["actual"])
        ):
            raise ValueError("wrong worker, road or kart")
        workers[key] = row["actual"]
    if workers.keys() != expected.keys():
        raise ValueError("missing workers")
    return dict(Counter(workers.values()))


def train_arm(seed, arm, rounds, out, init, home, compiler):
    folder = out / arm
    folder.mkdir()
    env = {
        "KARTSIM_GYM_HOME": str(home),
        "KARTSIM_ROOT": str(compiler.upstream.root),
        "KARTSIM_GYM_STRICT_UPSTREAM": "1",
        "KARTSIM_GYM_MLFLOW": "0",
        "KARTSIM_KART_LOG": str(folder / "kart-{worker}.jsonl"),
    }
    with patch.dict(os.environ, env):
        result = ppo.train(config(folder, init, seed, rounds, arm), transfer_controls=True)
    per_track = 2 * SLOTS * STEPS * rounds
    if (
        result["decisions_by_track"] != dict.fromkeys(TRACKS, per_track)
        or result["decisions"] != len(TRACKS) * per_track
    ):
        raise ValueError("unbalanced roads")
    logs = [
        [json.loads(line) for line in p.read_text().splitlines()]
        for p in sorted(folder.glob("kart-*.jsonl"))
    ]
    workers = verify_workers(logs, arm, seed)
    save(folder / "fleet.json", logs)
    with torch.serialization.safe_globals(
        [np._core.multiarray.scalar, np.dtype, np.dtypes.Float64DType]
    ):
        state = torch.load(folder / "last.pt", map_location="cpu", weights_only=True)["policy"]
    if not all(torch.isfinite(t).all() for t in state.values()):
        raise ValueError("nonfinite training export")
    torch.save(state, folder / "actor.pt")
    return {
        "workers": workers,
        "files": {
            name: file_sha256(folder / name)
            for name in ("actor.pt", "manifest.json", "summary.json", "fleet.json")
        },
    }


def run(parent: Path, out: Path, seed: int, smoke: bool = False, prepared: Path | None = None):
    if seed not in SEEDS or set(HELD) & set(ARMS["mixed"]):
        raise ValueError("unexpected seed or kart overlap")
    torch.set_num_threads(1)
    data = parent.read_bytes()
    if hashlib.sha256(data).hexdigest() != PARENT:
        raise ValueError("wrong parent")
    state = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
    ppo.Policy().load_state_dict(state, strict=True)
    compiler = runtime.workspace(auto_setup=False, allow_node_download=False)
    source = (
        compiler
        if prepared is None
        else Workspace(compiler.upstream, prepared.resolve(), compiler.node_bin)
    )
    if source.upstream.commit != KARTSIM_COMMIT or not all(source.is_ready(t) for t in TRACKS):
        raise ValueError("missing training inputs")
    profiles = profile_hashes(source, ARMS["mixed"])
    out = out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    rounds = 1 if smoke else ROUNDS
    with tempfile.TemporaryDirectory(prefix="kart-study-") as tmp:
        work = Path(tmp).resolve()
        init = work / "init.pt"
        torch.save({"policy": state}, init)
        ws = build(source, compiler, work, TRACKS, kart_check=True)
        home = work / "home"
        worker = dispatch(ws, source, home)
        label = os.path.relpath(ws.client / "kartsim-gym-kart-check.ts", compiler.client)
        plan = {
            "panel": PANEL,
            "normalized_worker": worker_hash(worker.read_bytes(), label),
            "pin": KARTSIM_COMMIT,
            "parent": PARENT,
            "init": file_sha256(init),
            "seed": seed,
            "rounds": rounds,
            "tracks": {t: file_sha256(ws.track_file(t)) for t in TRACKS},
            "arms": ARMS,
            "held": HELD,
            "profiles": profiles,
            "observer": file_sha256(ws.client / "kartsim-gym-kart-check.ts"),
            "worker": file_sha256(worker),
            "stock": file_sha256(source.client / "env-server.mjs"),
            "gate": GATE,
            "smoke": smoke,
        }
        save(out / "plan.json", plan)
        results = {arm: train_arm(seed, arm, rounds, out, init, home, compiler) for arm in ARMS}
        save(out / "pair.json", {"plan_sha256": file_sha256(out / "plan.json"), "arms": results})
        print({a: r["workers"] for a, r in results.items()})


if __name__ == "__main__":
    tyro.cli(run)
