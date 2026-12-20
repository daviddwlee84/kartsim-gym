"""One matched PPO rollout per arm, with unmodified evaluation physics and reward."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import tyro
from novel_roads import freeze
from rescue_signal import EXTRA, RUNS, TRACKS, build, cpu_seconds

from kartsim_gym import KARTSIM_COMMIT, runtime
from kartsim_gym.build import Workspace
from kartsim_gym.manifest import file_sha256

SLOTS = 16
STEPS = 512
SEED = 211
WARMUP = 150


def compare(a, b, logs):
    import torch

    if logs[0] != logs[1] or any(
        not torch.equal(a[k], b[k]) for k in ("obs_count", "obs_mean", "obs_var")
    ):
        raise ValueError("different pre-update events or observation statistics")
    if any(not torch.isfinite(x).all() for weights in (a, b) for x in weights.values()):
        raise ValueError("nonfinite weights")
    events = [h for h in logs[0] if h["index"] >= WARMUP * SLOTS]
    if any(h["index"] >= (WARMUP + STEPS) * SLOTS for h in events):
        raise ValueError("event outside training")
    changed = sum(not torch.equal(a[k], b[k]) for k in a if k.startswith("actor."))
    return {
        "rollout_rescues": sum(h["delta"] for h in events),
        "warmup_hits": len(logs[0]) - len(events),
        "changed_actor_tensors": changed,
        "pass": bool(events and changed),
    }


def run(out: Path):
    import torch

    torch.set_num_threads(1)
    out = out.resolve()
    if out.parent != RUNS or not out.name.startswith("rescue-smoke"):
        raise ValueError("use a new runs/rescue-smoke* directory")
    compiler = runtime.workspace(auto_setup=False, allow_node_download=False)
    source = Workspace(compiler.upstream, RUNS / "fold-screen-a/workspace", compiler.node_bin)
    if source.upstream.commit != KARTSIM_COMMIT or not all(source.is_ready(t) for t in TRACKS):
        raise ValueError("missing training inputs")
    out.mkdir(exist_ok=False)
    ws = build(source, compiler, out)
    home = out / "home"
    home.mkdir()
    Workspace.for_upstream(compiler.upstream, home).root.symlink_to(
        ws.root, target_is_directory=True
    )
    server = ws.client / "env-server.mjs"
    training = server.rename(ws.client / "training.mjs")
    (ws.client / "stock.mjs").symlink_to(source.client / "env-server.mjs")
    server.write_text(
        "if (process.argv[6] === 'train') await import('./training.mjs'); else await import('./stock.mjs');\n"
    )
    track = "jurassic_R01"
    plan = {
        "training": file_sha256(training),
        "stock": file_sha256(source.client / "env-server.mjs"),
        "pin": KARTSIM_COMMIT,
        "track": track,
        "track_sha256": file_sha256(ws.track_file(track)),
        "steps": STEPS,
        "slots": SLOTS,
        "seed": SEED,
        "extra": [0, EXTRA],
    }
    freeze(out / "plan.json", plan)
    logs = []
    policies = []
    for arm, cost in [("control", 0), ("extra", EXTRA)]:
        if cpu_seconds() > 75:
            raise RuntimeError("not enough budget")
        folder = out / arm
        hits = out / f"{arm}.jsonl"
        hits.touch(exist_ok=False)
        env = {
            **ws.env(),
            "KARTSIM_GYM_HOME": str(home),
            "KARTSIM_ROOT": str(compiler.upstream.root),
            "KARTSIM_GYM_STRICT_UPSTREAM": "1",
            "KARTSIM_GYM_MLFLOW": "0",
            "KARTSIM_EXTRA_RESCUE_COST": str(cost),
            "KARTSIM_RESCUE_LOG": str(hits),
        }
        cmd = [
            sys.executable,
            "-I",
            "-m",
            "kartsim_gym.baselines.ppo",
            "--track",
            track,
            "--out",
            str(folder),
            "--engine",
            "js",
            "--seed",
            str(SEED),
            "--rounds",
            "1",
            "--chain",
            "base",
            "--threads",
            "1",
            "--num-workers",
            "1",
            "--envs-per-worker",
            str(SLOTS),
            "--rollout",
            str(STEPS),
            "--minibatch",
            "1024",
            "--epochs",
            "2",
            "--max-kl",
            "0",
        ]
        with (out / f"{arm}.log").open("x") as log:
            subprocess.run(cmd, env=env, stdout=log, check=True, timeout=60)
        if json.loads((folder / "summary.json").read_bytes())["decisions"] != SLOTS * STEPS:
            raise ValueError("wrong rollout budget")
        logs.append([json.loads(line) for line in hits.read_text().splitlines()])
        # Only the just-written local trainer payload contains NumPy scalar metadata.
        with torch.serialization.safe_globals(
            [np._core.multiarray.scalar, np.dtype, np.dtypes.Float64DType]
        ):
            policies.append(
                torch.load(folder / "last.pt", map_location="cpu", weights_only=True)["policy"]
            )
    result = compare(policies[0], policies[1], logs)
    if cpu_seconds() > 120:
        raise RuntimeError("budget exhausted")
    freeze(out / "summary.json", {**result, "cpu_seconds": cpu_seconds()})
    print(result, cpu_seconds())


if __name__ == "__main__":
    tyro.cli(run)
