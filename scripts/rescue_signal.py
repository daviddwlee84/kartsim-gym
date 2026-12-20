"""Validate direct rescue charges on fixed training rollouts without changing KRL1."""

from __future__ import annotations

import json
import shutil
from hashlib import sha256
from pathlib import Path

import numpy as np
import tyro
from ground_loss import ROOT, RUNS
from novel_roads import freeze
from road_vote import cpu_seconds

from kartsim_gym import KARTSIM_COMMIT, EnvConfig, runtime
from kartsim_gym.backend import KRL1Process
from kartsim_gym.build import Workspace
from kartsim_gym.manifest import file_sha256

TRACKS = ("village_R01", "beach_R01", "jurassic_R01", "mine_R01")
SLOTS, STEPS, SEED = 8, 2048, 21100
EXTRA = 0.375
LIMIT = 150


def build(source, compiler, out):
    ws = Workspace(source.upstream, out / "workspace", source.node_bin)
    ws.client.mkdir(parents=True, exist_ok=False)
    entry = ws.client / "kartsim-gym-rescue-signal.ts"
    shutil.copyfile(ROOT / "src/kartsim_gym/_js" / entry.name, entry)
    for name in [
        "kartenv.ts",
        "kartrl.ts",
        "env-server.ts",
        "kart-profiles.json",
        "practiceV1-param.xml",
    ]:
        (ws.client / name).symlink_to(
            ((compiler if name.endswith(".ts") else source).client / name).resolve(strict=True)
        )
    for t in TRACKS:
        ws.track_file(t).symlink_to(source.track_file(t).resolve(strict=True))
        ws.track_info_file(t).symlink_to(source.track_info_file(t).resolve(strict=True))
    compiler.run(
        "node",
        "esbuild-bench.mjs",
        str(entry),
        str(ws.client / "env-server.mjs"),
        cwd=compiler.client,
    )
    return ws


def tape(seed):
    # A straight and a wandering probe, not a learned controller.
    rng = np.random.default_rng(seed)
    steer = rng.integers(0, 3, size=(STEPS // 16, SLOTS), dtype=np.uint8)
    steer[:, : SLOTS // 2] = 0
    return 3 + np.repeat(steer, 16, axis=0)


def collect(ws, track, seed, commands, cost=0.0, log=None):
    if cpu_seconds() >= LIMIT - 15:
        raise RuntimeError("insufficient rollout budget")
    env = {"KARTSIM_EXTRA_RESCUE_COST": str(cost), "KARTSIM_RESCUE_LOG": str(log) if log else ""}
    digest = sha256()
    rewards = []
    ends = []
    with KRL1Process(
        ws, track, SLOTS, seed, EnvConfig(), mode="train", engine="js", extra_env=env
    ) as proc:
        digest.update(proc.reset().tobytes())
        for command in commands:
            b = proc.step(command)
            for a in (b.obs, b.final_obs, b.done, b.outcome, b.progress, b.steps, b.race_ms):
                digest.update(a.tobytes())
            rewards.append(b.reward.copy())
            ends.append(b.done.copy())
    return digest.hexdigest(), np.concatenate(rewards), np.concatenate(ends)


def compare(base, observer, charged, hits):
    digest, raw, ends = base
    if digest != observer[0] or digest != charged[0] or raw.tobytes() != observer[1].tobytes():
        raise ValueError("physics or control reward mismatch")
    expected = raw.copy()
    previous = -1
    events = terminal = 0
    for h in hits:
        i, n, r = h["index"], h["delta"], h["reward"]
        if (
            type(i) is not int
            or not previous < i < len(raw)
            or type(n) is not int
            or n <= 0
            or not np.isfinite(r)
            or raw[i] != np.float32(r)
        ):
            raise ValueError("invalid event record")
        expected[i] = np.float32(r - EXTRA * n)
        events += n
        terminal += int(ends[i] != 0)
        previous = i
    if not np.isfinite(raw).all() or expected.tobytes() != charged[1].tobytes():
        raise ValueError("misaligned reward delta")
    return {
        "physics_sha256": digest,
        "decisions": len(raw),
        "rescues": events,
        "affected": len(hits),
        "terminal_hits": terminal,
        "ends": int(np.count_nonzero(ends)),
    }


def run(out: Path):
    out = out.resolve()
    if out.parent != RUNS or not out.name.startswith("rescue-signal"):
        raise ValueError("use a new runs/rescue-signal* directory")
    compiler = runtime.workspace(auto_setup=False, allow_node_download=False)
    source = Workspace(compiler.upstream, RUNS / "fold-screen-a/workspace", compiler.node_bin)
    if source.upstream.commit != KARTSIM_COMMIT:
        raise ValueError("unexpected checkout")
    out.mkdir(exist_ok=False)
    ws = build(source, compiler, out)
    plan = freeze(
        out / "plan.json",
        {
            "pin": KARTSIM_COMMIT,
            "hashes": {t: file_sha256(ws.track_file(t)) for t in TRACKS},
            "stock": file_sha256(source.client / "env-server.mjs"),
            "observer": file_sha256(ws.client / "env-server.mjs"),
            "steps": STEPS,
            "slots": SLOTS,
            "first_seed": SEED,
            "extra": EXTRA,
            "cpu_limit": LIMIT,
            "gate": "identical nonreward bytes, exact event charges, observed events and episode boundaries",
        },
    )
    rows = {}
    for seed, t in enumerate(TRACKS, SEED):
        commands = tape(seed)
        log = out / f"{t}.jsonl"
        log.touch(exist_ok=False)
        base = collect(source, t, seed, commands)
        observer = collect(ws, t, seed, commands, log=log)
        charged = collect(ws, t, seed, commands, cost=EXTRA)
        rows[t] = compare(
            base, observer, charged, [json.loads(line) for line in log.read_text().splitlines()]
        )
        print(t, rows[t], flush=True)
    if cpu_seconds() >= LIMIT:
        raise RuntimeError("budget exceeded")
    passed = any(r["rescues"] for r in rows.values()) and all(r["ends"] for r in rows.values())
    freeze(
        out / "summary.json",
        {"plan_sha256": plan, "rows": rows, "pass": passed, "cpu_seconds": cpu_seconds()},
    )
    print("signal verified", passed, "CPU seconds", cpu_seconds())


if __name__ == "__main__":
    tyro.cli(run)
