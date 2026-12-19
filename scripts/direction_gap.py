"""Reproduce the seven exposed fold-drive pairs and diagnose progress before DNF."""

from __future__ import annotations

import json
import math
import time
from collections import Counter
from pathlib import Path

import tyro
from fold_drive import CANDIDATE, PARENT, SCREEN, freeze

from kartsim_gym import KARTSIM_COMMIT, EnvConfig, actions, evaluate, observation, runtime
from kartsim_gym.backend import KRL1Process
from kartsim_gym.build import Workspace
from kartsim_gym.manifest import file_sha256
from kartsim_gym.protocol import OUTCOMES

PLAN = "b418d6f3e6ef75bc75f7bbf0c259281e2cd97fb9c9a4c730eb6b5c62bf1de311"
ROWS = "b29562d34f76bf227024a94a3e75c033e3e3a2cb2c5aa15fcd84d3af4b2eb721"
SERVER = "0e7267769a577463b1d6ab02cf1f6e64c0d8722cd5375fc381ef68f83bb73d99"
START_M = 200  # race-telemetry.ts start_s at this pin
WALL = observation.index("wall_contact")
SPEED = observation.index("forward_speed")


def pairs(groups):
    result = []
    for reverse, group in groups.items():
        if group["reverse"]:
            forward = reverse.removesuffix("_rvs")
            if groups.get(forward) != {**group, "reverse": False}:
                raise ValueError(f"missing exact forward match: {reverse}")
            result.append((forward, reverse))
    return result


def diagnose(trace, lap, outcome):
    """Trace rows are (progress, wall, signed km/h); terminal sensors are reset."""
    if not math.isfinite(lap) or lap <= 0:
        raise ValueError("invalid lap length")
    peak = max(p for p, _, _ in trace)
    contact = next(
        (
            {"decision": i, "progress_m": p, "forward_kmh": kmh, "lap_units": p / lap}
            for i, (p, wall, kmh) in enumerate(trace[:-1], 1)
            if wall and abs(kmh) < 20
        ),
        None,
    )
    return {
        "phase": "finished" if outcome == "finished" else "start" if peak < START_M else "later",
        "lap_m": lap,
        "peak_m": peak,
        "peak_lap_units": peak / lap,
        "first_slow_contact": contact,
    }


def verify(previous, terminal):
    if previous != terminal:
        raise ValueError(f"terminal mismatch: expected {previous}, got {terminal}")


def drive(ws, policy, previous, out):
    track, model = previous["track"], previous["model"]
    config = EnvConfig()
    taken, trace = [], []
    with KRL1Process(
        ws, track, 1, evaluate.EVAL_SEED, config, mode="eval", engine="js", log_dir=out
    ) as proc:
        obs = proc.reset()
        while True:
            flat = actions.encode(policy(obs))
            taken.append(int(flat[0]))
            block = proc.step(flat)
            obs = block.obs
            progress = float(block.progress[0])
            trace.append((progress, bool(obs[0, WALL]), float(obs[0, SPEED]) * 216))
            if block.done[0]:
                break
        outcome = OUTCOMES[int(block.outcome[0])]
        seconds = float(block.race_ms[0]) / 1000 if outcome == "finished" else None
        telemetry = proc.telemetry()
        metrics = diagnose(trace, proc.lap_length, outcome)
    terminal = {
        "model": model,
        "track": track,
        "status": "evaluated",
        "outcome": outcome,
        "seconds": seconds,
        "progress_m": progress,
        "decisions": len(taken),
    }
    if outcome == "finished":
        race = evaluate.Race(outcome, seconds, progress, len(taken), actions=taken)
        path = out / f"{track}-{model}.json"
        evaluate.save_actions(race, path, track=track, config=config)
        terminal["verified_actions_sha256"] = file_sha256(path)
    verify(previous, terminal)
    if (telemetry["start_s"] >= 0) != (metrics["peak_m"] >= START_M):
        raise ValueError("start telemetry disagrees with progress")
    prefix = "RESULT shortcutEntries="
    forks = next(
        line.removeprefix(prefix)
        for line in proc.log_path.read_text().splitlines()
        if line.startswith(prefix)
    )
    return {**terminal, **metrics, "start_s": telemetry["start_s"], "forks": forks}


def run(
    out: Path = Path("runs/direction-gap"),
    prior: Path = Path("runs/fold-drive-a"),
    screened: Path = Path("runs/fold-screen-a"),
    init: Path = Path("runs/r3-inputs/eight.pt"),
    candidate: Path = Path("runs/r10-anchor-a/out/seed-101/control/actor.pt"),
):
    """Only use the pinned fold-drive artifacts, local JS workspace and frozen weights."""
    import torch

    from kartsim_gym.baselines import ppo

    started = time.monotonic()
    torch.set_num_threads(1)
    source = runtime.workspace(auto_setup=False, allow_node_download=False)
    ws = Workspace(source.upstream, (screened / "workspace").resolve(), source.node_bin)
    for path, digest in (
        (prior / "plan.json", PLAN),
        (prior / "rows.json", ROWS),
        (screened / "screen.json", SCREEN),
        (ws.client / "env-server.mjs", SERVER),
        (init, PARENT),
        (candidate, CANDIDATE),
    ):
        if file_sha256(path) != digest:
            raise ValueError(f"expected frozen input: {path}")
    plan = json.loads((prior / "plan.json").read_text())
    if (
        not (source.upstream.commit == KARTSIM_COMMIT == plan["pin"])
        or plan["seed"] != evaluate.EVAL_SEED
    ):
        raise ValueError("pin or seed mismatch")
    panel = pairs(plan["groups"])
    roads = json.loads((screened / "screen.json").read_text())["roads"]
    hashes = {r["track"]: r["track_sha256"] for r in roads}
    tracks = [track for pair in panel for track in pair]
    if len(panel) != 7 or any(file_sha256(ws.track_file(t)) != hashes[t] for t in tracks):
        raise ValueError("split or track mismatch")
    controls = json.loads((prior / "rows.json").read_text())
    previous = {(r["track"], r["model"]): r for r in controls if r["track"] in tracks}
    out.mkdir(parents=True, exist_ok=False)
    registration = freeze(
        out / "plan.json",
        {
            "pin": KARTSIM_COMMIT,
            "seed": evaluate.EVAL_SEED,
            "pairs": panel,
            "parent": PARENT,
            "candidate": CANDIDATE,
            "screen": SCREEN,
            "server": SERVER,
            "fold_plan": PLAN,
            "controls": ROWS,
            "start_m": START_M,
            "slow_contact": "nonterminal wall and abs(forward_kmh) < 20",
        },
    )
    rows = []
    for name, path in (("parent", init), ("candidate", candidate)):
        weights = torch.load(path, map_location="cpu", weights_only=True)
        model = ppo.Policy()
        model.load_state_dict(weights["policy"] if name == "parent" else weights)
        policy = model.eval().as_policy(True)
        for track in tracks:
            row = drive(ws, policy, previous[track, name], out)
            rows.append(row)
            print(name, track, row["phase"], row["peak_m"], flush=True)
        for reverse in (False, True):
            subset = [
                r for r in rows if r["model"] == name and r["track"].endswith("_rvs") == reverse
            ]
            print(name, "reverse" if reverse else "forward", Counter(r["phase"] for r in subset))
    freeze(out / "rows.json", rows)
    print(
        "verified", len(rows), "plan", registration, "wall_s", round(time.monotonic() - started, 2)
    )


if __name__ == "__main__":
    tyro.cli(run)
