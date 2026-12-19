"""Matched throttle pulses ahead of the previously observed Village R13 stalls."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import tyro
from first_visits import register
from novel_roads import freeze
from road_clusters import load_panel
from stall_trace import control

from kartsim_gym import KARTSIM_COMMIT, evaluate, observation, runtime
from kartsim_gym.build import Workspace
from kartsim_gym.manifest import file_sha256

TRACK = "village_R13"
TRIGGER = 440
PULSE = 12
EXIT = 615
SPEED = observation.index("forward_speed")


def intervene(actor, cut, accel):
    n = 0

    def drive(obs):
        nonlocal n
        command = actor(obs).copy()
        if cut <= n < cut + PULSE:
            command[:, 1] = accel
        n += 1
        return command

    return drive


def measure(trace, baseline, cut):
    if len(trace) <= cut + PULSE or any(
        a != b or p != q or not np.array_equal(x, y)
        for (a, x, p), (b, y, q) in zip(trace[: cut + 1], baseline[: cut + 1], strict=True)
    ):
        raise ValueError("invalid prefix or pulse")
    peak = max(row[2] for row in trace)
    return {
        "changed": sum(trace[i][0] != baseline[i][0] for i in range(cut + 1, cut + PULSE + 1)),
        "speed": float(trace[cut + PULSE][1][SPEED]) * 216,
        "peak": peak,
        "crossed": peak >= EXIT,
    }


def run(init: Path, studies: tuple[Path, ...], visits: Path, out: Path):
    import torch
    from road_diversity import PARENT

    from kartsim_gym.baselines import ppo

    torch.set_num_threads(1)
    ref = {r["model"]: r for r in load_panel(visits) if r["track"] == TRACK}
    prior = json.loads((visits / "plan.json").read_text())
    paths, hashes = register(init, studies, PARENT, tuple(prior["prior"]))
    source = runtime.workspace(auto_setup=False, allow_node_download=False)
    ws = Workspace(source.upstream, (visits / "workspace").resolve(), source.node_bin)
    if (
        hashes != prior["policy_sha256"]
        or source.upstream.commit != KARTSIM_COMMIT
        or file_sha256(ws.track_file(TRACK))
        != json.loads((visits / "screen.json").read_text())["hashes"][TRACK]
    ):
        raise ValueError("changed inputs")
    out.mkdir(parents=True, exist_ok=False)
    freeze(
        out / "plan.json",
        {
            "track": TRACK,
            "trigger": TRIGGER,
            "pulse": PULSE,
            "exit": EXIT,
            "models": hashes,
            "seed": evaluate.EVAL_SEED,
            "primary": "brake",
            "modes": ["live", "lift", "brake"],
        },
    )
    rows = []
    for name, path in paths.items():
        actor = ppo.load(path)[0].eval().as_policy(True)
        result, base = control(ws, TRACK, name, actor)
        if result != ref[name]:
            raise ValueError("R7 mismatch")
        cut = next((i for i, (_, _, p) in enumerate(base) if p >= TRIGGER), None)
        if cut is None or cut + PULSE >= len(base):
            rows.append({"name": name, "cut": None})
            continue
        row = {
            "name": name,
            "cut": cut,
            "live": {**measure(base, base, cut), "outcome": result["outcome"]},
        }
        for mode, accel in [("lift", 0), ("brake", 2)]:
            race, trace = control(ws, TRACK, name, intervene(actor, cut, accel))
            row[mode] = {**measure(trace, base, cut), "outcome": race["outcome"]}
        rows.append(row)
        print(
            name,
            *[
                (k, round(row[k]["speed"]), round(row[k]["peak"]), row[k]["outcome"])
                for k in ("live", "lift", "brake")
            ],
            flush=True,
        )
    freeze(out / "summary.json", rows)


if __name__ == "__main__":
    tyro.cli(run)
