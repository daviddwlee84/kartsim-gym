"""Measure pre-action drop signals, not collisions or an inferred departure timestamp."""

from __future__ import annotations

import io
from collections import Counter
from itertools import product
from pathlib import Path

import torch
import tyro
from hard_draws import DRAWS, select
from novel_roads import freeze
from scale_score import SOURCES, audit, panel, read

from kartsim_gym import KARTSIM_COMMIT, evaluate
from kartsim_gym import observation as ob
from kartsim_gym.baselines.ppo import Policy
from kartsim_gym.manifest import file_sha256

REFERENCES = {
    151: "5c70403936dfbcfcff69bb49bdb0504015814bf63efb8847c49147d31798ad44",
    152: "a5842db476962903a241cec3bdef134c92fd588df4028033300f4a6bd84799b8",
    153: "8e142cce81775be924ea689757325b2f15a6b919c3ef914ec4b50bd462a383ed",
}
WINDOWS = {"early": (64, 96), "middle": (32, 63), "late": (1, 31)}
SPEED = ob.index("forward_speed")
DISTANCE = ob.index("ray+0_distance")
DROP = ob.index("ray+0_drop")


def signal(obs):
    speed = float(obs[SPEED]) * 60
    distance = float(obs[DISTANCE]) * 80
    return bool(obs[DROP] > 0 and speed > 20 / 3.6 and 0 < distance <= 0.75 * speed)


def windows(flags):
    n = len(flags)
    return {
        name: None if n < far else any(flags[n - far : n - near + 1])
        for name, (near, far) in WINDOWS.items()
    }


def load_grid(folder, seed, tracks):
    path = folder / "summary.json"
    if file_sha256(path) != REFERENCES[seed]:
        raise ValueError("unexpected stochastic panel")
    rows = read(path)["rows"]
    grid = {(r["arm"], r["track"], r["draw"]): r for r in rows}
    if len(grid) != len(rows) or grid.keys() != set(product(SOURCES, tracks, DRAWS)):
        raise ValueError("incomplete stochastic panel")
    return grid


def measure(ws, act, track, draw, reference, folder):
    flags = []

    def collect(batch):
        flags.append(signal(batch[0]))
        return act(batch)

    torch.manual_seed(draw)
    result = evaluate.race(collect, ws, track, engine="js")
    if (result.outcome, result.seconds, result.decisions, result.progress) != (
        reference["outcome"],
        reference["seconds"],
        reference["decisions"],
        reference["progress_m"],
    ) or len(flags) != result.decisions:
        raise RuntimeError("reference mismatch")
    if result.finished:
        path = folder / f"{track}-{reference['model']}.json"
        if (
            file_sha256(path) != reference["verified_actions_sha256"]
            or read(path)["actions"] != result.actions
        ):
            raise RuntimeError("action replay mismatch")
    return {
        "outcome": result.outcome,
        "steps": len(flags),
        "warned": sum(flags),
        "first": flags.index(True) if any(flags) else None,
        "windows": windows(flags),
    }


def run(study: Path, reference: Path, baseline: Path, screened: Path, out: Path):
    torch.set_num_threads(1)
    ws, groups, roads, hashes = panel(screened, baseline)
    seed, report, actors = audit(study, hashes)
    tracks = [r["track"] for r in select(groups, roads)]
    grid = load_grid(reference, seed, tracks)
    out.mkdir(parents=True, exist_ok=False)
    freeze(
        out / "plan.json",
        {
            "pin": KARTSIM_COMMIT,
            "seed": seed,
            "weights": report,
            "source": REFERENCES[seed],
            "windows": WINDOWS,
            "warning": "center drop, positive gap <=0.75 seconds at speed above 20 km/h",
            "gate": "more early warnings before falls than other endings in each pair",
        },
    )
    rows = []
    for name in SOURCES:
        net = Policy()
        net.load_state_dict(
            torch.load(io.BytesIO(actors[name]), weights_only=True, map_location="cpu")
        )
        act = net.eval().as_policy(False)
        for track, draw in product(tracks, DRAWS):
            measured = measure(ws, act, track, draw, grid[name, track, draw], reference)
            rows.append({"arm": name, "track": track, "draw": draw, **measured})
    freeze(out / "summary.json", {"seed": seed, "rows": rows})
    print(seed, Counter(r["outcome"] for r in rows), sum(r["steps"] for r in rows))


if __name__ == "__main__":
    tyro.cli(run)
