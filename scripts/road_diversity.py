"""Equal-budget rehearsal on known roads only; no access to the reserved pool."""

from __future__ import annotations

import json
from pathlib import Path

import torch
import tyro
from compare_tracks import EXPANDED

from kartsim_gym import KARTSIM_COMMIT, benchmark, evaluate, runtime
from kartsim_gym.baselines import ppo
from kartsim_gym.manifest import file_sha256

BASE = (benchmark.HOME_TRACK, *EXPANDED)
# First eight runnable layouts in the order of the two previous scouting panels.
ADDED = (
    "beach_R01",
    "castle_R01",
    "factory_R01",
    "gold_R01",
    "jurassic_R01",
    "mechanic_R01",
    "mine_R01",
    "moonhill_R01",
)
DEV = (*benchmark.ZERO_SHOT_TRACKS, "northeu_R01")
PARENT = "36b5a5e11e9814f1c701bd58d2167f92fe802080635f3359d42aafb6ea00baa7"


def plan(init: Path, out: Path, seed: int, rounds: int, start_study: bool = False):
    if len(set(BASE + ADDED + DEV)) != 21 or len(BASE) != 8 or len(ADDED) != 8:
        raise ValueError("source/development overlap or changed inventory")
    if not 0 <= seed < 2**32 or rounds < 2:
        raise ValueError("invalid seed or rounds")
    schedules = (("eight", BASE), ("sixteen", BASE + ADDED))
    if start_study:
        schedules = (("default", BASE + ADDED), ("official75", BASE + ADDED))
    return {
        name: ppo.Args(
            track=BASE[0],
            extra_tracks=tracks[1:],
            init=init,
            out=out / name,
            engine="native",
            chain="race",
            num_workers=16,
            envs_per_worker=4,
            rollout=128,
            lr=1e-4,
            threads=2,
            seed=seed,
            rounds=rounds,
            max_kl=0.0,
            config_overrides={"official": 0.75} if name == "official75" else {},
            eval_every=16,
        )
        for name, tracks in schedules
    }


def score(ws, path):
    act = ppo.load(path)[0].eval().as_policy(True)
    rows = {}
    for track in (BASE[0], *DEV, *ADDED):
        race = evaluate.race(act, ws, track, engine="native")
        if race.engine != "native":
            raise RuntimeError("unexpected engine")
        rows[track] = {
            "outcome": race.outcome,
            "seconds": race.seconds,
            "progress_m": race.progress,
            "decisions": race.decisions,
        }
    return rows


def run(init: Path, out: Path, seed: int = 51, rounds: int = 64, start_study: bool = False):
    """Compare frozen final weights on official starts. The five development roads are not blind."""
    arms = plan(init, out, seed, rounds, start_study)
    if file_sha256(init) != PARENT:
        raise ValueError("expected the compact historical generalist")
    ws = runtime.workspace(BASE + ADDED + DEV, auto_setup=False, allow_node_download=False)
    if ws.upstream.commit != KARTSIM_COMMIT:
        raise ValueError("pin mismatch")
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    settings = {
        "schema": "road-start-study-v1" if start_study else "road-diversity-v1",
        "training_overrides": {name: args.config_overrides for name, args in arms.items()},
        "pin": KARTSIM_COMMIT,
        "seed": seed,
        "rounds": rounds,
        "parent": PARENT,
        "source": BASE,
        "added": ADDED,
        "development": DEV,
        "hashes": {t: file_sha256(ws.track_file(t)) for t in BASE + ADDED + DEV},
    }
    if None in settings["hashes"].values() or len(set(settings["hashes"].values())) != 21:
        raise ValueError("missing or duplicate road bytes")
    (out / "plan.json").write_text(json.dumps(settings, indent=2) + "\n")
    report = {"initial": score(ws, init)}
    for name, args in arms.items():
        if file_sha256(init) != PARENT:
            raise RuntimeError("parent changed")
        summary = ppo.train(args, transfer_controls=True)
        tracks = (args.track, *args.extra_tracks)
        expected = rounds * 8192
        if summary["decisions"] != expected or summary["decisions_by_track"] != dict.fromkeys(
            tracks, expected // len(tracks)
        ):
            raise RuntimeError("unbalanced budget")
        final = args.out / "last.pt"
        torch.set_num_threads(1)
        report[name] = {
            "sha256": file_sha256(final),
            "decisions": expected,
            "evaluation": score(ws, final),
        }
        (out / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        print(name, [report[name]["evaluation"][t]["outcome"] for t in DEV], flush=True)


if __name__ == "__main__":
    tyro.cli(run)
