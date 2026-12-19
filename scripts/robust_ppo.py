"""Fixed-budget training on eight tracks: sticky actuator x wall speed-loss cost."""

from __future__ import annotations

import json
import time
from pathlib import Path

import torch
import tyro

from kartsim_gym import KARTSIM_COMMIT, benchmark, runtime
from kartsim_gym.baselines import ppo
from kartsim_gym.config import preset
from kartsim_gym.evaluate import EVAL_SEED
from kartsim_gym.manifest import file_sha256
from kartsim_gym.settings import Settings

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
ARMS = {"control": (0.0, 1), "sticky": (0.25, 1), "wall": (0.0, 2), "both": (0.25, 2)}
SUITE = benchmark.Suite(
    "robust-ppo-eval-v1",
    TRACKS[0],
    (
        benchmark.Task("clean", "official", EVAL_SEED),
        benchmark.Task(
            "sticky",
            "disturbance",
            31400,
            disturbance="sticky",
            params={"p": 0.25},
            deterministic=16,
        ),
        benchmark.Task("delay", "disturbance", 31700, disturbance="delay", params={"delay": 2}),
    ),
)


def arm_args(init: Path, out: Path, seed: int, rounds: int, multiplier: int):
    if not 0 <= seed < 2**32 or rounds < 2:
        raise ValueError("need an unsigned seed and at least two rounds for pace and polish")
    cost = preset("pace").wall_speed_penalty
    if cost != preset("polish").wall_speed_penalty:
        raise ValueError("race stages must share one wall speed-loss coefficient")
    return ppo.Args(
        track=TRACKS[0],
        extra_tracks=TRACKS[1:],
        init=init,
        out=out,
        seed=seed,
        rounds=rounds,
        eval_every=rounds,
        engine="native",
        chain="race",
        num_workers=8,
        envs_per_worker=8,
        rollout=128,
        threads=2,
        lr=1e-4,
        config_overrides={"wall_speed_penalty": cost * multiplier},
    )


def evaluate(ws, checkpoint):
    policy = ppo.load(checkpoint)[0].eval().as_policy(deterministic=True)
    runs = benchmark.run(SUITE, policy, None, benchmark.kartsim_env_factory(ws, "native"))
    result = {}
    for run in runs:
        episodes = run.episodes
        if any(e.engine != "native" for e in episodes):
            raise RuntimeError("expected native evaluation")
        result[run.task.name] = {
            "stats": benchmark.task_stats(episodes),
            "episodes": [ep.to_json() for ep in episodes],
        }
    return result


def paired(reference, candidate):
    """Pair the same task and seed; time deltas only exist for common finishes."""
    counts = {"both": 0, "reference_only": 0, "candidate_only": 0, "neither": 0}
    deltas = []
    for a, b in zip(reference["episodes"], candidate["episodes"], strict=True):
        if a["seed"] != b["seed"]:
            raise ValueError("mismatched evaluation seeds")
        if a["finished"] and b["finished"]:
            counts["both"] += 1
            deltas.append(b["seconds"] - a["seconds"])
        elif a["finished"] or b["finished"]:
            counts["reference_only" if a["finished"] else "candidate_only"] += 1
        else:
            counts["neither"] += 1
    return {**counts, "mean_delta_s": sum(deltas) / len(deltas) if deltas else None}


def study(init: Path, out: Path, seed: int = 1, rounds: int = 16):
    """Use a trusted local generalist parent, prepared native tracks and a fresh output path."""
    started = time.monotonic()
    plan = {
        name: arm_args(init, out / name, seed, rounds, factor) for name, (_, factor) in ARMS.items()
    }
    if not init.is_file():
        raise FileNotFoundError(init)
    if out.exists():
        raise FileExistsError(out)
    ws = runtime.workspace(TRACKS, auto_setup=False, allow_node_download=False)
    if ws.upstream.commit != KARTSIM_COMMIT or Settings().mlflow:
        raise RuntimeError("requires pinned simulator and disabled tracking")
    parent = file_sha256(init)
    out.mkdir(parents=True)
    torch.set_num_threads(1)
    evaluations = {"initial": evaluate(ws, init)}
    training = {}
    per_track = rounds * 8 * 128
    for name, args in plan.items():
        if not parent or file_sha256(init) != parent:
            raise RuntimeError("parent changed between arms")
        p, multiplier = ARMS[name]
        summary = ppo.train(args, sticky_p=p)
        audit = summary["sticky_training"]
        if (
            summary["decisions_by_track"] != dict.fromkeys(TRACKS, per_track)
            or summary["decisions"] != per_track * len(TRACKS)
            or audit["decisions"] != summary["decisions"]
            or summary["rounds"] != rounds
            or (not p and audit["proposal_sha256"] != audit["applied_sha256"])
        ):
            raise RuntimeError(f"training audit failed for {name}")
        path = args.out / "last.pt"
        training[name] = {
            "last_sha256": file_sha256(path),
            "sticky_training": audit,
            "wall_speed_multiplier": multiplier,
            "raw_wall_per_decision": -0.05 * preset("pace").wall_penalty,
            "raw_wall_per_kmh_lost": -0.05 * args.config_overrides["wall_speed_penalty"],
            "decisions_by_track": summary["decisions_by_track"],
        }
        torch.set_num_threads(1)
        evaluations[name] = evaluate(ws, path)
    contrasts = {}
    for a, b in (("control", "sticky"), ("wall", "both"), ("control", "wall"), ("sticky", "both")):
        contrasts[f"{b}_vs_{a}"] = {
            t.name: paired(evaluations[a][t.name], evaluations[b][t.name]) for t in SUITE.tasks
        }
    report = {
        "schema": "robust-ppo-v1",
        "pin": KARTSIM_COMMIT,
        "parent_sha256": parent,
        "trainer_sha256": file_sha256(Path(ppo.__file__)),
        "script_sha256": file_sha256(Path(__file__)),
        "seed": seed,
        "rounds": rounds,
        "decisions_per_arm": per_track * len(TRACKS),
        "evaluation": SUITE.definition(),
        "training": training,
        "results": evaluations,
        "paired": contrasts,
        "elapsed_s": time.monotonic() - started,
    }
    (out / "summary.json").write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
    print(json.dumps(contrasts), flush=True)


if __name__ == "__main__":
    tyro.cli(study)
