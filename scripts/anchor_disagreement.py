"""Diagnose Gold retention on the frozen R10 actors, without training or road selection."""

from __future__ import annotations

import json
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import numpy as np
import torch
import tyro
from novel_roads import freeze

from kartsim_gym import KARTSIM_COMMIT, actions, evaluate, observation, runtime
from kartsim_gym.baselines import ppo
from kartsim_gym.build import Workspace
from kartsim_gym.config import EnvConfig
from kartsim_gym.manifest import file_sha256

TRACK = "gold_R01"
WINDOW = 16
SUSTAINED = 3
PLAN = "44928eca29f1242a4b84c281b30d1a392aab7e28844d4f32a97a46bfcab67527"
SCORES = "1478d98a37c6da2b5632293b6e3b57bd70c73070df696ed396340f264871a133"
KINEMATICS = [observation.index(k) for k in ("forward_speed", "lateral_speed", "yaw_rate")]


def checked(path, digest):
    data = path.read_bytes()
    if sha256(data).hexdigest() != digest:
        raise ValueError(f"digest mismatch: {path}")
    return data


def policy(path, digest, *, parent=False):
    state = torch.load(BytesIO(checked(path, digest)), map_location="cpu", weights_only=True)
    model = ppo.Policy()
    model.load_state_dict(state["policy"] if parent else state)
    if not all(torch.isfinite(t).all() for t in model.state_dict().values()):
        raise ValueError("nonfinite weights")
    return model.eval().as_policy(True)


def metrics(race):
    return {
        "outcome": race.outcome,
        "seconds": race.seconds,
        "progress_m": race.progress,
        "decisions": race.decisions,
    }


def verify(score, row, race):
    if (
        race.engine != "js"
        or row["status"] != "evaluated"
        or any(row[k] != v for k, v in metrics(race).items())
    ):
        raise ValueError(f"JS result changed: {row['model']}")
    if race.finished:
        path = score / f"{TRACK}-{row['model']}.json"
        saved = json.loads(checked(path, row["verified_actions_sha256"]))
        if saved["track"] != TRACK or saved["actions"] != race.actions:
            raise ValueError("finished commands changed")


def first(mask):
    hits = np.flatnonzero(mask)
    return int(hits[0]) if hits.size else None


def changes(mask):
    starts, stops = np.flatnonzero(np.diff(mask, prepend=False, append=False)).reshape(-1, 2).T
    lengths = stops - starts
    sustained = starts[lengths >= SUSTAINED]
    return {
        "count": int(mask.sum()),
        "first": first(mask),
        "longest": int(lengths.max(initial=0)),
        "first_sustained": int(sustained[0]) if sustained.size else None,
    }


def matched(teacher_states, teacher_actions, student, driven_states):
    # Preserve the one-observation inference shape used by evaluate.race, even near ties.
    predicted = np.concatenate([student(obs) for obs in teacher_states])
    changed = predicted != teacher_actions
    n = min(len(teacher_states), len(driven_states))
    deviation = first(
        (teacher_states[:n, 0, KINEMATICS] != driven_states[:n, 0, KINEMATICS]).any(axis=1)
    )
    return {
        "any": changes(changed.any(axis=1)),
        "heads": {name: changes(changed[:, i]) for i, name in enumerate(actions.HEAD_NAMES)},
        "first_kinematic_difference": deviation,
    }


def drive(ws, actor):
    states = []

    def record(obs):
        states.append(obs.copy())
        return actor(obs)

    race = evaluate.race(record, ws, TRACK, engine="js")
    return race, np.stack(states)


def intervene(ws, teacher, student, baseline, states):
    # Find the first live steering disagreement, not a time on a different trajectory.
    original = actions.decode_many(baseline.actions)
    start = next((i for i, obs in enumerate(states) if teacher(obs)[0, 0] != original[i, 0]), None)
    if start is None:
        raise ValueError("no steering change to test")
    index = 0
    edits = []

    def patch(obs):
        nonlocal index
        i = index
        index += 1
        choice = student(obs).copy()
        if i <= start and (
            not np.array_equal(obs, states[i]) or not np.array_equal(choice[0], original[i])
        ):
            raise ValueError("unmatched prefix or fork state")
        if start <= i < start + WINDOW:
            steer = teacher(obs)[0, 0]
            if choice[0, 0] != steer:
                edits.append(i)
                choice[0, 0] = steer
        return choice

    result = evaluate.race(patch, ws, TRACK, engine="js")
    if (
        result.engine != "js"
        or result.actions[:start] != baseline.actions[:start]
        or not edits
        or edits[0] != start
        or index < start + WINDOW
    ):
        raise ValueError("incomplete or unmatched intervention")
    return result, {
        **metrics(result),
        "start": start,
        "from": actions.STEER[original[start, 0]],
        "to": actions.STEER[actions.decode(result.actions[start])[0]],
        "edits": edits,
        "prefix_sha256": sha256(bytes(result.actions[:start])).hexdigest(),
        "delta_m": result.progress - baseline.progress,
    }


def run(out: Path = Path("runs/anchor-disagreement")):
    torch.set_num_threads(1)
    root = Path("runs")
    score = root / "r10-score"
    plan = json.loads(checked(score / "plan.json", PLAN))
    training = plan["training"]
    rows = json.loads(checked(score / "summary.json", SCORES))["rows"]
    gold = {r["model"]: r for r in rows if r["track"] == TRACK}
    source = runtime.workspace(auto_setup=False, allow_node_download=False)
    ws = Workspace(source.upstream, (root / "first-visits-b/workspace").resolve(), source.node_bin)
    if (
        not (source.upstream.commit == KARTSIM_COMMIT == training["pin"])
        or plan["engine"] != "js"
        or file_sha256(ws.track_file(TRACK)) != plan["hashes"][TRACK]
        or set(gold) != {"parent", *plan["actors"]}
    ):
        raise ValueError("wrong pin, JS panel or Gold track")
    out.mkdir(parents=True, exist_ok=False)
    freeze(
        out / "plan.json",
        {
            "track": TRACK,
            "score_plan_sha256": PLAN,
            "score_summary_sha256": SCORES,
            "window": WINDOW,
            "sustained": SUSTAINED,
            "seed": evaluate.EVAL_SEED,
        },
    )
    teacher = policy(root / "r3-inputs/eight.pt", training["parent"], parent=True)
    parent, states = drive(ws, teacher)
    verify(score, gold["parent"], parent)
    labels = actions.decode_many(parent.actions)
    results = {"parent": metrics(parent)}
    failures = {}
    for seed, shard in [(101, "a"), (102, "b"), (103, "a")]:
        folder = root / f"r10-anchor-{shard}/out/seed-{seed}"
        donor = json.loads((folder / "donors.json").read_text())["races"][TRACK]
        if donor["actions_sha256"] != sha256(bytes(parent.actions)).hexdigest():
            raise ValueError("Gold demonstration changed")
        for arm in ("control", "anchor"):
            name = f"{arm}-{seed}"
            student = policy(folder / arm / "actor.pt", plan["actors"][name])
            race, driven = drive(ws, student)
            verify(score, gold[name], race)
            results[name] = {**metrics(race), **matched(states, labels, student, driven)}
            if not race.finished:
                failures[name] = student, race, driven
    for name, (student, race, driven) in failures.items():
        patched, info = intervene(ws, teacher, student, race, driven)
        start = info["start"]
        if race.actions[:start] != parent.actions[:start] or not np.array_equal(
            driven[: start + 1], states[: start + 1]
        ):
            raise ValueError("fork not on original teacher trajectory")
        path = out / f"{name}-patched.json"
        evaluate.save_actions(patched, path, track=TRACK, config=EnvConfig())
        replay = evaluate.replay(path, ws)
        if replay.actions != patched.actions or metrics(replay) != metrics(patched):
            raise ValueError("intervention did not replay")
        results[name]["intervention"] = {**info, "verified_actions_sha256": file_sha256(path)}
    print(out, freeze(out / "summary.json", results))


if __name__ == "__main__":
    tyro.cli(run)
