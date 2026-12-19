"""Freeze a Home pace grid before measuring traffic between blind scratch actors."""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path

import numpy as np
import torch
import tyro
from fresh_driver import SCHEDULES
from fresh_score import ARMS, BASE, audit, policy
from novel_roads import freeze
from race_duel import winner
from racecraft_probe import ObservedRace, measure

from kartsim_gym import KARTSIM_COMMIT, runtime
from kartsim_gym.manifest import file_sha256
from kartsim_gym.pack_env import PackEnv

# Score summaries bind the Home times to the scoring plans and actor digests.
SCORES = {
    "original": ("r13-fresh", "bafe3e8d21c5b2fb9f2bdc565ecc41ca082126998b157cb682e7b3840442cbf1"),
    "counterpart": (
        "r14-counterpart",
        "f0eaa6cfe58fc1ea77166f74ef5d527d5750c9ef9ee6c1610fc2c24e89a11d24",
    ),
    "paired": ("r14-paired", "5c87b7b39a10040bb0bb5348fee662a4f2e4a863350bae7e48e601b966171f1e"),
}
HOME = BASE[0]
FOCAL = "eight-142"
TRAINER = "single-141"
BAND_PERCENT = 5


def checked(path, digest):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"digest mismatch: {path}")
    return data


def inputs(root, home_hash):
    actors, paths = {}, {}
    for schedule, (prefix, digest) in SCORES.items():
        study = root / f"{prefix}-a/out/study"
        score = root / f"{prefix}-score"
        summary = json.loads(checked(score / "summary.json", digest))
        plan = json.loads(checked(score / "plan.json", summary["plan_sha256"]))
        training = json.loads(checked(study / "plan.json", plan["study_plan"]))
        if (
            plan["schema"] != "fresh-score-v1"
            or plan["pin"] != KARTSIM_COMMIT
            or plan["arms"] != ARMS
            or plan.get("schedule", "original") != schedule
            or plan.get("mirror", False) is not False
            or (plan["diagnostic"], plan["seed"], plan["kart"], plan["engine"])
            != (HOME, 999, 0, "js")
            or training["hashes"][HOME] != home_hash
            or plan["checkpoints"] != audit(study, training["hashes"], schedule)
        ):
            raise ValueError("wrong Home protocol or scratch actors")
        home = summary["home"]
        if len(home) != 2 or {r["model"] for r in home} != ARMS.keys():
            raise ValueError("incomplete Home pair")
        for row in home:
            arm = ARMS[row["model"]]
            seed = SCHEDULES[schedule][arm]
            name = f"{arm}-{seed}"
            if (
                (row["track"], row["status"], row["outcome"]) != (HOME, "evaluated", "finished")
                or row["seconds"] <= 0
                or row["verified_actions_sha256"]
                != file_sha256(score / f"{HOME}-{row['model']}.json")
            ):
                raise ValueError("expected verified full Home finish")
            actors[name] = {
                "seed": seed,
                "home_ms": round(row["seconds"] * 1000),
                "sha256": plan["checkpoints"][arm]["actor_sha256"],
            }
            paths[name] = study / arm / "actor.pt"
    if len({a["sha256"] for a in actors.values()}) != 6:
        raise ValueError("expected six distinct scratch actors")
    return actors, paths


def select(actors):
    focal = actors[FOCAL]
    roles = {}
    for name, actor in actors.items():
        gap = abs(actor["home_ms"] - focal["home_ms"])
        if name == FOCAL:
            roles[name] = "focal"
        elif name == TRAINER:
            roles[name] = "train-only"
        elif actor["seed"] == focal["seed"]:
            roles[name] = "same-seed"
        elif 100 * gap > BAND_PERCENT * focal["home_ms"]:
            roles[name] = "outside-band"
        else:
            roles[name] = "held-out"
    return roles


def exposure(frames):
    result = measure(frames)
    for role in ("pass", "retain"):
        events = result[role]
        scored = [e for e in events if e["status"] == "scored"]
        clean = [e for e in scored if e["clean"]]
        result[role] = {
            "short": sum(e["status"] == "short" for e in events),
            "interrupted": sum(e["status"] == "interrupted" for e in events),
            "scored": len(scored),
            "clean": len(clean),
            "clean_success": sum(e["success"] for e in clean),
        }
    return result


def duel(env, focal, rival, slot):
    race = ObservedRace(env, slot, presence=False)
    obs, info = race.reset(seed=999)
    seats = {"driver": slot, "rival": 1 - slot}
    while obs["active"].any():
        actions = np.zeros((2, 5), dtype=np.int64)
        for i, actor in ((slot, focal), (1 - slot, rival)):
            if obs["active"][i]:
                actions[i] = actor(obs["state"][i : i + 1])[0]
        obs, _, _, _, info = race.step(actions)
    ms = {k: int(info["race_ms"][i]) if info["finished"][i] else None for k, i in seats.items()}
    return {
        "slot": slot,
        "ms": ms,
        "winner": winner(ms),
        "contacts": info["contacts"],
        "bursts": {k: int(info["slipstream_bursts"][i]) for k, i in seats.items()},
        "joint_finish": None not in ms.values(),
        **exposure(race.frames),
    }


def run(out: Path = Path("runs/pace-grid")):
    """Run one deterministic race per held-out opponent and focal seat."""
    torch.set_num_threads(1)
    ws = runtime.workspace((HOME,), auto_setup=False, allow_node_download=False)
    home_hash = file_sha256(ws.track_file(HOME))
    if not home_hash or ws.upstream.commit != KARTSIM_COMMIT:
        raise ValueError("missing Home or changed checkout")
    actors, paths = inputs(Path("runs"), home_hash)
    roles = select(actors)
    rivals = [name for name, role in roles.items() if role == "held-out"]
    if not rivals:
        raise ValueError("no eligible opponents")
    plan = {
        "schema": "pace-grid-v1",
        "pin": KARTSIM_COMMIT,
        "track": HOME,
        "track_sha256": home_hash,
        "seed": 999,
        "slots": [0, 1],
        "contact": True,
        "draft": True,
        "policy": "greedy-blind-solo",
        "band_percent": BAND_PERCENT,
        "actors": actors,
        "roles": roles,
    }
    out.mkdir(parents=True, exist_ok=False)
    digest = freeze(out / "plan.json", plan)
    print(roles, flush=True)
    # Deserialize the exact verified bytes with fresh_score's weights-only flat-state loader.
    drivers = {
        name: policy(io.BytesIO(checked(paths[name], actors[name]["sha256"])))
        for name in (FOCAL, *rivals)
    }
    results = {}
    with PackEnv(HOME, racers=2, collisions=True, slipstream=True, workspace=ws) as env:
        for name in rivals:
            results[name] = [duel(env, drivers[FOCAL], drivers[name], s) for s in plan["slots"]]
            print(name, results[name], flush=True)
    freeze(out / "summary.json", {"plan_sha256": digest, "duels": results})


if __name__ == "__main__":
    tyro.cli(run)
