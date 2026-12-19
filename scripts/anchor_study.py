"""Preserve behavior on successful training-road states during matched PPO continuation."""

from __future__ import annotations

import json
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
import tyro
from road_diversity import ADDED, BASE, DEV, PARENT, plan
from road_updates import EXTRA

from kartsim_gym import KARTSIM_COMMIT, evaluate, runtime
from kartsim_gym.baselines import ppo
from kartsim_gym.manifest import file_sha256

DEMOS = (BASE[0], "gold_R01", "mechanic_R01")
BATCH = 256
WEIGHT = 1.0


class ParentKL:
    def __init__(self, teacher, states, seed):
        if not len(states) or not torch.isfinite(states).all():
            raise ValueError("need finite parent states")
        self.states = states.detach().clone()
        with torch.no_grad():
            logits = teacher.actor(teacher.norm(self.states))
            self.targets = [x.log_softmax(-1) for x in logits.split(teacher.heads, -1)]
        self.generator = torch.Generator().manual_seed(seed)
        self.steps = 0

    def __call__(self, student):
        indices = torch.randint(len(self.states), (BATCH,), generator=self.generator)
        predicted = student.actor(student.norm(self.states[indices])).split(student.heads, -1)
        self.steps += 1
        return WEIGHT * sum(
            torch.nn.functional.kl_div(
                x.log_softmax(-1), y[indices], log_target=True, reduction="batchmean"
            )
            for x, y in zip(predicted, self.targets, strict=True)
        )


def collect(ws, teacher):
    actor = teacher.as_policy(True)
    states = []
    donors = {}

    def record(obs):
        states.append(obs.copy())
        return actor(obs)

    for track in DEMOS:
        start = len(states)
        race = evaluate.race(record, ws, track, engine="native")
        if race.engine != "native" or not race.finished or race.decisions != len(states) - start:
            raise RuntimeError("expected complete training-road demonstration")
        donors[track] = {
            "seconds": race.seconds,
            "decisions": race.decisions,
            "actions_sha256": sha256(bytes(race.actions)).hexdigest(),
        }
    return torch.from_numpy(np.concatenate(states)), donors


def run(init: Path, out: Path, seed: int):
    if seed not in (101, 102, 103) or file_sha256(init) != PARENT:
        raise ValueError("wrong seed or parent")
    tracks = BASE + ADDED
    if not set(DEMOS) <= set(tracks) or set(tracks) & set(DEV + EXTRA):
        raise ValueError("training split changed")
    ws = runtime.workspace(tracks, auto_setup=False, allow_node_download=False)
    hashes = {t: file_sha256(ws.track_file(t)) for t in tracks}
    if (
        ws.upstream.commit != KARTSIM_COMMIT
        or None in hashes.values()
        or len(set(hashes.values())) != 16
    ):
        raise ValueError("check pin and road inputs")
    out.mkdir(parents=True, exist_ok=False)
    args = plan(init, out, seed, 64, True)["default"]
    settings = {
        "schema": "road-anchor-v1",
        "seed": seed,
        "parent": PARENT,
        "pin": KARTSIM_COMMIT,
        "rounds": 64,
        "hashes": hashes,
        "training": tracks,
        "development": DEV + EXTRA,
        "arms": {"control": 0.0, "anchor": WEIGHT},
        "batch": BATCH,
        "demos": DEMOS,
    }
    (out / "plan.json").write_text(json.dumps(settings, indent=2) + "\n")
    torch.set_num_threads(1)
    teacher = ppo.load(init)[0].eval()
    states, donors = collect(ws, teacher)
    (out / "donors.json").write_text(
        json.dumps(
            {"races": donors, "states_sha256": sha256(states.numpy().tobytes()).hexdigest()},
            indent=2,
        )
        + "\n"
    )
    anchor = ParentKL(teacher, states, seed)
    results = {}
    for name, penalty in [("control", None), ("anchor", anchor)]:
        folder = out / name
        if file_sha256(init) != PARENT:
            raise RuntimeError("changed parent")
        totals = ppo.train(replace(args, out=folder), transfer_controls=True, actor_penalty=penalty)
        if (
            totals["decisions"] != 524288
            or totals["decisions_by_track"] != dict.fromkeys(tracks, 32768)
            or anchor.steps != (512 if penalty else 0)
        ):
            raise RuntimeError("budget mismatch")
        path = folder / "last.pt"
        policy = ppo.load(path)[0].eval()
        if not all(torch.isfinite(t).all() for t in policy.state_dict().values()):
            raise ValueError("nonfinite policy")
        compact = folder / "actor.pt"
        torch.save(policy.state_dict(), compact)
        results[name] = {
            "sha256": file_sha256(path),
            "actor_sha256": file_sha256(compact),
            "decisions": totals["decisions"],
            "kl_updates": anchor.steps,
        }
        (out / "summary.json").write_text(json.dumps(results, indent=2) + "\n")
        print(name, results[name], flush=True)


if __name__ == "__main__":
    tyro.cli(run)
