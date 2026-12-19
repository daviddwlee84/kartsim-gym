"""Impose a small start handicap and fork the first closing opportunity for every actor."""

from __future__ import annotations

from hashlib import sha256
from itertools import product
from pathlib import Path

import torch
import tyro
from independent_duels import COSTS, FINALS, PARENT, SEEDS, TRACK, adapter, checked, policy, scratch
from novel_roads import freeze
from pass_forks import (
    HOLD,
    HORIZON,
    MODES,
    RESET,
    RecordedRace,
    commands_for,
    packet,
    score,
    totals,
)
from racecraft_probe import ObservedRace, encounters
from road_diversity import BASE

from kartsim_gym import KARTSIM_COMMIT, runtime
from kartsim_gym.pack_env import PackEnv

HOLDS = (16, 32, 48)
LIMIT = 600


def prefix_action(obs, expert, opponent, slot, delay, i):
    act = opponent(obs["state"]).copy()
    act[slot] = 0 if i < delay else expert(obs["state"][slot : slot + 1])[0]
    return act


def setup(env, expert, opponent, slot, delay):
    source = RecordedRace(env, slot)
    obs, _ = source.reset(seed=RESET)
    for i in range(LIMIT):
        if not obs["active"].all():
            break
        if (
            len(source.frames) >= HOLD
            and next(encounters(source.frames[-HOLD:], -1), None) is not None
        ):
            return source
        act = prefix_action(obs, expert, opponent, slot, delay, i)
        obs, *_ = source.step(act)
    return None


def fork(source, model, opponent, mode):
    race = ObservedRace(source.env, source.slot, False)
    obs, info = race.reset(seed=RESET)
    if packet(obs, info) != source.packets[0]:
        raise RuntimeError("reset diverged")
    for i, commands in enumerate(source.commands):
        obs, _, _, _, info = race.step(commands.copy())
        if packet(obs, info) != source.packets[i + 1]:
            raise RuntimeError("prefix diverged")
    first = len(race.frames) - HOLD
    for _ in range(HORIZON):
        if not obs["active"].all():
            break
        a = commands_for(obs, model, opponent, source.slot, mode)
        obs, _, _, _, info = race.step(a)
    return score(race.frames, first, info["contacts"])


def run(study: Path, out: Path, init: Path = Path("runs/r2-state-a-send/init.pt")):
    torch.set_num_threads(1)
    base = policy(
        torch.load(checked(init, PARENT), map_location="cpu", weights_only=True)["policy"]
    )
    expert = base.as_policy(True)
    models = {}
    sources = None
    for seed, cost in product(SEEDS, COSTS):
        batch = "b" if seed == 122 else "a"
        root = Path(f"runs/r12-contact-{batch}/out/seed-{seed}") / cost
        models[seed, cost], source = adapter(root, seed, cost, base)
        if sources is not None and sources != source:
            raise ValueError("inconsistent source panel")
        sources = source
    if sources is None:
        raise ValueError("missing source panel")
    ws = runtime.workspace(BASE, auto_setup=False, allow_node_download=False)
    rivals, provenance = scratch(study, ws, base, {*sources.values(), *FINALS.values()})
    out.mkdir(parents=True, exist_ok=False)
    freeze(
        out / "plan.json",
        {
            "schema": "head-start-v1",
            "pin": KARTSIM_COMMIT,
            "rivals": provenance,
            "reset": RESET,
            "holds": HOLDS,
            "limit": LIMIT,
            "gate": "more clean passes without more contacts than both peer controls on each rival",
        },
    )
    setups = []
    rows = []
    with PackEnv(track=TRACK, racers=2, collisions=True, slipstream=True, workspace=ws) as env:
        for rival, slot, delay in product(rivals, (0, 1), HOLDS):
            opponent = rivals[rival].as_policy(True)
            src = setup(env, expert, opponent, slot, delay)
            key = {"rival": rival, "slot": slot, "delay": delay}
            setups.append(
                {
                    **key,
                    "cut": len(src.commands) if src else None,
                    "prefix": sha256(b"".join(src.packets)).hexdigest() if src else None,
                }
            )
            if src is None:
                continue
            for (seed, cost), model in models.items():
                arms = {mode: fork(src, model, opponent, mode) for mode in MODES}
                rows.append({**key, "seed": seed, "reward": cost, "arms": arms})
    cells = {
        c: {r: totals([x for x in rows if x["reward"] == c and x["rival"] == r]) for r in rivals}
        for c in COSTS
    }
    freeze(out / "summary.json", {"setups": setups, "rows": rows, "cells": cells})
    print("triggered", sum(r["cut"] is not None for r in setups), len(setups), cells)


if __name__ == "__main__":
    tyro.cli(run)
