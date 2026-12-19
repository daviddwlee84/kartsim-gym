"""Exclude deterministic approaches from PPO; train only from a closing setup."""

from __future__ import annotations

import json
from hashlib import sha256
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
import tyro
from pace_train import BASE, SEEDS, TRAINER, wrap
from pack_ppo import PackPolicy, distribution, update
from racecraft_probe import HOLD, ObservedRace, encounters

from kartsim_gym import KARTSIM_COMMIT
from kartsim_gym.baselines import ppo
from kartsim_gym.manifest import file_sha256
from kartsim_gym.pack_env import PackEnv

HOLDS = (-24, -16, -8, -4, 0, 4, 8, 16, 24)
LIMIT = 1800
LENGTH = 128
ROUNDS = 128
STARTS_SHA = "3fc1a817315956ecc5625d568e593518373f152ebb9d87b6b3dc2e04f9d7d9cc"


def validate_starts(plan):
    if (
        plan["rounds"] != ROUNDS
        or plan["limit"] != LIMIT
        or tuple(plan["holds"]) != HOLDS
        or sha256(json.dumps(plan["starts"], sort_keys=True).encode()).hexdigest() != STARTS_SHA
    ):
        raise ValueError("unregistered challenge prefixes or budget")


def validate_updates(meta, plan):
    starts = plan["starts"]
    records = meta["training"]
    if (
        not meta.get("challenge")
        or len(records) != ROUNDS
        or meta["rollout"] != LENGTH
        or meta["rounds"] != ROUNDS
        or any(
            (r["case"], r["slot"], r["samples"])
            != (i % len(starts), starts[i % len(starts)]["slot"], LENGTH)
            for i, r in enumerate(records)
        )
        or meta["prefix_steps"] != sum(starts[i % len(starts)]["steps"] for i in range(ROUNDS))
    ):
        raise ValueError("unexpected challenge sampling")


def fingerprint(obs, info):
    return sha256(
        b"".join(x.tobytes() for x in (*obs.values(), info["route_m"]))
        + str(info["contacts"]).encode()
    ).hexdigest()


def approach(env, base, rival, slot, hold):
    race = ObservedRace(env, slot, False)
    obs, info = race.reset(seed=999)
    commands = []
    for step in range(LIMIT):
        if not obs["active"].all():
            break
        if len(race.frames) >= HOLD and next(encounters(race.frames[-HOLD:], -1), None) is not None:
            return {
                "slot": slot,
                "hold": hold,
                "commands": commands,
                "state": fingerprint(obs, info),
            }
        act = rival(obs["state"]).copy()
        act[slot] = base(obs["state"][slot : slot + 1])[0]
        if step < abs(hold):
            act[slot if hold > 0 else 1 - slot] = 0
        commands.append(act.copy())
        obs, _, _, _, info = race.step(act)
    return None


def restore(env, case):
    obs, info = env.reset(seed=999)
    for act in case["commands"]:
        obs, _, _, _, info = env.step(act.copy())
    if not obs["active"].all() or fingerprint(obs, info) != case["state"]:
        raise ValueError("different challenge start")
    return obs, info["contacts"]


def fit(env, roster, initial, trainer, seed, blind, folder, rounds=ROUNDS):
    torch.manual_seed(seed)
    base = ppo.load(initial)[0].eval()
    with torch.random.fork_rng(devices=[]):
        rival = ppo.load(trainer)[0].eval().as_policy(True)
    obs, _ = env.reset(seed=seed)
    shape = obs["peers"].shape[1:]
    model = PackPolicy(base, shape, blind)
    optimizer = torch.optim.Adam(model.adapter.parameters(), lr=3e-4, eps=1e-5)
    records = []
    prefix_steps = 0
    for index in range(rounds):
        case = roster[index % len(roster)]
        slot = case["slot"]
        obs, previous = restore(env, case)
        prefix_steps += len(case["commands"])
        batch = []
        for i in range(LENGTH):
            with torch.no_grad():
                x = model.encode(obs)[slot : slot + 1]
                logits, values = model(x)
                chosen, logp, _ = distribution(logits)
                act = rival(obs["state"]).copy()
                act[slot] = chosen[0].numpy()
                obs, reward, term, trunc, info = env.step(act)
                if term.any() or trunc.any() or not obs["active"].all():
                    raise RuntimeError("short challenge; do not silently shorten a batch")
                _, bootstrap = model(model.encode(obs)[slot : slot + 1])
                raw = torch.as_tensor(reward[slot : slot + 1], dtype=torch.float32)
                batch.append(
                    (
                        x,
                        chosen,
                        logp,
                        values,
                        raw,
                        bootstrap,
                        torch.tensor([True]),
                        torch.tensor([i == LENGTH - 1]),
                    )
                )
        row = update(model, optimizer, batch, 4)
        row.update(slot=slot, case=index % len(roster), contacts=int(info["contacts"]) - previous)
        records.append(row)
    settings = {
        "schema": "pack-ppo-v1",
        "relative": False,
        "contact_cost": 0.0,
        "pin": KARTSIM_COMMIT,
        "track": "village_R01",
        "racers": 2,
        "seed": seed,
        "peer_shape": shape,
        "blind": blind,
        "parent_sha256": file_sha256(initial),
        "opponents_sha256": [file_sha256(trainer)],
        "reward_scale": 1.0,
        "rounds": rounds,
        "epochs": 4,
        "lr": 3e-4,
        "rollout": LENGTH,
        "challenge": True,
    }
    folder.mkdir()
    torch.save({**settings, "model": model.state_dict()}, folder / "last.pt")
    digest = file_sha256(folder / "last.pt")
    summary = {
        **settings,
        "last_sha256": digest,
        "active_decisions": sum(x["samples"] for x in records),
        "updates": rounds * 4,
        "prefix_steps": prefix_steps,
        "training": records,
    }
    (folder / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    return digest


def run(init: Path, trainer: Path, out: Path, scout: bool = False, smoke: bool = False):
    torch.set_num_threads(1)
    out.mkdir(parents=True, exist_ok=False)
    with (
        TemporaryDirectory() as temp,
        PackEnv(track="village_R01", racers=2, collisions=True, slipstream=True) as env,
    ):
        left, right = Path(temp) / "base.pt", Path(temp) / "trainer.pt"
        parent, rival = wrap(init, BASE, left), wrap(trainer, TRAINER, right)
        policies = [ppo.load(p)[0].eval().as_policy(True) for p in (left, right)]
        roster = []
        for hold, slot in product(HOLDS, (1, 0)):
            case = approach(env, *policies, slot, hold)
            if case is not None:
                restore(env, case)
                roster.append(case)
        starts = [
            {
                "slot": c["slot"],
                "hold": c["hold"],
                "state": c["state"],
                "steps": len(c["commands"]),
                "commands_sha256": sha256(
                    np.asarray(c["commands"], dtype=np.uint8).tobytes()
                ).hexdigest(),
            }
            for c in roster
        ]
        rounds = 2 if smoke else ROUNDS
        plan = {
            "schema": "challenge-train-v1",
            "seeds": SEEDS,
            "pin": KARTSIM_COMMIT,
            "base": BASE,
            "trainer": TRAINER,
            "wrapped": [parent, rival],
            "rounds": rounds,
            "reward": "own",
            "input_scale": 1.0,
            "starts": starts,
            "holds": HOLDS,
            "limit": LIMIT,
        }
        (out / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
        print("setups", [(r["slot"], r["hold"], r["steps"]) for r in starts], flush=True)
        if {c["slot"] for c in roster} != {0, 1}:
            raise ValueError("not enough approaches for both grids")
        if scout:
            return
        if not smoke:
            validate_starts(plan)
        hashes = {}
        for seed in SEEDS[:1] if smoke else SEEDS:
            for blind in (False, True) if seed % 2 else (True, False):
                key = f"{seed}-{'blind' if blind else 'visible'}"
                hashes[key] = fit(env, roster, left, right, seed, blind, out / key, rounds)
                (out / "summary.json").write_text(json.dumps(hashes, indent=2) + "\n")
                print("trained", key, flush=True)


if __name__ == "__main__":
    tyro.cli(run)
