"""Calibrate closing windows on Single 141 only, without fitting or selecting a driver."""

from __future__ import annotations

import resource
import time
from copy import copy
from hashlib import sha256
from itertools import pairwise, product
from pathlib import Path

import numpy as np
import torch
import tyro
from challenge_train import BASE, HOLDS, TRAINER
from head_start import fork, prefix_action
from independent_duels import PARENT, TRACK, policy
from novel_roads import freeze
from pass_forks import HOLD, HORIZON, RESET, RecordedRace, branch, checked, solo
from pass_positive_control import Solo
from racecraft_probe import encounters

from kartsim_gym import KARTSIM_COMMIT, actions, runtime
from kartsim_gym.manifest import file_sha256
from kartsim_gym.pack_env import PackEnv

LIMIT = 3600
CAP = 3
CPU_LIMIT = 74  # Per process: Python and its one JS worker.
SLOTS = (0, 1)
ARMS = ("original", "expert", "yield")
GATE = "Expert clean in both slots, more clean than original overall, zero clean for yield"


def exported(path, digest):
    state = torch.load(checked(path, digest), map_location="cpu", weights_only=True)
    return policy(state).as_policy(True)


def neutral(state):
    return np.zeros((len(state), len(actions.HEADS)), dtype=np.int64)


def delayed(obs, original, opponent, slot, hold, step):
    command = prefix_action(obs, original, opponent, slot, hold, step)
    if step < -hold:
        command[1 - slot] = 0
    return command


def scout(env, original, opponent, slot, hold):
    race = RecordedRace(env, slot)
    obs, _ = race.reset(seed=RESET)
    for step in range(LIMIT):
        if not obs["active"].all():
            break
        obs, *_ = race.step(delayed(obs, original, opponent, slot, hold, step))
    # Only setup times matter. Never filter on the status of the original continuation.
    starts = [e["start"] for e in encounters(race.frames[:LIMIT], -1)]
    included = starts[:CAP]
    history = {
        "hold": hold,
        "slot": slot,
        "steps": len(race.commands),
        "included": included,
        "omitted": starts[CAP:],
    }
    # Complete even a setup ending on the last eligible frame. Do not scout the tail.
    if included:
        stop = included[-1] + HOLD - 1 + HORIZON
        while len(race.commands) < stop and obs["active"].all():
            obs, *_ = race.step(prefix_action(obs, original, opponent, slot, 0, 0))
    history["tail_steps"] = len(race.commands) - history["steps"]
    return history, race


def compare(source, start, original, expert, opponent):
    # The visible branch verifies the original continuation as well as its prefix.
    control = branch(source, start, Solo(original), opponent, "visible")
    cut = start + HOLD - 1
    prefix = copy(source)
    prefix.commands = source.commands[:cut]
    return {
        "start": start,
        "prefix_sha256": sha256(b"".join(source.packets[: cut + 1])).hexdigest(),
        "original": control,
        "expert": fork(prefix, Solo(expert), opponent, "visible"),
        "yield": fork(prefix, Solo(neutral), opponent, "visible"),
    }


def summarize(histories, rows):
    grid = {(h["hold"], h["slot"]) for h in histories}
    if len(grid) != len(histories) or grid != set(product(HOLDS, SLOTS)):
        raise ValueError("incomplete or duplicate training grid")
    expected = set()
    for h in histories:
        starts = h["included"] + h["omitted"]
        if (
            h["included"] != starts[:CAP]
            or any(b - a < HOLD + HORIZON for a, b in pairwise(starts))
            or any(s < 0 or s + HOLD > LIMIT for s in starts)
        ):
            raise ValueError("invalid setup cap or order")
        expected.update((h["hold"], h["slot"], s) for s in h["included"])
    actual = {(r["hold"], r["slot"], r["start"]) for r in rows}
    if actual != expected or len(rows) != len(expected):
        raise ValueError("missing or duplicate fork")
    counts = {}
    for name in ARMS:
        outcomes = [r[name] for r in rows]
        for o in outcomes:
            if (
                o["status"] not in {"scored", "interrupted", "short"}
                or not 0 <= o["steps"] <= HORIZON
                or (o["status"] == "short") != (o["steps"] < HORIZON)
                or o["contacts"] < 0
                or (o["clean_pass"] and (o["status"] != "scored" or o["contacts"]))
            ):
                raise ValueError("invalid pass outcome")
        counts[name] = {
            "clean": sum(o["clean_pass"] for o in outcomes),
            "clean_by_slot": [
                sum(r[name]["clean_pass"] for r in rows if r["slot"] == s) for s in SLOTS
            ],
            "contacts": sum(o["contacts"] for o in outcomes),
            "interrupted": sum(o["status"] == "interrupted" for o in outcomes),
            "short": sum(o["status"] == "short" for o in outcomes),
        }
    return {
        "histories": len(histories),
        "no_setup": sum(not h["included"] for h in histories),
        "omitted": sum(len(h["omitted"]) for h in histories),
        "n": len(rows),
        "arms": counts,
        "pass": all(counts["expert"]["clean_by_slot"])
        and counts["expert"]["clean"] > counts["original"]["clean"]
        and counts["yield"]["clean"] == 0,
    }


def run(out: Path = Path("runs/calibrate-passes")):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    root = Path("runs/r17-challenge-a-send")
    original = exported(root / "focal.pt", BASE)
    opponent = exported(root / "trainer.pt", TRAINER)
    expert = solo(checked(Path("runs/r2-state-a-send/init.pt"), PARENT)).as_policy(True)
    ws = runtime.workspace((TRACK,), auto_setup=False, allow_node_download=False)
    if ws.upstream.commit != KARTSIM_COMMIT:
        raise ValueError("wrong simulator pin")
    out.mkdir(parents=True, exist_ok=False)
    plan = {
        "schema": "calibrate-passes-v1",
        "pin": KARTSIM_COMMIT,
        "track": TRACK,
        "track_sha256": file_sha256(ws.track_file(TRACK)),
        "reset": RESET,
        "collisions": True,
        "slipstream": True,
        "sources": {"eight-142": BASE, "single-141": TRAINER, "expert": PARENT},
        "arms": ARMS,
        "yield": "neutral throughout the fork",
        "holds": HOLDS,
        "slots": SLOTS,
        "limit": LIMIT,
        "cap_per_history": CAP,
        "hold": HOLD,
        "horizon": HORIZON,
        "cpu_seconds_per_process": CPU_LIMIT,
        "gate": GATE,
    }
    freeze(out / "plan.json", plan)
    soft, hard = resource.getrlimit(resource.RLIMIT_CPU)
    limit = CPU_LIMIT if soft == resource.RLIM_INFINITY else min(soft, CPU_LIMIT)
    resource.setrlimit(resource.RLIMIT_CPU, (limit, hard))
    try:
        with PackEnv(track=TRACK, racers=2, collisions=True, slipstream=True, workspace=ws) as env:
            panel = [scout(env, original, opponent, s, h) for h, s in product(HOLDS, SLOTS)]
            histories = [history for history, _ in panel]
            freeze(out / "histories.json", histories)
            rows = [
                {
                    "hold": history["hold"],
                    "slot": history["slot"],
                    **compare(source, start, original, expert, opponent),
                }
                for history, source in panel
                for start in history["included"]
            ]
    finally:
        resource.setrlimit(resource.RLIMIT_CPU, (soft, hard))
    result = summarize(histories, rows)
    child = resource.getrusage(resource.RUSAGE_CHILDREN)
    cpu = time.process_time() + child.ru_utime + child.ru_stime
    freeze(out / "summary.json", {**result, "rows": rows, "cpu_seconds": cpu})
    print(result, f"CPU seconds {cpu:.2f}")


if __name__ == "__main__":
    tyro.cli(run)
