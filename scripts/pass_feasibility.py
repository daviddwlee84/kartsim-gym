"""Test a fixed menu of assisted Expert lane changes on the R17 training rival only."""

from __future__ import annotations

import resource
import tempfile
import time
from copy import copy
from hashlib import sha256
from itertools import product
from pathlib import Path

import calibrate_passes as calibration
import torch
import tyro
from challenge_train import BASE, HOLDS, TRAINER
from head_start import fork
from independent_duels import PARENT, TRACK
from novel_roads import freeze
from pass_forks import HOLD, HORIZON, RESET, checked, solo
from pass_positive_control import Solo

from kartsim_gym import KARTSIM_COMMIT
from kartsim_gym._upstream import locate
from kartsim_gym.build import Workspace
from kartsim_gym.manifest import file_sha256
from kartsim_gym.pack_env import PackEnv
from kartsim_gym.settings import Settings

SLOTS = (0, 1)
# Each entry is the complete steering tape. Force forward only during the tape.
PULSES = {
    f"{side}{n}{'-return' if reverse else ''}": (steer,) * n + (3 - steer,) * (n if reverse else 0)
    for side, steer in (("L", 1), ("R", 2))
    for n, reverse in product((2, 4, 8), (False, True))
}
GATE = "one identical pulse clean in both slots and zero yield conversions on the full grid"
PROCESS_CAP = 76


def assisted(expert, tape):
    steering = iter(tape)

    def act(state):
        command = expert(state).copy()
        steer = next(steering, None)
        if steer is not None:
            command[0, :2] = steer, 1
        return command

    return act


def scenario(history, source, start):
    cut = start + HOLD - 1
    return {
        "slot": history["slot"],
        "hold": history["hold"],
        "start": start,
        "cut": cut,
        "prefix_sha256": sha256(b"".join(source.packets[: cut + 1])).hexdigest(),
    }


def probe(case, source, original, expert, opponent):
    controls = calibration.compare(source, case["start"], original, expert, opponent)
    if controls["prefix_sha256"] != case["prefix_sha256"]:
        raise ValueError("changed training prefix")
    prefix = copy(source)
    prefix.commands = source.commands[: case["cut"]]
    pulses = {
        name: fork(prefix, Solo(assisted(expert, tape)), opponent, "visible")
        for name, tape in PULSES.items()
    }
    return {**case, **controls, "pulses": pulses}


def summarize(histories, cases, rows):
    for case, row in zip(cases, rows, strict=True):
        if any(row[k] != v for k, v in case.items()) or case["cut"] != case["start"] + HOLD - 1:
            raise ValueError("fork does not match frozen scenario")
        if row["pulses"].keys() != PULSES.keys():
            raise ValueError("incomplete pulse menu")
    # Reuse calibration's grid, cap, non-overlap and outcome checks for every arm.
    controls = calibration.summarize(histories, rows)
    fixed = {}
    for name in PULSES:
        paired = [{**row, "expert": row["pulses"][name]} for row in rows]
        fixed[name] = calibration.summarize(histories, paired)["arms"]["expert"]
    both = [name for name, counts in fixed.items() if all(counts["clean_by_slot"])]
    coverage = []
    for slot in SLOTS:
        grid = [h for h in histories if h["slot"] == slot]
        windows = [r for r in rows if r["slot"] == slot]
        coverage.append(
            {
                "slot": slot,
                "histories": len(grid),
                "no_setup": sum(not h["included"] for h in grid),
                "omitted": sum(len(h["omitted"]) for h in grid),
                "windows": len(windows),
                "fixed_clean": [n for n, c in fixed.items() if c["clean_by_slot"][slot]],
                "oracle_clean": sum(
                    any(o["clean_pass"] for o in r["pulses"].values()) for r in windows
                ),
            }
        )
    return {
        "coverage": coverage,
        "controls": controls["arms"],
        "fixed": fixed,
        "both_slots": both,
        "pass": bool(both) and controls["arms"]["yield"]["clean"] == 0,
    }


def prepared_workspace():
    home = Settings().home.expanduser()
    upstream = locate(
        home, root=home / f"KartSim-{KARTSIM_COMMIT[:12]}", allow_clone=False, strict=True
    )
    ws = Workspace.for_upstream(upstream, home)
    if not ws.is_ready(TRACK):
        raise ValueError("missing prepared Home workspace")
    ws.ensure_node(home, allow_download=False)
    return ws


def child_cpu():
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    return usage.ru_utime + usage.ru_stime


def run(out: Path = Path("runs/pass-feasibility")):
    # Standalone CLI: the sole race worker inherits the ceiling. Leave headroom for
    # the launcher, Node version check and bundle build. Never reset a spent budget.
    soft, hard = resource.getrlimit(resource.RLIMIT_CPU)
    cap = min(x for x in (PROCESS_CAP, soft, hard) if x != resource.RLIM_INFINITY)
    resource.setrlimit(resource.RLIMIT_CPU, (cap, cap))
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    root = Path("runs/r17-challenge-a-send")
    original = calibration.exported(root / "focal.pt", BASE)
    opponent = calibration.exported(root / "trainer.pt", TRAINER)
    expert = solo(checked(Path("runs/r2-state-a-send/init.pt"), PARENT)).as_policy(True)
    ws = prepared_workspace()
    out.mkdir(parents=True, exist_ok=False)
    tempfile.tempdir = str(out.resolve())
    plan = {
        "schema": "pass-feasibility-v1",
        "pin": KARTSIM_COMMIT,
        "pin_check": "strict cached checkout HEAD",
        "track": TRACK,
        "track_sha256": file_sha256(ws.track_file(TRACK)),
        "sources": {"eight-142": BASE, "single-141": TRAINER, "expert": PARENT},
        "reset": RESET,
        "collisions": True,
        "slipstream": True,
        "holds": HOLDS,
        "slots": SLOTS,
        "limit": calibration.LIMIT,
        "first_per_history": calibration.CAP,
        "hold": HOLD,
        "horizon": HORIZON,
        "controls": calibration.ARMS,
        "intervention": "Expert with steering tape + forward from cut; then unchanged Expert",
        "pulses": PULSES,
        "gate": GATE,
        "cpu_cap_each": cap,
        "budget_seconds": 180,
    }
    plan_hash = freeze(out / "plan.json", plan)
    histories, cases, sources, rows = [], [], [], []
    with PackEnv(track=TRACK, racers=2, collisions=True, slipstream=True, workspace=ws) as env:
        env.reset(seed=RESET)
        if child_cpu() > 8:
            raise RuntimeError("setup exceeded CPU allowance")
        for hold, slot in product(HOLDS, SLOTS):
            if time.process_time() >= cap - 5:
                raise RuntimeError("partial scouting; no gate")
            history, source = calibration.scout(env, original, opponent, slot, hold)
            histories.append(history)
            freeze(out / f"history-{len(histories):02}.json", history)
            for start in history["included"]:
                cases.append(scenario(history, source, start))
                sources.append(source)
        panel_hash = freeze(
            out / "panel.json", {"plan_sha256": plan_hash, "histories": histories, "cases": cases}
        )
        for case, source in zip(cases, sources, strict=True):
            if time.process_time() >= cap - 5:
                raise RuntimeError("partial panel; no gate")
            row = probe(case, source, original, expert, opponent)
            freeze(out / f"window-{len(rows):02}.json", row)
            rows.append(row)
    result = summarize(histories, cases, rows)
    cpu = time.process_time() + child_cpu()
    freeze(out / "summary.json", {"panel_sha256": panel_hash, "cpu_seconds": cpu, **result})
    print(result, f"CPU seconds {cpu:.2f}")


if __name__ == "__main__":
    tyro.cli(run)
