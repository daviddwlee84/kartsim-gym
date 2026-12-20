"""Test one live progress-triggered steering pulse on the first Desert approach."""

from __future__ import annotations

import io
import json
import math
import tempfile
from pathlib import Path

import torch
import tyro
from desert_reentry import R27, REPORT, SIDES, WIDTH, check_original, pulse, workspace
from desert_resets import MODELS, RUNS, TRACK
from direction_gap import SERVER
from fresh_score import policy
from novel_roads import freeze
from pace_grid import checked
from recovery_rescues import check_counter
from road_vote import cpu_seconds
from stall_trace import budget, control
from verified_teachers import replay

from kartsim_gym import KARTSIM_COMMIT, EnvConfig, KartSimEnv, actions, evaluate, runtime

R28 = "3f6ec73872fb38c04e7494b2933f75673d340b8f35be701644a4a9cef01892ac"
TRIGGER = 2800.0
TARGET = 2850.0
LIMIT = 180


def measure(progress, ticks, outcome):
    # Index zero is spawn. Exclude both ticks of the first rescue decision.
    stop = (ticks[0] + 1) // 2 if ticks else len(progress)
    peak = max(progress[:stop])
    return {
        "rescue_ticks": ticks,
        "peak_before_first_m": peak,
        "strict_pass": peak > TARGET,
        "strict_finish": outcome == "finished" and not ticks,
    }


def counter(ws, index, steps):
    logs = (ws.client / "counts.jsonl").read_text().splitlines()
    if len(logs) != index + 1:
        raise ValueError("missing or repeated counter log")
    return [i + 1 for i in check_counter(json.loads(logs[-1]), 0, steps)]


def trial(env, act, side, base, control_rescues):
    """The trigger sees only completed steps. Verify the prefix up to the first live edit."""
    obs, _ = env.reset(seed=evaluate.EVAL_SEED)
    commands, requested, progress = [], [], [0.0]
    offset = None
    drive = act
    diverged = False
    missed = False
    while True:
        i = len(commands)
        # Only a rescue on an already completed, matched prefix can veto a late pulse.
        if offset is None and (2 * i in control_rescues or 2 * i - 1 in control_rescues):
            missed = True
        if offset is None and not missed and progress[-1] >= TRIGGER:
            offset = i
            drive = pulse(act, side, 0, requested)
        choice = drive(obs[None])
        command = int(actions.encode(choice)[0])
        if i >= len(base) or obs.tobytes() != base[i][1].tobytes() or progress[i] != base[i][2]:
            diverged = True
        if offset is None or i == offset:
            if diverged or i + 1 >= len(base):
                raise ValueError("pre-pulse state drift")
            expected = actions.decode(base[i + 1][0])
            live = actions.decode(command)
            if offset is not None:
                live = (requested[0], *live[1:])
            if live != expected:
                raise ValueError("pre-pulse command drift")
        commands.append(command)
        obs, _, done, truncated, info = env.step(choice[0])
        if info["episode_steps"] != i + 1 or not math.isfinite(info["progress"]):
            raise ValueError("invalid live step")
        progress.append(info["progress"])
        if done or truncated:
            break
    diverged = (
        diverged
        or len(progress) != len(base)
        or obs.tobytes() != base[-1][1].tobytes()
        or progress[-1] != base[-1][2]
    )
    steer = actions.STEER.index(side)
    if offset is not None and (
        len(requested) != min(WIDTH, len(commands) - offset)
        or any(actions.decode(a)[0] != steer for a in commands[offset : offset + WIDTH])
    ):
        raise ValueError("incorrect pulse")
    effect = {
        "offset": offset,
        "trigger_m": progress[offset] if offset is not None else None,
        "requested": requested,
        "changed": sum(s != steer for s in requested),
        "trace_changed": diverged,
        "outcome": info["outcome"],
        "seconds": info["race_time"] if info["finished"] else None,
        "decisions": len(commands),
        "progress_m": progress[-1],
    }
    return effect, commands, progress


def check_pair(original, row):
    offset = row["offset"]
    if offset is not None and any(
        ticks and ticks[0] <= 2 * offset
        for ticks in (original["rescue_ticks"], row["rescue_ticks"])
    ):
        raise ValueError("post-rescue trigger")
    if not row["changed"] and (
        row["trace_changed"]
        or any(row[k] != original[k] for k in ("rescue_ticks", "outcome", "seconds", "decisions"))
    ):
        raise ValueError("no-op drift")


@torch.inference_mode()
def run(out: Path):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    out = out.resolve()
    if out.parent != RUNS or not out.name.startswith("desert-approach"):
        raise ValueError("use a fresh runs/desert-approach* directory")
    report = json.loads(checked(R27 / "summary.json", REPORT))
    plan = json.loads(checked(R27 / "plan.json", report["plan_sha256"]))
    previous = json.loads(checked(RUNS / "desert-reentry-r28/summary.json", R28))
    prior = [r for r in previous["rows"] if r["arm"] == "original"]
    source = runtime.workspace(auto_setup=False, allow_node_download=False)
    if (
        not source.upstream.commit == plan["pin"] == KARTSIM_COMMIT
        or plan["track"] != TRACK
        or plan["seed"] != evaluate.EVAL_SEED
        or plan["kart"] != 0
        or WIDTH != 8
        or SIDES != ("left", "right")
        or [r["model"] for r in report["rows"]] != list(MODELS)
    ):
        raise ValueError("unexpected Desert panel")
    actors = {m: policy(io.BytesIO(checked(p, plan["teachers"][m]))) for m, p in MODELS.items()}
    out.mkdir(exist_ok=False)
    tempfile.tempdir = str(out)
    ws = workspace(source, out, plan["files"])
    stock = workspace(source, out, plan["files"], stock=True)
    registration = freeze(
        out / "plan.json",
        {
            "r27": REPORT,
            "r28": R28,
            "stock": SERVER,
            "actors": plan["teachers"],
            "arms": ["original", *SIDES],
            "width": WIDTH,
            "trigger_m": TRIGGER,
            "target_m": TARGET,
            "rule": "first live progress >= trigger, steer next eight once; retain misses and no-ops",
            "gate": "peak > target before first rescue; strict finish needs zero rescues; replay finishes",
            "cpu_limit": LIMIT,
        },
    )
    rows = []
    controls = {}
    for original, old in zip(report["rows"], prior, strict=True):
        name = original["model"]
        row, packets = control(ws, TRACK, name, actors[name], start_limit=LIMIT - 20)
        ticks = counter(ws, len(rows), row["decisions"])
        row["rescues"] = len(ticks)
        progress = [p[2] for p in packets]
        check_original(original, row, ticks, progress)
        if any(old[k] != v for k, v in row.items()) or ticks != old["rescue_ticks"]:
            raise ValueError("R28 control drift")
        result = {**row, "arm": "original", **measure(progress, ticks, row["outcome"])}
        controls[name] = result, packets
        rows.append(result)
    print("controls matched", len(controls), cpu_seconds(), flush=True)
    for name, (baseline, packets) in controls.items():
        for side in SIDES:
            budget(LIMIT - 20)
            with KartSimEnv(
                TRACK, config=EnvConfig(), workspace=ws, mode="eval", engine="js"
            ) as env:
                effect, commands, progress = trial(
                    env, actors[name], side, packets, baseline["rescue_ticks"]
                )
            ticks = counter(ws, len(rows), len(commands))
            row = {
                "model": name,
                "track": TRACK,
                "arm": side,
                "rescues": len(ticks),
                **effect,
                **measure(progress, ticks, effect["outcome"]),
            }
            check_pair(baseline, row)
            if row["outcome"] == "finished":
                budget(LIMIT - 20)
                replay(stock, TRACK, commands, row)
                row["verified_actions_sha256"] = freeze(out / f"{name}-{side}.json", commands)
            rows.append(row)
        print(name, len(rows), cpu_seconds(), flush=True)
    budget(LIMIT)
    digest = freeze(
        out / "summary.json", {"plan_sha256": registration, "rows": rows, "cpu_s": cpu_seconds()}
    )
    print(sum(r["decisions"] for r in rows), digest)


if __name__ == "__main__":
    tyro.cli(run)
