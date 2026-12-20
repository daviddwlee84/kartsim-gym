"""Paired live steering pulses after the first verified R27 Desert rescue."""

from __future__ import annotations

import io
import json
import tempfile
from pathlib import Path

import torch
import tyro
from desert_resets import MODELS, RUNS, TRACK
from direction_gap import SERVER
from fresh_score import policy
from novel_roads import freeze
from pace_grid import checked
from recovery_rescues import check_counter
from road_vote import cpu_seconds
from stall_trace import budget, control
from verified_teachers import replay

from kartsim_gym import KARTSIM_COMMIT, actions, evaluate, runtime
from kartsim_gym.build import Workspace

R27 = RUNS / "desert-resets-r27"
REPORT = "59aaef94b8821880890b8fc56318a1faaf67bd181da38ad46dddce131fe687d1"
WIDTH = 8
SIDES = ("left", "right")
TARGET = 2850.0
LIMIT = 190


def check_original(original, row, ticks, progress):
    if row != {k: v for k, v in original.items() if k not in ("events", "terminal")}:
        raise ValueError("R27 terminal mismatch")
    for tick, event in zip(ticks, original["events"], strict=True):
        d = (tick + 1) // 2
        if (
            tick != event["tick"]
            or d != event["decision"]
            or progress[d - 1] != event["before_decision_m"]
            or progress[d] != event["after_decision_m"]
            or event["cause"] != "reset_surface"
        ):
            raise ValueError("R27 rescue mismatch")


def pulse(act, side, offset, requested):
    """Offset counts completed decisions. Keep all other live heads, even during the pulse."""
    steer = actions.STEER.index(side)
    count = 0

    def drive(obs):
        nonlocal count
        choice = act(obs)
        if offset <= count < offset + WIDTH:
            requested.append(int(choice[0, 0]))
            choice = choice.copy()
            choice[0, 0] = steer
        count += 1
        return choice

    return drive


def check_pair(base, trial, side, requested):
    original, first_ticks, before = base
    row, ticks, after = trial
    offset = (first_ticks[0] + 1) // 2
    if [t for t in ticks if t <= 2 * offset] != first_ticks[:1]:
        raise ValueError("first rescue drift")
    if len(requested) != WIDTH or len(after) <= offset + WIDTH:
        raise ValueError("incomplete pulse")
    for i in range(offset + 1):
        a, obs, p = before[i]
        b, other, q = after[i]
        if a != b or p != q or obs.tobytes() != other.tobytes():
            raise ValueError("prefix drift")
    steer = actions.STEER.index(side)
    if any(actions.decode(after[offset + j][0])[0] != steer for j in range(1, WIDTH + 1)):
        raise ValueError("pulse not applied")
    changed = sum(s != steer for s in requested)
    diverged = len(before) != len(after) or any(
        x[1].tobytes() != y[1].tobytes() or x[2] != y[2] for x, y in zip(before, after, strict=True)
    )
    if not changed and (diverged or row != original or ticks != first_ticks):
        raise ValueError("no-op drift")
    return {"live_steering": requested, "changed": changed, "trace_changed": diverged}


def measure(ticks, progress):
    """Use decision boundaries after rescue one; exclude the decision containing rescue two."""
    start = (ticks[0] + 1) // 2
    second = ticks[1] if len(ticks) > 1 else None
    stop = (second + 1) // 2 if second is not None else len(progress)
    peak = max(progress[start:stop])
    return {
        "rescue_ticks": ticks,
        "second_tick": second,
        "peak_before_second_m": peak,
        "past_before_second": peak >= TARGET,
        "past_ever": max(progress[start:]) >= TARGET,
    }


def workspace(source, out, files, *, stock=False):
    archive = Workspace(source.upstream, R27 / "workspace", source.node_bin)
    ws = Workspace(source.upstream, out / ("stock" if stock else "counter"), source.node_bin)
    ws.client.mkdir(parents=True)
    ws.site.symlink_to(archive.site.resolve(strict=True))
    for filename, digest in files.items():
        path = archive.client / filename
        if stock and filename == "env-server.mjs":
            path = source.client / filename
            digest = SERVER
        (ws.client / filename).write_bytes(checked(path, digest))
    return ws


@torch.inference_mode()
def run(out: Path):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    out = out.resolve()
    if out.parent != RUNS or not out.name.startswith("desert-reentry"):
        raise ValueError("use a fresh runs/desert-reentry* directory")
    report = json.loads(checked(R27 / "summary.json", REPORT))
    plan = json.loads(checked(R27 / "plan.json", report["plan_sha256"]))
    source = runtime.workspace(auto_setup=False, allow_node_download=False)
    if (
        not source.upstream.commit == plan["pin"] == KARTSIM_COMMIT
        or plan["track"] != TRACK
        or plan["kart"] != 0
        or plan["seed"] != evaluate.EVAL_SEED
        or [r["model"] for r in report["rows"]] != list(MODELS)
        or report["causes"] != {"reset_surface": 18}
    ):
        raise ValueError("R27 registration mismatch")
    actors = {m: policy(io.BytesIO(checked(p, plan["teachers"][m]))) for m, p in MODELS.items()}
    out.mkdir(exist_ok=False)
    tempfile.tempdir = str(out)
    ws = workspace(source, out, plan["files"])
    stock = workspace(source, out, plan["files"], stock=True)
    registration = freeze(
        out / "plan.json",
        {
            "reference": REPORT,
            "parent_plan": report["plan_sha256"],
            "stock": SERVER,
            "actors": plan["teachers"],
            "arms": ["original", *SIDES],
            "offsets": {r["model"]: r["events"][0]["decision"] for r in report["rows"]},
            "width": WIDTH,
            "target_m": TARGET,
            "rule": "live steer only after first reset; peak before second and ever; replay finishes",
            "cpu_limit": LIMIT,
        },
    )
    rows = []
    controls = {}

    def drive(name, act):
        row, packets = control(ws, TRACK, name, act, start_limit=LIMIT - 20)
        logs = (ws.client / "counts.jsonl").read_text().splitlines()
        if len(logs) != len(rows) + 1:
            raise ValueError("missing or repeated counter log")
        ticks = [i + 1 for i in check_counter(json.loads(logs[-1]), 0, row["decisions"])]
        row["rescues"] = len(ticks)
        return row, ticks, packets

    # Block both external arms until all six complete original races have matched.
    for original in report["rows"]:
        name = original["model"]
        row, ticks, packets = controls[name] = drive(name, actors[name])
        progress = [p[2] for p in packets]
        check_original(original, row, ticks, progress)
        rows.append({**row, "arm": "original", **measure(ticks, progress)})
    print("controls matched", len(controls), cpu_seconds(), flush=True)
    for name, base in controls.items():
        offset = (base[1][0] + 1) // 2
        for side in SIDES:
            requested = []
            trial = drive(name, pulse(actors[name], side, offset, requested))
            effect = check_pair(base, trial, side, requested)
            row, ticks, packets = trial
            result = {**row, "arm": side, **effect, **measure(ticks, [p[2] for p in packets])}
            if row["outcome"] == "finished":
                budget(LIMIT - 20)
                commands = [p[0] for p in packets[1:]]
                replay(stock, TRACK, commands, row)
                result["verified_actions_sha256"] = freeze(out / f"{name}-{side}.json", commands)
            rows.append(result)
        print(name, len(rows), cpu_seconds(), flush=True)
    budget(LIMIT)
    digest = freeze(
        out / "summary.json", {"plan_sha256": registration, "rows": rows, "cpu_s": cpu_seconds()}
    )
    print(sum(row["decisions"] for row in rows), digest)


if __name__ == "__main__":
    tyro.cli(run)
