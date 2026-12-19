"""Offline wheel-contact pilot on one frozen development cell; never train or intervene."""

from __future__ import annotations

import io
import math
import shutil
import subprocess
from pathlib import Path
from statistics import median

import numpy as np
import tyro
from camera_sync import receive, validate
from novel_roads import freeze
from road_vote import cpu_seconds
from stall_trace import control

from kartsim_gym import KARTSIM_COMMIT, runtime
from kartsim_gym.manifest import file_sha256
from kartsim_gym.protocol import OUTCOMES

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
TICK_MS = 16
HORIZON_MS = 750
ARM = "sixteen"
SEED = 152


def intervals(ticks, outcome):
    """Index 0 is reset. A rescue is not evidence of either departure or landing."""
    events = []
    start = None
    supported = False
    for i, tick in enumerate(ticks):
        if tick["reset"]:
            if start is not None:
                # The pinned low-height reset runs before rail and stall resets.
                kind = "fall" if tick.get("resetY", 0) < -5 else "reset"
                events.append((start, i, kind))
            start = None
            supported = False
        elif tick["ground"]:
            if start is not None:
                events.append((start, i, "landed"))
            start = None
            supported = True
        elif supported:
            start = i
            supported = False
    if start is not None:
        kind = "fall" if outcome == "fell" else "censored"
        events.append((start, len(ticks), kind))
    return events


def lead(alerts, onset):
    """First eligible pre-action alert, in ms before the first unsupported tick."""
    return max(
        ((onset - i) * TICK_MS for i in alerts if 0 < (onset - i) * TICK_MS <= HORIZON_MS),
        default=None,
    )


def measure(ticks, flags, progress, outcome):
    # Observation d precedes ticks 2d+1 and 2d+2; never use the terminal observation.
    alerts = [2 * d for d, flag in enumerate(flags) if flag]
    supported = [i for i in alerts if ticks[i]["ground"] and not ticks[i]["reset"]]
    events = intervals(ticks, outcome)
    falls = [i for i, _, kind in events if kind == "fall"]
    landed = [i for i, _, kind in events if kind == "landed"]
    last = len(ticks) - 1
    resets = [i for i, t in enumerate(ticks) if t["reset"]]

    def before(indices, onset):
        previous = max((i for i in resets if i < onset), default=-1)
        return lead([i for i in indices if i > previous], onset)

    departures = [
        {
            "kind": kind,
            "tick": i,
            "duration_ms": (min(j, last) - i) * TICK_MS,
            "progress_m": progress[(i - 1) // 2],
            "lead_ms": before(supported, i),
            "any_lead_ms": lead(alerts, i),
            "first_after_ms": next(((k - i) * TICK_MS for k in alerts if i <= k < j), None),
            "height_change_m": ticks[min(j, last)].get("resetY", ticks[min(j, last)]["y"])
            - ticks[i - 1]["y"],
        }
        for i, j, kind in events
        if kind in ("reset", "fall")
    ]
    row = {
        "outcome": outcome,
        "decisions": len(flags),
        "rescues": len(resets),
        "reset_heights": [ticks[i].get("resetY") for i in resets],
        "departures": departures,
        "falls": len(falls),
        "landings": len(landed),
        "warned_landings": sum(before(supported, i) is not None for i in landed),
        "supported_alerts": len(supported),
        "first_loss_tick": events[0][0] if events else None,
        "first_loss_lead_ms": before(supported, events[0][0]) if events else None,
    }
    # Count decisions, not independent alarms. Exclude incomplete horizons and resets.
    evaluable = [
        i
        for i in supported
        if (last - i) * TICK_MS >= HORIZON_MS
        and not any(t["reset"] for t in ticks[i + 1 : i + 1 + HORIZON_MS // TICK_MS])
    ]
    row["scored_alerts"] = len(evaluable)
    # An unknown reset mechanism makes physical fall precision unidentifiable.
    if any(ticks[i].get("resetY", 0) >= -5 for i in resets) or len(resets) > len(falls):
        row["false_alerts"] = None
    else:
        row["false_alerts"] = sum(
            not any(lead([i], onset) is not None for onset in falls) for i in evaluable
        )
    if falls:
        row.update(
            loss_tick=falls[0],
            progress_m=progress[(falls[0] - 1) // 2],
            to_terminal_ms=(last - falls[0]) * TICK_MS,
            lead_ms=before(supported, falls[0]),
            any_lead_ms=lead(alerts, falls[0]),
            first_after_ms=next(d["first_after_ms"] for d in departures if d["kind"] == "fall"),
        )
    return row, supported


def matched_control(progress, alerts, target):
    """First crossing of the fall group's median pre-departure progress, never best-of-laps."""
    for d, p in enumerate(progress):
        if p >= target:
            if p - target > 5 or 2 * d * TICK_MS < HORIZON_MS:
                break
            return {"offset_m": p - target, "lead_ms": lead(alerts, 2 * d)}
    raise ValueError("no comparable first crossing within 5 m")


def terminal_proxy(records):
    """Exploratory endpoint: unsupported until the reset on the final decision."""
    events = []
    controls = []
    for record in records:
        row = record["row"]
        if row["outcome"] == "finished":
            controls.append(record)
        elif row["outcome"] == "fell" and row["departures"]:
            last = row["departures"][-1]
            end = last["tick"] + last["duration_ms"] // TICK_MS
            if last["kind"] == "reset" and end in (2 * row["decisions"] - 1, 2 * row["decisions"]):
                events.append(last)
    if not events:
        return None
    target = median(e["progress_m"] for e in events)
    return {
        "terminal_reset_leads_ms": [e["lead_ms"] for e in events],
        "target_m": target,
        "finish_crossings": [matched_control(r["progress"], r["alerts"], target) for r in controls],
    }


def check_control(row, packets, reference, folder):
    if any(reference[k] != v for k, v in row.items()) or len(packets) != row["decisions"] + 1:
        raise ValueError("original terminal control mismatch")
    if row["outcome"] == "finished":
        from scale_score import read

        path = folder / f"{row['track']}-{row['model']}.json"
        if file_sha256(path) != reference["verified_actions_sha256"] or read(path)["actions"] != [
            p[0] for p in packets[1:]
        ]:
            raise ValueError("archived actions mismatch")


def bundle(source, out):
    # Resolve imports in the prepared client, writing only to the new private run.
    helper = ROOT / "src/kartsim_gym/_js/kartsim-gym-ground.ts"
    entry = out / helper.name
    shutil.copyfile(helper, entry)
    for name in ("kartenv.ts", "kartrl.ts", "rail-config.ts"):
        (out / name).symlink_to((source.client / name).resolve(strict=True))
    js = entry.with_suffix(".mjs")
    source.run("node", "esbuild-bench.mjs", str(entry), str(js), cwd=source.client)
    return js


def replay(ws, helper, row, packets):
    from fall_warning import signal

    track = row["track"]
    cmd = ["node", str(helper), track, str(ws.track_info(track)["laps"])]
    ticks = []
    clock = None
    with subprocess.Popen(
        cmd, cwd=ws.client, env=ws.env(), text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE
    ) as proc:
        for step, (action, obs, progress) in enumerate(packets):
            state = receive(proc, action if step else None)
            done = step == row["decisions"]
            now = validate(state, obs, 1, step, clock, done)
            batch = state["ticks"]
            if (
                len(batch) != (0 if clock is None else (now - clock) // TICK_MS)
                or float(np.float32(state["progress"])) != progress
                or OUTCOMES[state["outcome"]] != (row["outcome"] if done else "running")
                or (
                    done and row["seconds"] is not None and state["raceMs"] / 1000 != row["seconds"]
                )
            ):
                raise ValueError(f"JS alignment failed at decision {step}")
            if step == 0:
                ticks.append(
                    {"ground": state["grounded"], "reset": False, "y": state["pose"]["position"][1]}
                )
            ticks.extend(batch)
            clock = now
    if proc.returncode or any(
        type(t["ground"]) is not bool or type(t["reset"]) is not bool or not math.isfinite(t["y"])
        for t in ticks
    ):
        raise ValueError("invalid JS wheel trace")
    flags = [signal(p[1]) for p in packets[:-1]]
    progress = [p[2] for p in packets]
    row, alerts = measure(ticks, flags, progress, row["outcome"])
    return row, alerts, progress


def summarize(records):
    rows = [r["row"] for r in records]
    targets = [r["progress_m"] for r in rows if r["outcome"] == "fell" and r["falls"]]
    target = median(targets) if targets else None
    return {
        "rows": rows,
        "target_m": target,
        "matched": [
            matched_control(r["progress"], r["alerts"], target)
            for r in records
            if target is not None and r["row"]["outcome"] == "finished" and not r["row"]["rescues"]
        ],
        "exploratory": terminal_proxy(records),
        "cpu_seconds": cpu_seconds(),
    }


def run(out: Path, aligned: Path | None = None):
    import torch
    from fall_warning import REFERENCES, load_grid
    from hard_draws import DRAWS, select
    from scale_score import audit, panel, read

    from kartsim_gym.baselines.ppo import Policy

    out = out.resolve()
    if out.parent != RUNS or not out.name.startswith("ground-loss"):
        raise ValueError("use a new runs/ground-loss* directory")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    reference = RUNS / "r15-hard"
    ws, groups, roads, hashes = panel(RUNS / "fold-screen-a", RUNS / "fold-drive-a")
    seed, weights, actors = audit(RUNS / "r15-scale-b/out/seed-152", hashes)
    tracks = [r["track"] for r in select(groups, roads)]
    grid = load_grid(reference, seed, tracks)
    plan = read(reference / "plan.json")
    if (
        seed != SEED
        or not KARTSIM_COMMIT.startswith("6c631c8")
        or plan
        != {
            "pin": KARTSIM_COMMIT,
            "training_seed": SEED,
            "weights": weights,
            "directions": tracks,
            "action_seeds": list(DRAWS),
        }
    ):
        raise ValueError("unexpected hard-draw registration")
    # The sole direction with archived finishes in this frozen arm.
    (track,) = {t for (a, t, _), r in grid.items() if a == ARM and r["outcome"] == "finished"}
    records = []
    if aligned is not None:
        # Recount a completed pilot, not a substitute for JS replay or alignment.
        aligned = aligned.resolve()
        if aligned.parent != RUNS or not aligned.name.startswith("ground-loss"):
            raise ValueError("expected local aligned pilot")
        prior = read(aligned / "plan.json")
        original = read(aligned / "summary.json")["rows"]
        if (
            prior["pin"] != KARTSIM_COMMIT
            or prior["reference"] != REFERENCES[seed]
            or prior["track"] != track
            or prior["weights"] != weights[ARM]
            or prior["horizon_ms"] != HORIZON_MS
            or prior["draws"] != list(DRAWS)
        ):
            raise ValueError("unexpected aligned pilot")
        for draw, saved in zip(DRAWS, original, strict=True):
            record = read(aligned / f"draw-{draw}.json")
            row = record["row"]
            expected = grid[ARM, track, draw]
            if (
                saved != {"draw": draw, **row}
                or row["outcome"] != expected["outcome"]
                or row["decisions"] != expected["decisions"]
                or len(record["progress"]) != row["decisions"] + 1
                or record["progress"][-1] != expected["progress_m"]
                or len(record["alerts"]) != row["supported_alerts"]
            ):
                raise ValueError("inconsistent archived draw")
            if any(y >= -5 for y in row["reset_heights"]) or row["rescues"] > row["falls"]:
                row["false_alerts"] = None
            row["draw"] = draw
            records.append(record)
        out.mkdir(exist_ok=False)
        freeze(out / "summary.json", {**summarize(records), "recount_only": True})
        return
    source = runtime.workspace(auto_setup=False, allow_node_download=False)
    net = Policy()
    net.load_state_dict(torch.load(io.BytesIO(actors[ARM]), weights_only=True, map_location="cpu"))
    act = net.eval().as_policy(False)
    out.mkdir(exist_ok=False)
    helper = bundle(source, out)
    # KartEnv resolves the stock profile relative to import.meta.url, not cwd.
    (out / "kart-profiles.json").symlink_to(ws.client / "kart-profiles.json")
    freeze(
        out / "plan.json",
        {
            "pin": KARTSIM_COMMIT,
            "seed": seed,
            "weights": weights[ARM],
            "track": track,
            "draws": DRAWS,
            "reference": REFERENCES[seed],
            "helper": file_sha256(helper),
            "horizon_ms": HORIZON_MS,
            "match": "first crossing of median fall approach, <=5m",
            "cpu_cap_s": 180,
            "gate": "pilot only; cross-seed actionability untested",
        },
    )
    for draw in DRAWS:
        # The shared control also stops at 75 CPU seconds, before the next draw.
        torch.manual_seed(draw)
        row, packets = control(ws, track, f"{ARM}-{draw}", act)
        check_control(row, packets, grid[ARM, track, draw], reference)
        measured, alerts, progress = replay(ws, helper, row, packets)
        record = {"row": measured, "progress": progress, "alerts": alerts}
        freeze(out / f"draw-{draw}.json", record)
        measured["draw"] = draw
        records.append(record)
    if cpu_seconds() >= 180:
        raise RuntimeError("CPU budget exhausted")
    freeze(out / "summary.json", summarize(records))
    print("Aligned decisions", sum(r["row"]["decisions"] for r in records), "CPU s", cpu_seconds())


if __name__ == "__main__":
    tyro.cli(run)
