"""Check whether the R76 live ray rule preserves strict finishes outside Ice reverse."""

from __future__ import annotations

import time
from collections import Counter
from itertools import product
from pathlib import Path

import live_approach as ray
import panel_shift as shift
import torch
import tyro
import wall_response_replication as replication
from exposure_score import verify_reference
from ground_loss import RUNS
from novel_roads import freeze
from road_vote import cpu_seconds
from student_recovery_coverage import prefix
from student_state_rehearsal import read
from transfer_wall_response import LOG, ReplayLedger, strict

from kartsim_gym import KARTSIM_COMMIT
from kartsim_gym.manifest import file_sha256

R76 = RUNS / "live-approach-r76-retry"
REPORT = "a4e27a4d8024b9fd1032830ad4c22c17a42d865549318381d5ae630c150ee333"
MODELS = tuple(f"eight-{s}" for s in shift.SEEDS)
LIMIT = 660


def inputs():
    report = read(R76 / "summary.json", REPORT)
    plan = read(R76 / "plan.json", report["plan_sha256"])
    stock, actors, old, _ = ray.inputs()
    expected = {
        "pin": KARTSIM_COMMIT,
        "r75": ray.REPORT,
        "models": old["models"],
        "fields": list(ray.FIELDS),
        "speed_mps": ray.MIN_SPEED,
        "gap_seconds": ray.SECONDS,
        "consecutive": 2,
        "duration": ray.approach.DURATION,
        "reset": 999,
        "kart": 0,
    }
    if any(plan[k] != v for k, v in expected.items()) or (
        ray.MIN_SPEED,
        ray.SECONDS,
        ray.approach.DURATION,
    ) != (40, 1, 16):
        raise ValueError("R76 registration drift")
    result = ray.summarize(report["rows"])
    if any(report[k] != v for k, v in result.items()):
        raise ValueError("R76 score drift")
    _, spec, _ = replication.inputs()
    r66 = RUNS / "wall-response-replication-r66"
    if read(r66 / "plan.json", read(r66 / "summary.json", shift.R66)["plan_sha256"]) != spec:
        raise ValueError("R66 panel drift")
    panels = [list(spec["previous"]), list(spec["tracks"])]
    tracks = {**spec["previous"], **spec["tracks"]}
    if len(tracks) != 20 or ray.ice.TRACK in tracks or len(set(tracks.values())) != 20:
        raise ValueError("invalid retention panel")
    _, groups, _, _ = replication.r29.panel(RUNS / "fold-screen-a", RUNS / "fold-drive-a")
    endpoints = {
        (r["seed"], r["track"]): r
        for r in shift.ppo_rows(groups, set(tracks))
        if r["family"] == "eight"
    }
    refs = {}
    for seed in shift.SEEDS:
        folder = RUNS / f"r15-score/seed-{seed}"
        _, rows, _ = verify_reference(folder, seed, groups)
        for r in rows:
            t = r["track"]
            if r["model"] == "parent" and t in tracks:
                refs[f"eight-{seed}", t] = (r, endpoints[seed, t], folder)
    if set(refs) != set(product(MODELS, tracks)):
        raise ValueError("incomplete R15 controls")
    registration = {
        **expected,
        "r76": REPORT,
        "r15": shift.R15_SHA256,
        "r20": shift.R20,
        "r66": shift.R66,
        "models": {m: plan["models"][m] for m in MODELS},
        "panels": panels,
        "tracks": tracks,
        "cpu_limit": LIMIT,
        "gate": "Per seed require a changed, released Ray-only strict finish, no lost Live strict finish and no additional rescue events.",
    }
    return stock, registration, refs, {m: actors[m] for m in MODELS}


def check_control(row, tape, reference):
    old, endpoint, folder = reference
    if (
        any(
            row[k] != old[k]
            for k in ("track", "status", "outcome", "seconds", "progress_m", "decisions")
        )
        or strict(row) != endpoint["strict"]
    ):
        raise ValueError("R15 terminal or R20 strict mismatch")
    if old["outcome"] == "finished":
        saved = read(folder / f"{row['track']}-parent.json", old["verified_actions_sha256"])
        if tape != saved["actions"]:
            raise ValueError("R15 command drift")


def trial(ledger, out, name, track, policy, ref):
    live, history, tape, _ = ledger.drive(track, name, policy, "live")
    check_control(live, tape, ref)
    signals = [x[ray.COLUMNS].tolist() for _, x, _ in history[:-1]]
    expected = ray.first_signal(signals)
    actor = ray.RayDriver(policy)
    branch, packets, commands, _ = ledger.drive(track, name, actor, "ray")
    cut = actor.pulse.cut if actor.pulse is not None else None
    if actor.step != len(commands) or cut != expected:
        raise ValueError("first warning drift")
    proposals = [] if actor.pulse is None else actor.pulse.proposals
    changes = []
    if cut is not None:
        if prefix(history, cut) != prefix(packets, cut) or [
            t for t in live["events"] if t < 2 * cut
        ] != [t for t in branch["events"] if t < 2 * cut]:
            raise ValueError("different warning prefix")
        changes = ray.approach.check_pulse(commands, proposals, cut, "back")
        if changes:
            i = changes[0]
            if tape[:i] != commands[:i] or proposals[i - cut] != tape[i]:
                raise ValueError("first divergence drift")
    if not changes and (tape != commands or live != branch):
        raise ValueError("miss or no-op drift")
    return {
        "model": name,
        "track": track,
        "live": live,
        "ray": branch,
        "cut": cut,
        "proposals": proposals,
        "changes": changes,
        "trigger_m": None if cut is None else history[cut][2],
        "signals_sha256": freeze(out / f"{name}-{track}-signals.json", signals),
    }


def counts(rows):
    wins = []
    losses = []
    for r in rows:
        if strict(r["live"]) and not strict(r["ray"]):
            losses.append(r["track"])
        if (
            strict(r["ray"])
            and not strict(r["live"])
            and r["changes"]
            and r["cut"] is not None
            and r["ray"]["decisions"] > r["cut"] + ray.approach.DURATION
        ):
            wins.append(r["track"])
    rescues = [sum(len(r[arm]["events"]) for r in rows) for arm in ("live", "ray")]
    return {
        "gains": wins,
        "losses": losses,
        "rescues": rescues,
        "strict": [sum(strict(r[arm]) for r in rows) for arm in ("live", "ray")],
        "finished": [sum(r[arm]["outcome"] == "finished" for r in rows) for arm in ("live", "ray")],
        "miss": sum(r["cut"] is None for r in rows),
        "noop": sum(r["cut"] is not None and not r["changes"] for r in rows),
        "short": sum(
            r["cut"] is not None and r["ray"]["decisions"] <= r["cut"] + ray.approach.DURATION
            for r in rows
        ),
        "pass": bool(wins) and not losses and rescues[1] <= rescues[0],
    }


def summarize(rows, panels):
    tracks = [t for panel in panels for t in panel]
    if (
        len(panels) != 2
        or any(len(p) != 10 for p in panels)
        or len(set(tracks)) != 20
        or Counter((r["model"], r["track"]) for r in rows) != Counter(product(MODELS, tracks))
    ):
        raise ValueError("incomplete retention grid")
    scores = {}
    for name in MODELS:
        group = [r for r in rows if r["model"] == name]
        scores[name] = {
            **counts(group),
            "panels": [counts([r for r in group if r["track"] in p]) for p in panels],
        }
    return {"scores": scores, "pass": all(s["pass"] for s in scores.values())}


@torch.inference_mode()
def run(out: Path):
    torch.set_num_threads(1)
    start = time.monotonic()
    out = out.resolve()
    if out.parent != RUNS or not out.name.startswith("ray-retention-") or out.exists():
        raise ValueError("use a fresh runs/ray-retention-* directory")
    stock, plan, refs, actors = inputs()
    out.mkdir(exist_ok=False)
    digest = freeze(out / "plan.json", plan)
    ledger = ReplayLedger(out, plan["tracks"], stock, LIMIT)
    rows = [
        trial(ledger, out, m, t, actors[m], refs[m, t]) for m, t in product(MODELS, plan["tracks"])
    ]
    result = summarize(rows, plan["panels"])
    cpu = cpu_seconds()
    if ledger.races != 120 or cpu >= LIMIT:
        raise RuntimeError("incomplete study or CPU allowance exhausted")
    print(
        freeze(
            out / "summary.json",
            {
                "plan_sha256": digest,
                "counters_sha256": file_sha256(out / LOG),
                "rows": rows,
                **result,
                "cpu_s": cpu,
                "wall_s": time.monotonic() - start,
            },
        ),
        result["pass"],
    )


if __name__ == "__main__":
    tyro.cli(run)
