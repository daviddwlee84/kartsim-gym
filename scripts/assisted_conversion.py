"""Search for strict demonstrations using an oracle clock from assisted finishes."""

from __future__ import annotations

import time
from collections import Counter
from pathlib import Path

import ice_approach as approach
import ice_stall_trace as ice
import third_teacher_value as teachers
import torch
import tyro
from ground_loss import RUNS
from novel_roads import freeze
from road_vote import cpu_seconds
from student_recovery_coverage import prefix
from student_state_rehearsal import read
from transfer_wall_response import LOG, ReplayLedger, strict

from kartsim_gym import KARTSIM_COMMIT
from kartsim_gym.manifest import file_sha256

ARMS = ("neutral", "back")
LEAD = 96
LIMIT = 420


def select(rows):
    covered = {r["track"] for r in rows if r["strict"]}
    return sorted(
        (f"{r['family']}-{r['seed']}", r["track"])
        for r in rows
        if r["finished"] and r["track"] not in covered
    )


def inputs():
    rows, _, _, _ = teachers.inputs()
    pairs = select(rows)
    roads = {t for _, t in pairs}
    if len(pairs) != 10 or len(roads) != 5 or approach.DURATION != 16:
        raise ValueError("assisted panel drift")
    ws, _, _, actors, _, spec = ice.inputs()
    coverage = teachers.coverage
    shift = coverage.shift
    _, _, catalog, _ = ice.replication.r29.panel(RUNS / "fold-screen-a", RUNS / "fold-drive-a")
    tracks = {r["track"]: r["track_sha256"] for r in catalog if r["track"] in roads}
    if set(tracks) != roads or any(
        file_sha256(ws.track_file(t)) != sha for t, sha in tracks.items()
    ):
        raise ValueError("road mismatch")
    refs = references(pairs)
    if any(r["rescues"] <= 0 for r in refs.values()):
        raise ValueError("missing assisted reference")
    plan = {
        "pin": KARTSIM_COMMIT,
        "r69": teachers.REPORT,
        "r20": shift.R20,
        "r68": coverage.R68,
        "tracks": tracks,
        "pairs": pairs,
        "models": {m: spec["models"][m] for m, _ in pairs},
        "arms": ["live", *ARMS],
        "lead": LEAD,
        "duration": approach.DURATION,
        "kart": 0,
        "reset": 999,
        "cpu_limit": LIMIT,
        "gate": "Same changed, released arm must convert at least two different assisted-only directions to strict finishes. First rescue timing is an oracle.",
    }
    return ws, actors, plan, refs


def references(pairs):
    coverage = teachers.coverage
    shift = coverage.shift
    refs = {}
    for r in read(coverage.ROOT / "summary.json", coverage.R68)["rows"]:
        key = ("student-" + r["model"].split("-")[1], r["track"])
        if key in pairs:
            refs[key] = {**r, "rescues": len(r["events"])}
    root = RUNS / "rescue-coverage-r20-recount"
    ledger = read(root / "summary.json", shift.R20)
    for seed in shift.SEEDS:
        entries = read(root / f"seed-{seed}.json", ledger["ledger_sha256"][str(seed)])["rows"]
        for r in entries:
            key = (f"{shift.ARMS[r['model']]}-{seed}", r["track"])
            if key in pairs:
                path = RUNS / f"r15-score/seed-{seed}/{r['track']}-{r['model']}.json"
                refs[key] = {**r, "actions": read(path, r["verified_actions_sha256"])["actions"]}
    if set(refs) != set(pairs):
        raise ValueError("missing finish reference")
    return refs


def check_control(row, tape, ref, *, assisted=True):
    if (
        any(
            row[k] != ref[k]
            for k in ("track", "outcome", "decisions", "seconds", "progress_m", "status")
        )
        or row["outcome"] != "finished"
        or bool(row["events"]) != assisted
        or len(row["events"]) != ref["rescues"]
    ):
        raise ValueError("assisted control mismatch")
    if "actions" in ref:
        if tape != ref["actions"]:
            raise ValueError("PPO action drift")
    elif row["events"] != ref["events"] or row["tape_sha256"] != ref["tape_sha256"]:
        raise ValueError("Student replay drift")


def cut_at(events):
    return max(0, events[0] // 2 - LEAD)


def trial(ledger, model, track, policy, ref, *, shifts=None):
    live, history, tape, _ = ledger.drive(track, model, policy, "live")
    check_control(live, tape, ref)
    cut = cut_at(live["events"])
    digest = prefix(history, cut)
    item = {"model": model, "track": track, "cut": cut, "prefix": digest, "live": live}
    schedule = shifts if shifts is not None else {arm: (arm, 0) for arm in ARMS}
    for label, (arm, offset) in schedule.items():
        start = cut + offset
        actor = approach.Approach(policy, start, arm)
        run, packets, commands, _ = ledger.drive(track, model, actor, label)
        if prefix(packets, start) != prefix(history, start) or any(
            t < 2 * start for t in run["events"]
        ):
            raise ValueError("different pre-intervention history")
        edits = approach.check_pulse(commands, actor.proposals, start, arm)
        if edits:
            i = edits[0]
            if commands[:i] != tape[:i] or actor.proposals[i - start] != tape[i]:
                raise ValueError("first change mismatch")
        elif commands != tape or run != live:
            raise ValueError("no-op drift")
        item[label] = {**run, "changes": edits, "proposals": actor.proposals}
    return item


def summarize(rows, pairs):
    if (
        not pairs
        or len(set(pairs)) != len(pairs)
        or [(r["model"], r["track"]) for r in rows] != pairs
    ):
        raise ValueError("invalid paired grid")
    if any(
        r["live"]["outcome"] != "finished"
        or not r["live"]["events"]
        or cut_at(r["live"]["events"]) != r["cut"]
        for r in rows
    ):
        raise ValueError("invalid rescue clock")
    scores = {}
    for arm in ARMS:
        wins = []
        short = 0
        for r in rows:
            run = r[arm]
            released = run["decisions"] > r["cut"] + approach.DURATION
            short += int(not released)
            if run["changes"] and released and strict(run):
                wins.append([r["model"], r["track"]])
        directions = sorted({t for _, t in wins})
        scores[arm] = {
            "wins": wins,
            "directions": directions,
            "pass": len(directions) >= 2,
            "short": short,
            "noop": sum(not r[arm]["changes"] for r in rows),
            "edits": sum(len(r[arm]["changes"]) for r in rows),
            "rescues": sum(len(r[arm]["events"]) for r in rows),
            "outcomes": dict(Counter(r[arm]["outcome"] for r in rows)),
        }
    return {"scores": scores, "pass": any(s["pass"] for s in scores.values())}


@torch.inference_mode()
def run(out: Path):
    torch.set_num_threads(1)
    start = time.monotonic()
    out = out.resolve()
    if out.parent != RUNS or not out.name.startswith("assisted-conversion-") or out.exists():
        raise ValueError("use a fresh runs/assisted-conversion-* directory")
    ws, actors, plan, refs = inputs()
    out.mkdir(exist_ok=False)
    digest = freeze(out / "plan.json", plan)
    ledger = ReplayLedger(out, plan["tracks"], ws, LIMIT)
    rows = [trial(ledger, m, t, actors[m], refs[m, t]) for m, t in plan["pairs"]]
    result = summarize(rows, plan["pairs"])
    cpu = cpu_seconds()
    if cpu >= LIMIT or ledger.races != 30:
        raise RuntimeError("incomplete panel or CPU allowance exhausted")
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
