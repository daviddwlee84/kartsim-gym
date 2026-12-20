"""Test an acceleration-only pulse on the approach to the Ice reverse bottleneck."""

from __future__ import annotations

import math
import time
from collections import Counter
from itertools import product
from pathlib import Path

import ice_stall_escape as escape
import ice_stall_trace as ice
import torch
import tyro
from ground_loss import RUNS
from novel_roads import freeze
from road_vote import cpu_seconds
from student_recovery_coverage import prefix
from student_state_rehearsal import read
from transfer_wall_response import LOG, ReplayLedger, strict

from kartsim_gym import KARTSIM_COMMIT, actions
from kartsim_gym.manifest import file_sha256

R73 = RUNS / "ice-stall-escape-r73"
REPORT = "041a4cb21542c93a8cee9635a72d192c0f8371b38739a89212d054296f8ba9ba"
START_M = 140.0
CLEAR_M = 224.0
DURATION = 16
WINDOW = (97, 112)
ACCEL = {"neutral": 0, "forward": 1, "back": 2}
ARMS = ("live", *ACCEL)
LIMIT = 240


def crossing(progress, start_m=START_M):
    # Only a pre-action observation can start a pulse.
    return next((i for i, p in enumerate(progress[:-1]) if p >= start_m), None)


class Approach:
    def __init__(self, policy, cut, arm):
        self.policy = policy
        self.cut = cut
        self.accel = ACCEL[arm]
        self.step = 0
        self.proposals = []

    def __call__(self, obs):
        i = self.step
        self.step += 1
        choice = self.policy(obs)
        if self.cut <= i < self.cut + DURATION:
            self.proposals.append(int(actions.encode(choice)[0]))
            choice = choice.copy()
            choice[0, 1] = self.accel
        return choice


def check_pulse(tape, proposals, cut, arm):
    applied = tape[cut : cut + DURATION]
    if len(proposals) != len(applied):
        raise ValueError("missing live proposal")
    changed = []
    for i, (a, b) in enumerate(zip(proposals, applied, strict=True), cut):
        steer, _, drift, boost, exceed = actions.decode(a)
        if actions.decode(b) != (steer, ACCEL[arm], drift, boost, exceed):
            raise ValueError("non-acceleration intervention or wrong accel")
        if a != b:
            changed.append(i)
    return changed


def measure(progress, events, cut, *, start_m=START_M, clock=None):
    if (
        cut is None
        or crossing(progress, start_m) != cut
        or not all(math.isfinite(x) for x in progress)
    ):
        raise ValueError("unexpected approach cut or progress")
    # A timing comparison uses the unmodified driver's clock, not a later branch crossing.
    if clock is None:
        clock = cut
    if clock < 0 or cut + DURATION > clock + WINDOW[0]:
        raise ValueError("invalid scoring clock")
    end = clock + WINDOW[1]
    short = len(progress) <= end
    minimum = None if short else min(progress[clock + WINDOW[0] : end + 1])
    through = sum(t < 2 * min(end, len(progress) - 1) for t in events)
    return {
        "short": short,
        "minimum_m": minimum,
        "rescues_before": sum(t < 2 * cut for t in events),
        "rescues_through": through,
        "clear": minimum is not None and minimum >= CLEAR_M and through == 0,
    }


def summarize(rows):
    if [(r["model"], r["arm"]) for r in rows] != list(product(ice.NAMES, ARMS)):
        raise ValueError("incomplete approach grid")
    live = {r["model"]: r for r in rows if r["arm"] == "live"}
    scores = {}
    for arm in ACCEL:
        group = [r for r in rows if r["arm"] == arm]
        gains, losses = [], []
        for row in group:
            name = row["model"]
            base = live[name]
            if any(row[k] != base[k] for k in ("cut", "prefix", "rescues_before")):
                raise ValueError("unmatched approach prefix")
            if row["changes"] and row["clear"] and not base["clear"]:
                gains.append(name)
            if base["clear"] and not row["clear"]:
                losses.append(name)
        by_family = Counter(n.partition("-")[0] for n in gains)
        scores[arm] = {
            "gains": gains,
            "losses": losses,
            "noops": sum(not r["changes"] for r in group),
            "short": sum(r["short"] for r in group),
            "assisted": sum(r["rescues_through"] > 0 for r in group),
            "strict_finishes": [r["model"] for r in group if strict(r)],
            "pass": not losses and all(by_family[f] >= 2 for f in ice.clusters.shift.FAMILIES),
        }
    return {"scores": scores, "pass": any(s["pass"] for s in scores.values())}


def inputs():
    stock, actors, _, registration, histories, _ = escape.inputs()
    report = read(R73 / "summary.json", REPORT)
    plan = read(R73 / "plan.json", report["plan_sha256"])
    if (
        plan["pin"] != KARTSIM_COMMIT
        or plan["models"] != registration["models"]
        or plan["r72"] != escape.REPORT
    ):
        raise ValueError("R73 lineage drift")
    controls = {r["model"]: r for r in report["rows"] if r["arm"] == "live"}
    cuts = {}
    for name in ice.NAMES:
        progress = [p["progress_m"] for p in histories[name]]
        cut = crossing(progress)
        if cut is None or cut + WINDOW[1] >= len(progress) or cut >= controls[name]["cut"]:
            raise ValueError("missing approach or incomplete reference window")
        cuts[name] = cut
    return stock, actors, registration, histories, controls, cuts


@torch.inference_mode()
def run(out: Path):
    torch.set_num_threads(1)
    start = time.monotonic()
    out = out.resolve()
    if out.parent != RUNS or not out.name.startswith("ice-approach-") or out.exists():
        raise ValueError("use a fresh runs/ice-approach-* directory")
    stock, actors, registration, histories, controls, cuts = inputs()
    out.mkdir(exist_ok=False)
    tracks = {ice.TRACK: registration["track_sha256"]}
    plan = freeze(
        out / "plan.json",
        {
            "pin": KARTSIM_COMMIT,
            "r73": REPORT,
            "models": registration["models"],
            "tracks": tracks,
            "reset": 999,
            "kart": 0,
            "cuts": cuts,
            "start_m": START_M,
            "duration": DURATION,
            "accel": ACCEL,
            "window": WINDOW,
            "clear_m": CLEAR_M,
            "cpu_limit": LIMIT,
            "gate": "One fixed accel choice must gain unassisted clearance for two seeds per family without losses. Full finishes are separate.",
        },
    )
    ledger = ReplayLedger(out, tracks, stock, LIMIT)
    rows = []
    for name in ice.NAMES:
        cut = cuts[name]
        original = histories[name]
        tape = [p["action"] for p in original[1:]]
        ref = controls[name]
        baseline = None
        for arm in ARMS:
            policy = actors[name]
            actor = policy if arm == "live" else Approach(policy, cut, arm)
            row, packets, commands, _ = ledger.drive(ice.TRACK, name, actor, arm)
            progress = [p for _, _, p in packets]
            digest = prefix(packets, cut)
            proposals = []
            changes = []
            if arm == "live":
                if (
                    commands != tape
                    or progress != [p["progress_m"] for p in original]
                    or any(
                        row[k] != ref[k]
                        for k in ("outcome", "decisions", "events", "seconds", "tape_sha256")
                    )
                ):
                    raise ValueError("control drift")
                baseline = digest
            else:
                if digest != baseline or [t for t in row["events"] if t < 2 * cut] != [
                    t for t in ref["events"] if t < 2 * cut
                ]:
                    raise ValueError("approach history drift")
                proposals = actor.proposals
                changes = check_pulse(commands, proposals, cut, arm)
                if changes:
                    first = changes[0]
                    if commands[:first] != tape[:first] or proposals[first - cut] != tape[first]:
                        raise ValueError("first divergence drift")
                elif commands != tape or row["events"] != ref["events"]:
                    raise ValueError("no-op drift")
            row.update(
                arm=arm,
                cut=cut,
                prefix=digest,
                proposals=proposals,
                changes=changes,
                progress_sha256=freeze(out / f"{name}-{arm}-progress.json", progress),
                **measure(progress, row["events"], cut),
            )
            rows.append(row)
    result = summarize(rows)
    cpu = cpu_seconds()
    if ledger.races != 36 or cpu >= LIMIT:
        raise RuntimeError("incomplete run or CPU limit")
    print(
        freeze(
            out / "summary.json",
            {
                "plan_sha256": plan,
                "counters_sha256": file_sha256(out / LOG),
                "rows": rows,
                **result,
                "cpu_s": cpu,
                "wall_s": time.monotonic() - start,
            },
        ),
        result,
    )


if __name__ == "__main__":
    tyro.cli(run)
