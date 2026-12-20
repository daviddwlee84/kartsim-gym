"""Replace the fixed approach distance with a single live center-ray warning."""

from __future__ import annotations

import math
import time
from collections import Counter
from itertools import product
from pathlib import Path

import ice_approach as approach
import ice_approach_timing as timing
import ice_stall_trace as ice
import torch
import tyro
from ground_loss import RUNS
from novel_roads import freeze
from road_vote import cpu_seconds
from student_recovery_coverage import prefix
from student_state_rehearsal import read
from transfer_wall_response import LOG, ReplayLedger, strict

from kartsim_gym import KARTSIM_COMMIT, observation
from kartsim_gym.manifest import file_sha256

R75 = RUNS / "ice-approach-timing-r75"
REPORT = "60dc588b63e1dfd82a387dfadea83d4a0e133fa5ebc84f8c2e5bf95ae8bc3c4f"
ARMS = ("live", "back", "ray")
FIELDS = ("forward_speed", "ray+0_distance", "ray+0_drop", "airborne", "wall_contact")
COLUMNS = [observation.index(k) for k in FIELDS]
MIN_SPEED = 40.0
SECONDS = 1.0
LIMIT = 240


def signal(values):
    speed, gap, drop, airborne, wall = values
    if (
        not math.isfinite(speed)
        or not 0 <= gap <= 1
        # Height above ground combined with a jump hint, not a binary contact bit.
        or not 0 <= airborne <= 1
        or any(x not in (0, 1) for x in (drop, wall))
    ):
        raise ValueError("invalid ray observation")
    speed_mps = float(speed) * 60
    return (
        not (drop or airborne or wall)
        and speed_mps >= MIN_SPEED
        and 0 < gap < 1
        and float(gap) * 80 <= speed_mps * SECONDS
    )


def first_signal(samples):
    flags = [signal(x) for x in samples]
    return next((i for i in range(1, len(flags)) if flags[i - 1] and flags[i]), None)


class RayDriver:
    """No track, cut, reference tape or scoring clock enters the trigger."""

    def __init__(self, policy):
        self.policy = policy
        self.previous = False
        self.step = 0
        self.pulse = None

    def __call__(self, obs):
        if self.pulse is None:
            near = signal(obs[0, COLUMNS])
            if self.previous and near:
                self.pulse = approach.Approach(self.policy, self.step, "back")
                self.pulse.step = self.step
            self.previous = near
        self.step += 1
        return self.policy(obs) if self.pulse is None else self.pulse(obs)


def measure(progress, events, clock, cut):
    if clock < 0 or not progress or not all(math.isfinite(x) for x in progress):
        raise ValueError("invalid scoring history")
    begin, end = (clock + i for i in approach.WINDOW)
    short = len(progress) <= end
    minimum = None if short else min(progress[begin : end + 1])
    through = sum(t < 2 * min(end, len(progress) - 1) for t in events)
    return {
        "minimum_m": minimum,
        "short": short,
        "rescues_through": through,
        "late": cut is not None and cut + approach.DURATION > begin,
        "clear": minimum is not None and minimum >= approach.CLEAR_M and not through,
    }


def inputs():
    stock, actors, old, refs, cuts = timing.inputs()
    previous = read(R75 / "summary.json", REPORT)
    plan = read(R75 / "plan.json", previous["plan_sha256"])
    if (
        plan["pin"] != KARTSIM_COMMIT
        or plan["r74"] != timing.REPORT
        or plan["cuts"] != cuts
        or plan["clock"] != "live-140"
        or plan["models"] != old["models"]
        or plan["tracks"] != old["tracks"]
        or plan["window"] != list(approach.WINDOW)
        or plan["duration"] != approach.DURATION
        or plan["clear_m"] != approach.CLEAR_M
    ):
        raise ValueError("R75 lineage drift")
    result = timing.summarize(previous["rows"])
    if any(previous[k] != v for k, v in result.items()):
        raise ValueError("R75 score drift")
    for r in previous["rows"]:
        if (
            r["arm"] in ("live", "back")
            and {k: v for k, v in r.items() if k not in ("clock", "prefixes")}
            != refs[r["model"], r["arm"]]
        ):
            raise ValueError("R75 control drift")
    return stock, actors, old, refs


def trial(ledger, out, name, policy, refs, clock):
    rows = []
    ray = RayDriver(policy)
    base = None
    for arm in ARMS:
        fixed = approach.Approach(policy, clock, "back") if arm == "back" else None
        actor = ray if arm == "ray" else fixed if fixed is not None else policy
        row, packets, tape, _ = ledger.drive(ice.TRACK, name, actor, arm)
        progress = [p for _, _, p in packets]
        pulse = ray.pulse if arm == "ray" else fixed
        cut = pulse.cut if pulse is not None else None
        proposals = pulse.proposals if pulse is not None else []
        changes = [] if cut is None else approach.check_pulse(tape, proposals, cut, "back")
        row.update(
            arm=arm,
            clock=clock,
            cut=cut,
            proposals=proposals,
            changes=changes,
            progress_sha256=freeze(out / f"{name}-{arm}-progress.json", progress),
            **measure(progress, row["events"], clock, cut),
        )
        if arm in ("live", "back"):
            reference = refs[name, arm]
            compared = {
                **row,
                "cut": clock,
                "prefix": prefix(packets, clock),
                "rescues_before": sum(t < 2 * clock for t in row["events"]),
            }
            if any(compared[k] != v for k, v in reference.items()):
                raise ValueError("historical control mismatch")
        if arm == "live":
            samples = [x[COLUMNS].tolist() for _, x, _ in packets[:-1]]
            row["signals_sha256"] = freeze(out / f"{name}-signals.json", samples)
            row["expected_trigger"] = first_signal(samples)
            base = (packets, tape, row)
        else:
            if base is None:
                raise ValueError("missing Live control")
            history, original, live = base
            if arm == "ray" and (ray.step != len(tape) or cut != live["expected_trigger"]):
                raise ValueError("trigger drift")
            if cut is not None:
                row["prefix"] = prefix(packets, cut)
                if row["prefix"] != prefix(history, cut) or [
                    t for t in row["events"] if t < 2 * cut
                ] != [t for t in live["events"] if t < 2 * cut]:
                    raise ValueError("approach prefix drift")
                row["trigger_m"] = progress[cut]
            if changes:
                first = changes[0]
                if tape[:first] != original[:first] or proposals[first - cut] != original[first]:
                    raise ValueError("first divergence drift")
            elif tape != original or row["events"] != live["events"]:
                raise ValueError("no-op or missed trigger drift")
        rows.append(row)
    return rows


def summarize(rows):
    if [(r["model"], r["arm"]) for r in rows] != list(product(ice.NAMES, ARMS)):
        raise ValueError("incomplete live approach grid")
    data = {(r["model"], r["arm"]): r for r in rows}
    gains, losses = [], []
    for name in ice.NAMES:
        live, back, ray = [data[name, a] for a in ARMS]
        if (
            len({r["clock"] for r in (live, back, ray)}) != 1
            or ray["cut"] != live["expected_trigger"]
        ):
            raise ValueError("mismatched clock or trigger")
        if ray["clear"] and ray["changes"] and not ray["late"] and not live["clear"]:
            gains.append(name)
        if back["clear"] and not ray["clear"]:
            losses.append(name)
    by_family = Counter(n.partition("-")[0] for n in gains)
    stats = {}
    for arm in ARMS:
        group = [r for r in rows if r["arm"] == arm]
        stats[arm] = {
            "clear": [r["model"] for r in group if r["clear"]],
            "strict": [r["model"] for r in group if strict(r)],
            "rescues": sum(len(r["events"]) for r in group),
            "short": sum(r["short"] for r in group),
            "assisted": sum(r["rescues_through"] > 0 for r in group),
            "late": sum(r["late"] for r in group),
            "changed": sum(bool(r["changes"]) for r in group),
        }
    rays = [r for r in rows if r["arm"] == "ray"]
    return {
        "stats": stats,
        "gains": gains,
        "fixed_losses": losses,
        "misses": [r["model"] for r in rays if r["cut"] is None],
        "noops": [r["model"] for r in rays if r["cut"] is not None and not r["changes"]],
        "pass": not losses and all(by_family[f] >= 2 for f in ice.clusters.shift.FAMILIES),
    }


@torch.inference_mode()
def run(out: Path):
    torch.set_num_threads(1)
    start = time.monotonic()
    out = out.resolve()
    if out.parent != RUNS or not out.name.startswith("live-approach-") or out.exists():
        raise ValueError("use a fresh runs/live-approach-* directory")
    stock, actors, old, refs = inputs()
    out.mkdir(exist_ok=False)
    plan = freeze(
        out / "plan.json",
        {
            "pin": KARTSIM_COMMIT,
            "r75": REPORT,
            "models": old["models"],
            "tracks": old["tracks"],
            "fields": FIELDS,
            "speed_mps": MIN_SPEED,
            "gap_seconds": SECONDS,
            "consecutive": 2,
            "duration": approach.DURATION,
            "reset": 999,
            "kart": 0,
            "clocks": old["cuts"],
            "window": approach.WINDOW,
            "clear_m": approach.CLEAR_M,
            "cpu_limit": LIMIT,
            "gate": "Retain every fixed Back clearance and gain two changed unassisted clearances per family versus Live on the original clock.",
        },
    )
    ledger = ReplayLedger(out, old["tracks"], stock, LIMIT)
    rows = []
    for name in ice.NAMES:
        rows.extend(trial(ledger, out, name, actors[name], refs, old["cuts"][name]))
    result = summarize(rows)
    cpu = cpu_seconds()
    if ledger.races != 27 or cpu >= LIMIT:
        raise RuntimeError("incomplete grid or CPU allowance exhausted")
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
