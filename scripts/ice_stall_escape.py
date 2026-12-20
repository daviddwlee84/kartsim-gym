"""Compare bounded back-and-turn interventions after verified R72 stall confirmations."""

from __future__ import annotations

import time
from collections import Counter
from itertools import pairwise, product
from pathlib import Path

import ice_section_stall as section
import ice_stall_trace as ice
import numpy as np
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

R72 = RUNS / "ice-section-stall-r72"
REPORT = "77aec3d0b6dc3b4d95bfa5650059e510f135cd2eba6819191d5b81ce15c859cb"
STEERING = {"straight": (0, 0), "left-right": (1, 2), "right-left": (2, 1)}
ARMS = ("live", *STEERING)
PHASE = 16
WINDOW = (97, 112)
DISTANCE = 30.0
LIMIT = 240


def inputs():
    prior = read(R72 / "summary.json", REPORT)
    plan = read(R72 / "plan.json", prior["plan_sha256"])
    if (plan["pin"], plan["r71"], plan["track"], tuple(plan["onset_section"])) != (
        KARTSIM_COMMIT,
        section.REPORT,
        ice.TRACK,
        section.SECTION,
    ):
        raise ValueError("R72 lineage drift")
    histories, walls, old = section.inputs()
    ws, _, _, actors, expected, registration = ice.inputs()
    drivers = {name: section.describe(samples, walls) for name, samples in histories.items()}
    result = section.compare(drivers)
    if (
        old != registration
        or drivers != prior["drivers"]
        or not result["pass"]
        or any(prior[k] != v for k, v in result.items())
    ):
        raise ValueError("R72 controls changed")
    cuts = {}
    for name in ice.NAMES:
        stall = drivers[name]["stall"]
        if stall is None:
            raise ValueError("missing confirmation")
        cut = stall["confirmed_step"]
        # A confirmation is available at this observation, not at the earlier onset.
        confirmed = section.describe(histories[name][: cut + 1], walls)["stall"]
        if confirmed != stall or cut + WINDOW[1] >= len(histories[name]):
            raise ValueError("incomplete confirmation or control window")
        cuts[name] = cut
    return ws, actors, expected, registration, histories, cuts


def maneuver(arm):
    back, forward = STEERING[arm]
    return actions.encode(
        np.asarray([[back, 2, 0, 0, 0]] * PHASE + [[forward, 1, 0, 0, 0]] * PHASE)
    ).tolist()


class Pulse:
    def __init__(self, policy, cut, arm):
        self.policy = policy
        self.cut = cut
        self.commands = actions.decode_many(maneuver(arm))
        self.step = 0

    def __call__(self, obs):
        offset = self.step - self.cut
        self.step += 1
        if 0 <= offset < len(self.commands):
            return self.commands[offset : offset + 1].copy()
        return self.policy(obs)


def measure(progress, events, cut):
    if not 0 <= cut < len(progress) or not np.isfinite(progress).all():
        raise ValueError("invalid progress or cut")
    end = cut + WINDOW[1]
    short = end >= len(progress)
    through = sum(t < 2 * min(end, len(progress) - 1) for t in events)
    minimum = None if short else min(progress[cut + WINDOW[0] : end + 1]) - progress[cut]
    return {
        "short": short,
        "rescues_before": sum(t < 2 * cut for t in events),
        "rescues_through": through,
        "min_gain_m": minimum,
        "escape": minimum is not None and minimum >= DISTANCE and through == 0,
    }


def summarize(rows):
    if [(r["model"], r["arm"]) for r in rows] != list(product(ice.NAMES, ARMS)):
        raise ValueError("incomplete intervention grid")
    bases = {r["model"]: r for r in rows if r["arm"] == "live"}
    scores = {}
    for arm in STEERING:
        arms = [r for r in rows if r["arm"] == arm]
        gains = []
        losses = []
        for row in arms:
            name = row["model"]
            base = bases[name]
            if any(row[k] != base[k] for k in ("prefix", "cut", "rescues_before")):
                raise ValueError("unmatched prefix")
            if row["escape"] and not base["escape"] and row["changed"]:
                gains.append(name)
            if base["escape"] and not row["escape"]:
                losses.append(name)
        families = Counter(name.split("-")[0] for name in gains)
        scores[arm] = {
            "gains": gains,
            "losses": losses,
            "noops": sum(not r["changed"] for r in arms),
            "short": sum(r["short"] for r in arms),
            "assisted": sum(r["rescues_through"] > 0 for r in arms),
            "strict_finishes": [r["model"] for r in arms if strict(r)],
            "pass": not losses and all(families[f] >= 2 for f in ice.clusters.shift.FAMILIES),
        }
    return {"scores": scores, "pass": any(s["pass"] for s in scores.values())}


@torch.inference_mode()
def run(out: Path):
    torch.set_num_threads(1)
    start = time.monotonic()
    out = out.resolve()
    if out.parent != RUNS or not out.name.startswith("ice-stall-escape-") or out.exists():
        raise ValueError("use a fresh runs/ice-stall-escape-* directory")
    stock, actors, expected, registration, histories, cuts = inputs()
    out.mkdir(exist_ok=False)
    tracks = {ice.TRACK: registration["track_sha256"]}
    plan = freeze(
        out / "plan.json",
        {
            "pin": KARTSIM_COMMIT,
            "r72": REPORT,
            "models": registration["models"],
            "tracks": tracks,
            "reset": 999,
            "kart": 0,
            "cuts": cuts,
            "phase": PHASE,
            "steering": STEERING,
            "window": WINDOW,
            "distance": DISTANCE,
            "cpu_limit": LIMIT,
            "gate": "One fixed maneuver must gain two unassisted escapes per family without losses. Report strict finishes separately.",
        },
    )
    ledger = ReplayLedger(out, tracks, stock, LIMIT)
    rows = []
    for name in ice.NAMES:
        cut = cuts[name]
        original = histories[name]
        tape = [s["action"] for s in original[1:]]
        baseline = None
        for arm in ARMS:
            actor = actors[name] if arm == "live" else Pulse(actors[name], cut, arm)
            row, packets, commands, _ = ledger.drive(ice.TRACK, name, actor, arm)
            progress = [p for _, _, p in packets]
            row.update(
                arm=arm,
                cut=cut,
                prefix=prefix(packets, cut),
                **measure(progress, row["events"], cut),
            )
            if arm == "live":
                ref = expected[name]
                if (
                    ice.clusters.endpoint(ref["family"], ref["seed"], row) != ref
                    or commands != tape
                    or progress != [s["progress_m"] for s in original]
                    or [t // 2 + 1 for t in row["events"]]
                    != [s["step"] for a, s in pairwise(original) if a["rescues"] < s["rescues"]]
                ):
                    raise ValueError("R71 replay drift")
                baseline = row
            else:
                if (
                    baseline is None
                    or row["prefix"] != baseline["prefix"]
                    or [t for t in row["events"] if t < 2 * cut]
                    != [t for t in baseline["events"] if t < 2 * cut]
                ):
                    raise ValueError("intervention prefix drift")
                if commands[cut : cut + 2 * PHASE] != maneuver(arm)[: len(commands) - cut]:
                    raise ValueError("incorrect maneuver")
            stop = min(cut + 2 * PHASE, len(commands))
            row["changed"] = commands[cut:stop] != tape[cut:stop]
            if not row["changed"] and commands != tape:
                raise ValueError("no-op drift")
            row["progress_sha256"] = freeze(out / f"{name}-{arm}-progress.json", progress)
            rows.append(row)
    result = summarize(rows)
    cpu = cpu_seconds()
    if ledger.races != 36 or cpu >= LIMIT:
        raise RuntimeError("incomplete study or CPU limit")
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
