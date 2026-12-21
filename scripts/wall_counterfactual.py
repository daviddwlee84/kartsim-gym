"""Pair live Student decisions and a single Back pulse at first wall contact."""

from __future__ import annotations

import time
from collections import Counter
from itertools import product
from pathlib import Path
from statistics import mean

import ice_approach as approach
import ice_stall_trace as ice
import shared_dnf_clusters as clusters
import student_development_coverage as census
import torch
import transfer_wall_response as wall
import tyro
from ground_loss import RUNS
from novel_roads import freeze
from road_vote import cpu_seconds
from student_recovery_coverage import prefix
from student_state_rehearsal import read

from kartsim_gym import KARTSIM_COMMIT
from kartsim_gym.manifest import file_sha256

WINDOW = (81, 96)
LIMIT = 540


def inputs():
    root = RUNS / "shared-dnf-clusters-r70"
    old = read(root / "summary.json", ice.R70)
    protocol = read(root / "plan.json", old["plan_sha256"])
    roads, endpoints = clusters.inputs()
    if (
        protocol["pin"] != KARTSIM_COMMIT
        or protocol["r69"] != clusters.R69
        or set(old["roads"]) != set(roads)
        or len(endpoints) != 162
    ):
        raise ValueError("R70 direction drift")
    stock, source, actors, _ = census.inputs()
    hashes = {**source["first"], **source["second"], **source["pending"]}
    tracks = {t: hashes[t] for t in roads}
    if any(file_sha256(stock.track_file(t)) != h for t, h in tracks.items()):
        raise ValueError("changed road")
    raw = read(clusters.coverage.ROOT / "summary.json", clusters.coverage.R68)["rows"]
    refs = {(r["model"], r["track"]): r for r in raw if r["track"] in tracks}
    pairs = list(product(wall.MODELS, roads))
    if (
        len(pairs) != 54
        or set(refs) != set(pairs)
        or any(r["outcome"] == "finished" for r in refs.values())
    ):
        raise ValueError("invalid Student panel")
    plan = {
        "pin": KARTSIM_COMMIT,
        "r70": ice.R70,
        "r68": clusters.coverage.R68,
        "tracks": tracks,
        "models": source["models"],
        "pairs": pairs,
        "window": WINDOW,
        "duration": approach.DURATION,
        "reset": 999,
        "kart": 0,
        "cpu_limit": LIMIT,
        "gate": "At first wall_contact change acceleration to Back for 16 decisions. Require released strict conversions on two distinct directions. Local gain is diagnostic only.",
    }
    return stock, actors, plan, refs


class AtWall:
    def __init__(self, policy):
        self.policy = policy
        self.step = 0
        self.pulse = None

    def __call__(self, obs):
        if self.pulse is None and obs[0, wall.WALL]:
            self.pulse = approach.Approach(self.policy, self.step, "back")
            self.pulse.step = self.step
        self.step += 1
        return self.policy(obs) if self.pulse is None else self.pulse(obs)


def local(cut, changes, live, back, progress):
    if cut is None:
        return "miss", None
    if not changes:
        return "noop", None
    end = cut + WINDOW[1]
    if min(live["decisions"], back["decisions"]) < end:
        return "short", None
    if any(t < 2 * end for run in (live, back) for t in run["events"]):
        return "assisted", None
    left, right = progress
    if min(len(left), len(right)) <= end:
        raise ValueError("truncated progress tape")
    return "paired", mean(right[k] - left[k] for k in range(cut + WINDOW[0], end + 1))


def trial(ledger, out, m, t, policy, expected):
    live, history, tape, _ = ledger.drive(t, m, policy, "live")
    if any(expected[k] != v for k, v in live.items()):
        raise ValueError("R68 control mismatch")
    cut = next((i for i, (_, x, _) in enumerate(history[:-1]) if x[wall.WALL]), None)
    driver = AtWall(policy)
    back, packets, commands, _ = ledger.drive(t, m, driver, "back")
    pulse = driver.pulse
    if cut != (pulse.cut if pulse is not None else None):
        raise ValueError("first contact drift")
    changes = []
    if cut is not None and pulse is not None:
        if prefix(history, cut) != prefix(packets, cut) or [
            e for e in live["events"] if e < 2 * cut
        ] != [e for e in back["events"] if e < 2 * cut]:
            raise ValueError("different contact prefix")
        changes = approach.check_pulse(commands, pulse.proposals, cut, "back")
        if changes:
            first = changes[0]
            if commands[:first] != tape[:first] or pulse.proposals[first - cut] != tape[first]:
                raise ValueError("first change mismatch")
    if not changes and (commands != tape or back != live):
        raise ValueError("unchanged control drift")
    progress = [[p for _, _, p in branch] for branch in (history, packets)]
    status, gain = local(cut, changes, live, back, progress)
    detail = {
        "progress": progress,
        "wall": [bool(x[wall.WALL]) for _, x, _ in history[:-1]],
        "state": None if cut is None else history[cut][1].tolist(),
        "proposals": [] if pulse is None else pulse.proposals,
    }
    return {
        "model": m,
        "track": t,
        "cut": cut,
        "changes": changes,
        "live": live,
        "back": back,
        "status": status,
        "gain_m": gain,
        "detail_sha256": freeze(out / f"{m}-{t}-detail.json", detail),
    }


def summarize(rows, pairs):
    if (
        not pairs
        or len(set(pairs)) != len(pairs)
        or [(r["model"], r["track"]) for r in rows] != pairs
    ):
        raise ValueError("incomplete paired panel")
    if any(r["live"]["outcome"] == "finished" for r in rows):
        raise ValueError("unexpected control finish")
    wins = [
        [r["model"], r["track"]]
        for r in rows
        if r["cut"] is not None
        and r["changes"]
        and r["back"]["decisions"] > r["cut"] + approach.DURATION
        and wall.strict(r["back"])
    ]
    roads = sorted({t for _, t in wins})
    return {
        "wins": wins,
        "directions": roads,
        "pass": len(roads) >= 2,
        "statuses": dict(Counter(r["status"] for r in rows)),
        "outcomes": {a: dict(Counter(r[a]["outcome"] for r in rows)) for a in ("live", "back")},
    }


@torch.inference_mode()
def run(out: Path):
    torch.set_num_threads(1)
    start = time.monotonic()
    out = out.resolve()
    if out.parent != RUNS or not out.name.startswith("wall-counterfactual-") or out.exists():
        raise ValueError("use a fresh runs/wall-counterfactual-* directory")
    stock, actors, plan, refs = inputs()
    out.mkdir(exist_ok=False)
    digest = freeze(out / "plan.json", plan)
    ledger = wall.ReplayLedger(out, plan["tracks"], stock, LIMIT)
    rows = [trial(ledger, out, m, t, actors[m], refs[m, t]) for m, t in plan["pairs"]]
    result = summarize(rows, plan["pairs"])
    cpu = cpu_seconds()
    if ledger.races != 108 or cpu >= LIMIT:
        raise RuntimeError("incomplete study or CPU allowance exhausted")
    print(
        freeze(
            out / "summary.json",
            {
                "plan_sha256": digest,
                "counters_sha256": file_sha256(out / wall.LOG),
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
