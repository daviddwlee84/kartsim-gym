"""Isolate the first peer-order command change on matched post-impact starts."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import contact_peer_control as control
import numpy as np
import peer_order_audit as audit
import peer_order_driving as driving
import torch
import tyro
from ground_loss import RUNS
from impact_orders import STRIDES
from live_impact_entry import GRID_PLAN, HORIZON
from novel_roads import freeze
from pack_contact_feedback import outcome
from pack_mixed_grid import ADAPTER, SEATS, TRACK, controllers
from pass_feasibility import prepared_workspace
from pass_forks import checked
from road_vote import cpu_seconds

from kartsim_gym import KARTSIM_COMMIT, actions
from kartsim_gym.manifest import file_sha256
from kartsim_gym.pack_env import PackEnv

R62 = RUNS / "peer-order-driving-r62"
REPORT = "4bf4c6425fd7ce6ac2ff6c3eef41ccd1e542e9f6b9a29c9b866a74954adcebba"


class FirstChange:
    """Use the reversed choice once, only when it disagrees on the current state."""

    def __init__(self, adapter):
        self.adapter = adapter
        self.steps = 0
        self.offset = None

    def greedy(self, ego):
        normal = self.adapter.greedy(ego)
        self.steps += 1
        if self.offset is None:
            reverse = self.adapter.greedy(audit.reverse_peers(ego))
            if not np.array_equal(normal, reverse):
                self.offset = self.steps - 1
                return reverse
        return normal


def reference():
    report = json.loads(checked(R62 / "summary.json", REPORT).read_bytes())
    plan = json.loads(checked(R62 / "plan.json", report["plan_sha256"]).read_bytes())
    expected = {
        "pin": KARTSIM_COMMIT,
        "track": TRACK,
        "grid": GRID_PLAN,
        "reset": 999,
        "adapter": ADAPTER,
        "r61": driving.REPORT,
        "horizon": HORIZON,
        "tie_m": driving.TIE_M,
    }
    if any(plan[k] != v for k, v in expected.items()):
        raise ValueError("wrong R62 lineage")
    for stride in STRIDES:
        k = str(stride)
        if driving.summarize(stride, report["rows"][k]) != report["scores"][k]:
            raise ValueError("R62 score drift")
    return report["rows"]


def classify(normal, other):
    delta = normal - other
    if not math.isfinite(delta):
        raise ValueError("nonfinite progress")
    return 1 if delta > driving.TIE_M else -1 if delta < -driving.TIE_M else 0


def pair(env, adapter, stride, row, peer, ref):
    event, commands = audit.source(stride, row, peer)
    if commands is None:
        if event != ref:
            raise ValueError("changed miss")
        return event
    slot, cut = event["slot"], event["cut"]
    if (slot, cut, ref["status"]) != (ref["slot"], ref["cut"], "complete"):
        raise ValueError("unmatched start")
    base = actions.decode_many(commands)
    # Each drive also checks a second replay of its complete command grid.
    normal = driving.drive(env, adapter, base, slot, cut, False)
    reverse = driving.drive(env, adapter, base, slot, cut, True)
    visible = outcome(normal, normal, base, slot, cut)
    sustained = outcome(reverse, normal, base, slot, cut)
    if (
        visible != ref["visible"]
        or visible != peer["visible"]
        or sustained != ref["reversed"]
        or reverse["tape"] != ref["tape"]
        or normal["tape"] != commands
    ):
        raise ValueError("R62 control drift")
    actor = FirstChange(adapter)
    branch = driving.drive(env, actor, base, slot, cut, False)
    once = outcome(branch, normal, base, slot, cut)
    offset = actor.offset
    if offset != ref["first_offset"] or actor.steps != once["steps"]:
        raise ValueError("first action mismatch")
    if offset is None:
        if branch != normal or branch != reverse:
            raise ValueError("no-op drift")
    else:
        end = cut + offset + 1
        if (
            branch["tape"][:end] != reverse["tape"][:end]
            or branch["frames"][end] != reverse["frames"][end]
            or branch["tape"][: end - 1] != normal["tape"][: end - 1]
            or branch["tape"][end - 1] == normal["tape"][end - 1]
        ):
            raise ValueError("different first intervention")
    complete = once["steps"] == HORIZON and not once["retired"] and not any(once["rescues"])
    return {
        **event,
        "status": "complete" if complete else "interrupted",
        "first_offset": offset,
        "visible": visible,
        "reversed": sustained,
        "once": once,
        "tape": branch["tape"],
    }


def summarize(stride, rows):
    inventory = driving.summarize(stride, rows)
    progress, impacts = [], []
    for r in rows:
        if r["status"] != "complete":
            continue
        baseline = r["visible"]["metres"]
        if classify(baseline, r["reversed"]["metres"]) != classify(baseline, r["once"]["metres"]):
            progress.append(r["slot"])
        if r["once"]["impacts"] != r["reversed"]["impacts"]:
            impacts.append(r["slot"])
    return {k: inventory[k] for k in ("misses", "complete", "interrupted", "noops")} | {
        "progress_mismatch": progress,
        "impact_mismatch": impacts,
        "pass": not (progress or impacts or inventory["interrupted"]),
    }


@torch.inference_mode()
def run(out: Path):
    start = time.monotonic()
    out = out.resolve()
    if out.parent != RUNS or not out.name.startswith("peer-first-action-") or out.exists():
        raise ValueError("use a fresh runs/peer-first-action-* directory")
    torch.set_num_threads(1)
    refs, peers = reference(), audit.reference()
    ws = prepared_workspace()
    _, adapter, weights = controllers(file_sha256(ws.track_file(TRACK)))
    frozen = control.archive(ws, weights)
    out.mkdir(exist_ok=False)
    plan = freeze(
        out / "plan.json",
        {
            "pin": KARTSIM_COMMIT,
            "track": TRACK,
            "adapter": ADAPTER,
            "grid": GRID_PLAN,
            "reset": 999,
            "r62": REPORT,
            "horizon": HORIZON,
            "tie_m": driving.TIE_M,
            "cpu_limit": driving.LIMIT,
            "gate": "In both orders every matched pair must agree with sustained reversal on progress class and focal impacts. Retain no-ops and reject interruptions.",
        },
    )
    rows, scores = {}, {}
    cost, opened = cpu_seconds(), time.monotonic()
    with PackEnv(track=TRACK, racers=SEATS, workspace=ws) as env:
        for stride in STRIDES:
            k = str(stride)
            rows[k] = []
            for args in zip(frozen[k], peers[k], refs[k], strict=True):
                if cost + time.monotonic() - opened >= driving.LIMIT - 30:
                    raise RuntimeError("insufficient CPU headroom")
                rows[k].append(pair(env, adapter, stride, *args))
            scores[k] = summarize(stride, rows[k])
    cpu = cpu_seconds()
    if cpu >= driving.LIMIT:
        raise RuntimeError("CPU allowance exhausted")
    print(
        freeze(
            out / "summary.json",
            {
                "plan_sha256": plan,
                "rows": rows,
                "scores": scores,
                "pass": all(s["pass"] for s in scores.values()),
                "cpu_s": cpu,
                "wall_s": time.monotonic() - start,
            },
        ),
        scores,
    )


if __name__ == "__main__":
    tyro.cli(run)
