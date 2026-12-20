"""Drive both peer orders from the same impacts while holding traffic commands fixed."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import contact_peer_control as control
import peer_order_audit as audit
import peer_order_window as window
import torch
import tyro
from ground_loss import RUNS
from impact_orders import STRIDES
from live_impact_entry import GRID_PLAN, HORIZON
from novel_roads import freeze
from pack_contact_feedback import outcome, trace
from pack_mixed_grid import ADAPTER, SEATS, TRACK, controllers
from pass_feasibility import prepared_workspace
from pass_forks import checked
from road_vote import cpu_seconds

from kartsim_gym import KARTSIM_COMMIT, actions
from kartsim_gym.manifest import file_sha256
from kartsim_gym.pack_env import PackEnv

R61 = RUNS / "peer-order-window-r61"
REPORT = "bb8abc1477995a909091efbef9eddbd1ca0630be375f9513ea4c35137c3bc107"
TIE_M = 0.1
LIMIT = 240


def reference():
    report = json.loads(checked(R61 / "summary.json", REPORT).read_bytes())
    plan = json.loads(checked(R61 / "plan.json", report["plan_sha256"]).read_bytes())
    expected = {
        "pin": KARTSIM_COMMIT,
        "track": TRACK,
        "grid": GRID_PLAN,
        "reset": 999,
        "adapter": ADAPTER,
        "r44": control.REPORT,
        "r45": audit.REPORT,
        "r60": window.REPORT,
        "horizon": HORIZON,
    }
    if any(plan[k] != v for k, v in expected.items()):
        raise ValueError("wrong R61 lineage")
    for stride in STRIDES:
        k = str(stride)
        if window.summarize(stride, report["rows"][k]) != report["scores"][k]:
            raise ValueError("R61 window mismatch")
    return report["rows"]


def divergence(record, tape):
    """Only the first difference is predictable from a fixed-history query."""
    cut, slot = record["cut"], record["slot"]
    original, alternative = record["visible"], record["reversed"]
    expected = next(
        (i for i, (a, b) in enumerate(zip(original, alternative, strict=True)) if a != b), None
    )
    live = [cmd[slot] for cmd in tape[cut:]]
    if expected is None:
        if live != original:
            raise ValueError("no-op trajectory changed")
    elif live[: expected + 1] != alternative[: expected + 1]:
        raise ValueError("first divergence does not match R61")
    return expected


def drive(env, adapter, base, slot, cut, reverse):
    def act(obs, i):
        if i < cut:
            return base[i]
        ego = {k: v[slot : slot + 1] for k, v in obs.items()}
        cmd = base[i].copy()
        cmd[slot] = adapter.greedy(audit.reverse_peers(ego) if reverse else ego)[0]
        return cmd

    result = trace(env, len(base), act, limit=LIMIT)
    applied = actions.decode_many(result["tape"])
    if trace(env, len(applied), lambda _, i: applied[i], limit=LIMIT) != result:
        raise ValueError("branch replay mismatch")
    return result


def pair(env, adapter, stride, row, peer, first, record):
    event, commands = audit.source(stride, row, peer)
    if commands is None:
        if not event == first == record:
            raise ValueError("miss drift")
        return event
    slot, cut = event["slot"], event["cut"]
    check = window.compare(first, commands, record["visible"], record["reversed"])
    if record != {**first, **check} or first["visible_digest"] != peer["visible"]["digest"]:
        raise ValueError("wrong matched window")
    base = actions.decode_many(commands)
    visible = drive(env, adapter, base, slot, cut, False)
    normal = outcome(visible, visible, base, slot, cut)
    if normal != peer["visible"] or normal["changed"] or normal["steps"] != HORIZON:
        raise ValueError("R45 Visible drift")
    flipped = drive(env, adapter, base, slot, cut, True)
    reverse = outcome(flipped, visible, base, slot, cut)
    offset = divergence(record, flipped["tape"])
    if offset is None and flipped != visible:
        raise ValueError("no-op history drift")
    if offset is not None and flipped["frames"][cut + offset] != visible["frames"][cut + offset]:
        raise ValueError("divergent state before first changed action")
    complete = all(
        r["steps"] == HORIZON and not r["retired"] and not any(r["rescues"])
        for r in (normal, reverse)
    )
    return {
        **event,
        "status": "complete" if complete else "interrupted",
        "first_offset": offset,
        "visible": normal,
        "reversed": reverse,
        "tape": flipped["tape"],
    }


def summarize(stride, rows):
    if [r["slot"] for r in rows] != list(range(SEATS)):
        raise ValueError("incomplete order")
    misses = [r["slot"] for r in rows if r["status"] == "miss"]
    if misses != list(audit.MISSES[stride]) or any(
        r["status"] not in ("complete", "interrupted", "miss") for r in rows
    ):
        raise ValueError("wrong event inventory")
    active = [r for r in rows if r["status"] == "complete"]
    interrupted = [r["slot"] for r in rows if r["status"] == "interrupted"]
    gains = [r["visible"]["metres"] - r["reversed"]["metres"] for r in active]
    if not all(math.isfinite(x) for x in gains):
        raise ValueError("invalid progress")
    up = sum(x > TIE_M for x in gains)
    down = sum(x < -TIE_M for x in gains)
    hits = [sum(r[arm]["impacts"] for r in active) for arm in ("visible", "reversed")]
    return {
        "misses": misses,
        "interrupted": interrupted,
        "complete": len(active),
        "noops": [r["slot"] for r in active if r["first_offset"] is None],
        "up": up,
        "down": down,
        "ties": len(gains) - up - down,
        "impacts": hits,
        "pass": not interrupted and up > down and hits[0] <= hits[1],
    }


@torch.inference_mode()
def run(out: Path):
    start = time.monotonic()
    out = out.resolve()
    if out.parent != RUNS or not out.name.startswith("peer-order-driving-") or out.exists():
        raise ValueError("use a fresh runs/peer-order-driving-* directory")
    torch.set_num_threads(1)
    records, first, peers = reference(), window.reference(), audit.reference()
    ws = prepared_workspace()
    _, adapter, weights = controllers(file_sha256(ws.track_file(TRACK)))
    frozen = control.archive(ws, weights)
    out.mkdir(exist_ok=False)
    plan = freeze(
        out / "plan.json",
        {
            "pin": KARTSIM_COMMIT,
            "track": TRACK,
            "reset": 999,
            "grid": GRID_PLAN,
            "adapter": ADAPTER,
            "r61": REPORT,
            "horizon": HORIZON,
            "tie_m": TIE_M,
            "cpu_limit": LIMIT,
            "gate": "Both orders: more nearest-first gains than losses outside the tie band, no more focal impacts in aggregate and no interruptions. Keep no-ops.",
        },
    )
    rows, scores = {}, {}
    cost, opened = cpu_seconds(), time.monotonic()
    with PackEnv(track=TRACK, racers=SEATS, workspace=ws) as env:
        for stride in STRIDES:
            k = str(stride)
            rows[k] = []
            for args in zip(frozen[k], peers[k], first[k], records[k], strict=True):
                if cost + time.monotonic() - opened >= LIMIT - 30:
                    raise RuntimeError("insufficient CPU headroom")
                rows[k].append(pair(env, adapter, stride, *args))
            scores[k] = summarize(stride, rows[k])
    cpu = cpu_seconds()
    if cpu >= LIMIT:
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
