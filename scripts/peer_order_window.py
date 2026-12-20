"""Query both peer orders at every R45 Visible decision without changing the replay."""

from __future__ import annotations

import json
import time
from pathlib import Path

import contact_peer_control as control
import peer_order_audit as audit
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

R60 = RUNS / "peer-order-audit-r60"
REPORT = "afb8ae935b3838f8ab27bbfc595b4a5f268d752869352704b8a3f87a74f464b7"
LIMIT = 180


def reference():
    report = json.loads(checked(R60 / "summary.json", REPORT).read_bytes())
    plan = json.loads(checked(R60 / "plan.json", report["plan_sha256"]).read_bytes())
    if (
        plan["pin"] != KARTSIM_COMMIT
        or plan["adapter"] != ADAPTER
        or plan["grid"] != GRID_PLAN
        or plan["r44"] != control.REPORT
        or plan["r45"] != audit.REPORT
        or not report["pass"]
    ):
        raise ValueError("wrong R60 lineage")
    for stride in STRIDES:
        k = str(stride)
        if audit.summarize(stride, report["rows"][k]) != report["scores"][k]:
            raise ValueError("wrong R60 controls")
    return report["rows"]


def compare(first, commands, original, reversed_ids):
    if len(original) != HORIZON or len(reversed_ids) != HORIZON:
        raise ValueError("incomplete window")
    if original != [c[first["slot"]] for c in commands[first["cut"] :]]:
        raise ValueError("Visible command mismatch")
    if (original[0], reversed_ids[0]) != (first["visible"], first["reversed"]):
        raise ValueError("R60 first command mismatch")
    diff = actions.decode_many(original) != actions.decode_many(reversed_ids)
    return {
        "visible": original,
        "reversed": reversed_ids,
        "changed": int(diff.any(axis=1).sum()),
        "heads": dict(zip(actions.HEAD_NAMES, diff.sum(axis=0).tolist(), strict=True)),
    }


def window(env, adapter, stride, row, peer, first):
    event, commands = audit.source(stride, row, peer)
    if commands is None:
        if first != event:
            raise ValueError("wrong R60 miss")
        return event
    if any(first[k] != v for k, v in event.items() if k != "status"):
        raise ValueError("wrong R60 event")
    slot, cut = event["slot"], event["cut"]
    base = actions.decode_many(commands)
    original, reversed_ids = [], []

    def replay(obs, i):
        if i >= cut:
            ego = {k: v[slot : slot + 1] for k, v in obs.items()}
            original.append(int(actions.encode(adapter.greedy(ego)[0])))
            reversed_ids.append(int(actions.encode(adapter.greedy(audit.reverse_peers(ego))[0])))
        return base[i]

    visible = trace(env, len(base), replay, limit=LIMIT)
    if (
        len(visible["tape"]) != cut + HORIZON
        or outcome(visible, visible, base, slot, cut) != peer["visible"]
        or peer["visible"]["digest"] != first["visible_digest"]
    ):
        raise ValueError("Visible packet history mismatch")
    return {
        **event,
        "status": "matched",
        "visible_digest": first["visible_digest"],
        **compare(first, commands, original, reversed_ids),
    }


def summarize(stride, rows):
    # The R60 gate compares the two fields for equality, here over entire lists.
    score = audit.summarize(stride, rows)
    matched = [r for r in rows if r["status"] == "matched"]
    if any(len(r[key]) != HORIZON for r in matched for key in ("visible", "reversed")):
        raise ValueError("incomplete window")
    return {
        **score,
        "decisions": len(matched) * HORIZON,
        "changed": sum(r["changed"] for r in matched),
        "heads": {h: sum(r["heads"][h] for r in matched) for h in actions.HEAD_NAMES},
    }


@torch.inference_mode()
def run(out: Path):
    start = time.monotonic()
    out = out.resolve()
    if out.parent != RUNS or not out.name.startswith("peer-order-window-") or out.exists():
        raise ValueError("use a fresh runs/peer-order-window-* directory")
    torch.set_num_threads(1)
    first = reference()
    peers = audit.reference()
    ws = prepared_workspace()
    _, adapter, weights = controllers(file_sha256(ws.track_file(TRACK)))
    frozen = control.archive(ws, weights)
    out.mkdir(exist_ok=False)
    plan = freeze(
        out / "plan.json",
        {
            "pin": KARTSIM_COMMIT,
            "track": TRACK,
            "grid": GRID_PLAN,
            "reset": 999,
            "adapter": ADAPTER,
            "r44": control.REPORT,
            "r45": audit.REPORT,
            "r60": REPORT,
            "misses": audit.MISSES,
            "horizon": HORIZON,
            "cpu_limit": LIMIT,
            "gate": "No greedy differences in either order across all matched Visible windows. Reverse rows with masks, never execute the alternative.",
        },
    )
    rows, scores = {}, {}
    cost, opened = cpu_seconds(), time.monotonic()
    with PackEnv(track=TRACK, racers=SEATS, workspace=ws) as env:
        for stride in STRIDES:
            k = str(stride)
            rows[k] = []
            for row, peer, check in zip(frozen[k], peers[k], first[k], strict=True):
                if cost + time.monotonic() - opened >= LIMIT - 25:
                    raise RuntimeError("insufficient CPU headroom")
                rows[k].append(window(env, adapter, stride, row, peer, check))
            scores[k] = summarize(stride, rows[k])
    cpu = cpu_seconds()
    if cpu >= LIMIT:
        raise RuntimeError("CPU budget exhausted")
    summary = {
        "plan_sha256": plan,
        "rows": rows,
        "scores": scores,
        "pass": all(score["pass"] for score in scores.values()),
        "cpu_s": cpu,
        "wall_s": time.monotonic() - start,
    }
    print(freeze(out / "summary.json", summary), scores)


if __name__ == "__main__":
    tyro.cli(run)
