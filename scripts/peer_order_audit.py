"""Compare two greedy commands at each frozen R45 Visible release, without branching."""

from __future__ import annotations

import json
import time
from pathlib import Path

import contact_peer_control as control
import torch
import tyro
from ground_loss import RUNS
from impact_orders import STRIDES
from live_impact_entry import GRID_PLAN, HORIZON, select
from novel_roads import freeze
from pack_contact_feedback import outcome, trace
from pack_mixed_grid import ADAPTER, FOCAL, SEATS, TRACK, controllers
from pass_feasibility import prepared_workspace
from pass_forks import checked
from road_vote import cpu_seconds

from kartsim_gym import KARTSIM_COMMIT, actions
from kartsim_gym.manifest import file_sha256
from kartsim_gym.pack_env import PackEnv

R45 = RUNS / "contact-peer-control-r45"
REPORT = "9dd76fc07951e77d7c9ab483ebcf99ebf760f1aec87cd2fbcaeaa9d6839a74bd"
MISSES = {3: [1], 5: [2, 5, 6]}
LIMIT = 180


def reference():
    report = json.loads(checked(R45 / "summary.json", REPORT).read_bytes())
    plan = json.loads(checked(R45 / "plan.json", report["plan_sha256"]).read_bytes())
    if (
        plan["reference"] != control.REPORT
        or plan["pin"] != KARTSIM_COMMIT
        or plan["grid"] != GRID_PLAN
        or plan["horizon"] != HORIZON
    ):
        raise ValueError("wrong R45 lineage")
    return report["rows"]


def source(stride, row, peer):
    slot = row["slot"]
    path = control.SOURCE / str(stride) / f"{slot}-visible.json"
    race = json.loads(checked(path, row["sha256"]).read_bytes())
    event = select(race["frames"], slot)
    expected = "miss" if slot in MISSES[stride] else "ready"
    if event["status"] != expected or row["drivers"][FOCAL]["slot"] != slot:
        raise ValueError("unexpected R44 event")
    for record in (row, peer):
        if any(record[k] != v for k, v in event.items() if k != "status"):
            raise ValueError("unmatched event")
    if expected == "miss":
        if row["status"] != "miss" or peer != event:
            raise ValueError("unmatched miss")
        return event, None
    # R45 stored the Masked tape. Its Visible control reproduced R44's live commands.
    if peer["visible"] != row["live"] or peer["visible"]["changed"]:
        raise ValueError("R45 Visible differs from R44")
    return event, race["commands"][: event["cut"] + HORIZON]


def reverse_peers(ego):
    return {
        **ego,
        "peers": ego["peers"][:, ::-1].copy(),
        "mask": ego["mask"][:, ::-1].copy(),
    }


def pair(env, adapter, stride, row, peer):
    event, commands = source(stride, row, peer)
    if commands is None:
        return event
    slot, cut = event["slot"], event["cut"]
    base = actions.decode_many(commands)
    ego = None

    def replay(obs, i):
        nonlocal ego
        if i == cut:
            ego = {k: v[slot : slot + 1].copy() for k, v in obs.items()}
        return base[i]

    visible = trace(env, len(base), replay, limit=LIMIT)
    if ego is None or outcome(visible, visible, base, slot, cut) != peer["visible"]:
        raise ValueError("R45 Visible packet history mismatch")
    original = int(actions.encode(adapter.greedy(ego)[0]))
    if original != commands[cut][slot]:
        raise ValueError("R45 Visible command mismatch")
    alternative = int(actions.encode(adapter.greedy(reverse_peers(ego))[0]))
    return {
        **event,
        "status": "matched",
        "visible": original,
        "reversed": alternative,
        "visible_digest": peer["visible"]["digest"],
    }


def summarize(stride, rows):
    if [r["slot"] for r in rows] != list(range(SEATS)):
        raise ValueError("incomplete order")
    changed = []
    for r in rows:
        slot = r["slot"]
        if slot in MISSES[stride]:
            if r["status"] != "miss" or r["cut"] is not None:
                raise ValueError("expected miss")
        elif r["status"] != "matched" or r["cut"] is None:
            raise ValueError("missing matched observation")
        elif r["visible"] != r["reversed"]:
            changed.append(slot)
    return {
        "matched": SEATS - len(MISSES[stride]),
        "misses": MISSES[stride],
        "changed_slots": changed,
        "pass": not changed,
    }


@torch.inference_mode()
def run(out: Path):
    start = time.monotonic()
    out = out.resolve()
    if out.parent != RUNS or not out.name.startswith("peer-order-audit-") or out.exists():
        raise ValueError("use a fresh runs/peer-order-audit-* directory")
    torch.set_num_threads(1)
    ws = prepared_workspace()
    _, adapter, weights = controllers(file_sha256(ws.track_file(TRACK)))
    frozen = control.archive(ws, weights)
    peers = reference()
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
            "r45": REPORT,
            "misses": MISSES,
            "cpu_limit": LIMIT,
            "gate": "Identical greedy command at every first post-impact cut in both orders after reversing seven peer rows with their masks.",
        },
    )
    rows, scores = {}, {}
    # Child CPU enters os.times() only on exit. Reserve headroom while JS is live.
    cost, opened = cpu_seconds(), time.monotonic()
    with PackEnv(track=TRACK, racers=SEATS, workspace=ws) as env:
        for stride in STRIDES:
            k = str(stride)
            rows[k] = []
            for row, peer in zip(frozen[k], peers[k], strict=True):
                if cost + time.monotonic() - opened >= LIMIT - 25:
                    raise RuntimeError("insufficient CPU headroom")
                rows[k].append(pair(env, adapter, stride, row, peer))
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
