"""Compare visible and masked Deep Sets from identical live grid openings."""

from __future__ import annotations

import time
from pathlib import Path

import grid_position_change as order
import numpy as np
import torch
import tyro
from ground_loss import RUNS
from novel_roads import freeze
from pack_mixed_grid import drive
from pass_feasibility import prepared_workspace
from road_vote import cpu_seconds
from student_state_rehearsal import read

from kartsim_gym.manifest import file_sha256
from kartsim_gym.pack_env import PackEnv

R89 = RUNS / "grid-position-change-r89"
REPORT = "45fb95b92ccb7a326d56aaba52416259b969b90ba0946fa084d782a0842ba06c"
CUT = 128
LIMIT = 520
MODES = ("visible", "masked")


def inputs():
    plan, source = order.inputs()
    report = read(R89 / "summary.json", REPORT)
    old = read(R89 / "plan.json", report["plan_sha256"])
    if (
        old["r79"] != order.REPORT
        or old["gap_m"] != order.GAP
        or old["hold"] != order.HOLD
        or any(report[k] != v for k, v in order.summarize(report["rows"]).items())
    ):
        raise ValueError("R89 reference drift")
    ws = prepared_workspace()
    rival, models, hashes = order.grid.inputs()
    if (
        hashes != plan["adapters"]
        or plan["parent"] != order.grid.PARENT
        or file_sha256(ws.track_file(order.grid.TRACK)) != plan["track_sha256"]
    ):
        raise ValueError("R79 lineage drift")
    refs = [r for r in source if r["arm"] == "set"]
    registration = {
        "pin": plan["pin"],
        "r89": REPORT,
        "r79": order.REPORT,
        "track": plan["track"],
        "track_sha256": plan["track_sha256"],
        "parent": plan["parent"],
        "adapter": hashes["set"],
        "seed": plan["seed"],
        "reset": 999,
        "cut": CUT,
        "pairs": [[r["size"], r["slot"]] for r in refs],
        "cpu_limit": LIMIT,
        "gate": "At each size require more matched slots with higher clean gain counts than lower, no more clean losses, focal impacts or field contacts, and no lost strict seats under visibility.",
    }
    return ws, registration, models["set"], rival, refs


class Driver:
    def __init__(self, model, rival, slot, mode, *, presence=False):
        self.hidden_field = "peers" if presence else "mask"
        if mode not in MODES:
            raise ValueError("unknown visibility")
        self.model, self.rival, self.slot, self.mode = model, rival, slot, mode
        self.step = 0
        self.differences = []

    def __call__(self, obs):
        active = obs["active"]
        others = active.copy()
        others[self.slot] = False
        commands = np.zeros((len(active), 5), dtype=np.int64)
        if others.any():
            commands[others] = self.rival(obs["state"][others])
        if active[self.slot]:
            ego = {k: v[self.slot : self.slot + 1] for k, v in obs.items()}
            full = self.model.greedy(ego)[0]
            choice = full
            if self.step >= CUT:
                key = self.hidden_field
                masked = self.model.greedy({**ego, key: np.zeros_like(ego[key])})[0]
                if not np.array_equal(full, masked):
                    self.differences.append(self.step)
                if self.mode == "masked":
                    choice = masked
            commands[self.slot] = choice
        self.step += 1
        return commands


def check_prefix(visible, masked, changes, slot):
    if not all(visible["frames"][CUT]["active"]):
        raise ValueError("incomplete opening")
    if not changes:
        if visible != masked:
            raise ValueError("no-op race drift")
        return None
    first = changes[0]
    if (
        first < CUT
        or visible["frames"][: first + 1] != masked["frames"][: first + 1]
        or visible["commands"][:first] != masked["commands"][:first]
    ):
        raise ValueError("pre-divergence drift")
    changed = [
        i
        for i, (a, b) in enumerate(
            zip(visible["commands"][first], masked["commands"][first], strict=True)
        )
        if a != b
    ]
    if changed != [slot]:
        raise ValueError("first change was not focal only")
    return first


def metrics(record, n, i):
    stats = order.grid.classify(record, n, i)
    frames = record["frames"][CUT:]
    events = [{"rival": j, **order.first(frames, i, j)} for j in range(n) if j != i]
    return {
        **stats,
        "events": events,
        "gains": sum(e["kind"] == "gain" and e["clean"] for e in events),
        "losses": sum(e["kind"] == "loss" and e["clean"] for e in events),
        "post_contacts": stats["contacts"] - frames[0]["contacts"],
        "post_hits": stats["impacts"] - frames[0]["hits"][i],
    }


def pair(env, out, model, rival, ref, *, presence=False):
    n, i = ref["size"], ref["slot"]
    original = read(order.ROOT / f"{n}-{i}-set.json", ref["sha256"])
    order.verify(original, ref)
    visible = Driver(model, rival, i, "visible", presence=presence)
    if drive(env, controller=visible, tape=original["commands"]) != original:
        raise ValueError("visible R79 replay drift")
    masked = Driver(model, rival, i, "masked", presence=presence)
    branch = drive(env, controller=masked)
    if drive(env, tape=branch["commands"]) != branch:
        raise ValueError("masked replay drift")
    first = check_prefix(original, branch, visible.differences, i)
    if first != next(iter(masked.differences), None):
        raise ValueError("different first counterfactual command")
    return {
        "size": n,
        "slot": i,
        "first": first,
        "visible": metrics(original, n, i),
        "masked": metrics(branch, n, i),
        "visible_sha256": ref["sha256"],
        "masked_sha256": freeze(out / f"{n}-{i}-masked.json", branch),
    }


def summarize(rows):
    if [(r["size"], r["slot"]) for r in rows] != [
        (n, i) for n in order.grid.SIZES for i in range(n)
    ]:
        raise ValueError("incomplete paired grid")
    scores = {}
    for n in order.grid.SIZES:
        group = [r for r in rows if r["size"] == n]
        totals = {
            a: {
                k: sum(r[a][k] for r in group)
                for k in ("gains", "losses", "post_hits", "post_contacts")
            }
            for a in MODES
        }
        v, b = totals["visible"], totals["masked"]
        changes = [r["visible"]["gains"] - r["masked"]["gains"] for r in group]
        better = sum(x > 0 for x in changes)
        worse = sum(x < 0 for x in changes)
        lost = [
            [r["slot"], j]
            for r in group
            for j in r["masked"]["strict"]
            if j not in r["visible"]["strict"]
        ]
        scores[str(n)] = {
            **totals,
            "better": better,
            "worse": worse,
            "ties": changes.count(0),
            "lost": lost,
            "pass": better > worse
            and not lost
            and all(v[k] <= b[k] for k in ("losses", "post_hits", "post_contacts")),
        }
    return {"scores": scores, "pass": all(s["pass"] for s in scores.values())}


R91 = RUNS / "grid-visibility-r91"
R91_SHA = "21f34bd5d95b5cf3fef952c16695c2b00c5d4b4ffe572a1f6a03a9cd34fc4a3d"


def presence_inputs(plan):
    source = read(R91 / "summary.json", R91_SHA)
    if read(R91 / "plan.json", source["plan_sha256"]) != plan or any(
        source[k] != v for k, v in summarize(source["rows"]).items()
    ):
        raise ValueError("R91 reference drift")
    return {**plan, "r91": R91_SHA, "hidden_field": "peers", "keep_mask": True}, source["rows"]


@torch.inference_mode()
def run(out: Path, presence: bool = False):
    torch.set_num_threads(1)
    start = time.monotonic()
    out = out.resolve()
    prefix = "grid-presence-" if presence else "grid-visibility-"
    if out.parent != RUNS or not out.name.startswith(prefix) or out.exists():
        raise ValueError(f"use a fresh runs/{prefix}* directory")
    ws, plan, model, rival, refs = inputs()
    originals = None
    if presence:
        plan, originals = presence_inputs(plan)
    out.mkdir(exist_ok=False)
    digest = freeze(out / "plan.json", plan)
    rows = []
    for n in order.grid.SIZES:
        with PackEnv(
            track=plan["track"], racers=n, workspace=ws, collisions=True, slipstream=True
        ) as env:
            for ref in refs:
                if ref["size"] == n:
                    row = pair(env, out, model, rival, ref, presence=presence)
                    if originals is not None and row["visible"] != originals[len(rows)]["visible"]:
                        raise ValueError("R91 visible control drift")
                    rows.append(row)
        if cpu_seconds() >= LIMIT:
            raise RuntimeError("CPU allowance exhausted")
    result = summarize(rows)
    print(
        freeze(
            out / "summary.json",
            {
                "plan_sha256": digest,
                "rows": rows,
                **result,
                "cpu_s": cpu_seconds(),
                "wall_s": time.monotonic() - start,
            },
        ),
        result["pass"],
    )


if __name__ == "__main__":
    tyro.cli(run)
