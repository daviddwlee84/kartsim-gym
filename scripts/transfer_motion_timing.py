"""Time first contact, crossing and low progress on the verified R31 transfer panel."""

from __future__ import annotations

import json
import resource
from collections import Counter
from dataclasses import replace
from hashlib import sha256
from itertools import combinations
from math import hypot, isfinite
from pathlib import Path

import numpy as np
import pass_interruptions
import torch
import transfer_interruptions as r32
import transfer_lead as r31
import tyro
from handoff_control import interruption_flags
from novel_roads import freeze
from pass_feasibility import child_cpu, prepared_workspace
from pass_forks import HOLD, HORIZON, RESET
from peer_substitution import MODES, adapters, read
from road_vote import cpu_seconds

from kartsim_gym import KARTSIM_COMMIT
from kartsim_gym.manifest import file_sha256
from kartsim_gym.pack_env import PackEnv

PROTOCOL = Path(__file__).resolve().parents[1] / "docs/research/transfer-motion-timing.md"
OUT = Path("runs/transfer-motion-timing")
REFERENCE = "b1fdb34857a25847ff7e5b794b48bdc138e39e46840790c84e33f4351a2a69ae"
EVENTS = ("contact", "crossing", "low")


def registration():
    spec = json.loads(PROTOCOL.read_text().split("```json\n", 1)[1].split("```", 1)[0])
    parent = r31.registration()
    shared = ("starts", "setups", "pairs", "engine", "workers", "budget_cpu_s", "process_cap_s")
    if (
        (spec["r31_sha256"], spec["r32_sha256"]) != (r32.REFERENCE, REFERENCE)
        or (spec["horizon"], spec["decision_ms"]) != (HORIZON, 32)
        or any(spec[k] != parent[k] for k in (*shared, "setup_children_cap_s"))
    ):
        raise ValueError("changed timing registration")
    return spec


def archive(spec):
    saved = read(r32.OUT / "summary.json", spec["r32_sha256"])
    contract = read(r32.OUT / "plan.json", saved["plan_sha256"])
    if contract != r32.registration() or contract["r31_sha256"] != spec["r31_sha256"]:
        raise ValueError("R32 registration mismatch")
    result = r32.recount(contract)  # Revalidates R31 and R22, including the clean gate.
    if result != {k: saved[k] for k in result}:
        raise ValueError("R32 recount mismatch")
    original = read(r31.OUT / "summary.json", spec["r31_sha256"])
    ledger = read(r31.OUT / "replay.json", original["replay_sha256"])
    _, plan, panels = r31.inputs(r31.registration())
    return plan, panels, ledger, result


class Trace:
    """Observe the original replay without substituting masked policy inputs for geometry."""

    def __init__(self, prefix):
        self.env = prefix.env
        self.cut = len(prefix.commands)
        self.slot = prefix.slot
        self.samples = []

    def reset(self, seed):
        return self.env.reset(seed=seed)

    def step(self, command):
        result = self.env.step(command)
        obs, _, _, _, info = result
        if info["decision_id"] >= self.cut:
            if not obs["active"].all() or not obs["mask"][self.slot, 0]:
                raise ValueError("missing active peer")
            self.samples.append(
                {
                    "id": info["decision_id"],
                    "ms": info["sim_time_ms"],
                    "contacts": info["contacts"],
                    "route_m": info["route_m"].tolist(),
                    "rescues": info["rescues"].tolist(),
                    "distance": hypot(*(float(x) * 30 for x in obs["peers"][self.slot, 0, :3])),
                }
            )
        return result


def reconstruct(env, models, base, rival, cases, data):
    controls, rows = [], []
    for case in cases:
        prefix, natural = r31.restore(env, case, base, rival)
        digest = sha256(b"".join(prefix.packets)).hexdigest()
        key = {"prefix_sha256": digest, "slot": prefix.slot}
        control = {**key, **natural}
        if digest != case["prefix_sha256"] or control != data["controls"][len(controls)]:
            raise ValueError("prefix or base mismatch")
        controls.append(control)
        for seed in r31.SEEDS:
            expected = data["rows"][len(rows)]
            arms = {}
            for mode in MODES:
                trace = Trace(prefix)
                actual = pass_interruptions.replay(
                    replace(prefix, env=trace), models[seed], rival, mode, expected[mode]
                )
                arms[mode] = {"result": actual, "samples": trace.samples}
            rows.append({**key, "seed": seed, "cut": case["cut"], **arms})
    return {"controls": controls, "rows": rows}


def events(samples, cut, slot, arm):
    """Check every packet boundary and collect first decisions, without ranking them."""
    if len(samples) != HORIZON + 1:
        raise ValueError("incomplete timing trace")
    first = dict.fromkeys(EVENTS)
    counts = Counter()
    interruption = None
    lead = True
    previous = None
    for step, sample in enumerate(samples):
        if sample["id"] != cut + step or sample["ms"] != 32 * (cut + step):
            raise ValueError("noncontiguous clock")
        if not all(map(isfinite, [*sample["route_m"], sample["distance"]])):
            raise ValueError("nonfinite geometry")
        # Preserve PackEnv's float32 subtraction and threshold comparisons.
        current = {**sample, "route_m": np.asarray(sample["route_m"], dtype=np.float32)}
        if previous is not None:
            ticks = current["contacts"] - previous["contacts"]
            if ticks not in (0, 1, 2):
                raise ValueError("invalid contact increment")
            gap = float(current["route_m"][slot] - current["route_m"][1 - slot])
            if step > HORIZON - HOLD:
                lead &= gap >= 5
            flags = interruption_flags(previous, current, slot)
            counts.update(flags)
            if flags and interruption is None:
                delta = current["route_m"] - previous["route_m"]
                interruption = {
                    "step": step,
                    "flags": flags,
                    "ego_m": float(delta[slot]),
                    "rival_m": float(delta[1 - slot]),
                }
            if ticks and first["contact"] is None:
                first["contact"] = step
            if abs(gap) <= 2 and current["distance"] <= 8 and first["crossing"] is None:
                first["crossing"] = step
            if any(f.endswith("_progress") for f in flags) and first["low"] is None:
                first["low"] = step
        previous = current
    if (
        samples[-1]["contacts"] - samples[0]["contacts"] != arm["contacts"]
        or (first["crossing"] is not None) != arm["close"]
        or lead != arm["lead"]
        or gap != arm["end_gap"]
        or interruption != arm["first_interruption"]
        or dict(counts) != arm["flag_counts"]
    ):
        raise ValueError("trace disagrees with R31")
    return first


def verify(replay, ledger, panels):
    if replay.keys() != ledger.keys():
        raise ValueError("different rivals")
    rows = []
    for name, original in ledger.items():
        panel = replay[name]
        if panel["controls"] != original["controls"]:
            raise ValueError("unmatched base controls")
        cuts = {case["prefix_sha256"]: case["cut"] for case in panels[name][1]}
        for actual, expected in zip(panel["rows"], original["rows"], strict=True):
            key = {k: actual[k] for k in ("prefix_sha256", "slot", "seed")}
            if actual["cut"] != cuts[key["prefix_sha256"]] or expected != {
                **key,
                **{m: actual[m]["result"] for m in MODES},
            }:
                raise ValueError("R31 paired score or first interruption mismatch")
            rows.append({"rival": name, **actual})
    for row in rows:
        for mode in MODES:
            arm = row[mode]
            arm["first"] = events(arm["samples"], row["cut"], row["slot"], arm["result"])
    return rows


def order(first):
    steps = sorted({s for s in first.values() if s is not None})
    return "<".join("=".join(e for e in EVENTS if first[e] == s) for s in steps) or "none"


def relation(a, b):
    if a is None:
        return "neither" if b is None else "second_only"
    if b is None:
        return "first_only"
    return "before" if a < b else "after" if a > b else "same"


def breakdown(arms):
    times = [a["first"] for a in arms]
    return {
        "n": len(times),
        "orders": dict(Counter(map(order, times))),
        **{
            f"{a}_vs_{b}": dict(Counter(relation(t[a], t[b]) for t in times))
            for a, b in combinations(EVENTS, 2)
        },
    }


def summarize(rows):
    result = {"pairs": len(rows)}
    for mode in MODES:
        arms = [r[mode] for r in rows]
        result[mode] = {
            "all": breakdown(arms),
            "interrupted": breakdown([a for a in arms if a["result"]["status"] == "interrupted"]),
            "held_lead": breakdown([a for a in arms if a["result"]["lead"]]),
        }
    return result


def analyze(replay, ledger, panels, original):
    rows = verify(replay, ledger, panels)
    cells = []
    for cell in original["cells"]:
        name, slot = cell["rival"], cell["slot"]
        group = [r for r in rows if r["rival"] == name and r["slot"] == slot]
        cells.append({"rival": name, "slot": slot, "pass": cell["pass"], **summarize(group)})
    return {"pass": original["pass"], "overall": summarize(rows), "cells": cells}


@torch.inference_mode()
def run(out: Path = OUT):
    spec = registration()
    limits = (*resource.getrlimit(resource.RLIMIT_CPU), spec["process_cap_s"])
    cap = min(x for x in limits if x != resource.RLIM_INFINITY)
    resource.setrlimit(resource.RLIMIT_CPU, (cap, cap))
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    plan, panels, ledger, original = archive(spec)
    out.mkdir(exist_ok=False)
    frozen = freeze(out / "plan.json", {**spec, "r22": plan})
    ws = prepared_workspace()
    if (
        ws.upstream.commit != KARTSIM_COMMIT
        or plan["home"] != r31.TRACK
        or file_sha256(ws.track_file(r31.TRACK)) != plan["track_sha256"]
    ):
        raise ValueError("wrong transfer workspace")
    base = r31.exported(r31.INPUTS / "focal.pt", r31.BASE)
    rivals = {n: r31.exported(r31.ACTORS[n], plan["rivals"][n]) for n in r31.RIVALS}
    replay = {}
    with PackEnv(track=r31.TRACK, racers=2, collisions=True, slipstream=True, workspace=ws) as env:
        obs, _ = env.reset(seed=RESET)
        if child_cpu() > spec["setup_children_cap_s"]:
            raise RuntimeError("setup CPU allowance exhausted")
        models = adapters(obs["peers"].shape[1:])
        for name in r31.RIVALS:
            _, cases, data = panels[name]
            replay[name] = reconstruct(env, models, base, rivals[name], cases, data)
    result = analyze(replay, ledger, panels, original)
    digest = freeze(out / "replay.json", replay)
    cpu = cpu_seconds()
    if cpu > spec["budget_cpu_s"]:
        raise RuntimeError("timing CPU allowance exhausted")
    summary = freeze(
        out / "summary.json",
        {
            "plan_sha256": frozen,
            "replay_sha256": digest,
            "children_cpu_s": child_cpu(),
            "cpu_s": cpu,
            **result,
        },
    )
    print(result["overall"])
    for cell in result["cells"]:
        print(cell["rival"], cell["slot"], *(cell[m]["all"]["contact_vs_low"] for m in MODES))
    print("gate", result["pass"], "CPU seconds", cpu, "summary SHA256", summary)


if __name__ == "__main__":
    try:
        tyro.cli(run)
    except Exception:
        print("Timing gate unmet; no ordering reported.")
        raise
