"""Replay the R22 transfer panel before counting crossing and held lead independently."""

from __future__ import annotations

import json
import resource
from hashlib import sha256
from pathlib import Path

import torch
import tyro
from calibrate_passes import exported
from challenge_train import BASE, SEEDS
from independent_duels import TRACK
from novel_roads import freeze
from pace_score import RIVALS
from pass_feasibility import SLOTS, child_cpu, prepared_workspace
from pass_forks import RESET
from pass_interruptions import replay
from pass_spacing import check_replay, compare
from peer_contact_tail import R22, REFERENCE, archive
from peer_substitution import INPUTS, MODES, adapters, read, summarize
from road_vote import cpu_seconds
from same_base_passes import restore, validate
from same_base_transfer import transfer_pass

from kartsim_gym import KARTSIM_COMMIT
from kartsim_gym.manifest import file_sha256
from kartsim_gym.pack_env import PackEnv

PROTOCOL = Path(__file__).resolve().parents[1] / "docs/research/transfer-lead.md"
OUT = Path("runs/transfer-lead")
ACTORS = {
    "eight-141": Path("runs/r14-counterpart-a/out/study/eight/actor.pt"),
    "single-143": Path("runs/r14-paired-a/out/study/single/actor.pt"),
    "eight-143": Path("runs/r14-paired-a/out/study/eight/actor.pt"),
}


def registration():
    spec = json.loads(PROTOCOL.read_text().split("```json\n", 1)[1].split("```", 1)[0])
    if (
        spec["r22_sha256"] != REFERENCE
        or (spec["starts"], spec["setups"], spec["pairs"]) != (192, 60, 180)
        or (spec["engine"], spec["workers"]) != ("js", 1)
        or (spec["budget_cpu_s"], spec["process_cap_s"], spec["setup_children_cap_s"])
        != (700, 320, 10)
    ):
        raise ValueError("changed transfer registration")
    return spec


def inputs(spec):
    # archive() runs same_base_transfer.recount on the entire hash-bound grid.
    source, starts, pairs = archive()
    plan = read(R22 / "plan.json", source["plan_sha256"])
    panels = {}
    for name in RIVALS:
        root = R22 / name
        data = read(root / "summary.json", source["sources"][name])
        histories = read(root / "panel.json", data["panel_sha256"])["histories"]
        panels[name] = (histories, validate(histories), data)
    setups = sum(len(cases) for _, cases, _ in panels.values())
    if (starts, setups, len(pairs)) != (spec["starts"], spec["setups"], spec["pairs"]):
        raise ValueError("incomplete R22 archive")
    return source, plan, panels


def reconstruct(env, models, base, rival, cases, data):
    controls, rows = [], []
    for case, control in zip(cases, data["controls"], strict=True):
        prefix, natural = restore(env, case, base, rival)
        digest = sha256(b"".join(prefix.packets)).hexdigest()
        key = {"prefix_sha256": digest, "slot": prefix.slot}
        actual = {**key, **natural}
        if digest != case["prefix_sha256"] or actual != control:
            raise ValueError("R22 prefix or base control mismatch")
        controls.append(actual)
        for seed in SEEDS:
            expected = data["rows"][len(rows)]
            arms = {
                mode: replay(prefix, models[seed], rival, mode, expected[mode]) for mode in MODES
            }
            rows.append({**key, "seed": seed, **arms})
    return {"controls": controls, "rows": rows}


def analyze(source, panels, ledger):
    """Fail the entire replay, not a single cell, on any identity or score mismatch."""
    if set(ledger) != set(RIVALS):
        raise ValueError("incomplete rival replay")
    reports = {}
    for name in RIVALS:
        _, cases, data = panels[name]
        restored = ledger[name]
        check_replay(data, restored)
        reports[name] = summarize(cases, restored["rows"])
    passed = transfer_pass(reports)
    if passed != source["pass"] or json.loads(json.dumps(reports)) != source["reports"]:
        raise ValueError("changed R22 transfer gate")

    cells = []
    for name in RIVALS:
        histories = panels[name][0]
        for slot, gate in zip(SLOTS, reports[name]["slots"], strict=True):
            result = compare(
                [h for h in histories if h["slot"] == slot],
                [r for r in ledger[name]["rows"] if r["slot"] == slot],
            )
            cells.append({"rival": name, "slot": slot, "pass": gate["better"], **result})
    overall = compare(
        [h for name in RIVALS for h in panels[name][0]],
        [r for name in RIVALS for r in ledger[name]["rows"]],
    )
    return {"pass": passed, "overall": overall, "cells": cells}


@torch.inference_mode()
def run(out: Path = OUT):
    spec = registration()
    # Python and its sole race worker each inherit a hard ceiling. Account for
    # short-lived setup children separately, then measure again after worker exit.
    limits = (*resource.getrlimit(resource.RLIMIT_CPU), spec["process_cap_s"])
    cap = min(x for x in limits if x != resource.RLIM_INFINITY)
    resource.setrlimit(resource.RLIMIT_CPU, (cap, cap))
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    source, plan, panels = inputs(spec)
    out.mkdir(exist_ok=False)
    plan_hash = freeze(
        out / "plan.json",
        {**spec, "r22_plan_sha256": source["plan_sha256"], "r22": plan},
    )
    ws = prepared_workspace()
    if (
        ws.upstream.commit != KARTSIM_COMMIT
        or plan["home"] != TRACK
        or file_sha256(ws.track_file(TRACK)) != plan["track_sha256"]
    ):
        raise ValueError("wrong transfer workspace")
    base = exported(INPUTS / "focal.pt", BASE)
    rivals = {name: exported(ACTORS[name], plan["rivals"][name]) for name in RIVALS}
    ledger = {}
    with PackEnv(track=TRACK, racers=2, collisions=True, slipstream=True, workspace=ws) as env:
        obs, _ = env.reset(seed=RESET)
        if child_cpu() > spec["setup_children_cap_s"]:
            raise RuntimeError("setup CPU allowance exhausted")
        models = adapters(obs["peers"].shape[1:])
        for name in RIVALS:
            _, cases, data = panels[name]
            ledger[name] = reconstruct(env, models, base, rivals[name], cases, data)
    result = analyze(source, panels, ledger)
    ledger_hash = freeze(out / "replay.json", ledger)
    cpu = cpu_seconds()
    if cpu > spec["budget_cpu_s"]:
        raise RuntimeError("transfer CPU allowance exhausted")
    digest = freeze(
        out / "summary.json",
        {
            "plan_sha256": plan_hash,
            "replay_sha256": ledger_hash,
            "children_cpu_s": child_cpu(),
            "cpu_s": cpu,
            **result,
        },
    )
    print(result["overall"])
    for cell in result["cells"]:
        print(cell["rival"], cell["slot"], cell["pass"], cell["crossing"], cell["held_lead"])
    print("gate", result["pass"], "CPU seconds", cpu, "summary SHA256", digest)


if __name__ == "__main__":
    tyro.cli(run)
