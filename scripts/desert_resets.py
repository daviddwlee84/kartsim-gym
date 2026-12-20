"""Reconstruct the six R26 Desert failures and reconcile rescues before attribution."""

from __future__ import annotations

import io
import json
import tempfile
from collections import Counter
from pathlib import Path

import torch
import tyro
from fresh_score import policy
from gap_student import GAP_REPORT
from ground_loss import ROOT, RUNS, replay
from novel_roads import freeze
from pace_grid import checked
from recovery_rescues import PROFILES, check_counter
from reset_cause import BUNDLE, PILOT, ledger
from road_vote import cpu_seconds
from stall_trace import budget, control
from teacher_gaps import GAPS
from verified_teachers import inventory

from kartsim_gym import KARTSIM_COMMIT, evaluate, runtime
from kartsim_gym.build import Workspace

TRACK = "desert_R01"
REFERENCE = RUNS / "teacher-gaps-r26"
COUNTERS = "3e34486e9c120ea00903bf8b708d9b03bea66982e0d009afc6fb7c236b933887"
OBSERVER = "4a065f475383c94b607b2dc8934b01815a01f216eab0eae7e9a6533aef580fde"
SERVER = "045535c00cf82a028ef55f21132a1e15062fd6628ad86afa743c093ac23d93c8"
LIMIT = 180
MODELS = {
    f"{arm}-{seed}": RUNS / f"r15-scale-{batch}/out/seed-{seed}" / arm / "actor.pt"
    for seed, batch in ((151, "a"), (152, "b"), (153, "a"))
    for arm in ("eight", "sixteen")
}


def reference(client):
    report = json.loads(checked(REFERENCE / "summary.json", GAP_REPORT))
    plan = json.loads(checked(REFERENCE / "plan.json", report["plan_sha256"]))
    if (
        plan["pin"] != KARTSIM_COMMIT
        or plan["seed"] != evaluate.EVAL_SEED
        or plan["kart"] != 0
        or plan["profiles"] != PROFILES
        or set(plan["teachers"]) != set(MODELS)
        or inventory(report["rows"], tuple(MODELS), GAPS) != report["eligible"]
    ):
        raise ValueError("changed R26 registration")
    # The original counter records are positional, not labelled by model or road.
    logs = checked(client / "counts.jsonl", COUNTERS).splitlines()
    expected = {
        row["model"]: (row, json.loads(line))
        for row, line in zip(report["rows"], logs, strict=True)
        if row["track"] == TRACK
    }
    return plan, expected


def reconcile(expected, traces):
    """Do not decode any writer until the complete control and event clocks agree."""
    if set(expected) != set(MODELS) or set(traces) != set(MODELS):
        raise ValueError("incomplete Desert grid")
    for name, (original, counter) in expected.items():
        row, log, measured, hits, progress = traces[name]
        if row != original or log != counter or row["track"] != TRACK or row["model"] != name:
            raise ValueError(f"R26 terminal or counter drift: {name}")
        # Counter ticks are zero-based; the observer clock starts at one.
        ticks = [i + 1 for i in check_counter(log, 0, row["decisions"])]
        if (
            len(ticks) != row["rescues"]
            or any(measured[k] != row[k] for k in ("decisions", "rescues", "outcome"))
            or len(progress) != row["decisions"] + 1
            or progress[-1] != row["progress_m"]
            or not hits
            or hits[-1]["tick"] != log["ticks"]
            or any(
                [h["tick"] for h in hits if h["site"] == site] != ticks
                for site in ("section_reset", "rescue_increment")
            )
        ):
            raise ValueError(f"rescue alignment failed: {name}")

    rows = []
    for name in MODELS:
        row, _, measured, hits, progress = traces[name]
        result = ledger(hits, {**measured, "draw": name})
        for event in result["events"]:
            if event["cause"] == "unknown_request":
                raise ValueError(f"unresolved request: {name}")
            d = event["decision"]
            event.update(before_decision_m=progress[d - 1], after_decision_m=progress[d])
        rows.append({**row, "terminal": result["terminal"], "events": result["events"]})
    return {
        "rows": rows,
        "decisions": sum(r["decisions"] for r in rows),
        "causes": Counter(e["cause"] for r in rows for e in r["events"]),
        "terminals": Counter(r["terminal"] for r in rows),
    }


@torch.inference_mode()
def run(out: Path):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    out = out.resolve()
    if out.parent != RUNS or not out.name.startswith("desert-resets"):
        raise ValueError("use a fresh runs/desert-resets* directory")
    source = runtime.workspace(auto_setup=False, allow_node_download=False)
    if source.upstream.commit != KARTSIM_COMMIT:
        raise ValueError("unexpected simulator checkout")
    archive = Workspace(source.upstream, REFERENCE / "workspace", source.node_bin)
    plan, expected = reference(archive.client)
    checked(PILOT / "kartsim-gym-ground.mjs", BUNDLE)
    checked(PILOT / "kart-profiles.json", PROFILES)
    actors = {m: checked(path, plan["teachers"][m]) for m, path in MODELS.items()}
    out.mkdir(exist_ok=False)
    tempfile.tempdir = str(out)  # Keep KRL1 logs in this process's private run.
    ws = Workspace(source.upstream, out / "workspace", source.node_bin)
    ws.client.mkdir(parents=True)
    ws.site.symlink_to(archive.site.resolve(strict=True))
    # Copy the exact instrumented server; never append to the R26 counter log.
    files = {
        "env-server.mjs": SERVER,
        "kart-profiles.json": PROFILES,
        f"{TRACK}-track.1s": plan["tracks"][TRACK],
        f"{TRACK}-track.json": "9252cb51a6d50b6941060da759f90992b73e6163c56bf4a1e14563ad10ecf198",
        "practiceV1-param.xml": "b2340e2f9fb23e7df2da75d7fed20da6a05555c2c7d338aaab82a718d8b159b9",
    }
    for filename, digest in files.items():
        (ws.client / filename).write_bytes(checked(archive.client / filename, digest))
    bridge = out / "kartsim-gym-resets.ts"
    bridge.write_bytes(checked(ROOT / "src/kartsim_gym/_js" / bridge.name, OBSERVER))
    registration = freeze(
        out / "plan.json",
        {
            "reference": GAP_REPORT,
            "counters": COUNTERS,
            "pin": KARTSIM_COMMIT,
            "teachers": plan["teachers"],
            "track": TRACK,
            "files": files,
            "seed": plan["seed"],
            "kart": 0,
            "engine": "js",
            "bundle": BUNDLE,
            "observer": OBSERVER,
            "cpu_limit": LIMIT,
            "gate": "all six greedy terminals and every original rescue tick; direct branches only",
        },
    )
    traces = {}
    for name, data in actors.items():
        row, packets = control(ws, TRACK, name, policy(io.BytesIO(data)), start_limit=LIMIT - 20)
        logs = (ws.client / "counts.jsonl").read_text().splitlines()
        if len(logs) != len(traces) + 1:
            raise ValueError("missing or duplicate counter log")
        log = json.loads(logs[-1])
        row["rescues"] = len(check_counter(log, 0, row["decisions"]))
        if (row, log) != expected[name]:
            raise ValueError(f"R26 control drift: {name}")
        budget(LIMIT - 20)
        measured, _, progress = replay(ws, bridge, row, packets)
        hits = (out / "hits.json").rename(out / f"hits-{name}.json")
        traces[name] = row, log, measured, json.loads(hits.read_bytes()), progress
        print(name, row["decisions"], cpu_seconds(), flush=True)
    budget(LIMIT)
    result = reconcile(expected, traces)
    digest = freeze(
        out / "summary.json", {"plan_sha256": registration, **result, "cpu_s": cpu_seconds()}
    )
    print(result["decisions"], result["causes"], result["terminals"], digest)


if __name__ == "__main__":
    tyro.cli(run)
