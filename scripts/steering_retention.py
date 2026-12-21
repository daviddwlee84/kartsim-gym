"""Reproduce the R87 Right successes and measure retention on all clean R68 roads."""

from __future__ import annotations

import time
from collections import Counter
from itertools import product
from pathlib import Path
from statistics import median

import coverage_complement as coverage
import student_development_coverage as census
import torch
import tyro
import wall_steering as steering
from ground_loss import RUNS
from novel_roads import freeze
from road_vote import cpu_seconds
from student_recovery_coverage import prefix
from student_state_rehearsal import read
from transfer_wall_response import LOG, MODELS, WALL, ReplayLedger, strict

from kartsim_gym import KARTSIM_COMMIT
from kartsim_gym.manifest import file_sha256

R87 = RUNS / "wall-steering-r87"
REPORT = "1fa0f1d982fba4e0f68c1ecbafccb98f44e9c3fd0817a8a99a486c67c9d6cbdb"
TARGET = "village_R14"
LIMIT = 820


def select(rows, tracks):
    if len(tracks) != 59 or Counter((r["model"], r["track"]) for r in rows) != Counter(
        product(MODELS, tracks)
    ):
        raise ValueError("incomplete R68 census")
    refs = {(r["model"], r["track"]): r for r in rows}
    clean = sorted(t for t in tracks if all(strict(refs[m, t]) for m in MODELS))
    if len(clean) != 16 or any(refs[m, TARGET]["outcome"] == "finished" for m in MODELS):
        raise ValueError("unexpected clean panel")
    return clean, refs


def inputs():
    stock, source, actors, _ = census.inputs()
    verified, _ = coverage.students()
    if source != verified:
        raise ValueError("R68 plan drift")
    tracks = {**source["first"], **source["second"], **source["pending"]}
    rows = read(coverage.ROOT / "summary.json", coverage.R68)["rows"]
    clean, refs = select(rows, tracks)
    report = read(R87 / "summary.json", REPORT)
    plan = read(R87 / "plan.json", report["plan_sha256"])
    if (
        plan["pin"] != KARTSIM_COMMIT
        or plan["r68"] != coverage.R68
        or plan["models"] != source["models"]
        or plan["tracks"][TARGET] != tracks[TARGET]
        or plan["duration"] != steering.DURATION
        or steering.DURATION != 8
        or plan["kart"] != 0
        or plan["reset"] != 999
    ):
        raise ValueError("R87 registration drift")
    pairs = [tuple(p) for p in plan["pairs"]]
    scores = steering.summarize(report["rows"], pairs)
    if any(report[k] != v for k, v in scores.items()) or scores["scores"]["right"]["wins"] != [
        [m, TARGET] for m in MODELS
    ]:
        raise ValueError("R87 score drift")
    old = {r["model"]: r for r in report["rows"] if r["track"] == TARGET}
    selected = {t: tracks[t] for t in [TARGET, *clean]}
    if any(file_sha256(stock.track_file(t)) != sha for t, sha in selected.items()):
        raise ValueError("changed road")
    registration = {
        "pin": KARTSIM_COMMIT,
        "r68": coverage.R68,
        "r87": REPORT,
        "target": TARGET,
        "clean": clean,
        "tracks": selected,
        "pairs": [(m, t) for t in selected for m in MODELS],
        "models": source["models"],
        "duration": 8,
        "steer": "right",
        "kart": 0,
        "reset": 999,
        "cpu_limit": LIMIT,
        "gate": "Reproduce all three R87 Right conversions; retain every strict finish on all 48 clean starts. Report misses and no-ops separately.",
    }
    return stock, registration, actors, refs, old


def trial(ledger, out, m, t, policy, ref, previous):
    live, history, tape, _ = ledger.drive(t, m, policy, "live")
    if any(ref[k] != v for k, v in live.items()):
        raise ValueError("R68 control mismatch")
    flags = [bool(x[WALL]) for _, x, _ in history[:-1]]
    cut = flags.index(True) if any(flags) else None
    actor = steering.Steer(policy, "right")
    right, branch, commands, _ = ledger.drive(t, m, actor, "right")
    if actor.cut != cut or actor.step != len(commands):
        raise ValueError("first contact drift")
    edits = []
    if cut is not None:
        if prefix(history, cut) != prefix(branch, cut) or any(e < 2 * cut for e in right["events"]):
            raise ValueError("contact prefix drift")
        edits = steering.check_actions("right", cut, actor.proposals, commands, tape)
    if not edits and (commands != tape or live != right):
        raise ValueError("miss or no-op drift")
    if t == TARGET:
        old = previous[m]
        expected = old["right"]
        if (
            cut != old["cut"]
            or any(expected[k] != v for k, v in right.items())
            or edits != expected["changes"]
            or actor.proposals != expected["proposals"]
            or [p for _, _, p in branch]
            != read(R87 / f"{m}-{t}-right-progress.json", expected["progress_sha256"])
        ):
            raise ValueError("R87 reproduction failed")
    return {
        "model": m,
        "track": t,
        "cut": cut,
        "live": live,
        "right": right,
        "changes": edits,
        "proposals": actor.proposals,
        "flags_sha256": freeze(out / f"{m}-{t}-flags.json", flags),
    }


def counts(rows):
    losses = [r["track"] for r in rows if not strict(r["right"])]
    deltas = [
        round(1000 * (r["right"]["seconds"] - r["live"]["seconds"]))
        for r in rows
        if strict(r["right"])
    ]
    return {
        "strict": len(deltas),
        "losses": losses,
        "changed": sum(bool(r["changes"]) for r in rows),
        "miss": sum(r["cut"] is None for r in rows),
        "noop": sum(r["cut"] is not None and not r["changes"] for r in rows),
        "short": sum(
            r["cut"] is not None and r["right"]["decisions"] <= r["cut"] + 8 for r in rows
        ),
        "edits": sum(len(r["changes"]) for r in rows),
        "rescues": sum(len(r["right"]["events"]) for r in rows),
        "outcomes": dict(Counter(r["right"]["outcome"] for r in rows)),
        "median_delta_ms": median(deltas) if deltas else None,
        "faster": sum(x < 0 for x in deltas),
        "slower": sum(x > 0 for x in deltas),
    }


def summarize(rows, clean):
    expected = [(m, t) for t in [TARGET, *clean] for m in MODELS]
    if (
        len(set(clean)) != 16
        or len(clean) != 16
        or TARGET in clean
        or [(r["model"], r["track"]) for r in rows] != expected
    ):
        raise ValueError("invalid retention grid")
    targets, controls = rows[: len(MODELS)], rows[len(MODELS) :]
    if not all(strict(r["live"]) for r in controls):
        raise ValueError("invalid clean reference")
    if not all(
        r["live"]["outcome"] != "finished"
        and r["cut"] is not None
        and r["changes"]
        and r["right"]["decisions"] > r["cut"] + 8
        and strict(r["right"])
        for r in targets
    ):
        raise ValueError("invalid conversion control")
    overall = counts(controls)
    return {
        "all": overall,
        "models": {m: counts([r for r in controls if r["model"] == m]) for m in MODELS},
        "pass": overall["strict"] == 48,
    }


@torch.inference_mode()
def run(out: Path):
    torch.set_num_threads(1)
    start = time.monotonic()
    out = out.resolve()
    if out.parent != RUNS or not out.name.startswith("steering-retention-") or out.exists():
        raise ValueError("use a fresh runs/steering-retention-* directory")
    stock, plan, actors, refs, old = inputs()
    out.mkdir(exist_ok=False)
    digest = freeze(out / "plan.json", plan)
    ledger = ReplayLedger(out, plan["tracks"], stock, LIMIT)
    rows = [trial(ledger, out, m, t, actors[m], refs[m, t], old) for m, t in plan["pairs"]]
    result = summarize(rows, plan["clean"])
    cpu = cpu_seconds()
    if cpu >= LIMIT or ledger.races != 102:
        raise RuntimeError("incomplete study or CPU allowance exhausted")
    print(
        freeze(
            out / "summary.json",
            {
                "plan_sha256": digest,
                "counters_sha256": file_sha256(out / LOG),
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
