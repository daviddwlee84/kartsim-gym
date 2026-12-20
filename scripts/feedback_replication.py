"""Replicate the registered input hold on both remaining narrow actors."""

from __future__ import annotations

import json
import time
from pathlib import Path

import torch
import transfer_feedback as pilot
import tyro
from ground_loss import RUNS
from novel_roads import freeze
from pace_grid import checked
from road_vote import cpu_seconds

from kartsim_gym import KARTSIM_COMMIT
from kartsim_gym.manifest import file_sha256

REFERENCE = "35284743d04ca0d46391e4095d02817282f540cb4c5640ddf28adace82fc588b"
MODELS = ("w256-282", "w256-283")
LIMIT = 540
RULE = (
    "Repeat R34 on all ten directions per actor; hold decision 399 at 400:408. "
    "Each replication needs a live-only strict gain and no frozen-only strict gain "
    "by the original horizon. A censored frozen arm is not evidence of failure."
)


def paired(rows, tracks):
    scores = pilot.summarize(rows, tracks)
    live, frozen, exhausted = (set(scores[k]) for k in ("live", "frozen", "exhausted"))
    changed = set(scores["changed"])
    if not (live | frozen | exhausted) <= changed or frozen & exhausted:
        raise ValueError("inconsistent paired outcomes")
    live_only = sorted(live - frozen - exhausted)
    frozen_only = sorted(frozen - live)
    strict_original = {
        r["track"]
        for r in rows
        if r["status"] == "changed"
        and r["donor"]["outcome"] == "finished"
        and not r["donor"]["events"]
    }
    return {
        "scores": scores,
        "live_only": live_only,
        "frozen_only": frozen_only,
        "both": sorted(live & frozen),
        "strict_original": sorted(strict_original),
        "retained": sorted(strict_original & live),
        "lost_by_deadline": sorted(strict_original - live),
        "rescued_failures": sorted(live - strict_original),
        "pass": bool(live_only) and not frozen_only,
    }


def verify(folder, digest, model, tracks, actor, *, release=408):
    report = json.loads(checked(folder / "summary.json", digest))
    plan = json.loads(checked(folder / "plan.json", report["plan_sha256"]))
    if (
        plan["pin"] != KARTSIM_COMMIT
        or plan["archive"] != pilot.ARCHIVE
        or plan["counters"] != pilot.COUNTERS
        or plan["model"] != model
        or plan["actor"] != actor
        or plan["tracks"] != tracks
        or list(plan["tracks"]) != list(tracks)
        or plan["reset"] != 999
        or plan["kart"] != 0
        or plan["hold"] != [400, release]
    ):
        raise ValueError("different replication protocol")
    result = paired(report["rows"], tracks)
    if result["scores"] != report["scores"]:
        raise ValueError("inconsistent saved scores")
    return result


def run(out: Path):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    out = out.resolve()
    if out.parent != RUNS or not out.name.startswith("feedback-replication"):
        raise ValueError("use a new runs/feedback-replication* folder")
    if (pilot.MODEL, pilot.OFFSET, pilot.RELEASE) != ("w256-281", 400, 408):
        raise ValueError("changed R34 baseline")
    _, source, _, _ = pilot.inputs()
    tracks = source["tracks"]
    actors = {m: source["models"][m] for m in (pilot.MODEL, *MODELS)}
    baseline = verify(
        RUNS / "transfer-feedback-r34", REFERENCE, pilot.MODEL, tracks, actors[pilot.MODEL]
    )
    out.mkdir(exist_ok=False)
    registration = freeze(
        out / "plan.json",
        {
            "pin": KARTSIM_COMMIT,
            "pilot": REFERENCE,
            "actors": actors,
            "tracks": tracks,
            "models": MODELS,
            "rule": RULE,
            "limit": LIMIT,
            "shared_runner": file_sha256(Path(pilot.__file__)),
            "hold": [400, 408],
            "kart": 0,
            "reset": 999,
        },
    )
    digests = {}
    results = {}
    for model in MODELS:
        folder = out / model
        digests[model] = pilot.run_model(folder, model, RULE, LIMIT, time.monotonic())
        results[model] = verify(folder, digests[model], model, tracks, actors[model])
    if cpu_seconds() >= LIMIT:
        raise RuntimeError("no partial replication score")
    result = {
        "plan_sha256": registration,
        "reports": digests,
        "pilot": baseline,
        "replications": results,
        "passed": all(r["pass"] for r in results.values()),
        "cpu_s": cpu_seconds(),
    }
    print(freeze(out / "summary.json", result), results)


if __name__ == "__main__":
    tyro.cli(run)
