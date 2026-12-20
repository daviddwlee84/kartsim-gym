"""Reconstruct pre-action progress and the actual R33 training draw distribution."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import student_recovery_coverage as recovery
import suffix_imitation as training
import torch
import tyro
from ground_loss import RUNS
from novel_roads import freeze
from pace_grid import checked
from road_vote import cpu_seconds
from source_width import PER_ROAD, SEEDS
from stall_trace import control
from teacher_disagreement import DONOR, SOURCES, TARGET, sources

from kartsim_gym import KARTSIM_COMMIT, actions

REFERENCE = "f446debbd0eec325ad928d0b73be6664ae8b5a50153c13124d9862119a8a547d"
EDGES = tuple(range(0, 5001, 500))
LIMIT = 80


def histogram(progress):
    values = np.asarray(progress)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all():
        raise ValueError("invalid pre-action progress")
    # Include underflow and overflow. Never discard a reversal or clamp it to the start.
    return np.bincount(
        np.searchsorted(EDGES, values, side="right"), minlength=len(EDGES) + 1
    ).tolist()


def replay_progress(roads, row, commands, states):
    cut = row.get("cut", 0)
    if (
        row["rescues"]
        or row["outcome"] != "finished"
        or len(commands) != row["decisions"]
        or len(states) != len(commands) - cut
    ):
        raise ValueError("unexpected archived trajectory")
    stream = iter(commands)

    def scripted(_):
        return np.asarray([actions.decode(next(stream))], dtype=np.int64)

    actual, packets = control(roads, TARGET, row["model"], scripted, start_limit=LIMIT - 12)
    if (
        any(
            actual[k] != row[k]
            for k in ("model", "track", "outcome", "decisions", "seconds", "progress_m")
        )
        or [a for a, _, _ in packets[1:]] != commands
    ):
        raise ValueError("archived finish mismatch")
    if cut and recovery.prefix(packets, cut) != row["prefix"]:
        raise ValueError("student prefix mismatch")
    observed = np.stack([o for _, o, _ in packets[cut:-1]])
    if observed.tobytes() != states.numpy().tobytes():
        raise ValueError("pre-action state mismatch")
    return np.asarray([p for _, _, p in packets[cut:-1]], dtype=np.float64)


def recount(student, progress, quantiles):
    names = training.donors(student, {n: progress[n] for n in recovery.STUDENTS})
    if quantiles.shape != (training.UPDATES, len(SOURCES), PER_ROAD) or PER_ROAD % len(names):
        raise ValueError("unexpected target draws")
    q = quantiles[:, -1, :]
    if not torch.isfinite(q).all() or (q < 0).any() or (q >= 1).any():
        raise ValueError("invalid quantiles")

    def take(name, u):
        values = progress[name]
        return values[(u * len(values)).long().numpy().ravel()]

    ordinary = take(DONOR, q)
    suffix = np.concatenate(
        [take(n, v) for n, v in zip(names, q.chunk(len(names), dim=1), strict=True)]
    )
    return {
        "donors": list(names),
        "ordinary": histogram(ordinary),
        "suffix": histogram(suffix),
        "available": histogram(np.concatenate([progress[n] for n in names])),
    }


@torch.no_grad()
def run(out: Path):
    torch.set_num_threads(1)
    out = out.resolve()
    if out.parent != RUNS or not out.name.startswith("suffix-coverage"):
        raise ValueError("use a fresh runs/suffix-coverage* directory")
    root = RUNS / "student-recovery-coverage-r32"
    prior = RUNS / "suffix-imitation-r33"
    report = json.loads(checked(prior / "summary.json", REFERENCE))
    plan = json.loads(checked(prior / "plan.json", report["plan_sha256"]))
    original = json.loads(checked(root / "summary.json", training.ARCHIVE))
    roads, tracks, refs, teacher_tape, teacher, _, actors = recovery.inputs()
    demos = training.verified_suffixes(root, teacher, actors, tracks)
    bank, _, weights = sources()
    if (
        plan["archive"] != training.ARCHIVE
        or plan["actors"] != actors
        or plan["teachers"] != weights
        or plan["pin"] != KARTSIM_COMMIT
        or plan["tracks"][TARGET] != tracks[TARGET]
        or tuple(plan["seeds"]) != SEEDS
        or plan["updates"] != training.UPDATES
        or plan["per_road"] != PER_ROAD
        or tuple(plan["tracks"]) != SOURCES
        or SOURCES[-1] != TARGET
    ):
        raise ValueError("training lineage mismatch")
    out.mkdir(exist_ok=False)
    digest = freeze(
        out / "plan.json",
        {
            "training": REFERENCE,
            "demonstrations": training.ARCHIVE,
            "pin": KARTSIM_COMMIT,
            "edges": EDGES,
            "limit": LIMIT,
            "rule": "pre-action episode progress in left-closed bands; include underflow, overflow and empty bands",
        },
    )
    progress = {DONOR: replay_progress(roads, refs[DONOR], teacher_tape, bank[TARGET][0])}
    for row in original["rows"]:
        if not row["examples"]:
            continue
        name = row["model"]
        file = root / "{model}-{cut}.json".format(**row)
        commands = json.loads(checked(file, row["tape_sha256"]))
        progress[name] = replay_progress(roads, row, commands, demos[name][0])
    results = {}
    for seed in SEEDS:
        student = f"quarter-{seed}"
        u = torch.rand(
            (training.UPDATES, len(SOURCES), PER_ROAD),
            generator=torch.Generator().manual_seed(33000 + seed),
        )
        if hashlib.sha256(u.numpy().tobytes()).hexdigest() != plan["draws"][str(seed)]:
            raise ValueError("R33 draw digest mismatch")
        results[student] = recount(student, progress, u)
        if results[student]["donors"] != plan["donors"][student]:
            raise ValueError("different suffix sources")
    if cpu_seconds() >= LIMIT:
        raise RuntimeError("analysis budget exceeded")
    summary = {
        "plan_sha256": digest,
        "available": {n: histogram(p) for n, p in progress.items()},
        "ranges": {n: [float(p.min()), float(p.max())] for n, p in progress.items()},
        "students": results,
        "cpu_s": cpu_seconds(),
    }
    print(freeze(out / "summary.json", summary), summary)


if __name__ == "__main__":
    tyro.cli(run)
