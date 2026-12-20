"""Replace target labels only within the same pre-action progress band."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import student_recovery_coverage as recovery
import suffix_coverage as coverage
import suffix_imitation as training
import torch
import tyro
from auxiliary_weight import decision
from fresh_score import panel
from ground_loss import RUNS
from matched_target_dose import score
from novel_roads import freeze
from pace_grid import checked
from recovery_rescues import build
from road_vote import cpu_seconds
from source_width import PER_ROAD, SEEDS
from target_only_fit import load
from teacher_disagreement import DONOR, SOURCES, TARGET, sources

from kartsim_gym import KARTSIM_COMMIT, evaluate

COVERAGE = "fc61375743b560fe7372b31d5bc39634614707eac660bbaa6958f9c32e55ba23"
ARMS = ("ordinary", "matched")
LIMIT = 420


def replacements(student, progress, q, seed):
    """For each ordinary draw choose a uniform row from the eligible donor pool."""
    names = training.donors(student, {n: progress[n] for n in recovery.STUDENTS})
    if (
        q.ndim != 2
        or q.shape[1] != PER_ROAD
        or not torch.isfinite(q).all()
        or (q < 0).any()
        or (q >= 1).any()
    ):
        raise ValueError("invalid target quantiles")
    ordinary = progress[DONOR]
    pool = np.concatenate([progress[n] for n in names])
    if not np.isfinite(pool).all() or not np.isfinite(ordinary).all():
        raise ValueError("invalid progress")
    original = ordinary[(q * len(ordinary)).long().numpy()]
    requested = np.searchsorted(coverage.EDGES, original, side="right")
    available = np.searchsorted(coverage.EDGES, pool, side="right")
    rng = np.random.default_rng(34000 + seed)
    selected = np.full(requested.shape, -1, dtype=np.int64)
    for band in range(len(coverage.EDGES) + 1):
        candidates = np.flatnonzero(available == band)
        mask = requested == band
        if len(candidates):
            selected[mask] = rng.choice(candidates, size=int(mask.sum()), replace=True)
    use = selected >= 0
    if not np.array_equal(available[selected[use]], requested[use]):
        raise ValueError("progress band changed")
    sizes = np.cumsum([len(progress[n]) for n in names])
    stats = {
        "donors": list(names),
        "ordinary": coverage.histogram(original.ravel()),
        "replaced": int(use.sum()),
        "kept": int((~use).sum()),
        "by_donor": {
            n: int(((selected >= start) & (selected < stop)).sum())
            for n, start, stop in zip(names, [0, *sizes[:-1]], sizes, strict=True)
        },
        "kept_by_band": np.bincount(requested[~use], minlength=len(coverage.EDGES) + 1).tolist(),
        "selection_sha256": hashlib.sha256(selected.astype("<i8").tobytes()).hexdigest(),
    }
    return torch.from_numpy(selected), stats


class Matched:
    def __init__(self, student, demos, draws, selected):
        names = training.donors(student, demos)
        self.pool = tuple(
            torch.cat(parts) for parts in zip(*(demos[n] for n in names), strict=True)
        )
        self.student = student
        self.draws = draws
        self.selected = selected
        self.step = 0

    def __call__(self, bank, demos, student, q, arm):
        if (
            arm != "matched"
            or student != self.student
            or self.step >= len(self.draws)
            or not torch.equal(q, self.draws[self.step])
        ):
            raise ValueError("different paired draw")
        x, y = training.batches(bank, demos, student, q, "ordinary")
        indices = self.selected[self.step]
        mask = indices >= 0
        for batch, pool in zip((x, y), self.pool, strict=True):
            batch[-PER_ROAD:][mask] = pool[indices[mask]]
        self.step += 1
        return x, y


def recover_progress(roads, refs, tape, bank, demos):
    root = RUNS / "student-recovery-coverage-r32"
    ref = json.loads(checked(root / "summary.json", training.ARCHIVE))
    progress = {DONOR: coverage.replay_progress(roads, refs[DONOR], tape, bank[TARGET][0])}
    for row in ref["rows"]:
        if row["examples"]:
            name = row["model"]
            commands = json.loads(
                checked(root / "{model}-{cut}.json".format(**row), row["tape_sha256"])
            )
            progress[name] = coverage.replay_progress(roads, row, commands, demos[name][0])
    return progress


def run(out: Path):
    torch.set_num_threads(1)
    out = out.resolve()
    if out.parent != RUNS or not out.name.startswith("progress-matched-suffix"):
        raise ValueError("use a fresh runs/progress-matched-suffix* directory")
    root = RUNS / "suffix-imitation-r33"
    old = json.loads(checked(root / "summary.json", coverage.REFERENCE))
    plan = json.loads(checked(root / "plan.json", old["plan_sha256"]))
    baseline = json.loads(checked(root / "exports.json", old["exports_sha256"]))
    audit = json.loads(checked(RUNS / "suffix-coverage-r33/summary.json", COVERAGE))
    roads, target_tracks, refs, tape, teacher, students, actors = recovery.inputs()
    demos = training.verified_suffixes(
        RUNS / "student-recovery-coverage-r32", teacher, actors, target_tracks
    )
    bank, _, weights = sources()
    _, groups, _, hashes = panel(RUNS / "fold-screen-a", RUNS / "fold-drive-a")
    tracks = {t: hashes[t] for t in SOURCES}
    if (
        plan["pin"] != KARTSIM_COMMIT
        or plan["actors"] != actors
        or plan["teachers"] != weights
        or plan["archive"] != training.ARCHIVE
        or plan["tracks"] != tracks
        or tracks[TARGET] != target_tracks[TARGET]
        or set(bank) & groups.keys()
        or tuple(bank) != SOURCES
        or SOURCES[-1] != TARGET
        or evaluate.EVAL_SEED != 999
        or plan["updates"] != training.UPDATES
        or plan["lr"] != training.LR
        or plan["per_road"] != PER_ROAD
        or tuple(plan["seeds"]) != SEEDS
        or plan["auxiliary_multiplier"] != training.WEIGHT
    ):
        raise ValueError("different R33 inputs")
    out.mkdir(exist_ok=False)
    digest = freeze(
        out / "plan.json",
        {
            "pin": KARTSIM_COMMIT,
            "baseline": coverage.REFERENCE,
            "coverage": COVERAGE,
            "arms": ARMS,
            "edges": coverage.EDGES,
            "seeds": SEEDS,
            "limit": LIMIT,
            "rng_offset": 34000,
            "rule": "pool other students within each band; keep ordinary draws in missing bands; no teacher during evaluation",
            "gate": "strict target gain and no paired strict losses for every seed",
        },
    )
    progress = recover_progress(roads, refs, tape, bank, demos)
    if {n: coverage.histogram(p) for n, p in progress.items()} != audit["available"]:
        raise ValueError("different trajectory coverage")
    exports, selection = {}, {}
    for seed in SEEDS:
        student = f"quarter-{seed}"
        q = torch.rand(
            (training.UPDATES, len(SOURCES), PER_ROAD),
            generator=torch.Generator().manual_seed(33000 + seed),
        )
        if hashlib.sha256(q.numpy().tobytes()).hexdigest() != plan["draws"][str(seed)]:
            raise ValueError("different R33 draws")
        idx, stats = replacements(student, progress, q[:, -1, :], seed)
        if (
            stats["donors"] != plan["donors"][student]
            or stats["ordinary"] != audit["students"][student]["ordinary"]
        ):
            raise ValueError("different donor or target histogram")
        selection[student] = stats
        ordinary = f"ordinary-{seed}"
        path = out / f"{ordinary}.pt"
        exports[ordinary] = training.fit(
            students[student], bank, demos, student, q, "ordinary", path
        )
        actual = load(path, exports[ordinary]).state_dict()
        expected = load(root / path.name, baseline[ordinary]).state_dict()
        if any(not torch.equal(actual[k], t) for k, t in expected.items()):
            raise ValueError("ordinary weights differ from R33")
        matched = f"matched-{seed}"
        sampler = Matched(student, demos, q, idx)
        exports[matched] = training.fit(
            students[student],
            bank,
            demos,
            student,
            q,
            "matched",
            out / f"{matched}.pt",
            batch_fn=sampler,
        )
        if sampler.step != training.UPDATES:
            raise ValueError("partial draw sequence")
    export_hash = freeze(out / "exports.json", exports)
    selection_hash = freeze(out / "selection.json", selection)
    ws = build(out, tracks, roads=roads)
    result = score(out, roads, ws, bank[TARGET], exports, None, arms=ARMS, limit=LIMIT)
    for data in (old, result):
        if len([r for r in data["rows"] if r["model"].startswith("ordinary-")]) != 18:
            raise ValueError("incomplete controls")
    if any(r not in old["rows"] for r in result["rows"] if r["model"].startswith("ordinary-")):
        raise ValueError("ordinary race mismatch")
    result.update(decision(result["pairs"]))
    if cpu_seconds() >= LIMIT:
        raise RuntimeError("budget exhausted")
    print(
        freeze(
            out / "summary.json",
            {
                "plan_sha256": digest,
                "exports_sha256": export_hash,
                "selection_sha256": selection_hash,
                **result,
                "cpu_s": cpu_seconds(),
            },
        ),
        result["pairs"],
    )


if __name__ == "__main__":
    tyro.cli(run)
