"""Pair ordinary rehearsal with one round of teacher queries on each student's visits."""

from __future__ import annotations

import json
from pathlib import Path

import anchor_transfer as transfer
import numpy as np
import torch
import tyro
from ground_loss import RUNS
from mirror_imitation import LIMIT, budget, decision, registration, score
from novel_roads import freeze
from pass_forks import checked
from recovery_rehearsal import REPLACE, fit, indices
from recovery_rescues import check_counter
from retention_anchor import LR, ROOT, UPDATES, digest
from road_vote import cpu_seconds
from source_width import PER_ROAD, SEEDS
from student_state_labels import validate_grid
from target_only_fit import load
from teacher_disagreement import SOURCES

from kartsim_gym import KARTSIM_COMMIT, actions
from kartsim_gym.baselines.student import greedy
from kartsim_gym.manifest import file_sha256

LABELS = "748d86047cf0b0bbfc33c6eded5decaa8b5495e3391f1ad5e592b50a209352ca"
ORDINARY = "44988f90d82697eaeb0b4e484f8787a922c84cf65ce567b5103c2c4680e8d5fd"
COLLECTION = RUNS / "student-state-labels-r55"
CONTROL = RUNS / "recovery-rehearsal-r43"
ARMS = ("ordinary", "visited")
NAMES = tuple(f"{a}-{s}" for a in ARMS for s in SEEDS)


def read(path, sha):
    return json.loads(checked(path, sha).read_bytes())


def visits(sources, teachers, parents):
    report = read(COLLECTION / "summary.json", LABELS)
    plan = read(COLLECTION / "plan.json", report["plan_sha256"])
    validated = validate_grid(report["rows"])
    if (
        not validated["pass"]
        or validated != {k: report[k] for k in validated}
        or plan["pin"] != KARTSIM_COMMIT
        or plan["r28"] != transfer.REPORT
        or plan["tracks"] != sources
        or plan["teachers"] != teachers
        or plan["parents"] != parents
        or (plan["kart"], plan["reset"], plan["repeat"]) != (0, 999, 2)
    ):
        raise ValueError("unmatched student label archive")
    logs = checked(COLLECTION / transfer.LOG, report["counters_sha256"]).read_bytes().splitlines()
    bank = {s: {} for s in SEEDS}
    for row, line in zip(report["rows"], logs, strict=True):
        stem = "{model}-{track}".format(**row)
        tape = read(COLLECTION / f"{stem}.json", row["tape_sha256"])
        if (
            len(tape) != row["decisions"]
            or check_counter(json.loads(line), 0, len(tape)) != row["events"]
        ):
            raise ValueError("different student history")
        n = row["labels"]
        with np.load(
            checked(COLLECTION / f"{stem}.npz", row["data_sha256"]), allow_pickle=False
        ) as data:
            x, y = (torch.from_numpy(data[k]) for k in ("states", "logits"))
        if (
            x.shape != (n, 82)
            or y.shape != (n, 13)
            or not torch.isfinite(x).all()
            or not torch.isfinite(y).all()
        ):
            raise ValueError("invalid student examples")
        if (
            int(np.count_nonzero(actions.encode(greedy(y).numpy()) != np.asarray(tape[:n])))
            != row["disagreements"]
        ):
            raise ValueError("teacher proposals changed")
        bank[row["seed"]][row["track"]] = (x, y)
    return bank


def paired_indices(bank, own, seed, original_hash):
    if tuple(bank) != SOURCES or tuple(own) != SOURCES or any(len(x) == 0 for x, _ in own.values()):
        raise ValueError("incomplete or reordered training roads")
    ordinary, visited = indices(bank, own, seed)
    if digest(ordinary) != original_hash or (PER_ROAD, REPLACE, UPDATES) != (40, 8, 256):
        raise ValueError("changed ordinary rehearsal")
    offset = sum(len(x) for x, _ in bank.values())
    for i, t in enumerate(SOURCES):
        start = i * PER_ROAD
        end = start + PER_ROAD
        added = visited[:, start : start + REPLACE]
        if added.min() < offset or added.max() >= offset + len(own[t][0]):
            raise ValueError("off-road query draw")
        if not torch.equal(ordinary[:, start + REPLACE : end], visited[:, start + REPLACE : end]):
            raise ValueError("unmatched ordinary draws")
        offset += len(own[t][0])
    return ordinary, visited


def prepare():
    bank, sources, tracks, groups, teachers, parents, _, prior = registration()
    own = visits(sources, teachers, parents)
    original = read(CONTROL / "summary.json", ORDINARY)
    old = read(CONTROL / "plan.json", original["plan_sha256"])
    exports = read(CONTROL / "exports.json", original["exports_sha256"])
    if (
        old["pin"] != KARTSIM_COMMIT
        or old["tracks"] != sources
        or old["lr"] != LR
        or old["updates"] != UPDATES
        or old["parents"] != {str(s): parents[f"w256-{s}"] for s in SEEDS}
        or old["replace"] != REPLACE
    ):
        raise ValueError("different R43 parent or optimizer budget")
    batches = {s: paired_indices(bank, own[s], s, old["draws"][str(s)][0]) for s in SEEDS}
    return bank, own, batches, sources, tracks, groups, parents, prior, exports, original["rows"]


def train(out, bank, own, batches, parents, reference):
    exports = {}
    for seed in SEEDS:
        parent_name = f"w256-{seed}"
        parent = load(ROOT / f"{parent_name}.pt", parents[parent_name])
        parts = [*bank.values(), *(own[seed][t] for t in SOURCES)]
        x, y = (torch.cat(z) for z in zip(*parts, strict=True))
        for arm, idx in zip(ARMS, batches[seed], strict=True):
            budget()
            name = f"{arm}-{seed}"
            path = out / f"{name}.pt"
            exports[name] = fit(parent, x, y, idx, path)
            if arm == "ordinary":
                expected = load(CONTROL / path.name, reference[name]).state_dict()
                actual = load(path, exports[name]).state_dict()
                if actual.keys() != expected.keys() or any(
                    not torch.equal(t, expected[k]) for k, t in actual.items()
                ):
                    raise ValueError("R43 ordinary weights changed")
    return exports


def check_controls(rows, original):
    expected = {
        (r["model"], r["track"]): r for r in original if r["cut"] is None and r["arm"] == "ordinary"
    }
    actual = {
        (r["model"], r["track"]): r
        for r in rows
        if r["model"].startswith("ordinary-") and r["track"] in SOURCES
    }
    if set(expected) != set(actual) or len(actual) != len(SEEDS) * len(SOURCES):
        raise ValueError("incomplete clean controls")
    for key, r in actual.items():
        previous = expected[key]
        if r["steps"] != previous["decisions"] or any(
            r[k] != previous[k] for k in ("seconds", "outcome", "rescues")
        ):
            raise ValueError("ordinary source outcome changed")


def results(rows, prior, sources, tracks, groups):
    report = decision(rows, sources, tracks, groups, "visited", control_arm="ordinary")
    report["vs_parent"] = {
        arm: decision(
            prior + [r for r in rows if r["model"].startswith(arm + "-")],
            sources,
            tracks,
            groups,
            arm,
        )
        for arm in ARMS
    }
    return report


def run(out: Path):
    torch.set_num_threads(1)
    out = out.resolve()
    if out.parent != RUNS or not out.name.startswith("student-state-rehearsal"):
        raise ValueError("use a fresh student-state-rehearsal directory")
    bank, own, batches, sources, tracks, groups, parents, prior, reference, original = prepare()
    out.mkdir(exist_ok=False)
    plan = freeze(
        out / "plan.json",
        {
            "pin": KARTSIM_COMMIT,
            "labels": LABELS,
            "ordinary": ORDINARY,
            "r29": transfer.ARCHIVE,
            "parents": parents,
            "sources": sources,
            "development": tracks,
            "groups": groups,
            "seeds": SEEDS,
            "arms": ARMS,
            "draws": {s: [digest(i) for i in pair] for s, pair in batches.items()},
            "lr": LR,
            "updates": UPDATES,
            "per_road": PER_ROAD,
            "replace": REPLACE,
            "reset": 999,
            "kart": 0,
            "cpu_limit": LIMIT,
            "gate": "Every seed must gain more strict development finishes than it loses and retain all ordinary strict source finishes. Report parent comparisons separately.",
        },
    )
    exports = train(out, bank, own, batches, parents, reference)
    export_hash = freeze(out / "exports.json", exports)
    rows = score(out, {**sources, **tracks}, exports, NAMES)
    check_controls(rows, original)
    report = results(rows, prior, sources, tracks, groups)
    if cpu_seconds() >= LIMIT:
        raise RuntimeError("CPU allowance exhausted")
    print(
        freeze(
            out / "summary.json",
            {
                "plan_sha256": plan,
                "exports_sha256": export_hash,
                "counters_sha256": file_sha256(out / transfer.LOG),
                "rows": rows,
                **report,
                "cpu_s": cpu_seconds(),
            },
        ),
        report["passed_seeds"],
    )


if __name__ == "__main__":
    tyro.cli(run)
