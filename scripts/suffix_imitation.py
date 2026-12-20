"""Compare ordinary rehearsal with verified handoff suffixes from other students."""

from __future__ import annotations

import copy
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import student_recovery_coverage as recovery
import torch
import tyro
from auxiliary_weight import WEIGHT, decision, weighted_loss
from fresh_score import panel
from ground_loss import RUNS
from matched_target_dose import score
from novel_roads import freeze
from pace_grid import checked
from recovery_rescues import build
from road_vote import cpu_seconds
from source_width import PER_ROAD, SEEDS
from target_only_fit import check_pair
from teacher_disagreement import DONOR, SOURCES, TARGET, sources

from kartsim_gym import KARTSIM_COMMIT, actions, evaluate
from kartsim_gym.baselines.student import greedy
from kartsim_gym.manifest import file_sha256

ARCHIVE = "6b7802379b9d5e88af56ca3d19c400f211e25d6887f2967972abf5c56fe42b3c"
ARMS = ("ordinary", "suffix")
UPDATES = 256
LR = 0.0001
LIMIT = 390


@torch.no_grad()
def verified_suffixes(root, teacher, actors, tracks):
    data = json.loads(checked(root / "summary.json", ARCHIVE))
    plan = json.loads(checked(root / "plan.json", data["plan_sha256"]))
    frozen = json.loads(checked(root / "prefixes.json", data["prefixes_sha256"]))
    expected = {(r["model"], r["cut"]): r["sha256"] for r in frozen["prefixes"]}
    result = recovery.summarize(data["rows"], expected)
    if (
        plan["actors"] != actors
        or plan["tracks"] != tracks
        or plan["pin"] != KARTSIM_COMMIT
        or plan["reset"] != 999
        or plan["kart"] != 0
        or plan["student_reference"] != recovery.REFERENCE
        or plan["teacher_reference"] != recovery.GAP_REPORT
        or tuple(plan["cuts"]) != recovery.CUTS
        or {str(k): v for k, v in result.items()} != data["by_cut"]
    ):
        raise ValueError("different recovery archive")
    controls = {r["model"]: r for r in frozen["controls"]}
    demos = {}
    for row in data["rows"]:
        if not row["examples"]:
            continue
        name, cut = row["model"], row["cut"]
        if name in demos or row["track"] != TARGET:
            raise ValueError("unexpected donor")
        student = json.loads(checked(root / f"{name}.json", controls[name]["commands_sha256"]))
        tape = json.loads(checked(root / f"{name}-{cut}.json", row["tape_sha256"]))
        raw = checked(root / f"{name}-{cut}.npz", row["demo_sha256"])
        with np.load(io.BytesIO(raw), allow_pickle=False) as sample:
            x, y = sample["states"], sample["logits"]
        if (
            tape[:cut] != student[:cut]
            or len(tape) != row["decisions"]
            or x.shape != (row["examples"], 82)
            or y.shape != (len(x), sum(actions.HEADS))
            or x.dtype != np.float32
            or y.dtype != np.float32
            or not np.isfinite(x).all()
            or not np.isfinite(y).all()
        ):
            raise ValueError("invalid suffix alignment")
        states, labels = torch.from_numpy(x), torch.from_numpy(y)
        actual = teacher.actor(teacher.norm(states))
        if not torch.allclose(labels, actual, rtol=1e-5, atol=1e-6) or any(
            actions.encode(greedy(t).numpy()).tolist() != tape[cut:] for t in (actual, labels)
        ):
            raise ValueError("suffix label mismatch")
        demos[name] = (states, labels)
    if set(demos) != set(recovery.STUDENTS):
        raise ValueError("incomplete suffix bank")
    return demos


def donors(student, demos):
    if student not in recovery.STUDENTS or set(demos) != set(recovery.STUDENTS):
        raise ValueError("unknown student or missing donor")
    return tuple(n for n in recovery.STUDENTS if n != student)


def batches(bank, demos, student, quantiles, arm):
    if (
        tuple(bank) != SOURCES
        or SOURCES[-1] != TARGET
        or arm not in ARMS
        or quantiles.shape != (len(SOURCES), PER_ROAD)
    ):
        raise ValueError("unmatched batch")

    def take(pair, q):
        x, y = pair
        idx = (q * len(x)).long()
        return x[idx], y[idx]

    parts = [take(bank[t], q) for t, q in zip(SOURCES[:-1], quantiles[:-1], strict=True)]
    if arm == "ordinary":
        parts.append(take(bank[TARGET], quantiles[-1]))
    else:
        names = donors(student, demos)
        if PER_ROAD % len(names):
            raise ValueError("unbalanced suffix block")
        for name, q in zip(names, quantiles[-1].chunk(len(names)), strict=True):
            parts.append(take(demos[name], q))
    return tuple(torch.cat(block) for block in zip(*parts, strict=True))


def fit(parent, bank, demos, student, quantiles, arm, dest, *, batch_fn=batches):
    net = copy.deepcopy(parent).train()
    optimizer = torch.optim.Adam(net.actor.parameters(), lr=LR)
    for q in quantiles:
        x, y = batch_fn(bank, demos, student, q, arm)
        loss = weighted_loss(net.actor(net.norm(x)), y, "quarter")
        if not torch.isfinite(loss):
            raise ValueError("invalid imitation loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    check_pair(parent, net)
    if not all(torch.isfinite(t).all() for t in net.state_dict().values()):
        raise ValueError("nonfinite student")
    torch.save(net.state_dict(), dest)
    return file_sha256(dest)


def run(out: Path):
    torch.set_num_threads(1)
    out = out.resolve()
    if out.parent != RUNS or not out.name.startswith("suffix-imitation"):
        raise ValueError("use a fresh runs/suffix-imitation* folder")
    _, target_tracks, _, _, teacher, students, actors = recovery.inputs()
    demos = verified_suffixes(
        RUNS / "student-recovery-coverage-r32", teacher, actors, target_tracks
    )
    bank, _, weights = sources()
    roads, groups, _, hashes = panel(RUNS / "fold-screen-a", RUNS / "fold-drive-a")
    tracks = {t: hashes[t] for t in SOURCES}
    if (
        tracks[TARGET] != target_tracks[TARGET]
        or weights[DONOR] != actors[DONOR]
        or set(bank) & groups.keys()
        or tuple(students) != tuple(f"quarter-{s}" for s in SEEDS)
        or evaluate.EVAL_SEED != 999
    ):
        raise ValueError("different source registration")
    out.mkdir(exist_ok=False)
    samples = {
        s: torch.rand(
            (UPDATES, len(SOURCES), PER_ROAD), generator=torch.Generator().manual_seed(33000 + s)
        )
        for s in SEEDS
    }
    digest = freeze(
        out / "plan.json",
        {
            "pin": KARTSIM_COMMIT,
            "archive": ARCHIVE,
            "actors": actors,
            "teachers": weights,
            "tracks": tracks,
            "reset": 999,
            "kart": 0,
            "arms": ARMS,
            "updates": UPDATES,
            "lr": LR,
            "per_road": PER_ROAD,
            "seeds": SEEDS,
            "auxiliary_multiplier": WEIGHT,
            "cpu_limit": LIMIT,
            "donors": {n: donors(n, demos) for n in students},
            "draws": {
                s: hashlib.sha256(q.numpy().tobytes()).hexdigest() for s, q in samples.items()
            },
            "gate": "gain strict target and retain every ordinary strict road in every seed, no handoffs",
        },
    )
    exports = {}
    for seed in SEEDS:
        student = f"quarter-{seed}"
        for arm in ARMS:
            name = f"{arm}-{seed}"
            exports[name] = fit(
                students[student], bank, demos, student, samples[seed], arm, out / f"{name}.pt"
            )
    export_hash = freeze(out / "exports.json", exports)
    ws = build(out, tracks, roads=roads)
    result = score(out, roads, ws, bank[TARGET], exports, None, arms=ARMS, limit=LIMIT)
    result.update(decision(result["pairs"]))
    if cpu_seconds() >= LIMIT:
        raise RuntimeError("budget exhausted")
    print(
        freeze(
            out / "summary.json",
            {
                "plan_sha256": digest,
                "exports_sha256": export_hash,
                **result,
                "cpu_s": cpu_seconds(),
            },
        ),
        result["pairs"],
    )


if __name__ == "__main__":
    tyro.cli(run)
