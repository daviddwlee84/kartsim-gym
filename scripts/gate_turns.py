"""Test adjacent gate-normal directions without changing the simulator interface."""

from __future__ import annotations

from pathlib import Path

import anchor_transfer as transfer
import numpy as np
import torch
import tyro
from ground_loss import RUNS
from mirror_imitation import LIMIT, budget, decision, registration, score
from novel_roads import freeze
from retention_anchor import digest
from road_vote import cpu_seconds
from source_width import LR, SEEDS, UPDATES, fit
from target_only_fit import BATCH, WIDTH, load

from kartsim_gym import KARTSIM_COMMIT, observation
from kartsim_gym.manifest import file_sha256
from kartsim_gym.protocol import OBS_DIM

EPS = 1e-6
FORWARD = [observation.index(f"gate{i}_normal_forward") for i in range(5)]
RIGHT = [observation.index(f"gate{i}_normal_right") for i in range(5)]
CHANGED = FORWARD[1:] + RIGHT[1:]
ARM = "turns"
STUDENTS = tuple(f"{ARM}-{s}" for s in SEEDS)


def relative_normals(raw):
    """Rotate each horizontal normal into its predecessor's frame, preserving length."""
    x = np.asarray(raw)
    if x.ndim < 1 or x.shape[-1] != OBS_DIM or not np.issubdtype(x.dtype, np.floating):
        raise ValueError("expected floating-point kart observations")
    if not np.isfinite(x).all():
        raise ValueError("nonfinite observation")
    f, r = x[..., FORWARD], x[..., RIGHT]
    length = np.hypot(f[..., :-1], r[..., :-1])
    # A missing horizontal reference cannot define a rotation. Keep the car frame.
    c = np.divide(f[..., :-1], length, out=np.ones_like(length), where=length > EPS)
    s = np.divide(r[..., :-1], length, out=np.zeros_like(length), where=length > EPS)
    result = x.copy()
    result[..., FORWARD[1:]] = c * f[..., 1:] + s * r[..., 1:]
    result[..., RIGHT[1:]] = c * r[..., 1:] - s * f[..., 1:]
    return result


def paired_fit(out, raw, turns, labels, indices, seed, expected):
    """Reproduce the archived control exactly and check untouched parameters."""
    budget()
    control_path = out / f"w256-{seed}.pt"
    control_log = fit(raw, labels, indices, seed, WIDTH, control_path)
    control = load(control_path, control_log["sha256"])
    reference = load(transfer.R28 / control_path.name, expected)
    expected_state = reference.state_dict()
    if any(not torch.equal(t, expected_state[k]) for k, t in control.state_dict().items()):
        raise ValueError("R28 control tensor mismatch")
    budget()
    path = out / f"{ARM}-{seed}.pt"
    log = fit(turns, labels, indices, seed, WIDTH, path)
    student = load(path, log["sha256"])
    if (
        control_log["draws"] != log["draws"]
        or control_log["actor_parameters"] != log["actor_parameters"]
    ):
        raise ValueError("different draws or capacity")
    for key, value in student.state_dict().items():
        if key.startswith("actor."):
            continue
        other = expected_state[key]
        if key in ("obs_mean", "obs_var"):
            keep = [i for i in range(OBS_DIM) if i not in CHANGED]
            value, other = value[keep], other[keep]
        if not torch.equal(value, other):
            raise ValueError(f"unexpected change outside gate directions: {key}")
    return {control_path.stem: control_log, path.stem: log}


def run(out: Path):
    torch.set_num_threads(1)
    out = out.resolve()
    if out.parent != RUNS or not out.name.startswith("gate-turns"):
        raise ValueError("use a fresh runs/gate-turns* directory")
    bank, sources, tracks, groups, teachers, parents, indices, prior = registration()
    raw, labels = (torch.cat(parts) for parts in zip(*bank.values(), strict=True))
    turns = torch.from_numpy(relative_normals(raw.numpy()))
    fallback = int((torch.hypot(raw[:, FORWARD[:-1]], raw[:, RIGHT[:-1]]) <= EPS).sum())
    out.mkdir(exist_ok=False)
    plan = freeze(
        out / "plan.json",
        {
            "pin": KARTSIM_COMMIT,
            "r28": transfer.REPORT,
            "r29": transfer.ARCHIVE,
            "teachers": teachers,
            "controls": parents,
            "sources": sources,
            "development": tracks,
            "groups": groups,
            "seeds": SEEDS,
            "width": WIDTH,
            "lr": LR,
            "updates": UPDATES,
            "batch": BATCH,
            "reset": 999,
            "kart": 0,
            "draws": {s: digest(idx) for s, idx in indices.items()},
            "raw": digest(raw),
            "turns": digest(turns),
            "labels": digest(labels),
            "transform": "adjacent-horizontal-normals-v1",
            "epsilon": EPS,
            "changed_columns": CHANGED,
            "training_fallbacks": fallback,
            "cpu_limit": LIMIT,
            "gate": "Every seed needs more strict development gains than losses and no strict source loss.",
        },
    )
    exports = {}
    for seed in SEEDS:
        exports.update(
            paired_fit(out, raw, turns, labels, indices[seed], seed, parents[f"w256-{seed}"])
        )
    export_hash = freeze(out / "exports.json", exports)
    rows = score(
        out,
        {**sources, **tracks},
        {n: exports[n]["sha256"] for n in STUDENTS},
        STUDENTS,
        transform=relative_normals,
    )
    result = decision(prior + rows, sources, tracks, groups, ARM)
    if cpu_seconds() >= LIMIT:
        raise RuntimeError("CPU budget exhausted")
    print(
        freeze(
            out / "summary.json",
            {
                "plan_sha256": plan,
                "exports_sha256": export_hash,
                "counters_sha256": file_sha256(out / transfer.LOG),
                "rows": prior + rows,
                **result,
                "cpu_s": cpu_seconds(),
            },
        ),
        result["passed_seeds"],
    )


if __name__ == "__main__":
    tyro.cli(run)
