"""Matched camera fine-tuning with a specialist or a per-head teacher mixture."""

from __future__ import annotations

import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
import tyro
from dagger_study import BATCH, HISTORY, MODE, evaluate
from distill import train

from kartsim_gym import KARTSIM_COMMIT, actions
from kartsim_gym.baselines.ppo import Policy
from kartsim_gym.baselines.student import greedy
from kartsim_gym.manifest import file_sha256
from kartsim_gym.protocol import OBS_DIM

ATOL = 5e-5  # Batch inference vs the collector's single-state float32 forward passes.
LR = 1e-4


def teacher(path):
    # The multi-track checkpoint includes a NumPy float64 training statistic.
    with torch.serialization.safe_globals(
        [np._core.multiarray.scalar, np.dtype, np.dtypes.Float64DType]
    ):
        saved = torch.load(path, map_location="cpu", weights_only=True)
    if tuple(saved["heads"]) != actions.HEADS:
        raise ValueError("incompatible teacher heads")
    model = Policy(heads=saved["heads"])
    model.load_state_dict(saved["policy"])
    return model.eval()


def mix_logits(specialist, generalist, weight):
    """Log of the arithmetic probability pool; weight is the generalist share."""
    if not 0 <= weight <= 1 or specialist.shape != generalist.shape:
        raise ValueError("expected aligned teachers and a weight in [0, 1]")
    a = specialist.split(actions.HEADS, dim=-1)
    b = generalist.split(actions.HEADS, dim=-1)
    # Work in log space so even very unlikely actions keep finite log targets.
    left = math.log1p(-weight) if weight < 1 else -math.inf
    right = math.log(weight) if weight else -math.inf
    return torch.cat(
        [
            torch.logaddexp(x.log_softmax(-1) + left, y.log_softmax(-1) + right)
            for x, y in zip(a, b, strict=True)
        ],
        dim=-1,
    )


def disagreement(different):
    """Fraction of decisions with different greedy choices, not sampled actions."""
    any_head = different.any(dim=1)
    return {
        "samples": len(different),
        "count": int(any_head.sum()),
        "fraction": int(any_head.sum()) / len(different),
        "by_head": dict(zip(actions.HEAD_NAMES, different.double().mean(0).tolist(), strict=True)),
    }


@torch.no_grad()
def relabel(data, rows, work, specialist, generalist, weight):
    """Only change training labels. Keep validation against the same recorded specialist."""
    mixed_rows = []
    differences = {"train": [], "validation": []}
    max_error = 0.0
    for i, row in enumerate(rows):
        path = data / row["file"]
        if path.resolve().parent != data.resolve() or file_sha256(path) != row["sha256"]:
            raise ValueError("invalid demonstration file")
        with np.load(path, allow_pickle=False) as race:
            frames = race[MODE]
            states = torch.from_numpy(race["state"])
            recorded = torch.from_numpy(race["logits"])
        n = row["decisions"]
        if (
            n < 1
            or frames.shape != (n, 27, 48, 3)
            or frames.dtype != np.uint8
            or states.shape != (n, OBS_DIM)
            or recorded.shape != (n, sum(actions.HEADS))
            or not torch.isfinite(states).all()
        ):
            raise ValueError("invalid aligned race")
        logits = specialist.actor(specialist.norm(states))
        if not torch.isfinite(logits).all() or not torch.allclose(
            logits, recorded, rtol=0, atol=ATOL
        ):
            raise ValueError("specialist logits do not match demonstrations")
        max_error = max(max_error, (logits - recorded).abs().max().item())
        other = generalist.actor(generalist.norm(states))
        if not torch.isfinite(other).all():
            raise ValueError("non-finite generalist logits")
        split = row["split"]
        differences[split].append(greedy(recorded) != greedy(other))
        targets = mix_logits(recorded, other, weight) if split == "train" else recorded
        dest = work / f"race-{i}.npz"
        np.savez(dest, camera_rgb=frames, logits=targets.numpy())
        mixed_rows.append({**row, "file": dest.name, "sha256": file_sha256(dest)})
    return mixed_rows, max_error, {k: disagreement(torch.cat(v)) for k, v in differences.items()}


def study(
    data: Path,
    specialist: Path,
    generalist: Path,
    initial: Path,
    out: Path,
    weight: float = 0.5,
    epochs: int = 1,
    seed: int = 101,
):
    """Run a fixed-budget CPU ablation on the adaptation track, not a transfer test."""
    if not 0 < weight < 1 or epochs < 1 or seed < 0:
        raise ValueError("need an interior mixture, positive epochs and nonnegative seed")
    torch.set_num_threads(1)
    manifest = data / "dataset.json"
    meta = json.loads(manifest.read_text())
    rows = meta["races"]
    if (
        meta["schema"] != "aligned-teacher-v1"
        or meta["pin"] != KARTSIM_COMMIT
        or meta["checkout"] != KARTSIM_COMMIT
        or meta["teacher_sha256"] != file_sha256(specialist)
        or file_sha256(generalist) == meta["teacher_sha256"]
        or {r["split"] for r in rows} != {"train", "validation"}
        or len({r["sha256"] for r in rows}) != len(rows)
    ):
        raise ValueError("incompatible teachers, simulator or split")
    out.mkdir(parents=True, exist_ok=False)
    report = {
        "schema": "camera-multi-teacher-v1",
        "track": meta["track"],
        "dataset_sha256": file_sha256(manifest),
        "specialist_sha256": meta["teacher_sha256"],
        "generalist_sha256": file_sha256(generalist),
        "initial_sha256": file_sha256(initial),
        "generalist_weight": weight,
        "specialist_atol": ATOL,
        "validation_target": "specialist",
        "seed": seed,
        "epochs": epochs,
        "batch_size": BATCH,
        "lr": LR,
        "history": HISTORY,
        "torch": str(torch.__version__),
        "device": "cpu",
        "results": {},
    }
    with TemporaryDirectory(dir=out) as scratch:
        work = Path(scratch)
        mixed, error, rates = relabel(
            data, rows, work, teacher(specialist), teacher(generalist), weight
        )
        report.update(specialist_max_abs_error=error, greedy_disagreement=rates)
        print("Teacher disagreement:", rates, flush=True)
        for name, folder, examples in (("specialist", data, rows), ("mixture", work, mixed)):
            dest = out / f"{name}.pt"
            fit = train(
                folder, examples, MODE, HISTORY, epochs, BATCH, seed, dest, initial=initial, lr=LR
            )
            n = rates["train"]["samples"]
            if fit["train_samples"] != n or fit["updates"] != math.ceil(n / BATCH) * epochs:
                raise RuntimeError("mismatched training budget")
            report["results"][name] = {"fit": fit}
    # evaluate constructs a fresh camera-only student for each distill.rollout.
    for name, result in report["results"].items():
        result["races"] = evaluate(meta["track"], out / f"{name}.pt")
        print(name, result, flush=True)
    (out / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    tyro.cli(study)
