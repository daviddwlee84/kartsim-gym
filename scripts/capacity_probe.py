"""Fixed-data diagnostic for fitting a state teacher. This is not PPO or race evaluation."""

from __future__ import annotations

import json
import time
from itertools import product
from pathlib import Path

import torch
import tyro
from torch import nn
from torch.nn import functional as F

from kartsim_gym import KARTSIM_COMMIT, actions
from kartsim_gym.baselines.student import distillation_loss, greedy
from kartsim_gym.manifest import file_sha256
from kartsim_gym.protocol import OBS_DIM

if __package__:
    from .distill import agreement, load_split, prepared
else:
    from distill import agreement, load_split, prepared

WIDTHS = (128, 256, 512)
RATES = (3e-4, 1e-3)
OPTIMIZERS = {"adam": (torch.optim.Adam, 0.0), "adamw": (torch.optim.AdamW, 0.01)}
SEEDS = (11, 21)
EPOCHS = (2, 8, 32)
BATCH = 256


def dataset(folder):
    meta = json.loads((folder / "dataset.json").read_text())
    races = meta["races"]
    if not (
        meta["schema"] == "aligned-teacher-v1"
        and meta["pin"] == meta["checkout"] == KARTSIM_COMMIT
        and meta["track"] == "village_R01"
        and [(r["seed"], r["split"]) for r in races]
        == [(71, "train"), (72, "train"), (73, "train"), (74, "validation")]
        and len({r["sha256"] for r in races}) == 4
        and len({r["file"] for r in races}) == 4
    ):
        raise ValueError("expected disjoint aligned home races, train 71-73 and validation 74")
    x, y, _ = load_split(folder, races, "train", "state", 1)
    vx, vy, _ = load_split(folder, races, "validation", "state", 1)
    if any(t.dtype != torch.float32 or not torch.isfinite(t).all() for t in (x, y, vx, vy)):
        raise ValueError("expected finite float32 state and logits")
    stats = (x.mean(0), x.std(0, unbiased=False).clamp_min(1e-3))
    return (prepared(x, stats), y), (prepared(vx, stats), vy), meta


@torch.no_grad()
def metrics(logits, teacher):
    by_head = {}
    for name, student, target in zip(
        actions.HEAD_NAMES,
        logits.split(actions.HEADS, 1),
        teacher.split(actions.HEADS, 1),
        strict=True,
    ):
        by_head[name] = F.kl_div(
            student.log_softmax(1), target.log_softmax(1), reduction="batchmean", log_target=True
        ).item()
    return {
        "kl": sum(by_head.values()) / len(by_head),
        "kl_by_head": by_head,
        **agreement(greedy(logits), greedy(teacher)),
    }


def fit(train, validation, width, lr, optimizer, seed):
    x, y = train
    vx, vy = validation
    torch.manual_seed(seed)
    shuffle = torch.Generator().manual_seed(seed)
    model = nn.Sequential(
        nn.Linear(OBS_DIM, width),
        nn.Tanh(),
        nn.Linear(width, width),
        nn.Tanh(),
        nn.Linear(width, sum(actions.HEADS)),
    )
    factory, decay = OPTIMIZERS[optimizer]
    opt = factory(model.parameters(), lr=lr, weight_decay=decay)
    curve = []
    updates = 0
    for epoch in range(1, EPOCHS[-1] + 1):
        for ids in torch.randperm(len(x), generator=shuffle).split(BATCH):
            opt.zero_grad(set_to_none=True)
            loss = distillation_loss(model(x[ids]), y[ids])
            if not torch.isfinite(loss):
                raise ValueError("non-finite training loss")
            loss.backward()
            opt.step()
            updates += 1
        if epoch in EPOCHS:
            with torch.no_grad():
                curve.append(
                    {
                        "epoch": epoch,
                        "updates": updates,
                        "train": metrics(model(x), y),
                        "validation": metrics(model(vx), vy),
                    }
                )
    return {
        "seed": seed,
        "width": width,
        "parameters": sum(p.numel() for p in model.parameters()),
        "lr": lr,
        "optimizer": optimizer,
        "weight_decay": decay,
        "curve": curve,
    }


def run(data: Path, out: Path):
    """Run a paired CPU sweep on local aligned teacher data. No checkpoints are written."""
    torch.set_num_threads(1)
    if out.exists():
        raise FileExistsError(out)
    start = time.monotonic()
    train, validation, meta = dataset(data)
    out.mkdir(parents=True, exist_ok=False)
    rows = [fit(train, validation, *config) for config in product(WIDTHS, RATES, OPTIMIZERS, SEEDS)]
    report = {
        "schema": "capacity-probe-v1",
        "pin": KARTSIM_COMMIT,
        "track": meta["track"],
        "teacher_sha256": meta["teacher_sha256"],
        "dataset_sha256": file_sha256(data / "dataset.json"),
        "race_sha256": [r["sha256"] for r in meta["races"]],
        "torch": str(torch.__version__),
        "train_rows": len(train[0]),
        "validation_rows": len(validation[0]),
        "batch": BATCH,
        "rows": rows,
        "seconds": time.monotonic() - start,
    }
    (out / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"{len(rows)} fits in {report['seconds']:.2f} s")


if __name__ == "__main__":
    tyro.cli(run)
