"""Use past per-road KL to weight the next unmodified six-road training batch."""

from __future__ import annotations

from pathlib import Path

import anchor_transfer as transfer
import torch
import tyro
from ground_loss import RUNS
from mirror_imitation import LIMIT, budget, decision, registration, score
from novel_roads import freeze
from retention_anchor import digest
from road_vote import cpu_seconds
from source_width import LR, PER_ROAD, SEEDS, UPDATES, fit
from target_only_fit import BATCH, WIDTH, check_pair, load
from teacher_disagreement import SOURCES

from kartsim_gym import KARTSIM_COMMIT
from kartsim_gym.baselines.student import distillation_loss
from kartsim_gym.manifest import file_sha256

ARM = "adaptive"
STUDENTS = tuple(f"{ARM}-{s}" for s in SEEDS)
DECAY = 0.95
TEMPERATURE = 1.0


class RoadLoss:
    def __init__(self):
        self.ema = torch.zeros(len(SOURCES))
        self.history = []

    def __call__(self, logits, labels):
        if logits.shape != (BATCH, 13) or labels.shape != logits.shape:
            raise ValueError("expected six 40-example blocks")
        weights = torch.softmax(self.ema / TEMPERATURE, dim=0)
        losses = torch.stack(
            [
                distillation_loss(predicted, target)
                for predicted, target in zip(
                    logits.split(PER_ROAD), labels.split(PER_ROAD), strict=True
                )
            ]
        )
        # Preserve the original reduction exactly on the first (uniform) update.
        loss = distillation_loss(logits, labels) if not self.history else weights.dot(losses)
        self.history.append({"weights": weights.tolist(), "kl": losses.detach().tolist()})
        self.ema = DECAY * self.ema + (1 - DECAY) * losses.detach()
        return loss


def check_blocks(indices, lengths):
    if indices.shape != (UPDATES, BATCH) or len(lengths) != len(SOURCES):
        raise ValueError("unexpected training grid")
    offset = 0
    for block, length in zip(indices.split(PER_ROAD, dim=1), lengths, strict=True):
        if block.min() < offset or block.max() >= offset + length:
            raise ValueError("mixed road blocks")
        offset += length


def paired_fit(out, x, y, indices, seed, expected):
    budget()
    path = out / f"w256-{seed}.pt"
    control = fit(x, y, indices, seed, WIDTH, path)
    baseline = load(path, control["sha256"])
    saved = load(transfer.R28 / path.name, expected).state_dict()
    if any(not torch.equal(v, saved[k]) for k, v in baseline.state_dict().items()):
        raise ValueError("R28 tensor mismatch")
    budget()
    objective = RoadLoss()
    treatment = out / f"{ARM}-{seed}.pt"
    log = fit(x, y, indices, seed, WIDTH, treatment, objective=objective)
    check_pair(baseline, load(treatment, log["sha256"]))
    if len(objective.history) != UPDATES or any(
        log[k] != control[k] for k in ("draws", "actor_parameters")
    ):
        raise ValueError("training budget drift")
    log["history_sha256"] = freeze(out / f"loss-{seed}.json", objective.history)
    return {path.stem: control, treatment.stem: log}


def run(out: Path):
    torch.set_num_threads(1)
    out = out.resolve()
    if out.parent != RUNS or not out.name.startswith("adaptive-road-loss"):
        raise ValueError("use a fresh runs/adaptive-road-loss* directory")
    bank, sources, tracks, groups, teachers, parents, indices, prior = registration()
    if tuple(bank) != SOURCES or tuple(sources) != SOURCES:
        raise ValueError("unexpected source order")
    lengths = [len(x) for x, _ in bank.values()]
    for idx in indices.values():
        check_blocks(idx, lengths)
    x, y = (torch.cat(parts) for parts in zip(*bank.values(), strict=True))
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
            "per_road": PER_ROAD,
            "engine": "js",
            "reset": 999,
            "kart": 0,
            "cpu_limit": LIMIT,
            "decay": DECAY,
            "temperature": TEMPERATURE,
            "initial_ema": 0,
            "draws": {s: digest(idx) for s, idx in indices.items()},
            "states": digest(x),
            "logits": digest(y),
            "gate": "Every seed must gain net strict development finishes and lose no strict source finishes.",
        },
    )
    exports = {}
    for seed in SEEDS:
        exports.update(paired_fit(out, x, y, indices[seed], seed, parents[f"w256-{seed}"]))
    export_hash = freeze(out / "exports.json", exports)
    new = score(out, {**sources, **tracks}, {n: exports[n]["sha256"] for n in STUDENTS}, STUDENTS)
    rows = prior + new
    result = decision(rows, sources, tracks, groups, ARM)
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
                **result,
                "cpu_s": cpu_seconds(),
            },
        ),
        result["passed_seeds"],
    )


if __name__ == "__main__":
    tyro.cli(run)
