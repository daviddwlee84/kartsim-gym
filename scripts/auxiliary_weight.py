"""Test a single, fixed reduction of the auxiliary gradients in the R30 comparison."""

from __future__ import annotations

from pathlib import Path

import torch
import tyro
from fresh_score import panel
from ground_loss import RUNS
from matched_target_dose import fit_pair, matched_indices, objective, score
from novel_roads import freeze
from recovery_rescues import build
from road_vote import cpu_seconds
from source_width import LR, PER_ROAD, SEEDS, UPDATES
from target_only_fit import BATCH, REFERENCE, WIDTH, load, reference
from teacher_disagreement import SOURCES, TARGET, sources

from kartsim_gym import KARTSIM_COMMIT, evaluate

ARMS = ("w256", "quarter")
WEIGHT = 0.25
LIMIT = 390


def weighted_loss(predicted, labels, arm):
    if arm not in ARMS:
        raise ValueError("unknown auxiliary arm")
    mixed = objective(predicted, labels, "w256")
    if arm == "w256":
        return mixed
    # Both components already include the same 40/240 target weight.
    target = objective(predicted, labels, "target40")
    return WEIGHT * mixed + (1 - WEIGHT) * target


def decision(pairs):
    if set(pairs) != set(SEEDS):
        raise ValueError("incomplete seed grid")
    passed = [s for s in SEEDS if pairs[s]["target_gain"] and not pairs[s]["lost"]]
    return {"passed_seeds": passed, "pass": len(passed) == len(SEEDS)}


def run(out: Path):
    torch.set_num_threads(1)
    out = out.resolve()
    if out.parent != RUNS or not out.name.startswith("auxiliary-weight"):
        raise ValueError("use a fresh runs/auxiliary-weight* directory")
    bank, _, weights = sources()
    roads, groups, _, hashes = panel(RUNS / "fold-screen-a", RUNS / "fold-drive-a")
    if tuple(bank) != SOURCES or set(bank) & groups.keys() or evaluate.EVAL_SEED != 999:
        raise ValueError("unexpected source split")
    tracks = {t: hashes[t] for t in SOURCES}
    root = RUNS / "source-width-r28"
    previous = reference(root, tracks, weights)
    out.mkdir(exist_ok=False)
    plan = freeze(
        out / "plan.json",
        {
            "pin": KARTSIM_COMMIT,
            "report": REFERENCE,
            "weights": weights,
            "tracks": tracks,
            "parent": None,
            "seeds": SEEDS,
            "arms": ARMS,
            "batch": BATCH,
            "target": TARGET,
            "target_per_update": PER_ROAD,
            "target_weight": PER_ROAD / BATCH,
            "auxiliary_multiplier": WEIGHT,
            "width": WIDTH,
            "lr": LR,
            "updates": UPDATES,
            "reset": evaluate.EVAL_SEED,
            "kart": 0,
            "cpu_limit": LIMIT,
            "gate": "strict target gain with no strict loss on any of the other five roads for every seed",
        },
    )
    x, y = (torch.cat(parts) for parts in zip(*bank.values(), strict=True))
    lengths = [len(a) for a, _ in bank.values()]
    exports = {}
    for seed in SEEDS:
        mixed, quarter = (f"{arm}-{seed}" for arm in ARMS)
        control = previous["models"][mixed]
        idx = matched_indices(lengths, seed, control["draws"])
        baseline = load(root / f"{mixed}.pt", control["sha256"])
        exports[mixed] = control["sha256"]
        exports[quarter] = fit_pair(
            x, y, idx, seed, baseline, out / f"{quarter}.pt", arms=ARMS, loss_fn=weighted_loss
        )
    export_hash = freeze(out / "exports.json", exports)
    ws = build(out, tracks, roads=roads)
    result = score(out, roads, ws, bank[TARGET], exports, previous, arms=ARMS, limit=LIMIT)
    result.update(decision(result["pairs"]))
    if cpu_seconds() >= LIMIT:
        raise RuntimeError("budget exceeded")
    digest = freeze(
        out / "summary.json",
        {"plan_sha256": plan, "exports_sha256": export_hash, **result, "cpu_s": cpu_seconds()},
    )
    print(digest, result["pairs"], result["passed_seeds"])


if __name__ == "__main__":
    tyro.cli(run)
