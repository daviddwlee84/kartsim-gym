"""Remove only auxiliary actor gradients opposing Village R03 in the R28 batches."""

from __future__ import annotations

import copy
from pathlib import Path

import torch
import tyro
from auxiliary_weight import decision
from fresh_score import panel
from ground_loss import RUNS
from matched_target_dose import matched_indices, objective, score
from novel_roads import freeze
from recovery_rescues import build
from road_vote import cpu_seconds
from source_width import LR, PER_ROAD, SEEDS, UPDATES
from target_only_fit import BATCH, REFERENCE, WIDTH, check_pair, load, reference
from teacher_disagreement import SOURCES, TARGET, sources
from torch.nn.utils import parameters_to_vector

from kartsim_gym import KARTSIM_COMMIT, evaluate
from kartsim_gym.baselines.ppo import Policy
from kartsim_gym.manifest import file_sha256

ARMS = ("w256", "projected")
LIMIT = 420


def project(mixed, target):
    """Use one dot product over the whole actor, never one per layer or road."""
    m = parameters_to_vector(mixed)
    t = parameters_to_vector(target)
    dot = torch.dot(m - t, t)
    norm_sq = torch.dot(t, t)
    if not torch.isfinite(dot) or not torch.isfinite(norm_sq):
        raise ValueError("nonfinite gradient product")
    if dot >= 0:
        return mixed, False
    if norm_sq == 0:
        raise ValueError("zero target norm despite negative dot product")
    corrected = m - (dot / norm_sq) * t
    if not torch.isfinite(corrected).all():
        raise ValueError("nonfinite projected gradient")
    blocks = corrected.split([g.numel() for g in mixed])
    return tuple(b.view_as(g) for b, g in zip(blocks, mixed, strict=True)), True


def backward(predicted, labels, params, *, projected):
    mixed = objective(predicted, labels, "w256")
    if not torch.isfinite(mixed):
        raise ValueError("nonfinite mixed loss")
    if not projected:
        mixed.backward()
        return False
    # The last 40 rows retain their original weight in the same forward pass.
    target = objective(predicted, labels, "target40")
    if not torch.isfinite(target):
        raise ValueError("nonfinite target loss")
    target_grads = torch.autograd.grad(target, params, retain_graph=True)
    mixed.backward()
    grads, conflict = project(tuple(p.grad for p in params), target_grads)
    if conflict:
        for p, grad in zip(params, grads, strict=True):
            p.grad = grad
    return conflict


def budget():
    if cpu_seconds() >= LIMIT - 15:
        raise RuntimeError("insufficient remaining CPU budget")


def fit_pair(x, y, idx, seed, baseline, path):
    torch.manual_seed(seed)
    mixed = Policy(hidden=WIDTH)
    mixed.update_norm(x)
    projected = copy.deepcopy(mixed)
    conflicts = 0
    for net in (mixed, projected):
        params = tuple(net.actor.parameters())
        optimizer = torch.optim.Adam(params, lr=LR)
        for batch in idx:
            budget()
            optimizer.zero_grad(set_to_none=True)
            conflicts += backward(
                net.actor(net.norm(x[batch])), y[batch], params, projected=net is projected
            )
            optimizer.step()
        if not all(torch.isfinite(t).all() for t in net.state_dict().values()):
            raise ValueError("nonfinite student")
        if net is mixed:
            expected = baseline.state_dict()
            for key, value in mixed.state_dict().items():
                if not torch.equal(value, expected[key]):
                    raise ValueError(f"mixed weights differ from R28: {key}")
    check_pair(mixed, projected)
    torch.save(projected.state_dict(), path)
    return file_sha256(path), conflicts


def run(out: Path):
    torch.set_num_threads(1)
    out = out.resolve()
    if out.parent != RUNS or not out.name.startswith("conflict-projection"):
        raise ValueError("use a fresh runs/conflict-projection* directory")
    budget()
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
            "auxiliary_per_update": BATCH - PER_ROAD,
            "projection": "Before Adam, subtract dot(mixed - target, target) / ||target||^2 times target across the actor only when the dot is negative.",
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
    exports, conflicts = {}, {}
    for seed in SEEDS:
        mixed, projected = (f"{arm}-{seed}" for arm in ARMS)
        control = previous["models"][mixed]
        idx = matched_indices(lengths, seed, control["draws"])
        baseline = load(root / f"{mixed}.pt", control["sha256"])
        exports[mixed] = control["sha256"]
        exports[projected], conflicts[seed] = fit_pair(
            x, y, idx, seed, baseline, out / f"{projected}.pt"
        )
    export_hash = freeze(out / "exports.json", exports)
    budget()
    ws = build(out, tracks, roads=roads)
    result = score(out, roads, ws, bank[TARGET], exports, previous, arms=ARMS, limit=LIMIT)
    result.update(decision(result["pairs"]))
    elapsed = cpu_seconds()
    if elapsed >= LIMIT:
        raise RuntimeError("budget exceeded")
    digest = freeze(
        out / "summary.json",
        {
            "plan_sha256": plan,
            "exports_sha256": export_hash,
            "conflict_steps": conflicts,
            **result,
            "cpu_s": elapsed,
        },
    )
    print(digest, conflicts, result["pairs"], result["passed_seeds"])


if __name__ == "__main__":
    tyro.cli(run)
