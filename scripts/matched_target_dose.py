"""Remove auxiliary gradients without changing Village R03 exposure or weighting."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import torch
import tyro
from fresh_score import panel
from gap_fit import measure
from ground_loss import RUNS
from novel_roads import freeze
from recovery_rescues import build, check_counter
from road_vote import cpu_seconds
from source_distill import counts
from source_width import LR, PER_ROAD, SEEDS, UPDATES, draws
from target_only_fit import BATCH, REFERENCE, WIDTH, check_pair, load, reference
from teacher_disagreement import SOURCES, TARGET, sources

from kartsim_gym import KARTSIM_COMMIT, EnvConfig, evaluate
from kartsim_gym.baselines.ppo import Policy
from kartsim_gym.baselines.student import distillation_loss
from kartsim_gym.manifest import file_sha256

LIMIT = 330
ARMS = ("w256", "target40")


def objective(predicted, labels, arm):
    if arm not in ARMS or predicted.shape != labels.shape or len(labels) != BATCH:
        raise ValueError("invalid matched batch")
    if arm == "w256":
        return distillation_loss(predicted, labels)
    # Same forward pass; remove the five auxiliary blocks from the gradient only.
    return distillation_loss(predicted[-PER_ROAD:], labels[-PER_ROAD:]) * (PER_ROAD / BATCH)


def matched_indices(lengths, seed, expected):
    if len(lengths) != len(SOURCES) or SOURCES[-1] != TARGET or any(n <= 0 for n in lengths):
        raise ValueError("unexpected trajectory order or size")
    idx = draws(lengths, seed)
    if hashlib.sha256(idx.numpy().tobytes()).hexdigest() != expected:
        raise ValueError("different R28 draws")
    start = sum(lengths[:-1])
    if (idx[:, :-PER_ROAD] >= start).any() or (idx[:, -PER_ROAD:] < start).any():
        raise ValueError("incorrect target block")
    return idx


def fit_pair(x, y, idx, seed, baseline, path, *, arms=ARMS, loss_fn=objective):
    torch.manual_seed(seed)
    mixed = Policy(hidden=WIDTH)
    mixed.update_norm(x)
    isolated = copy.deepcopy(mixed)
    for arm, net in zip(arms, (mixed, isolated), strict=True):
        optimizer = torch.optim.Adam(net.actor.parameters(), lr=LR)
        for batch in idx:
            loss = loss_fn(net.actor(net.norm(x[batch])), y[batch], arm)
            if not torch.isfinite(loss):
                raise ValueError("invalid loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    if not all(torch.equal(t, baseline.state_dict()[k]) for k, t in mixed.state_dict().items()):
        raise ValueError("mixed weights differ from R28")
    check_pair(mixed, isolated)
    if not all(torch.isfinite(t).all() for t in isolated.state_dict().values()):
        raise ValueError("nonfinite isolated student")
    torch.save(isolated.state_dict(), path)
    return file_sha256(path)


def summarize(rows, arms=ARMS):
    names = [f"{a}-{s}" for s in SEEDS for a in arms]
    scores = counts(rows, names, SOURCES)
    pairs = {}
    for seed in SEEDS:
        a, b = [set(scores[f"{arm}-{seed}"]["strict"]) for arm in arms]
        pairs[seed] = {
            "target": [TARGET in a, TARGET in b],
            "other_strict": [len(a - {TARGET}), len(b - {TARGET})],
            "lost": sorted(a - b - {TARGET}),
            "gained": sorted(b - a - {TARGET}),
            "target_gain": TARGET in b - a,
        }
    return {
        "scores": scores,
        "pairs": pairs,
        "all_target_gains": all(p["target_gain"] for p in pairs.values()),
    }


@torch.inference_mode()
def score(out, roads, ws, demo, exports, previous, *, arms=ARMS, limit=LIMIT):
    rows, fits = [], {}
    x, y = demo
    for seed in SEEDS:
        for arm in arms:
            name = f"{arm}-{seed}"
            root = RUNS / "source-width-r28" if arm == "w256" else out
            net = load(root / f"{name}.pt", exports[name])
            fits[name] = measure(net.actor(net.norm(x)), y)
            if arm == "w256" and fits[name] != previous["models"][name]["fit"][TARGET]:
                raise ValueError("R28 target fit changed")
            act = net.as_policy(True)
            for track in SOURCES:
                if cpu_seconds() >= limit - 15:
                    raise RuntimeError("budget exhausted; no partial scores")
                race = evaluate.race(act, ws, track, EnvConfig(), engine="js")
                logs = (ws.client / "counts.jsonl").read_text().splitlines()
                if len(logs) != len(rows) + 1:
                    raise ValueError("counter record mismatch")
                rescues = len(check_counter(json.loads(logs[-1]), 0, race.decisions))
                row = {
                    "model": name,
                    "track": track,
                    "outcome": race.outcome,
                    "seconds": race.seconds,
                    "steps": race.decisions,
                    "rescues": rescues,
                }
                if race.finished:
                    tape = out / f"{name}-{track}.json"
                    evaluate.save_actions(race, tape, track=track, config=EnvConfig())
                    stock = evaluate.replay(tape, roads)
                    if (stock.actions, stock.seconds, stock.progress, stock.outcome) != (
                        race.actions,
                        race.seconds,
                        race.progress,
                        race.outcome,
                    ):
                        raise ValueError("stock replay mismatch")
                    row["tape_sha256"] = file_sha256(tape)
                if arm == "w256" and row not in previous["rows"]:
                    raise ValueError("R28 mixed control mismatch")
                rows.append(row)
    return {"rows": rows, "fits": fits, **summarize(rows, arms)}


def run(out: Path):
    torch.set_num_threads(1)
    out = out.resolve()
    if out.parent != RUNS or not out.name.startswith("matched-target-dose"):
        raise ValueError("use a fresh runs/matched-target-dose* directory")
    bank, _, weights = sources()
    roads, groups, _, hashes = panel(RUNS / "fold-screen-a", RUNS / "fold-drive-a")
    if tuple(bank) != SOURCES or set(bank) & groups.keys() or evaluate.EVAL_SEED != 999:
        raise ValueError("unexpected split")
    tracks = {t: hashes[t] for t in SOURCES}
    root = RUNS / "source-width-r28"
    previous = reference(root, tracks, weights)
    out.mkdir(exist_ok=False)
    digest = freeze(
        out / "plan.json",
        {
            "pin": KARTSIM_COMMIT,
            "report": REFERENCE,
            "tracks": tracks,
            "weights": weights,
            "target": TARGET,
            "arms": ARMS,
            "seeds": SEEDS,
            "width": WIDTH,
            "lr": LR,
            "updates": UPDATES,
            "batch": BATCH,
            "target_per_update": PER_ROAD,
            "target_weight": PER_ROAD / BATCH,
            "kart": 0,
            "reset": 999,
            "limit": LIMIT,
            "gate": "Require strict target gains for all seeds; report strict coverage on the remaining five separately.",
        },
    )
    x, y = (torch.cat(parts) for parts in zip(*bank.values(), strict=True))
    lengths = [len(a) for a, _ in bank.values()]
    exports = {}
    for seed in SEEDS:
        mixed, isolated = (f"{a}-{seed}" for a in ARMS)
        rec = previous["models"][mixed]
        idx = matched_indices(lengths, seed, rec["draws"])
        baseline = load(root / f"{mixed}.pt", rec["sha256"])
        exports[mixed] = rec["sha256"]
        exports[isolated] = fit_pair(x, y, idx, seed, baseline, out / f"{isolated}.pt")
    export_hash = freeze(out / "exports.json", exports)
    ws = build(out, tracks, roads=roads)
    result = score(out, roads, ws, bank[TARGET], exports, previous)
    if cpu_seconds() >= LIMIT:
        raise RuntimeError("budget exceeded")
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
