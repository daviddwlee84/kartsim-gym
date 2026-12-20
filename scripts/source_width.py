"""Compare fresh student widths with the same six-source training batches."""

from __future__ import annotations

import hashlib
import io
import json
from itertools import product
from pathlib import Path

import torch
import tyro
from fresh_score import panel
from gap_fit import measure
from ground_loss import RUNS
from novel_roads import freeze
from pace_grid import checked
from recovery_rescues import build, check_counter
from road_vote import cpu_seconds
from source_distill import counts
from teacher_disagreement import BANK, GAP_REPORT, SOURCES, TARGET, sources

from kartsim_gym import KARTSIM_COMMIT, EnvConfig, evaluate
from kartsim_gym.baselines.ppo import Policy
from kartsim_gym.baselines.student import distillation_loss
from kartsim_gym.manifest import file_sha256

SEEDS = (281, 282, 283)
WIDTHS = (256, 512)
UPDATES = 1024
PER_ROAD = 40
LR = 0.0003
LIMIT = 350


def draws(lengths, seed):
    g = torch.Generator().manual_seed(28000 + seed)
    offset = 0
    blocks = []
    for size in lengths:
        if size <= 0:
            raise ValueError("empty trajectory")
        blocks.append(torch.randint(size, (UPDATES, PER_ROAD), generator=g) + offset)
        offset += size
    return torch.cat(blocks, dim=1)


def fit(x, y, indices, seed, width, path, *, normalization=None, objective=distillation_loss):
    start = cpu_seconds()
    torch.manual_seed(seed)
    net = Policy(hidden=width)
    net.update_norm(x if normalization is None else normalization)
    optimizer = torch.optim.Adam(net.actor.parameters(), lr=LR)
    for idx in indices:
        loss = objective(net.actor(net.norm(x[idx])), y[idx])
        if not torch.isfinite(loss):
            raise ValueError("nonfinite loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    if not all(torch.isfinite(t).all() for t in net.state_dict().values()):
        raise ValueError("nonfinite student")
    torch.save(net.state_dict(), path)
    return {
        "sha256": file_sha256(path),
        "actor_parameters": sum(p.numel() for p in net.actor.parameters()),
        "cpu_s": cpu_seconds() - start,
        "draws": hashlib.sha256(indices.numpy().tobytes()).hexdigest(),
    }


def paired(control, wide):
    if control["draws"] != wide["draws"] or control["sha256"] == wide["sha256"]:
        raise ValueError("not a matched pair")
    a, b = set(control["strict"]), set(wide["strict"])
    if any(
        set(r["fit"]) != set(SOURCES) or not set(r["strict"]) <= set(SOURCES)
        for r in (control, wide)
    ):
        raise ValueError("wrong panel")
    means = [sum(r["fit"][t]["kl"] for t in SOURCES) / len(SOURCES) for r in (control, wide)]
    return {
        "kl": means,
        "gain": sorted(b - a),
        "loss": sorted(a - b),
        "target": [TARGET in a, TARGET in b],
        "pass": bool(b > a and means[1] < means[0]),
    }


@torch.inference_mode()
def score(out, roads, ws, bank, exports):
    rows = []
    for seed, width in product(SEEDS, WIDTHS):
        name = f"w{width}-{seed}"
        rec = exports[name]
        blob = checked(out / f"{name}.pt", rec["sha256"])
        net = Policy(hidden=width).eval()
        net.load_state_dict(
            torch.load(io.BytesIO(blob), weights_only=True, map_location="cpu"), strict=True
        )
        rec["fit"] = {t: measure(net.actor(net.norm(x)), y) for t, (x, y) in bank.items()}
        act = net.as_policy(True)
        for track in SOURCES:
            if cpu_seconds() > LIMIT - 15:
                raise RuntimeError("budget exhausted; no partial scores")
            race = evaluate.race(act, ws, track, EnvConfig(), engine="js")
            logs = (ws.client / "counts.jsonl").read_text().splitlines()
            if len(logs) != len(rows) + 1:
                raise ValueError("counter mismatch")
            n = len(check_counter(json.loads(logs[-1]), 0, race.decisions))
            row = {
                "model": name,
                "track": track,
                "outcome": race.outcome,
                "seconds": race.seconds,
                "steps": race.decisions,
                "rescues": n,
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
                    raise ValueError("replay mismatch")
                row["tape_sha256"] = file_sha256(tape)
            rows.append(row)
    for name, result in counts(rows, exports, SOURCES).items():
        exports[name].update(result)
    return rows


def run(out: Path):
    torch.set_num_threads(1)
    out = out.resolve()
    if out.parent != RUNS or not out.name.startswith("source-width"):
        raise ValueError("use a fresh runs/source-width* folder")
    bank, _, weights = sources()
    roads, groups, _, hashes = panel(RUNS / "fold-screen-a", RUNS / "fold-drive-a")
    if set(bank) & groups.keys() or evaluate.EVAL_SEED != 999 or tuple(bank) != SOURCES:
        raise ValueError("unexpected split")
    tracks = {t: hashes[t] for t in SOURCES}
    out.mkdir(exist_ok=False)
    digest = freeze(
        out / "plan.json",
        {
            "pin": KARTSIM_COMMIT,
            "tracks": tracks,
            "sources": [BANK, GAP_REPORT],
            "weights": weights,
            "parent": None,
            "seeds": SEEDS,
            "widths": WIDTHS,
            "lr": LR,
            "per_road": PER_ROAD,
            "updates": UPDATES,
            "kart": 0,
            "reset": 999,
            "cpu_limit": LIMIT,
            "gate": "lower equal-road KL and strict superset for every seed",
        },
    )
    x, y = (torch.cat(parts) for parts in zip(*bank.values(), strict=True))
    exports = {}
    for seed in SEEDS:
        indices = draws([len(a) for a, _ in bank.values()], seed)
        for width in WIDTHS:
            name = f"w{width}-{seed}"
            exports[name] = fit(x, y, indices, seed, width, out / f"{name}.pt")
    freeze(out / "exports.json", exports)
    ws = build(out, tracks, roads=roads)
    rows = score(out, roads, ws, bank, exports)
    pairs = {seed: paired(exports[f"w256-{seed}"], exports[f"w512-{seed}"]) for seed in SEEDS}
    if cpu_seconds() >= LIMIT:
        raise RuntimeError("budget exceeded")
    print(
        freeze(
            out / "summary.json",
            {
                "plan_sha256": digest,
                "models": exports,
                "rows": rows,
                "pairs": pairs,
                "pass": all(r["pass"] for r in pairs.values()),
                "cpu_s": cpu_seconds(),
            },
        ),
        pairs,
    )


if __name__ == "__main__":
    tyro.cli(run)
