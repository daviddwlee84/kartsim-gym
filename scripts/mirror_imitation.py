"""Reflect half of each road's R28 training draws; evaluate ordinary greedy actors."""

from __future__ import annotations

import copy
import json
import time
import traceback
from pathlib import Path

import anchor_transfer as transfer
import torch
import tyro
from adapt_transfer import verify_rows
from ground_loss import RUNS
from matched_target_dose import matched_indices
from mirror_probe import PERM, reflect
from novel_roads import freeze
from pace_grid import checked
from recovery_rescues import build, check_counter
from retention_anchor import digest, inputs
from road_vote import cpu_seconds
from source_distill import counts
from source_width import LR, PER_ROAD, SEEDS, UPDATES
from target_only_fit import BATCH, WIDTH, check_pair, load
from teacher_disagreement import BANK, GAP_REPORT, SOURCES

from kartsim_gym import KARTSIM_COMMIT, EnvConfig, evaluate, runtime
from kartsim_gym.baselines.ppo import Policy
from kartsim_gym.baselines.student import distillation_loss
from kartsim_gym.build import Workspace
from kartsim_gym.manifest import file_sha256

SOURCE_LOG = "9c30c38593b7c31f1ecce63118f478d49fe6ad92be35ecf17cd33c841c28f2ab"
HALF = 20
LIMIT = 450
PARENTS = tuple(f"w256-{s}" for s in SEEDS)
STUDENTS = tuple(f"mirror-{s}" for s in SEEDS)


def budget():
    if cpu_seconds() >= LIMIT - 30:
        raise RuntimeError("insufficient CPU budget; no partial result")


def controls(root, report, log_digest, tracks):
    logs = checked(root / transfer.LOG, log_digest).splitlines()
    rows = []
    for row, line in zip(report["rows"], logs, strict=True):
        if row["model"] not in PARENTS:
            continue
        if len(check_counter(json.loads(line), 0, row["steps"])) != row["rescues"]:
            raise ValueError("archive counter mismatch")
        if row["outcome"] == "finished":
            checked(root / "{model}-{track}.json".format(**row), row["tape_sha256"])
        rows.append(row)
    scores = counts(rows, PARENTS, tracks)
    expected = report["scores"] if "scores" in report else report["models"]
    if any(score != {k: expected[name][k] for k in score} for name, score in scores.items()):
        raise ValueError("archive strict score mismatch")
    return rows


def registration():
    bank, sources, teachers, original = inputs()
    report, panel = transfer.archive(transfer.R29, transfer.ARCHIVE)
    tracks, groups = panel["tracks"], panel["groups"]
    transfer.validate_panel(tracks, groups)
    parents = {name: original["models"][name]["sha256"] for name in PARENTS}
    if (
        panel["report"] != transfer.REPORT
        or panel["ledger"] != transfer.LEDGER
        or not parents.items() <= panel["models"].items()
        or not sources.items() <= panel["excluded"].items()
        or set(tracks) & panel["excluded"].keys()
        or set(tracks.values()) & set(panel["excluded"].values())
        or (evaluate.EVAL_SEED, EnvConfig().kart, EnvConfig().repeat) != (999, 0, 2)
        or (PER_ROAD, BATCH, WIDTH, UPDATES, LR) != (40, 240, 256, 1024, 0.0003)
        or SEEDS != (281, 282, 283)
    ):
        raise ValueError("R28/R29 registration mismatch")
    prior = controls(transfer.R28, original, SOURCE_LOG, sources)
    prior += controls(transfer.R29, report, transfer.COUNTERS, tracks)
    lengths = [len(x) for x, _ in bank.values()]
    indices = {
        s: matched_indices(lengths, s, original["models"][f"w256-{s}"]["draws"]) for s in SEEDS
    }
    return bank, sources, tracks, groups, teachers, parents, indices, prior


def mirrored_batch(x, y):
    if x.shape != (BATCH, 82) or y.shape != (BATCH, len(PERM)):
        raise ValueError("expected six blocks of forty paired observations and logits")
    # Advanced indexing into the bank makes a fresh batch. Reflect before normalization.
    a = x.reshape(len(SOURCES), PER_ROAD, -1)[:, :HALF]
    b = y.reshape(len(SOURCES), PER_ROAD, -1)[:, :HALF]
    a.copy_(torch.from_numpy(reflect(a.numpy())))
    b.copy_(b[..., PERM])
    return x, y


def fit_pair(x, y, indices, seed, baseline):
    torch.manual_seed(seed)
    control = Policy(hidden=WIDTH)
    control.update_norm(x)
    student = copy.deepcopy(control)
    for net in (control, student):
        optimizer = torch.optim.Adam(net.actor.parameters(), lr=LR)
        for idx in indices:
            budget()
            states, labels = x[idx], y[idx]
            if net is student:
                states, labels = mirrored_batch(states, labels)
            loss = distillation_loss(net.actor(net.norm(states)), labels)
            if not torch.isfinite(loss):
                raise ValueError("nonfinite imitation loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        if not all(torch.isfinite(t).all() for t in net.state_dict().values()):
            raise ValueError("nonfinite model")
        if net is control:
            expected = baseline.state_dict()
            for key, tensor in control.state_dict().items():
                if not torch.equal(tensor, expected[key]):
                    raise ValueError(f"R28 tensor mismatch: {key}")
    check_pair(baseline, student)
    return student


def decision(rows, sources, tracks, groups):
    transfer.validate_panel(tracks, groups)
    if tuple(sources) != SOURCES or set(sources) & set(tracks):
        raise ValueError("unexpected split")
    scores = counts(rows, PARENTS + STUDENTS, [*sources, *tracks])
    pairs = {}
    for seed in SEEDS:
        control, mirror = [set(scores[f"{a}-{seed}"]["strict"]) for a in ("w256", "mirror")]

        def compare(panel, a=control, b=mirror):
            roads = set(panel)
            return {
                "strict": [len(roads & a), len(roads & b)],
                "gain": sorted(roads & (b - a)),
                "loss": sorted(roads & (a - b)),
            }

        source, dev = compare(sources), compare(tracks)
        pairs[seed] = {
            "source": source,
            "development": dev,
            "folds": [compare(t for t in tracks if groups[t]["fold"] == f) for f in range(1, 6)],
            "pass": len(dev["gain"]) > len(dev["loss"]) and not source["loss"],
        }
    passed = [s for s in SEEDS if pairs[s]["pass"]]
    return {"scores": scores, "pairs": pairs, "passed_seeds": passed, "pass": passed == list(SEEDS)}


@torch.inference_mode()
def score(out, hashes, exports):
    source = runtime.workspace(auto_setup=False, allow_node_download=False)
    stock = Workspace(source.upstream, RUNS / "fold-screen-a/workspace", source.node_bin)
    ws = build(out, hashes, roads=stock)
    rows = []
    for name in STUDENTS:
        act = load(out / f"{name}.pt", exports[name]).as_policy(True)
        for track in hashes:
            budget()
            row, _ = transfer.drive(out, ws, stock, name, act, track, len(rows))
            rows.append(row)
    logs = (out / transfer.LOG).read_bytes().splitlines()
    verify_rows(out, rows, logs, STUDENTS, hashes, {})
    return rows


def experiment(out, start):
    budget()
    bank, sources, tracks, groups, teachers, parents, indices, prior = registration()
    x, y = (torch.cat(parts) for parts in zip(*bank.values(), strict=True))
    plan = freeze(
        out / "plan.json",
        {
            "pin": KARTSIM_COMMIT,
            "archives": [BANK, GAP_REPORT, transfer.REPORT, transfer.ARCHIVE],
            "counters": [SOURCE_LOG, transfer.COUNTERS],
            "sources": sources,
            "development": tracks,
            "groups": groups,
            "teachers": teachers,
            "controls": parents,
            "parent": None,
            "seeds": SEEDS,
            "draws": {s: digest(idx) for s, idx in indices.items()},
            "states": digest(x),
            "logits": digest(y),
            "width": WIDTH,
            "lr": LR,
            "updates": UPDATES,
            "per_road": PER_ROAD,
            "reflect_first": HALF,
            "perm": PERM,
            "normalization": "original six trajectories only, before reflection",
            "inference": "ordinary greedy actor, no reflection",
            "engine": "js",
            "reset": 999,
            "kart": 0,
            "cpu_limit": LIMIT,
            "gate": "Every seed: more strict development gains than losses and no paired strict source loss. Strict requires a stock-replayed finish with zero rescues.",
        },
    )
    exports = {}
    for seed in SEEDS:
        control = f"w256-{seed}"
        baseline = load(transfer.R28 / f"{control}.pt", parents[control])
        net = fit_pair(x, y, indices[seed], seed, baseline)
        path = out / f"mirror-{seed}.pt"
        torch.save(net.state_dict(), path)
        exports[path.stem] = file_sha256(path)
    export_hash = freeze(out / "exports.json", exports)
    budget()
    rows = prior + score(out, {**sources, **tracks}, exports)
    result = decision(rows, sources, tracks, groups)
    budget()
    result.update(
        rows=rows,
        reproduced=list(parents),
        plan_sha256=plan,
        exports_sha256=export_hash,
        counters_sha256=file_sha256(out / transfer.LOG),
        cpu_s=cpu_seconds(),
        wall_s=time.monotonic() - start,
    )
    print(freeze(out / "summary.json", result), result["passed_seeds"], result["cpu_s"])


def run(out: Path):
    start = time.monotonic()
    torch.set_num_threads(1)
    out = out.resolve()
    if out.parent != RUNS or not out.name.startswith("mirror-imitation-r43"):
        raise ValueError("use a fresh runs/mirror-imitation-r43* directory")
    out.mkdir(exist_ok=False)
    try:
        experiment(out, start)
    except Exception:
        freeze(out / "error.json", {"error": traceback.format_exc(), "cpu_s": cpu_seconds()})
        raise


if __name__ == "__main__":
    tyro.cli(run)
