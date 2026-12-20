"""Compare six and ten demonstration roads under a fixed per-update draw budget."""

from __future__ import annotations

import io
import json
from pathlib import Path

import anchor_transfer as transfer
import numpy as np
import torch
import tyro
from adapt_transfer import verify_rows
from expanded_teachers import ADDED, selection, validate_split
from ground_loss import RUNS
from mirror_imitation import LIMIT, budget, decision, registration
from novel_roads import freeze
from pace_grid import checked
from recovery_rescues import PROFILES, build
from retention_anchor import digest
from road_vote import cpu_seconds
from source_distill import counts
from source_width import LR, PER_ROAD, SEEDS, UPDATES, fit
from target_only_fit import BATCH, WIDTH, check_pair, load
from teacher_disagreement import SOURCES

from kartsim_gym import KARTSIM_COMMIT, actions, runtime
from kartsim_gym.baselines.student import greedy
from kartsim_gym.build import Workspace
from kartsim_gym.manifest import file_sha256

BANK = "23af5cf64536761a3f880f3ef3d33f772bda6a70f17e90d43b77c7159dfaba16"
KEEP = 30
EXTRA = 15
CONTROLS = tuple(f"six-{s}" for s in SEEDS)
STUDENTS = tuple(f"expanded-{s}" for s in SEEDS)


def additions(root, development):
    report = json.loads(checked(root / "summary.json", BANK))
    plan = json.loads(checked(root / "plan.json", report["plan_sha256"]))
    _, panel = transfer.archive(transfer.R29, transfer.ARCHIVE)
    validate_split(plan["lineage"], panel["excluded"], development)
    verified = selection(report["rows"])
    if (
        plan["pin"] != KARTSIM_COMMIT
        or plan["panel"] != transfer.ARCHIVE
        or plan["profiles"] != PROFILES
        or plan["tracks"] != {t: plan["lineage"][t] for t in ADDED}
        or development != panel["tracks"]
        or not verified["pass"]
        or verified != {k: report[k] for k in verified}
        or len(verified["selected"]) != 4
    ):
        raise ValueError("changed R50 teacher panel")
    data = {}
    for track, name in verified["selected"].items():
        row = next(r for r in report["rows"] if (r["track"], r["model"]) == (track, name))
        stem = f"{track}-{name}"
        tape = json.loads(checked(root / f"{stem}.json", row["tape_sha256"]))
        with np.load(
            io.BytesIO(checked(root / f"{stem}.npz", row["demo_sha256"])), allow_pickle=False
        ) as demo:
            x, y = (torch.from_numpy(demo[field]) for field in ("states", "logits"))
        n = row["decisions"]
        if (
            n <= 0
            or x.shape != (n, 82)
            or y.shape != (n, 13)
            or not torch.isfinite(x).all()
            or not torch.isfinite(y).all()
            or actions.encode(greedy(y).numpy()).tolist() != tape
        ):
            raise ValueError("invalid extra demonstration")
        data[track] = (x, y)
    return data, {t: plan["tracks"][t] for t in data}, verified["selected"]


def expanded_draws(original, original_size, extra_sizes, seed):
    if (
        original.shape != (UPDATES, BATCH)
        or len(extra_sizes) != 4
        or min(extra_sizes) <= 0
        or original.min() < 0
        or original.max() >= original_size
        or seed not in SEEDS
    ):
        raise ValueError("unexpected draw matrix or trajectory lengths")
    # Preserve the first 30 indices of each original 40-draw block, in order.
    retained = original.reshape(UPDATES, len(SOURCES), PER_ROAD)[:, :, :KEEP].reshape(UPDATES, -1)
    g = torch.Generator().manual_seed(50000 + seed)
    blocks = [retained]
    offset = original_size
    for n in extra_sizes:
        blocks.append(torch.randint(n, (UPDATES, EXTRA), generator=g) + offset)
        offset += n
    result = torch.cat(blocks, dim=1)
    if result.shape != original.shape:
        raise ValueError("unequal draw budgets")
    return result


def train(out, x, y, original_size, draws, parents):
    exports = {}
    for seed in SEEDS:
        budget()
        source = f"w256-{seed}"
        original = load(transfer.R28 / f"{source}.pt", parents[source])
        for arm, idx in zip(("six", "expanded"), draws[seed], strict=True):
            name = f"{arm}-{seed}"
            path = out / f"{name}.pt"
            log = fit(x, y, idx, seed, WIDTH, path, normalization=x[:original_size])
            net = load(path, log["sha256"])
            check_pair(original, net)
            if arm == "six" and any(
                not torch.equal(value, original.state_dict()[key])
                for key, value in net.state_dict().items()
            ):
                raise ValueError("R28 control tensor mismatch")
            exports[name] = log
    return exports


@torch.inference_mode()
def evaluate(out, common, added, exports):
    source = runtime.workspace(auto_setup=False, allow_node_download=False)
    stock = Workspace(source.upstream, RUNS / "fold-screen-a/workspace", source.node_bin)
    full = {**common, **added}
    ws = build(out, full, roads=stock)
    rows = []
    for names, tracks in ((CONTROLS, added), (STUDENTS, full)):
        for name in names:
            act = load(out / f"{name}.pt", exports[name]["sha256"]).as_policy(True)
            for track in tracks:
                budget()
                row, _ = transfer.drive(out, ws, stock, name, act, track, len(rows))
                rows.append(row)
    verify_panel(out, rows, common, added)
    return rows


def verify_panel(out, rows, common, added):
    logs = (out / transfer.LOG).read_bytes().splitlines()
    split = len(CONTROLS) * len(added)
    verify_rows(out, rows[:split], logs[:split], CONTROLS, added, {})
    verify_rows(out, rows[split:], logs[split:], STUDENTS, {**common, **added}, {})


def results(prior, rows, sources, tracks, groups, added):
    if set(added) & (set(sources) | set(tracks)):
        raise ValueError("added road in paired panel")
    new = [r for r in rows if r["track"] in added]
    common = [r for r in rows if r["track"] not in added]
    report = decision(prior + common, sources, tracks, groups, "expanded")
    report["added_scores"] = counts(new, CONTROLS + STUDENTS, added)
    return report


def run(out: Path):
    torch.set_num_threads(1)
    out = out.resolve()
    if out.parent != RUNS or not out.name.startswith("expanded-student"):
        raise ValueError("use a fresh runs/expanded-student* directory")
    bank, sources, tracks, groups, teachers, parents, indices, prior = registration()
    data, added, selected = additions(RUNS / "expanded-teachers-r50", tracks)
    if set(data) & set(bank) or tuple(bank) != SOURCES:
        raise ValueError("unexpected source split")
    original_size = sum(len(x) for x, _ in bank.values())
    sizes = [len(x) for x, _ in data.values()]
    x, y = (torch.cat(parts) for parts in zip(*bank.values(), *data.values(), strict=True))
    draws = {s: (indices[s], expanded_draws(indices[s], original_size, sizes, s)) for s in SEEDS}
    out.mkdir(exist_ok=False)
    plan = freeze(
        out / "plan.json",
        {
            "pin": KARTSIM_COMMIT,
            "bank": BANK,
            "controls": parents,
            "original_teachers": teachers,
            "sources": sources,
            "added": added,
            "selected": selected,
            "development": tracks,
            "groups": groups,
            "r28": transfer.REPORT,
            "r29": transfer.ARCHIVE,
            "seeds": SEEDS,
            "width": WIDTH,
            "lr": LR,
            "updates": UPDATES,
            "batch": BATCH,
            "keep": KEEP,
            "extra": EXTRA,
            "normalization_rows": original_size,
            "states": digest(x),
            "logits": digest(y),
            "draws": {s: [digest(i) for i in pair] for s, pair in draws.items()},
            "reset": 999,
            "kart": 0,
            "cpu_limit": LIMIT,
            "gate": "Each seed must gain more strict development finishes than it loses and preserve every strict original source finish. Score the added roads separately.",
        },
    )
    exports = train(out, x, y, original_size, draws, parents)
    export_hash = freeze(out / "exports.json", exports)
    rows = evaluate(out, {**sources, **tracks}, added, exports)
    report = results(prior, rows, sources, tracks, groups, added)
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
                **report,
                "cpu_s": cpu_seconds(),
            },
        ),
        report["passed_seeds"],
    )


if __name__ == "__main__":
    tyro.cli(run)
