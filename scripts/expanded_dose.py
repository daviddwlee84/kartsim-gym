"""Keep every six-road draw and vary the source of sixty additional examples."""

from __future__ import annotations

import json
from pathlib import Path

import anchor_transfer as transfer
import torch
import tyro
from expanded_student import BANK, additions, expanded_draws
from ground_loss import RUNS
from mirror_imitation import LIMIT, budget, decision, registration, score
from novel_roads import freeze
from pace_grid import checked
from retention_anchor import digest
from road_vote import cpu_seconds
from source_distill import counts
from source_width import LR, PER_ROAD, SEEDS, UPDATES, fit
from target_only_fit import BATCH, WIDTH, check_pair, load
from teacher_disagreement import SOURCES

from kartsim_gym import KARTSIM_COMMIT
from kartsim_gym.manifest import file_sha256

REFERENCE = "47a755dfbd9845b86ce322a9f762effd1d9834c13414c60ab72ba12953586917"
ARMS = ("rehearse", "diverse")
NAMES = tuple(f"{arm}-{s}" for arm in ARMS for s in SEEDS)
APPEND = 60


def paired_draws(original, sizes, extra_sizes, seed, recorded):
    if len(sizes) != len(SOURCES) or min(sizes) <= 0 or len(extra_sizes) != 4:
        raise ValueError("invalid demonstration inventory")
    prior = expanded_draws(original, sum(sizes), extra_sizes, seed)
    if [digest(original), digest(prior)] != recorded:
        raise ValueError("different R50 samples")
    generator = torch.Generator().manual_seed(51000 + seed)
    blocks = []
    offset = 0
    for i, size in enumerate(sizes):
        block = original[:, i * PER_ROAD : (i + 1) * PER_ROAD]
        if block.min() < offset or block.max() >= offset + size:
            raise ValueError("changed original road order")
        blocks.append(torch.randint(size, (UPDATES, 10), generator=generator) + offset)
        offset += size
    control = torch.cat([original, *blocks], dim=1)
    diverse = torch.cat([original, prior[:, -APPEND:]], dim=1)
    if control.shape != diverse.shape or control.shape != (UPDATES, BATCH + APPEND):
        raise ValueError("unequal draw budgets")
    return control, diverse


def prepare():
    root = RUNS / "expanded-student-r50"
    old = json.loads(checked(root / "summary.json", REFERENCE))
    plan = json.loads(checked(root / "plan.json", old["plan_sha256"]))
    bank, sources, tracks, groups, teachers, parents, indices, _ = registration()
    extra, added, selection = additions(RUNS / "expanded-teachers-r50", tracks)
    sizes = [len(x) for x, _ in bank.values()]
    extra_sizes = [len(x) for x, _ in extra.values()]
    x, y = (torch.cat(parts) for parts in zip(*bank.values(), *extra.values(), strict=True))
    if (
        plan["pin"] != KARTSIM_COMMIT
        or plan["bank"] != BANK
        or plan["sources"] != sources
        or plan["controls"] != parents
        or plan["original_teachers"] != teachers
        or plan["development"] != tracks
        or plan["groups"] != groups
        or plan["selected"] != selection
        or plan["added"] != added
        or plan["states"] != digest(x)
        or plan["logits"] != digest(y)
        or plan["normalization_rows"] != sum(sizes)
        or tuple(bank) != SOURCES
        or set(sources) & set(added)
        or set(added) & set(tracks)
    ):
        raise ValueError("different R50 bank, lineage or split")
    draws = {
        s: paired_draws(indices[s], sizes, extra_sizes, s, plan["draws"][str(s)]) for s in SEEDS
    }
    return x, y, draws, plan


def results(rows, sources, tracks, groups, added):
    if set(added) & (set(sources) | set(tracks)) or len(added) != 4:
        raise ValueError("overlapping or incomplete additions")
    common = [r for r in rows if r["track"] not in added]
    additions_only = [r for r in rows if r["track"] in added]
    report = decision(common, sources, tracks, groups, ARMS[1], control_arm=ARMS[0])
    report["added_scores"] = counts(additions_only, NAMES, added)
    return report


def run(out: Path):
    torch.set_num_threads(1)
    out = out.resolve()
    if out.parent != RUNS or not out.name.startswith("expanded-dose"):
        raise ValueError("use a fresh expanded-dose directory")
    x, y, draws, old = prepare()
    sources, tracks, groups, added = (old[k] for k in ("sources", "development", "groups", "added"))
    n = old["normalization_rows"]
    out.mkdir(exist_ok=False)
    plan = freeze(
        out / "plan.json",
        {
            "pin": KARTSIM_COMMIT,
            "reference": REFERENCE,
            "bank": BANK,
            "sources": sources,
            "development": tracks,
            "groups": groups,
            "added": added,
            "seeds": SEEDS,
            "arms": ARMS,
            "draws": {s: [digest(idx) for idx in pair] for s, pair in draws.items()},
            "normalization_rows": n,
            "original": BATCH,
            "append": APPEND,
            "width": WIDTH,
            "lr": LR,
            "updates": UPDATES,
            "reset": 999,
            "kart": 0,
            "cpu_limit": LIMIT,
            "gate": "Each seed must gain more strict development finishes than it loses without losing any strict original source finish. Report the additions separately.",
        },
    )
    exports = {}
    for seed in SEEDS:
        ref = f"w256-{seed}"
        control = load(transfer.R28 / f"{ref}.pt", old["controls"][ref])
        for arm, idx in zip(ARMS, draws[seed], strict=True):
            budget()
            name = f"{arm}-{seed}"
            path = out / f"{name}.pt"
            log = fit(x, y, idx, seed, WIDTH, path, normalization=x[:n])
            check_pair(control, load(path, log["sha256"]))
            exports[name] = log
    export_hash = freeze(out / "exports.json", exports)
    rows = score(
        out, {**sources, **tracks, **added}, {k: v["sha256"] for k, v in exports.items()}, NAMES
    )
    report = results(rows, sources, tracks, groups, added)
    if cpu_seconds() >= LIMIT:
        raise RuntimeError("CPU budget exhausted")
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
