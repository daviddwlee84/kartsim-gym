"""Compare frozen students on common teacher states and autonomous source outcomes."""

from __future__ import annotations

import io
import json
from itertools import product
from pathlib import Path

import torch
import tyro
from ground_loss import RUNS
from novel_roads import freeze
from pace_grid import checked
from road_vote import cpu_seconds
from source_distill import ARMS, BANK, SEEDS, SINGLE, counts, load_bank
from verified_teachers import BASE, TEACHERS

from kartsim_gym import KARTSIM_COMMIT
from kartsim_gym.baselines.ppo import Policy
from kartsim_gym.baselines.student import greedy

REPORT = "d29002bac95aafe4d3946f9ef32b8d7e85bf7ee6331f1e96e53190344917f1c4"


def compare(predicted, expected):
    if (
        predicted.shape != expected.shape
        or predicted.ndim != 2
        or predicted.shape[1] != 5
        or not len(predicted)
    ):
        raise ValueError("expected aligned five-head decisions")
    diff = predicted != expected
    return {
        "steps": len(diff),
        "steering": int(diff[:, 0].sum()),
        "joint": int(diff.any(dim=1).sum()),
    }


def summarize(rows, sources):
    keys = {(r["seed"], r["arm"], r["track"]) for r in rows}
    if not sources or len(rows) != len(keys) or keys != set(product(SEEDS, ARMS, sources)):
        raise ValueError("incomplete student grid")
    references = {}
    for row in rows:
        teachers = row["by_teacher"]
        if (
            SINGLE not in teachers
            or not teachers.keys() <= set(TEACHERS)
            or type(row["strict"]) is not bool
        ):
            raise ValueError("invalid teacher or finish label")
        for metrics in teachers.values():
            if any(type(metrics[k]) is not int for k in ("steps", "steering", "joint")) or not (
                0 <= metrics["steering"] <= metrics["joint"] <= metrics["steps"]
                and metrics["steps"] > 0
            ):
                raise ValueError("invalid disagreement counts")
        sizes = {name: metrics["steps"] for name, metrics in teachers.items()}
        if references.setdefault(row["track"], sizes) != sizes:
            raise ValueError("different observation counts by road or teacher")
        pooled = {k: sum(m[k] for m in teachers.values()) for k in ("steps", "steering", "joint")}
        if row["common"] != teachers[SINGLE] or row["all"] != pooled:
            raise ValueError("inconsistent teacher summaries")
    totals = []
    for seed in SEEDS:
        trials = {}
        for arm in ARMS:
            group = [r for r in rows if r["seed"] == seed and r["arm"] == arm]
            trials[arm] = {"strict": sum(r["strict"] for r in group)}
            for subset in ("common", "all"):
                trials[arm][subset] = {
                    key: sum(r[subset][key] for r in group)
                    for key in ("steps", "steering", "joint")
                }
        totals.append({"seed": seed, **trials})
    return totals


@torch.inference_mode()
def run(out: Path):
    torch.set_num_threads(1)
    root = RUNS / "source-distill-r25"
    original = json.loads(checked(root / "summary.json", REPORT))
    plan = json.loads(checked(root / "plan.json", original["plan_sha256"]))
    names = [f"{arm}-{seed}" for seed, arm in product(SEEDS, ARMS)]
    if (
        plan["pin"] != KARTSIM_COMMIT
        or plan["bank"] != BANK
        or plan["single"] != SINGLE
        or tuple(plan["seeds"]) != SEEDS
        or tuple(plan["arms"]) != ARMS
        or set(plan["teachers"]) != set(TEACHERS)
        or set(original["exports"]) != set(names)
    ):
        raise ValueError("different student registration")
    bank = load_bank(
        RUNS / "verified-teachers-r25", {k: plan["tracks"][k] for k in BASE}, plan["teachers"]
    )
    if list(bank) != plan["sources"]:
        raise ValueError("different demonstration panel")
    source_rows = [r for r in original["rows"] if r["track"] in BASE]
    if counts(source_rows, names, BASE) != original["source"]:
        raise ValueError("different source scores")
    out.mkdir(parents=True, exist_ok=False)
    registration = freeze(
        out / "plan.json",
        {
            "report": REPORT,
            "bank": BANK,
            "sources": list(bank),
            "primary": "Eight 141 states shared by both training recipes",
            "secondary": "all eligible teacher states; different training exposure",
        },
    )
    rows = []
    for seed, arm in product(SEEDS, ARMS):
        name = f"{arm}-{seed}"
        blob = checked(root / f"{name}.pt", original["exports"][name])
        net = Policy().eval()
        net.load_state_dict(
            torch.load(io.BytesIO(blob), map_location="cpu", weights_only=True), strict=True
        )
        for track, teachers in bank.items():
            by_teacher = {}
            for teacher, (x, y) in teachers.items():
                logits = net.actor(net.norm(x))
                if not torch.isfinite(logits).all():
                    raise ValueError("nonfinite student")
                by_teacher[teacher] = compare(greedy(logits), greedy(y))
            rows.append(
                {
                    "seed": seed,
                    "arm": arm,
                    "track": track,
                    "strict": track in original["source"][name]["strict"],
                    "common": by_teacher[SINGLE],
                    "by_teacher": by_teacher,
                    "all": {
                        key: sum(r[key] for r in by_teacher.values())
                        for key in ("steps", "steering", "joint")
                    },
                }
            )
    pairs = summarize(rows, list(bank))
    freeze(
        out / "summary.json",
        {"plan_sha256": registration, "rows": rows, "pairs": pairs, "cpu_s": cpu_seconds()},
    )
    print(pairs)


if __name__ == "__main__":
    tyro.cli(run)
