"""Compare nine frozen policies on the same verified source demonstration."""

from __future__ import annotations

import io
import json
from pathlib import Path

import torch
import tyro
from gap_student import ARMS, GAP_REPORT, TARGET, extra_demo
from ground_loss import RUNS
from novel_roads import freeze
from pace_grid import checked
from road_vote import cpu_seconds
from source_agreement import REPORT, compare
from source_distill import SEEDS

from kartsim_gym import KARTSIM_COMMIT
from kartsim_gym.baselines.ppo import Policy
from kartsim_gym.baselines.student import distillation_loss, greedy

STUDY = "0318630c1b6c1af3b5e4e9f258abcabf8b705ca635a54b6cdc00c84f71f10b42"


def measure(predicted, teacher):
    loss = distillation_loss(predicted, teacher)
    if not torch.isfinite(loss):
        raise ValueError("invalid KL")
    a, b = greedy(predicted), greedy(teacher)
    diff = (a != b).any(dim=1).nonzero()
    return {**compare(a, b), "kl": float(loss), "first": int(diff[0, 0]) if len(diff) else None}


def improved(rows):
    if set(rows) != {"parent", *ARMS} or any(r["steps"] != 3839 for r in rows.values()):
        raise ValueError("incomplete comparison")
    return all(rows["extended"][k] < rows["rehearsal"][k] for k in ("kl", "joint"))


@torch.inference_mode()
def run(out: Path):
    out = out.resolve()
    if out.parent != RUNS or not out.name.startswith("gap-fit"):
        raise ValueError("use a fresh runs/gap-fit* directory")
    torch.set_num_threads(1)
    root = RUNS / "gap-student-r26"
    parent = RUNS / "source-distill-r25"
    study = json.loads(checked(root / "summary.json", STUDY))
    plan = json.loads(checked(root / "plan.json", study["plan_sha256"]))
    old = json.loads(checked(parent / "summary.json", REPORT))
    if (
        plan["pin"] != KARTSIM_COMMIT
        or plan["prior"] != REPORT
        or plan["new_bank"] != GAP_REPORT
        or plan["target"] != TARGET
        or plan["parents"] != {str(s): old["exports"][f"single-{s}"] for s in SEEDS}
        or tuple(plan["arms"]) != ARMS
    ):
        raise ValueError("unexpected lineage")
    x, y = extra_demo(RUNS / "teacher-gaps-r26", plan["tracks"])
    out.mkdir(exist_ok=False)
    registration = freeze(
        out / "plan.json",
        {
            "study": STUDY,
            "donor": GAP_REPORT,
            "parent": REPORT,
            "seeds": SEEDS,
            "gate": "lower KL and fewer joint misses than rehearsal for every pair on all 3839 states",
        },
    )
    results = {}
    for seed in SEEDS:
        rows = {}
        for arm in ("parent", *ARMS):
            if arm == "parent":
                path, digest = parent / f"single-{seed}.pt", plan["parents"][str(seed)]
            else:
                path, digest = root / f"{arm}-{seed}.pt", study["exports"][f"{arm}-{seed}"]
            net = Policy().eval()
            net.load_state_dict(
                torch.load(
                    io.BytesIO(checked(path, digest)), weights_only=True, map_location="cpu"
                ),
                strict=True,
            )
            rows[arm] = measure(net.actor(net.norm(x)), y)
        results[seed] = {"rows": rows, "improved": improved(rows)}
    digest = freeze(
        out / "summary.json",
        {
            "plan_sha256": registration,
            "pairs": results,
            "passed": all(p["improved"] for p in results.values()),
            "cpu_s": cpu_seconds(),
        },
    )
    print(digest, results)


if __name__ == "__main__":
    tyro.cli(run)
