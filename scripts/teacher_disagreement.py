"""Compare the two R26 teachers on identical, verified source states."""

from __future__ import annotations

import io
from pathlib import Path

import torch
import tyro
from gap_student import DONOR, GAP_REPORT, TARGET, extra_demo
from ground_loss import RUNS
from novel_roads import freeze
from pace_grid import checked, inputs
from road_vote import cpu_seconds
from scale_score import BASE, panel
from source_distill import BANK, SINGLE, load_bank
from teacher_gaps import GAPS, teachers
from verified_teachers import TEACHERS

from kartsim_gym import KARTSIM_COMMIT, actions
from kartsim_gym.baselines.ppo import Policy
from kartsim_gym.baselines.student import greedy

HEADS = ("steer", "accel", "drift", "booster", "exceed")
METRICS = ("joint", *HEADS)
SOURCES = (*(t for t in BASE if t not in GAPS), TARGET)
LIMIT = 30


def measure(recorded, own, alternate):
    if (
        own.shape != alternate.shape
        or own.ndim != 2
        or own.shape[1] != sum(actions.HEADS)
        or not len(own)
        or not torch.equal(own, recorded)
        or not torch.isfinite(own).all()
        or not torch.isfinite(alternate).all()
    ):
        raise ValueError("unverified teacher logits")
    diff = greedy(own) != greedy(alternate)
    joint = diff.any(dim=1)
    return {
        "steps": len(diff),
        "joint": int(joint.sum()),
        **dict(zip(HEADS, diff.sum(dim=0).tolist(), strict=True)),
    }


def rates(rows):
    if not rows or any(type(r["steps"]) is not int or r["steps"] <= 0 for r in rows):
        raise ValueError("missing observations")
    for row in rows:
        if any(type(row[k]) is not int or not 0 <= row[k] <= row["joint"] for k in METRICS) or row[
            "joint"
        ] > min(row["steps"], sum(row[k] for k in HEADS)):
            raise ValueError("impossible disagreement counts")
    steps = sum(row["steps"] for row in rows)
    return {
        "roads": len(rows),
        "steps": steps,
        "decision": {k: sum(r[k] for r in rows) / steps for k in METRICS},
        "equal_road": {k: sum(r[k] / r["steps"] for r in rows) / len(rows) for k in METRICS},
    }


def summarize(rows):
    expected = {(t, DONOR if t == TARGET else SINGLE) for t in SOURCES}
    if len(rows) != len(expected) or {(r["track"], r["donor"]) for r in rows} != expected:
        raise ValueError("different donor panel")
    return {
        "all": rates(rows),
        **{d: rates([r for r in rows if r["donor"] == d]) for d in (SINGLE, DONOR)},
    }


def sources():
    _, groups, _, hashes = panel(RUNS / "fold-screen-a", RUNS / "fold-drive-a")
    base = {t: hashes[t] for t in BASE}
    actors, paths = inputs(RUNS, base[BASE[0]])
    weights = {key: actors[key]["sha256"] for key in TEACHERS}
    bank = load_bank(RUNS / "verified-teachers-r25", base, weights)
    trajectories = {t: members[SINGLE] for t, members in bank.items()}
    trajectories[TARGET] = extra_demo(RUNS / "teacher-gaps-r26", base)
    others, alt_weights = teachers(groups, hashes)
    if tuple(trajectories) != SOURCES or set(SOURCES) & groups.keys():
        raise ValueError("different source split")
    return (
        trajectories,
        {SINGLE: paths[SINGLE], DONOR: others[DONOR]},
        {SINGLE: weights[SINGLE], DONOR: alt_weights[DONOR]},
    )


@torch.inference_mode()
def run(out: Path):
    out = out.resolve()
    if out.parent != RUNS or not out.name.startswith("teacher-disagreement"):
        raise ValueError("use a fresh runs/teacher-disagreement* directory")
    torch.set_num_threads(1)
    trajectories, paths, weights = sources()
    out.mkdir(exist_ok=False)
    plan = freeze(
        out / "plan.json",
        {
            "pin": KARTSIM_COMMIT,
            "weights": weights,
            "bank": BANK,
            "gap": GAP_REPORT,
            "sources": SOURCES,
            "target": TARGET,
            "heads": HEADS,
            "cpu_limit": LIMIT,
            "rule": "reproduce each donor exactly, compare both greedy actors on each saved pre-action state; report equal-road and decision-weighted disagreement",
        },
    )
    nets = {}
    for name, digest in weights.items():
        net = Policy().eval()
        net.load_state_dict(
            torch.load(
                io.BytesIO(checked(paths[name], digest)), map_location="cpu", weights_only=True
            ),
            strict=True,
        )
        if not all(torch.isfinite(v).all() for v in net.state_dict().values()):
            raise ValueError("invalid actor")
        nets[name] = net
    rows = []
    for track, (x, y) in trajectories.items():
        donor, other = (DONOR, SINGLE) if track == TARGET else (SINGLE, DONOR)
        logits = {k: n.actor(n.norm(x)) for k, n in nets.items()}
        rows.append({"track": track, "donor": donor, **measure(y, logits[donor], logits[other])})
    result = summarize(rows)
    if cpu_seconds() >= LIMIT:
        raise RuntimeError("analysis budget exceeded")
    digest = freeze(
        out / "summary.json",
        {"plan_sha256": plan, "rows": rows, "rates": result, "cpu_s": cpu_seconds()},
    )
    print(digest, rows, result["all"])


if __name__ == "__main__":
    tyro.cli(run)
