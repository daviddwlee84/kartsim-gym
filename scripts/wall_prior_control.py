"""Correct balanced training odds without tuning a threshold on driving outcomes."""

from __future__ import annotations

from pathlib import Path

import live_wall_trigger as live
import numpy as np
import torch
import tyro
from ground_loss import RUNS
from novel_roads import freeze
from pass_forks import checked
from road_vote import cpu_seconds
from student_state_rehearsal import COLLECTION, LABELS, read

from kartsim_gym import KARTSIM_COMMIT
from kartsim_gym.manifest import file_sha256

ROOT = RUNS / "live-wall-trigger-r58"
REFERENCE = "a79ee6dd6de3af799692d33b514b110570382f33dd79e8fbb7480d901f95738e"


def adjust(score, positive, negative):
    """Prior odds are positive / negative; the sampled training odds were one."""
    if not 0 <= score <= 1 or positive <= 0 or negative <= 0:
        raise ValueError("invalid score or training counts")
    return score * positive / (score * positive + (1 - score) * negative)


class Adjusted:
    def __init__(self, frozen, positive, negative):
        self.frozen = frozen
        self.positive = positive
        self.negative = negative

    def risk(self, obs):
        return adjust(self.frozen.risk(obs), self.positive, self.negative)


def states(row):
    path = COLLECTION / "{model}-{track}.npz".format(**row)
    with np.load(checked(path, row["data_sha256"]), allow_pickle=False) as data:
        x = data["states"]
    if len(x) != row["labels"]:
        raise ValueError("source length mismatch")
    return x


def training_counts(records, held, expected):
    selected = live.split(records, held)
    if [r["data_sha256"] for r in selected] != expected["inputs"]:
        raise ValueError("training membership changed")
    positive = negative = 0
    for r in selected:
        _, labels = live.examples(states(r))
        positive += int(labels.sum())
        negative += int((~labels).sum())
    if (positive, negative) != (expected["positive"], expected["negative"]) or min(
        positive, negative
    ) <= 0:
        raise ValueError("training prevalence changed")
    return positive, negative


def load_frozen():
    old = read(ROOT / "summary.json", REFERENCE)
    spec = read(ROOT / "plan.json", old["plan_sha256"])
    exports = read(ROOT / "exports.json", old["exports_sha256"])
    source = read(COLLECTION / "summary.json", LABELS)
    if (
        spec["pin"] != KARTSIM_COMMIT
        or spec["source"] != LABELS
        or spec["target"] != live.TARGET
        or spec["features"] != list(live.FEATURES)
        or spec["seeds"] != list(live.SEEDS)
        or spec["per_class"] != live.HALF
        or spec["arms"] != list(live.ARMS)
        or (spec["threshold"], spec["horizon"], spec["duration"])
        != (live.THRESHOLD, live.HORIZON, live.DURATION)
        or (live.THRESHOLD, live.HORIZON, live.DURATION) != (0.5, 16, 8)
    ):
        raise ValueError("R58 configuration mismatch")
    models = {}
    for seed in live.SEEDS:
        info = exports[str(seed)]
        if info["inputs"] != spec["training"][str(seed)]:
            raise ValueError("different frozen training split")
        positive, negative = training_counts(source["rows"], seed, info)
        path = checked(ROOT / f"risk-{seed}.pt", info["sha256"])
        model = live.Risk()
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
        models[seed] = Adjusted(model.eval(), positive, negative)
    return models, old, source["rows"]


def ranking(scores, horizon):
    """Is any first-crossing threshold possible on this one baseline history?"""
    if horizon <= 0 or not len(scores) or any(not 0 <= v <= 1 for v in scores):
        raise ValueError("invalid pre-wall scores")
    early = max(scores[:-horizon], default=None)
    timely = max(scores[-horizon:])
    return {
        "earlier_peak": early,
        "timely_peak": timely,
        "possible": early is None or timely > early,
    }


def crossing(scores):
    return next((i for i, v in enumerate(scores) if v >= live.THRESHOLD), None)


def audit(rows, old, records, models):
    """Use the unassisted prefix only after all three drivers have finished."""
    diagnostics = []
    for row, prior, record in zip(rows, old["rows"], records, strict=True):
        seed, track = row["seed"], row["track"]
        if (seed, track) != (prior["seed"], prior["track"]) or (seed, track) != (
            record["seed"],
            record["track"],
        ):
            raise ValueError("history order changed")
        if any(row[arm] != prior[arm] for arm in ("student", "reactive")):
            raise ValueError("control drift")
        raw = states(record)
        flags = np.flatnonzero(raw[:, live.WALL])
        if not len(flags) or int(flags[0]) != row["student"]["first_wall"]:
            raise ValueError("expected the registered pre-rescue wall")
        wall = int(flags[0])
        model = models[seed]
        scores = [model.frozen.risk(obs[None]) for obs in raw[:wall]]
        corrected = [adjust(v, model.positive, model.negative) for v in scores]
        for run, values in ((prior, scores), (row, corrected)):
            index = crossing(values)
            predicted = run["predictive"]
            if index != predicted["trigger"] or live.alert(index, wall, len(raw)) != run["alert"]:
                raise ValueError("first crossing mismatch")
            if index is not None and abs(values[index] - predicted["trigger_score"]) > 1e-6:
                raise ValueError("trigger score mismatch")
        diagnostics.append(
            {
                "seed": seed,
                "track": track,
                "wall": wall,
                "original": crossing(scores),
                "adjusted": crossing(corrected),
                **ranking(scores, live.HORIZON),
            }
        )
    return diagnostics


def decision(rows, old):
    result = live.summarize(rows)
    before = sum(r["alert"] == "hit" for r in old["rows"])
    after = sum(r["alert"] == "hit" for r in rows)
    return {
        "driving": result,
        "timely_before": before,
        "timely_after": after,
        "pass": after > before and result["pass"],
    }


@torch.inference_mode()
def run(out: Path):
    torch.set_num_threads(1)
    out = out.resolve()
    if out.parent != RUNS or not out.name.startswith("wall-prior-control"):
        raise ValueError("use a fresh wall-prior-control directory")
    models, old, records = load_frozen()
    out.mkdir(exist_ok=False)
    plan = freeze(
        out / "plan.json",
        {
            "pin": KARTSIM_COMMIT,
            "source": REFERENCE,
            "labels": LABELS,
            "counts": {s: [m.positive, m.negative] for s, m in models.items()},
            "threshold": live.THRESHOLD,
            "horizon": live.HORIZON,
            "duration": live.DURATION,
            "cpu_limit": live.LIMIT,
            "rule": "Multiply odds by eligible positive/negative training counts for each held seed. No threshold search. Require more timely warnings and the original R58 driving gate.",
        },
    )
    rows = live.evaluate(out, models)
    diagnostics = audit(rows, old, records, models)
    result = decision(rows, old)
    if cpu_seconds() >= live.LIMIT:
        raise RuntimeError("CPU allowance exhausted")
    print(
        freeze(
            out / "summary.json",
            {
                "plan_sha256": plan,
                "counters_sha256": file_sha256(out / live.LOG),
                "rows": rows,
                "diagnostics": diagnostics,
                **result,
                "cpu_s": cpu_seconds(),
            },
        ),
        result,
    )


if __name__ == "__main__":
    tyro.cli(run)
