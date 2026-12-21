"""Cross-fit a first-contact Back decision using paired R85 progress labels."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from statistics import mean

import live_wall_trigger as features
import numpy as np
import torch
import tyro
import wall_counterfactual as study
from ground_loss import RUNS
from novel_roads import freeze
from pass_forks import checked
from recovery_rescues import check_counter
from road_vote import cpu_seconds
from student_state_rehearsal import read

R85 = RUNS / "wall-counterfactual-r85"
REPORT = "828e4f1358a7a4490b8872aa88fc1484a6dad0300faafa34d59f77ef0c426736"
LIMIT = 30


def inputs():
    data = read(R85 / "summary.json", REPORT)
    plan = read(R85 / "plan.json", data["plan_sha256"])
    _, _, expected, refs = study.inputs()
    if plan != json.loads(json.dumps(expected)) or any(
        data[k] != v for k, v in study.summarize(data["rows"], expected["pairs"]).items()
    ):
        raise ValueError("R85 protocol or score drift")
    logs = checked(R85 / study.wall.LOG, data["counters_sha256"]).read_bytes().splitlines()
    if len(logs) != 108:
        raise ValueError("missing R85 counters")
    source = study.clusters.coverage
    census = read(source.ROOT / "summary.json", source.R68)
    groups = read(source.ROOT / "plan.json", census["plan_sha256"])["groups"]
    states = []
    proxies = []
    for i, r in enumerate(data["rows"]):
        m, t = r["model"], r["track"]
        detail = read(R85 / f"{m}-{t}-detail.json", r["detail_sha256"])
        if any(refs[m, t][k] != v for k, v in r["live"].items()):
            raise ValueError("R68 control drift")
        cut = r["cut"]
        if cut is None or detail["wall"].index(True) != cut or not detail["state"][study.wall.WALL]:
            raise ValueError("missing first contact")
        tapes = {}
        for j, a in enumerate(("live", "back")):
            run = r[a]
            tape = read(R85 / f"{m}-{t}-{a}.json", run["tape_sha256"])
            if (
                len(tape) != run["decisions"]
                or check_counter(json.loads(logs[2 * i + j]), 0, len(tape)) != run["events"]
            ):
                raise ValueError("R85 counter drift")
            tapes[a] = tape
        if tapes["live"][:cut] != tapes["back"][:cut]:
            raise ValueError("R85 command prefix drift")
        edits = study.approach.check_pulse(tapes["back"], detail["proposals"], cut, "back")
        status, gain = study.local(cut, edits, r["live"], r["back"], detail["progress"])
        if (status, gain, edits) != (r["status"], r["gain_m"], r["changes"]):
            raise ValueError("paired label drift")
        states.append(detail["state"])
        proxies.append(groups[t]["proxy"])
    return plan, data["rows"], np.asarray(states, dtype=np.float64)[:, features.COLUMNS], proxies


def predict(x, labels, proxies):
    if x.ndim != 2 or len(x) != len(labels) or len(x) != len(proxies) or not np.isfinite(x).all():
        raise ValueError("invalid feature grid")
    y = np.asarray(labels, dtype=float)
    groups = np.asarray(proxies)
    predictions = np.empty(len(x))
    for proxy in sorted(set(proxies)):
        test = groups == proxy
        train = ~test & np.isfinite(y)
        if train.sum() < 2:
            raise ValueError("insufficient other-road labels")
        sample = x[train]
        z = np.clip((x - sample.mean(0)) / sample.std(0).clip(min=1e-5), -8, 8)
        center = z[train].mean(0)
        design = z[train] - center
        intercept = y[train].mean()
        coef = np.linalg.solve(
            design.T @ design + train.sum() * np.eye(x.shape[1]), design.T @ (y[train] - intercept)
        )
        predictions[test] = (z[test] - center) @ coef + intercept
    if not np.isfinite(predictions).all():
        raise ValueError("invalid prediction")
    return predictions.tolist()


def score(rows, predictions):
    def metrics(group):
        complete = [(r, p) for r, p in group if r["gain_m"] is not None]
        if not complete:
            raise ValueError("no comparable pairs")
        return {
            "starts": len(group),
            "paired": len(complete),
            "chosen": sum(p > 0 for _, p in group),
            "censored_chosen": sum(p > 0 and r["gain_m"] is None for r, p in group),
            "positive_chosen": sum(p > 0 and r["gain_m"] > 0 for r, p in complete),
            "always_m": mean(r["gain_m"] for r, _ in complete),
            "policy_m": mean(r["gain_m"] if p > 0 else 0 for r, p in complete),
            "oracle_m": mean(max(r["gain_m"], 0) for r, _ in complete),
            "outcomes": dict(Counter(r["back" if p > 0 else "live"]["outcome"] for r, p in group)),
        }

    pairs = list(zip(rows, predictions, strict=True))
    all_rows = metrics(pairs)
    models = {m: metrics([(r, p) for r, p in pairs if r["model"] == m]) for m in study.wall.MODELS}
    return {
        "all": all_rows,
        "models": models,
        "pass": all_rows["policy_m"] > max(0, all_rows["always_m"])
        and all(v["policy_m"] > 0 for v in models.values()),
    }


def run(out: Path):
    torch.set_num_threads(1)
    out = out.resolve()
    if out.parent != RUNS or not out.name.startswith("wall-advantage-") or out.exists():
        raise ValueError("use a fresh runs/wall-advantage-* directory")
    old, rows, x, proxies = inputs()
    out.mkdir(exist_ok=False)
    digest = freeze(
        out / "plan.json",
        {
            "pin": old["pin"],
            "r85": REPORT,
            "pairs": old["pairs"],
            "proxies": proxies,
            "features": features.FEATURES,
            "cpu_limit": LIMIT,
            "gate": "Leave out each proxy. Ridge with training-only scaling, clip +/-8, penalty n. Back iff positive. Beat Live for each seed and both constants overall.",
        },
    )
    predictions = predict(x, [r["gain_m"] for r in rows], proxies)
    result = score(rows, predictions)
    cpu = cpu_seconds()
    if cpu >= LIMIT:
        raise RuntimeError("CPU allowance exhausted")
    print(
        freeze(
            out / "summary.json",
            {"plan_sha256": digest, "predictions": predictions, **result, "cpu_s": cpu},
        ),
        result["pass"],
    )


if __name__ == "__main__":
    tyro.cli(run)
