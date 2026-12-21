"""Exchange the four R83 opening clocks without changing their distribution."""

from __future__ import annotations

import json
import time
from collections import Counter
from itertools import permutations
from pathlib import Path

import rescue_warning as warning
import torch
import tyro
from ground_loss import RUNS
from novel_roads import freeze
from road_vote import cpu_seconds
from student_state_rehearsal import read
from transfer_wall_response import LOG, ReplayLedger, strict

from kartsim_gym.manifest import file_sha256

R83 = RUNS / "rescue-warning-r83"
REPORT = "e2c6d85299bd4126ef15ec63aba3acfa528bbeed412827465c24c3c5fd74897c"
LIMIT = 300


def inputs():
    ws, actors, old, refs, _ = warning.inputs()
    report = read(R83 / "summary.json", REPORT)
    if read(R83 / "plan.json", report["plan_sha256"]) != json.loads(json.dumps(old)):
        raise ValueError("R83 plan drift")
    if any(report[k] != v for k, v in warning.summarize(report["rows"], old).items()):
        raise ValueError("R83 score drift")
    original = [r for r in report["rows"] if r["track"] in warning.TEST]
    pairs = [(r["model"], r["track"]) for r in original]
    clocks = []
    for r in original:
        scores = read(R83 / f"{r['model']}-{r['track']}-scores.json", r["scores_sha256"])
        cut = warning.alarm(scores)
        if cut is None or cut != r["cut"] or len(scores) != r["live"]["decisions"]:
            raise ValueError("R83 clock drift")
        clocks.append(cut)
    if (
        len(pairs) != 4
        or len(set(clocks)) != 4
        or max(clocks) >= min(r["live"]["events"][0] // 2 for r in original)
    ):
        raise ValueError("expected four distinct opening clocks")
    plan = {
        "pin": old["pin"],
        "r83": REPORT,
        "tracks": {t: old["tracks"][t] for _, t in pairs},
        "models": {m: old["models"][m] for m, _ in pairs},
        "pairs": pairs,
        "clocks": clocks,
        "reset": 999,
        "kart": 0,
        "duration": old["duration"],
        "cpu_limit": LIMIT,
        "gate": "The original assignment must strictly beat all other assignments on changed, released, rescue-free finishes.",
    }
    return ws, actors, plan, refs, original


def compare(matrix):
    if len(matrix) != 4 or any(
        len(row) != 4 or any(type(x) is not bool for x in row) for row in matrix
    ):
        raise ValueError("expected a four by four conversion grid")
    counts = [sum(matrix[i][j] for i, j in enumerate(order)) for order in permutations(range(4))]
    actual = counts[0]
    others = counts[1:]
    return {
        "original": actual,
        "tied": others.count(actual),
        "better": sum(n > actual for n in others),
        "worse": sum(n < actual for n in others),
        "histogram": dict(Counter(map(str, counts))),
        "pass": actual > max(others),
    }


def summarize(rows, plan, original):
    if [(r["model"], r["track"]) for r in rows] != plan["pairs"]:
        raise ValueError("incomplete or reordered starts")
    matrix = []
    for i, (r, old) in enumerate(zip(rows, original, strict=True)):
        expected = {**old["warning"], "changes": old["changes"], "proposals": old["proposals"]}
        if r["live"] != old["live"] or r[f"clock{i}"] != expected:
            raise ValueError("original race drift")
        matrix.append(
            [
                bool(run["changes"]) and run["decisions"] > cut + 16 and strict(run)
                for j, cut in enumerate(plan["clocks"])
                for run in (r[f"clock{j}"],)
            ]
        )
    return {"matrix": matrix, **compare(matrix)}


@torch.inference_mode()
def run(out: Path):
    torch.set_num_threads(1)
    start = time.monotonic()
    out = out.resolve()
    if out.parent != RUNS or not out.name.startswith("warning-clock-swap-") or out.exists():
        raise ValueError("use a fresh runs/warning-clock-swap-* directory")
    ws, actors, plan, refs, original = inputs()
    out.mkdir(exist_ok=False)
    digest = freeze(out / "plan.json", plan)
    ledger = ReplayLedger(out, plan["tracks"], ws, LIMIT)
    rows = []
    for (m, t), old in zip(plan["pairs"], original, strict=True):
        center = warning.search.cut_at(old["live"]["events"])
        schedule = {f"clock{i}": ("back", cut - center) for i, cut in enumerate(plan["clocks"])}
        rows.append(warning.search.trial(ledger, m, t, actors[m], refs[m, t], shifts=schedule))
    result = summarize(rows, plan, original)
    cpu = cpu_seconds()
    if cpu >= LIMIT or ledger.races != 20:
        raise RuntimeError("incomplete panel or CPU allowance exhausted")
    print(
        freeze(
            out / "summary.json",
            {
                "plan_sha256": digest,
                "counters_sha256": file_sha256(out / LOG),
                "rows": rows,
                **result,
                "cpu_s": cpu,
                "wall_s": time.monotonic() - start,
            },
        ),
        result["pass"],
    )


if __name__ == "__main__":
    tyro.cli(run)
