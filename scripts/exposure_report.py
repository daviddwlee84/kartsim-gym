"""Recompute the three equal-exposure comparisons from verified JS rows."""

from __future__ import annotations

import json
from pathlib import Path

import exposure_score as es
import tyro
from novel_roads import freeze

from kartsim_gym import KARTSIM_COMMIT, evaluate
from kartsim_gym.manifest import file_sha256


def verify(study, reference, scored, groups, hashes):
    seed, checkpoint, _ = es.audit(study, hashes)
    digest, old, previous_home = es.verify_reference(reference, seed, groups)
    summary = es.scale_score.read(scored / "summary.json")
    plan = es.checked_json(scored / "plan.json", summary["plan_sha256"])
    rows = es.checked_json(scored / "rows.json", summary["rows_sha256"])
    expected = {
        "schema": "exposure-score-v1",
        "training_seed": seed,
        "engine": "js",
        "pin": KARTSIM_COMMIT,
        "seed": evaluate.EVAL_SEED,
        "mirror": False,
        "kart": 0,
        "server": es.fresh_score.SERVER,
        "screen": es.fresh_score.SCREEN,
        "fold_plan": es.fresh_score.PLAN,
        "r15_analysis": es.R15_SHA256,
        "reference_sha256": digest,
        "model": es.MODEL,
        "diagnostic": es.BASE[0],
        "checkpoint": checkpoint,
        "study_plan": file_sha256(study / "plan.json"),
        "manifest": file_sha256(study / "sixteen" / "manifest.json"),
    }
    if summary["training_seed"] != seed or any(plan.get(k) != v for k, v in expected.items()):
        raise ValueError("exposure protocol mismatch")
    after, contrasts = es.compare(old, rows, groups)
    metrics = {k: v["reference"] for k, v in contrasts.items()} | {es.MODEL: after}
    hard = {k: {code: v["strata"][code] for code in es.HARD} for k, v in metrics.items()}
    if (
        json.loads(json.dumps(after)) != summary["metrics"]
        or json.loads(json.dumps(contrasts)) != summary["comparisons"]
        or summary["pair_pass"] != es.pair_pass(contrasts)
        or summary["hard"] != hard
    ):
        raise ValueError("exposure summary disagrees with rows")
    home = summary["home"][es.MODEL]
    es.check_home([home], [es.MODEL])
    if summary["home"] != {es.scale_score.ARMS[r["model"]]: r for r in previous_home} | {
        es.MODEL: home
    }:
        raise ValueError("home comparison mismatch")
    for row in [*rows, home]:
        if row["outcome"] == "finished":
            path = scored / f"{row['track']}-{es.MODEL}.json"
            if not path.is_file() or file_sha256(path) != row["verified_actions_sha256"]:
                raise ValueError("missing or modified exposure replay")
    return summary


def run(
    studies: tuple[Path, Path, Path],
    reference: Path,
    scores: Path,
    screened: Path,
    baseline: Path,
    out: Path,
):
    _, groups, _, hashes = es.scale_score.panel(screened, baseline)
    summaries = [
        verify(study, reference / f"seed-{seed}", scores / f"seed-{seed}", groups, hashes)
        for seed, study in zip(es.SEEDS, studies, strict=True)
    ]
    if [s["training_seed"] for s in summaries] != list(es.SEEDS):
        raise ValueError("study paths must follow registered seed order")
    totals = {}
    for arm in ("eight", "sixteen", es.MODEL):
        cells = [
            s["metrics"] if arm == es.MODEL else s["comparisons"][arm]["reference"]
            for s in summaries
        ]
        totals[arm] = {
            "finishes": sum(r["finishes"] for r in cells),
            "minimums": [r["primary"] for r in cells],
            "strata": {
                name: [sum(r["strata"][name][i] for r in cells) for i in (0, 1)]
                for name in cells[0]["strata"]
            },
        }
    report = {
        "passed": es.study_pass(summaries),
        "totals": totals,
        "sources": [file_sha256(scores / f"seed-{s}/summary.json") for s in es.SEEDS],
    }
    out.mkdir(parents=True, exist_ok=False)
    freeze(out / "summary.json", report)
    print(report)


if __name__ == "__main__":
    tyro.cli(run)
