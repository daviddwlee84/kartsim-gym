"""Validate all paired source-count runs against the registered panel before pooling."""

from __future__ import annotations

import json
from pathlib import Path

import tyro
from scale_score import (
    ARMS,
    BASE,
    SEEDS,
    SOURCES,
    audit,
    freeze,
    fresh_score,
    metrics,
    panel,
    read,
    study_pass,
)

from kartsim_gym import KARTSIM_COMMIT
from kartsim_gym.manifest import file_sha256


def verify(study, score, groups, hashes):
    seed, report, _ = audit(study, hashes)
    plan = read(score / "plan.json")
    summary = read(score / "summary.json")
    rows = read(score / "rows.json")
    if (
        plan["schema"] != "scale-score-v1"
        or plan["pin"] != KARTSIM_COMMIT
        or plan["arms"] != ARMS
        or plan["training_seed"] != seed
        or plan["mirror"]
        or plan["server"] != fresh_score.SERVER
        or plan["fold_plan"] != fresh_score.PLAN
        or plan["screen"] != fresh_score.SCREEN
        or plan["engine"] != "js"
        or plan["kart"] != 0
        or plan["seed"] != 999
        or plan["checkpoints"] != report
        or plan["study_plan"] != file_sha256(study / "plan.json")
        or plan["manifests"] != {k: file_sha256(study / k / "manifest.json") for k in SOURCES}
        or summary["training_seed"] != seed
        or summary["plan_sha256"] != file_sha256(score / "plan.json")
        or summary["rows_sha256"] != file_sha256(score / "rows.json")
    ):
        raise ValueError("score does not match registered inputs")
    values = metrics(rows, groups)
    if json.loads(json.dumps(values)) != summary["metrics"]:
        raise ValueError("summary disagrees with race rows")
    if len(summary["home"]) != 2 or {
        (r["model"], r["track"], r["status"]) for r in summary["home"]
    } != {(m, BASE[0], "evaluated") for m in ARMS}:
        raise ValueError("missing Home diagnostic")
    for row in rows + summary["home"]:
        if row["outcome"] == "finished":
            path = score / (row["track"] + "-" + row["model"] + ".json")
            if not path.is_file() or file_sha256(path) != row["verified_actions_sha256"]:
                raise ValueError("missing or modified replay input")
    return summary


def run(
    studies: tuple[Path, Path, Path],
    scores: tuple[Path, Path, Path],
    baseline: Path,
    screened: Path,
    out: Path,
):
    _, groups, _, hashes = panel(screened, baseline)
    summaries = [verify(s, t, groups, hashes) for s, t in zip(studies, scores, strict=True)]
    passed = study_pass(summaries)
    stats = {}
    for key, arm in ARMS.items():
        cells = [record["metrics"][key] for record in summaries]
        stats[arm] = {
            "directions": sum(c["finishes"] for c in cells),
            "per_seed": {s["training_seed"]: s["metrics"][key]["finishes"] for s in summaries},
            "strata": {
                label: [sum(c["strata"][label][i] for c in cells) for i in (0, 1)]
                for label in cells[0]["strata"]
            },
        }
    out.mkdir(parents=True, exist_ok=False)
    freeze(
        out / "summary.json",
        {
            "seeds": SEEDS,
            "sources": [file_sha256(p / "summary.json") for p in scores],
            "pass": passed,
            "statistics": stats,
        },
    )
    print(passed, stats)


if __name__ == "__main__":
    tyro.cli(run)
