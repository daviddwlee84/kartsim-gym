"""Cross-check the recorded Eight 143 training inputs, without reading layouts."""

from __future__ import annotations

import json
from pathlib import Path

import tyro
from fresh_score import DECISIONS, audit
from ground_loss import RUNS
from novel_roads import freeze
from pace_grid import SCORES, checked
from road_diversity import BASE
from road_vote import cpu_seconds

from kartsim_gym import KARTSIM_COMMIT

MANIFEST = "1cc486c1f04131040eba45054c023b78e9e6190065212e29140b905325c0e379"
ACTOR = "3e5e2cbb91a96725500922e658cf0287a58e5e41fa7d7c7f140147b85a357c28"


def validate(record, plan, totals):
    args = record["command"]["args"]
    sim = record["kartsim"]
    if (
        plan["parent"] is not None
        or args["init"] is not None
        or record.get("init_sha256") is not None
        or args["seed"] != 143
        or plan["seeds"]["eight"] != 143
        or record["seeds"]["torch"] != 143
        or record["seeds"]["numpy"] != 143
        or sim["pinned_commit"] != KARTSIM_COMMIT
        or sim["checkout_commit"] != KARTSIM_COMMIT
        or sim["checkout_dirty"] is not False
    ):
        raise ValueError("scratch origin mismatch")
    if (
        [args["track"], *args["extra_tracks"]] != list(BASE)
        or args["kart"] is not None
        or args["extra_karts"] != []
        or [(r["id"], r["track_1s_sha256"]) for r in record["training_tracks"]]
        != [(t, plan["hashes"][t]) for t in BASE]
        or len(set(plan["hashes"].values())) != 8
    ):
        raise ValueError("source mismatch")
    if [e["mode"] for e in record["envs"]] != ["train", "eval"] * 2:
        raise ValueError("unexpected stages")
    for env in record["envs"]:
        workers = env["processes"]
        if (
            env["engine_fallback"] is not False
            or env["engines"] != ["native"]
            or env["config"]["kart"] != 0
            or env["track"] != BASE[0]
            or any(p["argv"][13] != "0" or p["engine"] != "native" for p in workers)
            or (env["mode"] == "train" and [p["track"] for p in workers] != list(BASE))
            or (env["mode"] == "eval" and (len(workers) != 1 or workers[0]["seed"] != 999))
        ):
            raise ValueError("worker mismatch")
    warmup = (
        args["num_workers"]
        * args["envs_per_worker"]
        * record["transfer_controls"]["warmup_per_env"]
    )
    if (
        warmup != 24000
        or record["results"] != totals
        or totals["decisions"] != DECISIONS
        or totals["decisions_by_track"] != dict.fromkeys(BASE, DECISIONS // 8)
        or record["totals"]["decisions"] != DECISIONS + warmup
    ):
        raise ValueError("budget mismatch")
    return warmup


def run(out: Path):
    out = out.resolve()
    if out.parent != RUNS or not out.name.startswith("scratch-lineage"):
        raise ValueError("use a fresh runs/scratch-lineage* folder")
    prefix, digest = SCORES["paired"]
    study = RUNS / f"{prefix}-a/out/study"
    score = RUNS / f"{prefix}-score"
    summary = json.loads(checked(score / "summary.json", digest))
    registration = json.loads(checked(score / "plan.json", summary["plan_sha256"]))
    plan = json.loads(checked(study / "plan.json", registration["study_plan"]))
    report = audit(study, plan["hashes"], "paired")
    if (
        registration["pin"] != KARTSIM_COMMIT
        or registration["schedule"] != "paired"
        or report != registration["checkpoints"]
        or report["eight"]["actor_sha256"] != ACTOR
    ):
        raise ValueError("unexpected candidate")
    folder = study / "eight"
    record = json.loads(checked(folder / "manifest.json", MANIFEST))
    warmup = validate(record, plan, json.loads((folder / "summary.json").read_bytes()))
    out.mkdir(exist_ok=False)
    print(
        freeze(
            out / "summary.json",
            {
                "score": digest,
                "study_plan": registration["study_plan"],
                "manifest_retrospective": MANIFEST,
                "pin": KARTSIM_COMMIT,
                "actor": ACTOR,
                "parent": None,
                "seed": 143,
                "configured_kart": 0,
                "sources": plan["hashes"],
                "learner": DECISIONS,
                "warmup": warmup,
                "unverified": [
                    "runtime kart identity",
                    "complete inspection history",
                    "layout independence",
                    "reserve support",
                ],
                "sealed_authorized": False,
                "cpu_s": cpu_seconds(),
            },
        )
    )


if __name__ == "__main__":
    tyro.cli(run)
