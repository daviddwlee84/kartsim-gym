"""Score one matched eight-vs-sixteen scratch pair on the exposed development folds."""

from __future__ import annotations

import hashlib
import io
import json
from dataclasses import asdict
from pathlib import Path

import fresh_score
import torch
import tyro
from fold_drive import metrics
from novel_roads import drive, freeze
from road_diversity import ADDED, BASE
from source_scale import BUDGET, ROLLOUT, ROUNDS, SEEDS, SLOTS, WORKERS, configs

from kartsim_gym import KARTSIM_COMMIT, evaluate, manifest
from kartsim_gym.manifest import file_sha256

ARMS = {"parent": "eight", "candidate": "sixteen"}
SOURCES = {"eight": list(BASE), "sixteen": list(BASE + ADDED)}


def read(path):
    return json.loads(path.read_text())


def panel(screened: Path, baseline: Path):
    ws, groups, roads, hashes = fresh_score.panel(screened, baseline)
    history = read(screened / "plan.json")["history"]
    screen = read(screened / "screen.json")["hashes"]
    hashes.update({t: file_sha256(ws.track_file(t)) for t in ADDED})
    if (
        len(hashes) != 16
        or None in hashes.values()
        or len(set(hashes.values())) != 16
        or any(history.get(t) != h or screen.get(t) != h for t, h in hashes.items())
    ):
        raise ValueError("training track mismatch")
    if groups.keys() & hashes.keys() or any(
        r["track_sha256"] in hashes.values() or screen.get(r["track"]) != r["track_sha256"]
        for r in roads
    ):
        raise ValueError("training overlap or inconsistent direction hash")
    return ws, groups, roads, hashes


def verify_training(folder, args, tracks, hashes):
    record = manifest.load(folder / "manifest.json")
    totals = read(folder / "summary.json")
    # The exported folder may have moved. Only the output path is host-specific.
    expected = asdict(args)
    expected.pop("out")
    actual = {k: v for k, v in record["command"]["args"].items() if k != "out"}
    seed = args.seed
    controls = {"warmup_per_env": 150, "snapshot_interval": 8, "seed": seed}
    seeds = {
        "torch": seed,
        "numpy": seed,
        "eval": evaluate.EVAL_SEED,
        "stage_resets": [seed * 1000, seed * 1000 + 1],
    }
    extra = {
        "delayed_training",
        "sticky_training",
        "actor_penalty",
        "optimizer",
        "reward_transform",
    }
    if (
        record["kind"] != "train-ppo"
        or record["kartsim"]["pinned_commit"] != KARTSIM_COMMIT
        or record["kartsim"]["checkout_commit"] != KARTSIM_COMMIT
        or actual != json.loads(json.dumps(expected))
        or record.get("init_sha256") is not None
        or record.get("transfer_controls") != controls
        or record.get("seeds") != seeds
        or extra.intersection(record)
        or extra.intersection(totals)
        or [(t["id"], t["track_1s_sha256"]) for t in record["training_tracks"]]
        != [(t, hashes[t]) for t in tracks]
    ):
        raise ValueError(f"invalid scratch settings or sources: {folder.name}")
    if (
        record["results"] != totals
        or totals["rounds"] != ROUNDS
        or totals["workers"] != WORKERS
        or totals["envs"] != WORKERS * SLOTS
        or totals["worker_tracks"] != tracks * (WORKERS // len(tracks))
        or totals["decisions"] != BUDGET
        or totals["decisions_by_track"] != dict.fromkeys(tracks, BUDGET // len(tracks))
    ):
        raise ValueError(f"invalid training budget: {folder.name}")


def audit(study: Path, hashes):
    plan = read(study / "plan.json")
    report = read(study / "summary.json")
    seed = plan.get("seed")
    expected = {
        "schema": "source-scale-v1",
        "pin": KARTSIM_COMMIT,
        "seed": seed,
        "rounds": ROUNDS,
        "sources": SOURCES,
        "hashes": hashes,
        "parent": None,
        "workers": WORKERS,
        "slots": SLOTS,
        "rollout": ROLLOUT,
    }
    if seed not in SEEDS or plan != expected or report.keys() != SOURCES.keys():
        raise ValueError("wrong source-scale plan or arms")
    settings = configs(seed, study, BASE + ADDED)
    actors = {}
    for name, tracks in SOURCES.items():
        folder = study / name
        verify_training(folder, settings[name], tracks, hashes)
        # Hash and load the same bytes. Never deserialize the full trainer checkpoint.
        actors[name] = (folder / "actor.pt").read_bytes()
        actor = hashlib.sha256(actors[name]).hexdigest()
        last = file_sha256(folder / "last.pt")
        if not last or report[name] != {"actor_sha256": actor, "sha256": last, "decisions": BUDGET}:
            raise ValueError(f"invalid checkpoint: {name}")
    if any(report["eight"][k] == report["sixteen"][k] for k in ("actor_sha256", "sha256")):
        raise ValueError("duplicate checkpoints")
    return seed, report, actors


def pair_pass(scores):
    control, candidate = scores["parent"], scores["candidate"]
    return (
        candidate["finishes"] > control["finishes"] and candidate["primary"] >= control["primary"]
    )


def study_pass(summaries):
    """Require three distinct matched seeds, not an improvement in the pooled total."""
    summaries = list(summaries)
    if sorted(s["training_seed"] for s in summaries) != sorted(SEEDS):
        raise ValueError("expected one pair per registered seed")
    return all(pair_pass(s["metrics"]) for s in summaries)


def run(study: Path, baseline: Path, screened: Path, out: Path):
    """Score one seed with raw deterministic actors and replay every JS finish."""
    torch.set_num_threads(1)
    ws, groups, roads, hashes = panel(screened, baseline)
    seed, report, actors = audit(study, hashes)
    policies = {k: fresh_score.policy(io.BytesIO(actors[v])) for k, v in ARMS.items()}
    out.mkdir(parents=True, exist_ok=False)
    digest = freeze(
        out / "plan.json",
        {
            "schema": "scale-score-v1",
            "pin": KARTSIM_COMMIT,
            "engine": "js",
            "mirror": False,
            "seed": evaluate.EVAL_SEED,
            "kart": 0,
            "server": fresh_score.SERVER,
            "screen": fresh_score.SCREEN,
            "fold_plan": fresh_score.PLAN,
            "training_seed": seed,
            "study_plan": file_sha256(study / "plan.json"),
            "manifests": {k: file_sha256(study / k / "manifest.json") for k in SOURCES},
            "arms": ARMS,
            "checkpoints": report,
            "primary": "minimum fold mean over proxy means",
            "gate": "more direction finishes and no lower primary in each of 151, 152, 153",
            "diagnostic": BASE[0],
        },
    )
    rows = drive(ws, roads, policies, out)
    scores = metrics(rows, groups)
    home = {"track": BASE[0], "track_sha256": hashes[BASE[0]], "status": "eligible"}
    diagnostic = drive(ws, [home], policies, out)
    if (
        len(diagnostic) != 2
        or {r["model"] for r in diagnostic} != ARMS.keys()
        or any(r["track"] != BASE[0] or r["status"] != "evaluated" for r in diagnostic)
    ):
        raise ValueError("incomplete Home diagnostic")
    summary = {
        "training_seed": seed,
        "plan_sha256": digest,
        "rows_sha256": freeze(out / "rows.json", rows),
        "metrics": scores,
        "delta": {
            k: scores["candidate"][k] - scores["parent"][k]
            for k in ("primary", "pooled", "finishes")
        },
        "hard": {
            k: {code: scores[k]["strata"][code] for code in ("code-5", "code-6")} for k in ARMS
        },
        "pair_pass": pair_pass(scores),
        "home": diagnostic,
    }
    freeze(out / "summary.json", summary)
    print(summary)


if __name__ == "__main__":
    tyro.cli(run)
