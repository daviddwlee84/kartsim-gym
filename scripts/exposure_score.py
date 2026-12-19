"""Score one long sixteen-road actor against both same-seed R15 references."""

from __future__ import annotations

import hashlib
import io
import json
from contextlib import redirect_stdout
from dataclasses import asdict, replace
from pathlib import Path

import fresh_score
import scale_score
import torch
import tyro
from fold_drive import metrics
from novel_roads import drive, freeze
from road_diversity import ADDED, BASE
from source_scale import SEEDS, configs

from kartsim_gym import KARTSIM_COMMIT, evaluate, manifest
from kartsim_gym.manifest import file_sha256

TRACKS = list(BASE + ADDED)
BUDGET = 10_485_760
R15 = Path("runs/r15-analysis/summary.json")
# Published in docs/research/source-scale.md, independent of the supplied score directory.
R15_SHA256 = "921b08eb51dd7905b33235bc5a2e68fa8fe5e1e967bc558863c92dae2a008200"
HARD = ("code-5", "code-6")
MODEL = "sixteen-long"


def audit(study, hashes):
    plan = scale_score.read(study / "plan.json")
    seed = plan.get("seed")
    expected_plan = {
        "schema": "exposure-v1",
        "pin": KARTSIM_COMMIT,
        "seed": seed,
        "rounds": 256,
        "tracks": TRACKS,
        "hashes": hashes,
        "parent": None,
    }
    if type(seed) is not int or seed not in SEEDS or plan != expected_plan:
        raise ValueError("invalid exposure plan")

    folder = study / "sixteen"
    record = manifest.load(folder / "manifest.json")
    totals = scale_score.read(folder / "summary.json")
    args = replace(configs(seed, study, BASE + ADDED)["sixteen"], rounds=256)
    expected = asdict(args)
    expected.pop("out")  # The training directory can move between hosts.
    actual = {k: v for k, v in record["command"]["args"].items() if k != "out"}
    extras = {
        "delayed_training",
        "sticky_training",
        "actor_penalty",
        "optimizer",
        "reward_transform",
    }
    seeds = {
        "torch": seed,
        "numpy": seed,
        "eval": evaluate.EVAL_SEED,
        "stage_resets": [seed * 1000, seed * 1000 + 1],
    }
    controls = {"warmup_per_env": 150, "snapshot_interval": 8, "seed": seed}
    if (
        record["kind"] != "train-ppo"
        or record["kartsim"]["pinned_commit"] != KARTSIM_COMMIT
        or record["kartsim"]["checkout_commit"] != KARTSIM_COMMIT
        or actual != json.loads(json.dumps(expected))
        or record.get("init_sha256") is not None
        or record.get("transfer_controls") != controls
        or record.get("seeds") != seeds
        or extras.intersection(record)
        or extras.intersection(totals)
        or [(r["id"], r["track_1s_sha256"]) for r in record["training_tracks"]]
        != [(t, hashes[t]) for t in TRACKS]
    ):
        raise ValueError("invalid scratch manifest")
    if (
        record["results"] != totals
        or totals["rounds"] != 256
        or totals["workers"] != 16
        or totals["envs"] != 160
        or totals["worker_tracks"] != TRACKS
        or totals["decisions"] != BUDGET
        or totals["decisions_by_track"] != dict.fromkeys(TRACKS, 655_360)
    ):
        raise ValueError("invalid exposure budget")

    actor = (folder / "actor.pt").read_bytes()
    last = file_sha256(folder / "last.pt")
    checkpoint = {
        "actor_sha256": hashlib.sha256(actor).hexdigest(),
        "sha256": last,
        "decisions": BUDGET,
    }
    if not last or scale_score.read(study / "summary.json") != {"sixteen": checkpoint}:
        raise ValueError("invalid exposure checkpoint")
    return seed, checkpoint, actor


def checked_json(path, digest):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"R15 digest mismatch: {path.name}")
    return json.loads(data)


def check_home(rows, models):
    if len(rows) != len(models) or {(r["model"], r["track"], r["status"]) for r in rows} != {
        (model, BASE[0], "evaluated") for model in models
    }:
        raise ValueError("incomplete Home diagnostic")


def verify_reference(reference, seed, groups):
    aggregate = checked_json(R15, R15_SHA256)
    if aggregate["seeds"] != list(SEEDS) or len(aggregate["sources"]) != len(SEEDS):
        raise ValueError("invalid R15 seed inventory")
    digest = aggregate["sources"][SEEDS.index(seed)]
    summary = checked_json(reference / "summary.json", digest)
    plan = checked_json(reference / "plan.json", summary["plan_sha256"])
    rows = checked_json(reference / "rows.json", summary["rows_sha256"])
    if (
        summary["training_seed"] != seed
        or plan["training_seed"] != seed
        or plan["schema"] != "scale-score-v1"
        or plan["pin"] != KARTSIM_COMMIT
        or plan["arms"] != scale_score.ARMS
        or plan["engine"] != "js"
        or plan["mirror"] is not False
        or plan["kart"] != 0
        or plan["seed"] != evaluate.EVAL_SEED
        or plan["server"] != fresh_score.SERVER
        or plan["screen"] != fresh_score.SCREEN
        or plan["fold_plan"] != fresh_score.PLAN
        or plan["diagnostic"] != BASE[0]
    ):
        raise ValueError("R15 seed or protocol mismatch")
    if json.loads(json.dumps(metrics(rows, groups))) != summary["metrics"]:
        raise ValueError("R15 metrics disagree with original rows")
    check_home(summary["home"], scale_score.ARMS)
    for row in rows + summary["home"]:
        if row["outcome"] == "finished":
            path = reference / f"{row['track']}-{row['model']}.json"
            if not path.is_file() or file_sha256(path) != row["verified_actions_sha256"]:
                raise ValueError("missing or modified R15 replay")
    return digest, rows, summary["home"]


def compare(original, rows, groups):
    if any(r["model"] != MODEL for r in rows):
        raise ValueError("unexpected exposure model")
    candidate = [dict(r, model="candidate") for r in rows]
    pairs = {}
    for label, name in scale_score.ARMS.items():
        control = [dict(r, model="parent") for r in original if r["model"] == label]
        pairs[name] = metrics(control + candidate, groups)

    after = pairs["eight"]["candidate"]
    comparisons = {}
    for name, scores in pairs.items():
        before = scores["parent"]
        comparisons[name] = {
            "reference": before,
            "delta": {k: after[k] - before[k] for k in ("finishes", "primary", "pooled")},
            "gained": scores["gained"],
            "lost": scores["lost"],
            "hard_lost": [t for t in scores["lost"] if str(groups[t]["code"]) in ("5", "6")],
        }
    return after, comparisons


def pair_pass(comparisons):
    delta = comparisons["eight"]["delta"]
    return (
        delta["finishes"] > 0
        and delta["primary"] > 0
        and not comparisons["eight"]["hard_lost"]
        and not comparisons["sixteen"]["hard_lost"]
    )


def study_pass(summaries):
    summaries = list(summaries)
    if sorted(s["training_seed"] for s in summaries) != sorted(SEEDS):
        raise ValueError("expected one comparison per registered seed")
    return all(pair_pass(s["comparisons"]) for s in summaries)


def run(study: Path, reference: Path, baseline: Path, screened: Path, out: Path):
    """Verify one training export and its R15 controls before driving the new actor."""
    ws, groups, roads, hashes = scale_score.panel(screened, baseline)
    seed, checkpoint, actor = audit(study, hashes)
    source, original, previous_home = verify_reference(reference, seed, groups)
    torch.set_num_threads(1)
    policies = {MODEL: fresh_score.policy(io.BytesIO(actor))}
    out.mkdir(parents=True, exist_ok=False)
    digest = freeze(
        out / "plan.json",
        {
            "schema": "exposure-score-v1",
            "pin": KARTSIM_COMMIT,
            "engine": "js",
            "mirror": False,
            "kart": 0,
            "seed": evaluate.EVAL_SEED,
            "server": fresh_score.SERVER,
            "screen": fresh_score.SCREEN,
            "fold_plan": fresh_score.PLAN,
            "training_seed": seed,
            "study_plan": file_sha256(study / "plan.json"),
            "manifest": file_sha256(study / "sixteen" / "manifest.json"),
            "checkpoint": checkpoint,
            "model": MODEL,
            "r15_analysis": R15_SHA256,
            "reference_sha256": source,
            "gate": "strictly beat eight on finishes and minimum fold; retain both arms' code 5/6 finishes in every seed",
            "diagnostic": BASE[0],
        },
    )
    home = {"track": BASE[0], "track_sha256": hashes[BASE[0]], "status": "eligible"}
    # drive prints individual direction IDs; keep those in the private run directory.
    with (out / "drive.log").open("x") as log, redirect_stdout(log):
        rows = drive(ws, roads, policies, out)
        scores, comparisons = compare(original, rows, groups)
        diagnostic = drive(ws, [home], policies, out)
    check_home(diagnostic, policies)
    arms = {name: result["reference"] for name, result in comparisons.items()}
    arms[MODEL] = scores
    summary = {
        "training_seed": seed,
        "plan_sha256": digest,
        "rows_sha256": freeze(out / "rows.json", rows),
        "metrics": scores,
        "comparisons": comparisons,
        "hard": {name: {k: arm["strata"][k] for k in HARD} for name, arm in arms.items()},
        "pair_pass": pair_pass(comparisons),
        "home": {scale_score.ARMS[r["model"]]: r for r in previous_home} | {MODEL: diagnostic[0]},
    }
    freeze(out / "summary.json", summary)
    print(seed, scores["finishes"], scores["primary"], "pair_pass", summary["pair_pass"])


if __name__ == "__main__":
    tyro.cli(run)
