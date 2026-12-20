"""Validate all matched continuation exports, then evaluate both finish definitions."""

from __future__ import annotations

import io
import json
from dataclasses import asdict
from pathlib import Path

import torch
import tyro
from fresh_score import panel, policy
from ground_loss import RUNS, replay
from novel_roads import freeze
from rescue_coverage import score_pair
from rescue_free import BUNDLE, PILOT, verified
from rescue_incentive import (
    ARMS,
    GATE,
    PARENT,
    ROUNDS,
    SEEDS,
    SLOTS,
    STEPS,
    TRACKS,
    event_counts,
    settings,
)
from road_vote import cpu_seconds
from stall_trace import budget, control

from kartsim_gym import KARTSIM_COMMIT, evaluate
from kartsim_gym.manifest import file_sha256

MODELS = {"parent": "control", "candidate": "extra"}
LIMIT = 750


def validate_manifest(manifest, summary, plan, seed, rounds):
    args = manifest["command"]["args"]
    want = asdict(settings(Path("."), Path("init.pt"), seed, rounds))
    for k in ("out", "init"):
        want.pop(k)
    amount = rounds * SLOTS * STEPS
    if (
        manifest["kind"] != "train-ppo"
        or manifest["kartsim"]["checkout_commit"] != KARTSIM_COMMIT
        or manifest["kartsim"]["pinned_commit"] != KARTSIM_COMMIT
        or manifest["init_sha256"] != plan["init"]
        or not args["init"]
        or {k: v for k, v in args.items() if k not in ("out", "init")}
        != json.loads(json.dumps(want))
        or manifest["results"] != summary
        or summary["rounds"] != rounds
        or summary["worker_tracks"] != list(TRACKS)
        or summary["decisions"] != len(TRACKS) * amount
        or summary["decisions_by_track"] != dict.fromkeys(TRACKS, amount)
        or manifest["seeds"]
        != {"torch": seed, "numpy": seed, "stage_resets": [seed * 1000], "eval": 999}
        or manifest["transfer_controls"]
        != {"warmup_per_env": 150, "snapshot_interval": 8, "seed": seed}
        or [(r["id"], r["track_1s_sha256"]) for r in manifest["training_tracks"]]
        != list(plan["tracks"].items())
        or [(e["mode"], e["engines"], e["workers"]) for e in manifest["envs"]]
        != [("train", ["js"], 8), ("eval", ["js"], 1)]
    ):
        raise ValueError("training settings or budget mismatch")


def validate_registration(plan, report, hashes, *, smoke=False, expected_seed=None):
    seed = plan["seed"]
    rounds = 1 if smoke else ROUNDS
    if (
        seed not in SEEDS
        or plan["smoke"] is not smoke
        or plan["rounds"] != rounds
        or plan["charges"] != ARMS
        or plan["tracks"] != hashes
        or tuple(plan["tracks"]) != TRACKS
        or plan["pin"] != KARTSIM_COMMIT
        or plan["parent"] != PARENT
        or plan["gate"] != GATE
        or report["arms"].keys() != ARMS.keys()
    ):
        raise ValueError("unexpected continuation registration")
    if expected_seed is not None and seed != expected_seed:
        raise ValueError("unexpected seed result")
    if any(report["arms"][name]["extra"] != cost for name, cost in ARMS.items()):
        raise ValueError("wrong arm charge")
    return seed, rounds


def verify_tape(folder, row):
    path = folder / f"{row['track']}-{row['model']}.json"
    actions = json.loads(verified(path, row["tape_sha256"]))["actions"]
    if (
        not isinstance(actions, list)
        or len(actions) != row["decisions"]
        or not actions
        or any(type(a) is not int or not 0 <= a < 96 for a in actions)
    ):
        raise ValueError("invalid finish tape")


def audit(folder, hashes, *, smoke=False):
    report = json.loads((folder / "pair.json").read_bytes())
    plan = json.loads(verified(folder / "plan.json", report["plan_sha256"]))
    seed, rounds = validate_registration(plan, report, hashes, smoke=smoke)
    actors = {}
    for name, cost in ARMS.items():
        arm = report["arms"][name]
        root = folder / name
        if (
            arm["extra"] != cost
            or event_counts(sorted(root.glob("hits-*.jsonl")), rounds) != arm["events"]
        ):
            raise ValueError("unexpected charge or events")
        files = arm["files"]
        summary = json.loads(verified(root / "summary.json", files["summary.json"]))
        manifest = json.loads(verified(root / "manifest.json", files["manifest.json"]))
        validate_manifest(manifest, summary, plan, seed, rounds)
        actors[name] = verified(root / "actor.pt", files["actor.pt"])
    return plan, report, actors


def validate_rebuild(plans, evidence):
    """Bind an independently reproduced worker report to the exact training runs."""
    if evidence.get("pin") != KARTSIM_COMMIT:
        raise ValueError("wrong worker pin")
    workers = evidence["workers"]
    if set(workers) != {str(seed) for seed in SEEDS}:
        raise ValueError("wrong worker seed inventory")
    normalized = set()
    for p in plans:
        run = p["training"]
        proof = workers[str(run["seed"])]
        if run["stock"] != evidence["stock"] or run["training"] != proof["raw"]:
            raise ValueError("wrong worker or stock digest")
        digest = proof["normalized"]
        line = proof["line"]
        if (
            type(line) is not int
            or line < 1
            or not isinstance(digest, str)
            or len(digest) != 64
            or any(c not in "0123456789abcdef" for c in digest)
        ):
            raise ValueError("invalid worker evidence")
        normalized.add((line, digest))
    if len(normalized) != 1:
        raise ValueError("worker differences beyond source comment")


def validate_exports(plans, evidence=None):
    if [p["training"]["seed"] for p in plans] != list(SEEDS):
        raise ValueError("incomplete or repeated seed")
    if evidence is not None:
        validate_rebuild(plans, evidence)
    elif len({(p["training"]["training"], p["training"]["stock"]) for p in plans}) != 1:
        raise ValueError("mixed training worker versions")
    seen = set()
    for p in plans:
        current = {p["source"]["arms"][a]["files"]["actor.pt"] for a in ARMS}
        if current & seen:
            raise ValueError("actor reused across seeds")
        seen.update(current)


def transitions(groups, measurements):
    """Cross-tabulate the two arms after score_pair verifies the complete grid."""
    labels = ("strict", "assisted", "dnf")
    table = {a: dict.fromkeys(labels, 0) for a in labels}
    finishes = {
        (r["track"], r["model"]): "assisted" if r["rescues"] else "strict" for r in measurements
    }
    for track in groups:
        before = finishes.get((track, "parent"), "dnf")
        after = finishes.get((track, "candidate"), "dnf")
        table[before][after] += 1
    return table


def passes(pair):
    standard, strict = pair["standard"], pair["metrics"]
    return (
        strict["candidate"]["finishes"] > strict["parent"]["finishes"]
        and standard["candidate"]["finishes"] >= standard["parent"]["finishes"]
        and all(p["candidate"]["primary"] >= p["parent"]["primary"] for p in (standard, strict))
    )


def score(folder, out, ws, groups, hashes, helper):
    plan, report, actors = audit(folder, hashes)
    seed = plan["seed"]
    out.mkdir(parents=True, exist_ok=False)
    registration = freeze(
        out / "plan.json",
        {
            "source": report,
            "training": plan,
            "observer": BUNDLE,
            "seed": evaluate.EVAL_SEED,
            "gate": GATE,
        },
    )
    rows = []
    measurements = []
    for model, arm in MODELS.items():
        act = policy(io.BytesIO(actors[arm]))
        for track in groups:
            row, packets = control(ws, track, model, act, start_limit=LIMIT - 25)
            if row["outcome"] == "finished":
                budget(LIMIT - 15)
                measured, _, _ = replay(ws, helper, row, packets)
                row["tape_sha256"] = freeze(
                    out / f"{track}-{model}.json", {"actions": [p[0] for p in packets[1:]]}
                )
                measurements.append({**row, "rescues": measured["rescues"]})
            rows.append(row)
    pair = score_pair(rows, groups, measurements)
    budget(LIMIT)
    result = {
        "seed": seed,
        "plan_sha256": registration,
        "rows": rows,
        "measurements": measurements,
        **pair,
        "pass": passes(pair),
        "cpu_s": cpu_seconds(),
    }
    freeze(out / "summary.json", result)
    print(
        seed,
        [(k, [pair[k][m]["finishes"] for m in MODELS]) for k in pair],
        result["pass"],
        result["cpu_s"],
    )


# Independent, build-only reproduction of the three archived R22 workers.
REBUILD_SHA256 = "4db407c44caf8e2350f87b0036c14029ec71023b0bf631856aaca5a13d712311"


def run(study: Path, out: Path, aggregate: bool = False, rebuild: Path | None = None):
    """Score a seed directory or aggregate three completed seed directories."""
    torch.set_num_threads(1)
    ws, groups, _, hashes = panel(RUNS / "fold-screen-a", RUNS / "fold-drive-a")
    helper = PILOT / "kartsim-gym-ground.mjs"
    if (
        len(groups) != 59
        or file_sha256(helper) != BUNDLE
        or not (PILOT / "kart-profiles.json").samefile(ws.client / "kart-profiles.json")
    ):
        raise ValueError("invalid JS probe")
    if not aggregate:
        if rebuild is not None:
            raise ValueError("worker evidence is for aggregation only")
        score(study, out, ws, groups, hashes, helper)
        return
    pairs = []
    plans = []
    for seed in SEEDS:
        folder = study / f"seed-{seed}"
        path = folder / "summary.json"
        data = json.loads(path.read_bytes())
        plan = json.loads(verified(folder / "plan.json", data["plan_sha256"]))
        plans.append(plan)
        validate_registration(plan["training"], plan["source"], hashes, expected_seed=seed)
        if (
            data["seed"] != seed
            or plan["gate"] != GATE
            or plan["observer"] != BUNDLE
            or plan["seed"] != evaluate.EVAL_SEED
        ):
            raise ValueError("unexpected seed result")
        pair = score_pair(data["rows"], groups, data["measurements"])
        if [{k: v for k, v in r.items() if k != "rescues"} for r in data["measurements"]] != [
            r for r in data["rows"] if r["outcome"] == "finished"
        ]:
            raise ValueError("mismatched measurement")
        for r in data["measurements"]:
            verify_tape(folder, r)
        if any(data[k] != json.loads(json.dumps(v)) for k, v in pair.items()) or data[
            "pass"
        ] != passes(pair):
            raise ValueError("changed scores")
        pairs.append(
            {
                "seed": seed,
                "source": file_sha256(path),
                **pair,
                "transitions": transitions(groups, data["measurements"]),
                "pass": passes(pair),
            }
        )
    evidence = None if rebuild is None else json.loads(verified(rebuild, REBUILD_SHA256))
    validate_exports(plans, evidence)
    out.mkdir(parents=True, exist_ok=False)
    result = {"pairs": pairs, "pass": all(p["pass"] for p in pairs)}
    if evidence is not None:
        result["rebuild_sha256"] = REBUILD_SHA256
        result["worker_evidence"] = evidence
    freeze(out / "summary.json", result)
    print("passed seeds", [p["seed"] for p in pairs if p["pass"]])


if __name__ == "__main__":
    tyro.cli(run)
