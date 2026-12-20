"""Check whether the recurring R22 strict changes persist after a kart swap."""

from __future__ import annotations

import io
import json
from itertools import product
from pathlib import Path

import torch
import tyro
from fresh_score import panel, policy
from ground_loss import RUNS
from incentive_score import MODELS, audit, validate_exports
from novel_roads import freeze
from recovery_rescues import PROFILES, build, check_counter
from rescue_free import verified
from rescue_incentive import SEEDS
from road_vote import cpu_seconds
from strict_retention import REPORT, classify

from kartsim_gym import KARTSIM_COMMIT, EnvConfig, evaluate
from kartsim_gym.manifest import file_sha256

REFERENCE = "10c31df6832b15d23b4e475798a97fdb2f8bc7e976050f3fcdb8a9bfa7e84b30"
KARTS = (0, 83, 1398)
LIMIT = 360


def repeated(changes):
    label = classify(changes)
    if label.startswith(("twice_", "unanimous_")):
        return 1 if label.endswith("_gain") else -1
    return 0


def selection(reference):
    rows = reference["rows"]
    if (
        len(rows) != 59
        or len({r["track"] for r in rows}) != 59
        or reference["report_sha256"] != REPORT
    ):
        raise ValueError("invalid retention grid")
    selected = {}
    for row in rows:
        changes = {int(k): v for k, v in row["changes"].items()}
        if classify(changes) != row["category"]:
            raise ValueError("inconsistent retention category")
        if repeated(changes):
            selected[row["track"]] = changes
    return selected


def summarize(rows, selected):
    grid = {(r["kart"], r["track"], r["seed"], r["model"]): r for r in rows}
    if len(grid) != len(rows) or set(grid) != set(product(KARTS, selected, SEEDS, MODELS)):
        raise ValueError("incomplete or duplicate race grid")
    if any(type(r["rescues"]) is not int or r["rescues"] < 0 for r in rows):
        raise ValueError("invalid rescue count")
    results = {}
    for track, original in selected.items():
        cells = {}
        for kart in KARTS:
            strict = {}
            for model in MODELS:
                strict[model] = [
                    s
                    for s in SEEDS
                    if grid[kart, track, s, model]["outcome"] == "finished"
                    and grid[kart, track, s, model]["rescues"] == 0
                ]
            changes = {s: int(s in strict["candidate"]) - int(s in strict["parent"]) for s in SEEDS}
            if kart == 0 and changes != original:
                raise ValueError("different practice effect")
            cells[kart] = {
                "strict": strict,
                "changes": changes,
                "category": classify(changes),
                "same_direction": repeated(changes) == repeated(original),
            }
        results[track] = cells
    return results


def archived_inputs(hashes, selected):
    report = json.loads(verified(RUNS / "r22-report-verified/summary.json", REPORT))
    drivers, controls, plans = {}, {}, []
    for pair in report["pairs"]:
        seed = pair["seed"]
        folder = RUNS / f"r22-score/seed-{seed}"
        data = json.loads(verified(folder / "summary.json", pair["source"]))
        plan = json.loads(verified(folder / "plan.json", data["plan_sha256"]))
        batch = "b" if seed == 222 else "a"
        training, source, actors = audit(RUNS / f"r22-cost-{batch}/out/seed-{seed}", hashes)
        if seed != training["seed"] or training != plan["training"] or source != plan["source"]:
            raise ValueError("changed training export")
        plans.append(plan)
        for model, arm in MODELS.items():
            drivers[seed, model] = policy(io.BytesIO(actors[arm]))
        for row in data["rows"]:
            track, model = row["track"], row["model"]
            if track not in selected:
                continue
            ref = dict(row)
            if row["outcome"] == "finished":
                ref["actions"] = json.loads(
                    verified(folder / f"{track}-{model}.json", row["tape_sha256"])
                )["actions"]
                ref["rescues"] = next(
                    m["rescues"]
                    for m in data["measurements"]
                    if (m["track"], m["model"]) == (track, model)
                )
            controls[seed, track, model] = ref
    validate_exports(plans, report["worker_evidence"])
    return drivers, controls


def check_control(row, commands, ref):
    if any(row[k] != ref[k] for k in ("seconds", "outcome", "progress_m", "decisions")):
        raise ValueError("practice endpoint mismatch")
    if row["outcome"] == "finished" and (
        commands != ref["actions"] or row["rescues"] != ref["rescues"]
    ):
        raise ValueError("practice actions or rescues changed")


def run(out: Path):
    torch.set_num_threads(1)
    out = out.resolve()
    if out.parent != RUNS or not out.name.startswith("strict-stability"):
        raise ValueError("use a new runs/strict-stability* directory")
    selected = selection(json.loads(verified(RUNS / "r23-retention/summary.json", REFERENCE)))
    roads, _, inventory, hashes = panel(RUNS / "fold-screen-a", RUNS / "fold-drive-a")
    tracks = {r["track"]: r["track_sha256"] for r in inventory if r["track"] in selected}
    if tracks.keys() != selected.keys() or evaluate.EVAL_SEED != 999:
        raise ValueError("unknown direction or reset")
    drivers, controls = archived_inputs(hashes, selected)
    out.mkdir(exist_ok=False)
    ws = build(out, tracks, roads=roads)
    digest = freeze(
        out / "plan.json",
        {
            "pin": KARTSIM_COMMIT,
            "profiles": PROFILES,
            "reference": REFERENCE,
            "tracks": tracks,
            "karts": KARTS,
            "seeds": SEEDS,
            "eval_seed": 999,
            "observer": file_sha256(ws.client / "env-server.mjs"),
            "cpu_limit": LIMIT,
            "comparison": "at least two differences of original sign, none opposed, on both new karts",
        },
    )
    rows = []
    log = ws.client / "counts.jsonl"
    for kart, track, seed, model in product(KARTS, selected, SEEDS, MODELS):
        if cpu_seconds() > LIMIT - 20:
            raise RuntimeError("insufficient CPU headroom")
        config = EnvConfig(kart=kart)
        run_result = evaluate.race(drivers[seed, model], ws, track, config, engine="js")
        records = log.read_text().splitlines()
        if len(records) != len(rows) + 1:
            raise ValueError("missing or extra terminal log")
        counter = json.loads(records[-1])
        events = check_counter(counter, kart, run_result.decisions)
        row = {
            "kart": kart,
            "track": track,
            "seed": seed,
            "model": model,
            "decisions": run_result.decisions,
            "seconds": run_result.seconds,
            "progress_m": run_result.progress,
            "outcome": run_result.outcome,
            "rescues": len(events),
        }
        if kart == 0:
            check_control(row, run_result.actions, controls[seed, track, model])
        if run_result.finished:
            path = out / f"{track}-{kart}-{seed}-{model}.json"
            evaluate.save_actions(run_result, path, track=track, config=config)
            replay = evaluate.replay(path, roads)
            if (replay.actions, replay.seconds, replay.progress, replay.outcome) != (
                run_result.actions,
                run_result.seconds,
                run_result.progress,
                run_result.outcome,
            ):
                raise ValueError("stock replay mismatch")
            row["tape_sha256"] = file_sha256(path)
        rows.append(row)
    results = summarize(rows, selected)
    if cpu_seconds() >= LIMIT:
        raise RuntimeError("CPU budget exceeded")
    freeze(
        out / "summary.json",
        {"plan_sha256": digest, "rows": rows, "results": results, "cpu_s": cpu_seconds()},
    )
    print(results, cpu_seconds())


if __name__ == "__main__":
    tyro.cli(run)
