"""Score all three frozen R40 anchors against their own R29 development controls."""

from __future__ import annotations

import json
import time
import traceback
from itertools import product
from pathlib import Path

import torch
import tyro
from ground_loss import RUNS
from novel_roads import freeze
from pace_grid import checked
from recovery_rescues import build, check_counter
from road_vote import cpu_seconds
from source_distill import counts
from source_width import SEEDS
from target_only_fit import check_pair, load
from transfer_feedback import ARCHIVE, COUNTERS
from width_transfer import LEDGER, REPORT

from kartsim_gym import KARTSIM_COMMIT, EnvConfig, evaluate, runtime
from kartsim_gym.build import Workspace
from kartsim_gym.manifest import file_sha256

R28 = RUNS / "source-width-r28"
R29 = RUNS / "width-transfer-r29-retry"
R40 = RUNS / "retention-anchor-r40"
ANCHORS = "464a98110a2b5faca7dfbda834bb4de811937d234973bda75d8090e54674c509"
LOG = "workspace/webclone/KartSim-src/client/counts.jsonl"
ARMS = ("w256", "anchor")
NAMES = tuple(f"{a}-{s}" for s, a in product(SEEDS, ARMS))
LIMIT = 480


def budget():
    if cpu_seconds() >= LIMIT - 20:
        raise RuntimeError("insufficient CPU budget; no partial score")


def archive(root, digest):
    report = json.loads(checked(root / "summary.json", digest))
    plan = json.loads(checked(root / "plan.json", report["plan_sha256"]))
    if plan["pin"] != KARTSIM_COMMIT or plan["reset"] != 999 or plan["kart"] != 0:
        raise ValueError("archive pin or reset mismatch")
    return report, plan


def validate_panel(tracks, groups):
    if (
        len(tracks) != 10
        or len(set(tracks.values())) != 10
        or set(groups) != set(tracks)
        or [groups[t]["fold"] for t in tracks] != [i for i in range(1, 6) for _ in range(2)]
        or len({g["proxy"] for g in groups.values()}) != 10
    ):
        raise ValueError("invalid ten-direction development panel")


def inputs():
    # Reuse the exact hash-bound R29 selection. Never scan the full track catalog.
    original, training = archive(R28, REPORT)
    baseline, panel = archive(R29, ARCHIVE)
    adapted, plan = archive(R40, ANCHORS)
    exports = json.loads(checked(R40 / "exports.json", adapted["exports_sha256"]))
    tracks, groups = panel["tracks"], panel["groups"]
    validate_panel(tracks, groups)
    parents = {f"w256-{s}": original["models"][f"w256-{s}"]["sha256"] for s in SEEDS}
    models = {name: exports[name] for name in NAMES}
    if (
        SEEDS != (281, 282, 283)
        or evaluate.EVAL_SEED != 999
        or (EnvConfig().kart, EnvConfig().repeat) != (0, 2)
        or panel["ledger"] != LEDGER
        or panel["report"] != REPORT
        or plan["report"] != REPORT
        or plan["parents"] != parents
        or tuple(plan["seeds"]) != SEEDS
        or plan["tracks"] != training["tracks"]
        or not training["tracks"].items() <= panel["excluded"].items()
        or set(tracks) & panel["excluded"].keys()
        or set(tracks.values()) & set(panel["excluded"].values())
        or any(panel["models"][n] != h or models[n] != h for n, h in parents.items())
        or len(set(models.values())) != 6
        or counts(baseline["rows"], panel["models"], tracks) != baseline["scores"]
    ):
        raise ValueError("inconsistent R28/R29/R40 lineage")
    actors = {}
    for name, digest in models.items():
        root = R28 if name in parents else R40
        net = load(root / f"{name}.pt", digest)
        if not all(torch.isfinite(t).all() for t in net.state_dict().values()):
            raise ValueError("nonfinite checkpoint")
        actors[name] = net
    for seed in SEEDS:
        check_pair(actors[f"w256-{seed}"], actors[f"anchor-{seed}"])
    controls = {}
    logs = checked(R29 / LOG, COUNTERS).splitlines()
    for row, line in zip(baseline["rows"], logs, strict=True):
        name, track = row["model"], row["track"]
        if name not in parents:
            continue
        counter = json.loads(line)
        if len(check_counter(counter, 0, row["steps"])) != row["rescues"]:
            raise ValueError("invalid original rescue count")
        if row["outcome"] == "finished":
            checked(R29 / f"{name}-{track}.json", row["tape_sha256"])
        controls[name, track] = row, counter
    if set(controls) != set(product(parents, tracks)):
        raise ValueError("missing R29 controls")
    return tracks, groups, models, actors, controls


def decision(rows, tracks, groups):
    validate_panel(tracks, groups)
    scores = counts(rows, NAMES, tracks)
    for name, score in scores.items():
        races = [r for r in rows if r["model"] == name]
        score["rescues"] = sum(r["rescues"] for r in races)
        score["assisted_finishes"] = score["standard"] - len(score["strict"])
    pairs = {}
    for seed in SEEDS:
        parent, anchor = [set(scores[f"{a}-{seed}"]["strict"]) for a in ARMS]
        gains, losses = anchor - parent, parent - anchor
        folds = []
        for fold in range(1, 6):
            roads = {t for t in tracks if groups[t]["fold"] == fold}
            folds.append(
                {
                    "fold": fold,
                    "strict": [len(roads & parent), len(roads & anchor)],
                    "gain": sorted(roads & gains),
                    "loss": sorted(roads & losses),
                }
            )
        pairs[seed] = {
            "gain": sorted(gains),
            "loss": sorted(losses),
            "folds": folds,
            "pass": len(gains) > len(losses) and not losses,
        }
    passed = [s for s in SEEDS if pairs[s]["pass"]]
    return {"scores": scores, "pairs": pairs, "passed_seeds": passed, "pass": passed == list(SEEDS)}


def verify_parent(row, counter, controls):
    key = row["model"], row["track"]
    if (row, counter) != controls.get(key):
        raise ValueError(f"R29 control mismatch: {key}")


def drive(out, ws, stock, name, act, track, index):
    budget()
    race = evaluate.race(act, ws, track, EnvConfig(), engine="js")
    logs = (ws.client / "counts.jsonl").read_bytes().splitlines()
    if len(logs) != index + 1:
        raise ValueError("missing or duplicated counter")
    counter = json.loads(logs[-1])
    row = {
        "model": name,
        "track": track,
        "outcome": race.outcome,
        "seconds": race.seconds,
        "steps": race.decisions,
        "rescues": len(check_counter(counter, 0, race.decisions)),
    }
    if race.finished:
        budget()
        tape = out / f"{name}-{track}.json"
        evaluate.save_actions(race, tape, track=track, config=EnvConfig())
        replay = evaluate.replay(tape, stock)
        if (race.actions, race.seconds, race.progress, race.outcome) != (
            replay.actions,
            replay.seconds,
            replay.progress,
            replay.outcome,
        ):
            raise ValueError("stock JS replay mismatch")
        row["tape_sha256"] = file_sha256(tape)
    return row, counter


@torch.inference_mode()
def experiment(out, start):
    budget()
    tracks, groups, models, actors, controls = inputs()
    plan = freeze(
        out / "plan.json",
        {
            "pin": KARTSIM_COMMIT,
            "r28": REPORT,
            "r29": ARCHIVE,
            "r29_counters": COUNTERS,
            "r40": ANCHORS,
            "tracks": tracks,
            "groups": groups,
            "models": models,
            "seeds": SEEDS,
            "arms": ARMS,
            "engine": "js",
            "kart": 0,
            "reset": 999,
            "cpu_limit": LIMIT,
            "gate": "Per seed, more paired strict gains than losses and no lost strict direction in any fold. Strict requires a stock-replayed finish with zero rescues.",
        },
    )
    source = runtime.workspace(auto_setup=False, allow_node_download=False)
    stock = Workspace(source.upstream, RUNS / "fold-screen-a/workspace", source.node_bin)
    ws = build(out, tracks, roads=stock)
    rows = []
    for name in NAMES:
        act = actors[name].as_policy(True)
        for track in tracks:
            row, counter = drive(out, ws, stock, name, act, track, len(rows))
            if name.startswith("w256-"):
                verify_parent(row, counter, controls)
            rows.append(row)
    result = decision(rows, tracks, groups)
    budget()
    result.update(
        rows=rows,
        plan_sha256=plan,
        counters_sha256=file_sha256(out / LOG),
        matched_controls=len(controls),
        cpu_s=cpu_seconds(),
        wall_s=time.monotonic() - start,
    )
    print(freeze(out / "summary.json", result), result["passed_seeds"], result["cpu_s"])


def run(out: Path):
    start = time.monotonic()
    torch.set_num_threads(1)
    out = out.resolve()
    if out.parent != RUNS or not out.name.startswith("anchor-transfer-r41"):
        raise ValueError("use a fresh runs/anchor-transfer-r41* directory")
    out.mkdir(exist_ok=False)
    try:
        experiment(out, start)
    except Exception:
        freeze(out / "error.json", {"error": traceback.format_exc(), "cpu_s": cpu_seconds()})
        raise


if __name__ == "__main__":
    tyro.cli(run)
