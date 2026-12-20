"""Complete the R41 development comparison with all three frozen adapt-only actors."""

from __future__ import annotations

import json
import time
import traceback
from itertools import product
from pathlib import Path

import anchor_transfer as r41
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

from kartsim_gym import KARTSIM_COMMIT, runtime
from kartsim_gym.build import Workspace
from kartsim_gym.manifest import file_sha256

R41 = RUNS / "anchor-transfer-r41"
ARCHIVE = "ce1ecdca69af45b15726a5325908cf14cbf8cee804008d7b4f93c7bbfd63a584"
ARMS = ("w256", "adapt", "anchor")
NAMES = tuple(f"{a}-{s}" for s, a in product(SEEDS, ARMS))
LIMIT = 300


def budget():
    # Reserve room for an entire start and its stock replay in r41.drive.
    if cpu_seconds() >= LIMIT - 30:
        raise RuntimeError("insufficient CPU budget; no partial scores")


def verify_rows(root, rows, logs, names, tracks, controls):
    keys = [(r["model"], r["track"]) for r in rows]
    if keys != list(product(names, tracks)):
        raise ValueError("unexpected race order or incomplete panel")
    for row, line in zip(rows, logs, strict=True):
        counter = json.loads(line)
        if len(check_counter(counter, 0, row["steps"])) != row["rescues"]:
            raise ValueError("rescue trace mismatch")
        if row["model"].startswith("w256-"):
            r41.verify_parent(row, counter, controls)
        if row["outcome"] == "finished":
            tape = root / "{model}-{track}.json".format(**row)
            data = json.loads(checked(tape, row["tape_sha256"]))
            if len(data["actions"]) != row["steps"] or any(
                data[k] != row[k] for k in ("track", "seconds", "outcome")
            ):
                raise ValueError("finish tape mismatch")


def inputs():
    tracks, groups, prior, actors, controls = r41.inputs()
    report, plan = r41.archive(R41, ARCHIVE)
    rows = report["rows"]
    if (
        plan["tracks"] != tracks
        or plan["groups"] != groups
        or plan["models"] != prior
        or (plan["r28"], plan["r29"], plan["r40"]) != (r41.REPORT, r41.ARCHIVE, r41.ANCHORS)
        or plan["r29_counters"] != r41.COUNTERS
        or plan["engine"] != "js"
        or tuple(plan["seeds"]) != SEEDS
        or tuple(plan["arms"]) != r41.ARMS
        or report["matched_controls"] != 30
        or not 0 < report["cpu_s"] < plan["cpu_limit"]
    ):
        raise ValueError("R41 registration mismatch")
    logs = checked(R41 / r41.LOG, report["counters_sha256"]).splitlines()
    verify_rows(R41, rows, logs, r41.NAMES, tracks, controls)
    for key, value in r41.decision(rows, tracks, groups).items():
        if json.loads(json.dumps(value)) != report[key]:
            raise ValueError("R41 score mismatch")
    source, training = r41.archive(r41.R40, r41.ANCHORS)
    models = json.loads(checked(r41.R40 / "exports.json", source["exports_sha256"]))
    if (
        set(models) != set(NAMES)
        or len(set(models.values())) != 9
        or not prior.items() <= models.items()
        or training["arms"] != ["adapt", "anchor"]
        or training["updates"] != 256
        or training["lr"] != 0.0001
    ):
        raise ValueError("R40 export mismatch")
    students = {}
    for seed in SEEDS:
        name = f"adapt-{seed}"
        net = load(r41.R40 / f"{name}.pt", models[name])
        check_pair(actors[f"w256-{seed}"], net)
        if not all(torch.isfinite(t).all() for t in net.state_dict().values()):
            raise ValueError("nonfinite adapt-only checkpoint")
        students[name] = net
    return tracks, groups, models, students, rows


def contrasts(parent, adapt, anchor):
    def change(before, after):
        return {"wins": sorted(after - before), "losses": sorted(before - after)}

    return {
        "strict": [len(parent), len(adapt), len(anchor)],
        "adapt_vs_parent": change(parent, adapt),
        "anchor_vs_parent": change(parent, anchor),
        "anchor_vs_adapt": change(adapt, anchor),
    }


def decision(rows, tracks, groups):
    r41.validate_panel(tracks, groups)
    scores = counts(rows, NAMES, tracks)
    for name, score in scores.items():
        score["rescues"] = sum(r["rescues"] for r in rows if r["model"] == name)
    pairs = {}
    for seed in SEEDS:
        sets = [set(scores[f"{a}-{seed}"]["strict"]) for a in ARMS]
        parent, adapt, anchor = sets
        pair = contrasts(*sets)
        pair["folds"] = []
        for fold in range(1, 6):
            roads = {t for t in tracks if groups[t]["fold"] == fold}
            pair["folds"].append({"fold": fold, **contrasts(*(s & roads for s in sets))})
        pair["net_win"] = len(anchor - adapt) > len(adapt - anchor)
        pair["parent_count_retained"] = len(anchor) >= len(parent)
        pair["pass"] = pair["net_win"] and parent <= anchor
        pairs[seed] = pair
    passed = [s for s in SEEDS if pairs[s]["pass"]]
    return {"scores": scores, "pairs": pairs, "passed_seeds": passed, "pass": passed == list(SEEDS)}


@torch.inference_mode()
def experiment(out, start):
    budget()
    tracks, groups, models, students, prior = inputs()
    plan = freeze(
        out / "plan.json",
        {
            "pin": KARTSIM_COMMIT,
            "r29": r41.ARCHIVE,
            "r40": r41.ANCHORS,
            "r41": ARCHIVE,
            "tracks": tracks,
            "groups": groups,
            "models": models,
            "seeds": SEEDS,
            "arms": ARMS,
            "reuse": r41.NAMES,
            "new": list(students),
            "engine": "js",
            "kart": 0,
            "reset": 999,
            "cpu_limit": LIMIT,
            "gate": "Every seed: more strict anchor wins than losses against adapt-only, retaining every parent strict direction. Strict means stock-replayed finish, zero rescues.",
        },
    )
    budget()
    source = runtime.workspace(auto_setup=False, allow_node_download=False)
    stock = Workspace(source.upstream, RUNS / "fold-screen-a/workspace", source.node_bin)
    ws = build(out, tracks, roads=stock)
    new = []
    for name, net in students.items():
        act = net.as_policy(True)
        for track in tracks:
            budget()
            row, _ = r41.drive(out, ws, stock, name, act, track, len(new))
            new.append(row)
    logs = (out / r41.LOG).read_bytes().splitlines()
    verify_rows(out, new, logs, students, tracks, {})
    rows = [*prior, *new]
    result = decision(rows, tracks, groups)
    budget()
    result.update(
        rows=rows,
        plan_sha256=plan,
        counters_sha256=file_sha256(out / r41.LOG),
        cpu_s=cpu_seconds(),
        wall_s=time.monotonic() - start,
    )
    print(freeze(out / "summary.json", result), result["passed_seeds"], result["cpu_s"])


def run(out: Path):
    start = time.monotonic()
    torch.set_num_threads(1)
    out = out.resolve()
    if out.parent != RUNS or not out.name.startswith("adapt-transfer-r42"):
        raise ValueError("use a fresh runs/adapt-transfer-r42* directory")
    out.mkdir(exist_ok=False)
    try:
        experiment(out, start)
    except Exception:
        freeze(out / "error.json", {"error": traceback.format_exc(), "cpu_s": cpu_seconds()})
        raise


if __name__ == "__main__":
    tyro.cli(run)
