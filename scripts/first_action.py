"""Paired JS diagnostic: neutral steering at decision 1 on the entire old R10 panel."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import tyro
from anchor_disagreement import PLAN, SCORES, checked, metrics, policy
from novel_roads import freeze
from road_diversity import ADDED, BASE, DEV
from road_updates import EXTRA

from kartsim_gym import KARTSIM_COMMIT, actions, evaluate, runtime
from kartsim_gym.build import Workspace
from kartsim_gym.config import EnvConfig
from kartsim_gym.manifest import file_sha256

PANEL = (*EXTRA, *DEV, BASE[0], *ADDED)
SHARDS = {101: "a", 102: "b"}
NEUTRAL = actions.STEER.index("none")
GATE = "Compare all gained and lost completions rather than only failed trajectories."


def verify_control(score, row, race):
    if (
        race.engine != "js"
        or row["status"] != "evaluated"
        or any(row[k] != v for k, v in metrics(race).items())
    ):
        raise ValueError(f"control mismatch: {row['track']} {row['model']}")
    if race.finished:
        path = score / f"{row['track']}-{row['model']}.json"
        saved = json.loads(checked(path, row["verified_actions_sha256"]))
        if saved["track"] != row["track"] or saved["actions"] != race.actions:
            raise ValueError("control actions changed")


def pair(ws, actor, row, score, out):
    track = row["track"]
    prefix = []

    def control(obs):
        choice = actor(obs)
        if len(prefix) < 2:
            prefix.append((obs.copy(), choice.copy()))
        return choice

    baseline = evaluate.race(control, ws, track, engine="js")
    verify_control(score, row, baseline)
    if len(prefix) != 2:
        raise ValueError("missing decision 1")
    steer = prefix[1][1][0, 0]
    index = 0

    def intervention(obs):
        nonlocal index
        choice = actor(obs)
        if index < 2:
            state, original = prefix[index]
            if not np.array_equal(obs, state) or not np.array_equal(choice, original):
                raise ValueError("unmatched prefix or fork")
            if index == 1:
                choice = choice.copy()
                choice[0, 0] = NEUTRAL
        index += 1
        return choice

    result = evaluate.race(intervention, ws, track, engine="js")
    if result.engine != "js" or index < 2:
        raise ValueError("incomplete JS intervention")
    record = {
        "track": track,
        "model": row["model"],
        "from": actions.STEER[steer],
        "control": metrics(baseline),
        "neutral": metrics(result),
        "delta": int(result.finished) - int(baseline.finished),
    }
    if steer == NEUTRAL:
        if result.actions != baseline.actions or metrics(result) != metrics(baseline):
            raise ValueError("no-op changed race")
    elif result.finished:
        path = out / f"{track}-{row['model']}.json"
        evaluate.save_actions(result, path, track=track, config=EnvConfig())
        replay = evaluate.replay(path, ws)
        if (
            replay.engine != "js"
            or replay.actions != result.actions
            or metrics(replay) != metrics(result)
        ):
            raise ValueError("changed finish did not replay")
        record["verified_actions_sha256"] = file_sha256(path)
    return record


def counts(rows):
    return {
        "pairs": len(rows),
        "no_ops": sum(r["from"] == "none" for r in rows),
        "control": sum(r["control"]["outcome"] == "finished" for r in rows),
        "neutral": sum(r["neutral"]["outcome"] == "finished" for r in rows),
        "gains": [r["track"] for r in rows if r["delta"] == 1],
        "losses": [r["track"] for r in rows if r["delta"] == -1],
        "replays": sum("verified_actions_sha256" in r for r in rows),
    }


def run(out: Path = Path("runs/first-action")):
    torch.set_num_threads(1)
    root = Path("runs")
    score = root / "r10-score"
    plan = json.loads(checked(score / "plan.json", PLAN))
    reference = json.loads(checked(score / "summary.json", SCORES))["rows"]
    source = runtime.workspace(auto_setup=False, allow_node_download=False)
    ws = Workspace(source.upstream, (root / "first-visits-b/workspace").resolve(), source.node_bin)
    if (
        not (source.upstream.commit == KARTSIM_COMMIT == plan["training"]["pin"])
        or plan["engine"] != "js"
        or len(PANEL) != 25
        or len(set(PANEL)) != 25
        or any(file_sha256(ws.track_file(t)) != plan["hashes"][t] for t in PANEL)
    ):
        raise ValueError("wrong pin, engine or panel")
    out.mkdir(parents=True, exist_ok=False)
    freeze(
        out / "plan.json",
        {
            "score_plan_sha256": PLAN,
            "score_summary_sha256": SCORES,
            "tracks": PANEL,
            "anchors": list(SHARDS),
            "eval_seed": evaluate.EVAL_SEED,
            "decision": 1,
            "steer": "none",
            "gate": GATE,
        },
    )
    rows = []
    totals = {}
    for seed, shard in SHARDS.items():
        model = f"anchor-{seed}"
        controls = [r for r in reference if r["model"] == model]
        if tuple(r["track"] for r in controls) != PANEL:
            raise ValueError(f"incomplete or reordered panel: {model}")
        path = root / f"r10-anchor-{shard}/out/seed-{seed}/anchor/actor.pt"
        actor = policy(path, plan["actors"][model])
        pairs = [pair(ws, actor, row, score, out) for row in controls]
        rows.extend(pairs)
        totals[model] = counts(pairs)
        print(model, totals[model], flush=True)
    print(out, freeze(out / "summary.json", {"totals": totals, "rows": rows}))


if __name__ == "__main__":
    tyro.cli(run)
