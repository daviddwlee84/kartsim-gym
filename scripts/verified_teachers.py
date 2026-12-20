"""Build a training-only demonstration bank from three frozen Eight policies."""

from __future__ import annotations

import io
import json
from itertools import product
from pathlib import Path

import numpy as np
import torch
import tyro
from fresh_score import panel
from ground_loss import RUNS
from novel_roads import freeze
from pace_grid import checked, inputs
from recovery_rescues import PROFILES, build, check_counter
from road_diversity import BASE
from road_vote import cpu_seconds
from stall_trace import control

from kartsim_gym import KARTSIM_COMMIT, EnvConfig, actions, evaluate
from kartsim_gym.baselines.ppo import Policy
from kartsim_gym.manifest import file_sha256

TEACHERS = ("eight-141", "eight-142", "eight-143")
LIMIT = 200


def inventory(rows, teachers=TEACHERS, tracks=BASE):
    keys = {(r["model"], r["track"]) for r in rows}
    if len(rows) != len(keys) or keys != set(product(teachers, tracks)):
        raise ValueError("incomplete or duplicate teacher grid")
    eligible = {t: [] for t in tracks}
    for r in rows:
        if r["status"] != "evaluated" or type(r["rescues"]) is not int or r["rescues"] < 0:
            raise ValueError("invalid observation")
        finished = r["outcome"] == "finished"
        if finished != bool(r.get("tape_sha256")):
            raise ValueError("finish replay mismatch")
        if bool(r.get("demo_sha256")) != (finished and not r["rescues"]):
            raise ValueError("invalid demonstration membership")
        if r.get("demo_sha256"):
            eligible[r["track"]].append(r["model"])
    return eligible


def replay(roads, track, commands, row):
    stream = iter(commands)

    def act(_):
        return np.asarray([next(stream)], dtype=np.uint8)

    race = evaluate.race(act, roads, track, EnvConfig(), engine="js")
    if (race.outcome, race.seconds, race.progress, race.actions) != (
        row["outcome"],
        row["seconds"],
        row["progress_m"],
        commands,
    ):
        raise ValueError("stock replay diverged")


@torch.inference_mode()
def collect_grid(roads, ws, out, paths, weights, tracks, limit):
    """Drive a registered grid and label only stock-replayed rescue-free finishes."""
    rows = []
    for name in weights:
        net = Policy().eval()
        net.load_state_dict(
            torch.load(
                io.BytesIO(checked(paths[name], weights[name])),
                map_location="cpu",
                weights_only=True,
            ),
            strict=True,
        )
        if not all(torch.isfinite(v).all() for v in net.state_dict().values()):
            raise ValueError("invalid actor")
        for track in tracks:
            row, packets = control(ws, track, name, net.as_policy(True), start_limit=limit - 15)
            logs = (ws.client / "counts.jsonl").read_text().splitlines()
            if len(logs) != len(rows) + 1:
                raise ValueError("missing or repeated rescue log")
            row["rescues"] = len(check_counter(json.loads(logs[-1]), 0, row["decisions"]))
            if row["outcome"] == "finished":
                commands = [a for a, _, _ in packets[1:]]
                replay(roads, track, commands, row)
                label = f"{track}-{name}"
                row["tape_sha256"] = freeze(out / f"{label}.json", commands)
                if not row["rescues"]:
                    states = np.stack([o for _, o, _ in packets[:-1]])
                    x = torch.from_numpy(states)
                    logits = net.actor(net.norm(x))
                    heads = torch.stack(
                        [h.argmax(1) for h in logits.split(actions.HEADS, dim=1)], dim=1
                    )
                    if (
                        not torch.isfinite(logits).all()
                        or actions.encode(heads.numpy()).tolist() != commands
                    ):
                        raise ValueError("demonstration logits do not match greedy commands")
                    dest = out / f"{label}.npz"
                    np.savez(dest, states=states, logits=logits.numpy())
                    row["demo_sha256"] = file_sha256(dest)
            rows.append(row)
        print(name, len(rows), cpu_seconds(), flush=True)
    return rows


@torch.inference_mode()
def run(out: Path):
    torch.set_num_threads(1)
    out = out.resolve()
    if out.parent != RUNS or not out.name.startswith("verified-teachers"):
        raise ValueError("use a fresh runs/verified-teachers* directory")
    roads, groups, _, hashes = panel(RUNS / "fold-screen-a", RUNS / "fold-drive-a")
    if set(hashes) != set(BASE) or groups.keys() & hashes.keys() or evaluate.EVAL_SEED != 999:
        raise ValueError("source split mismatch")
    actors, paths = inputs(RUNS, hashes[BASE[0]])
    weights = {m: actors[m]["sha256"] for m in TEACHERS}
    out.mkdir(exist_ok=False)
    ws = build(out, hashes, roads=roads)
    plan = freeze(
        out / "plan.json",
        {
            "pin": KARTSIM_COMMIT,
            "tracks": hashes,
            "teachers": weights,
            "profiles": PROFILES,
            "seed": 999,
            "kart": 0,
            "cpu_limit": LIMIT,
            "rule": "one greedy run per source and actor, admit every exact zero-rescue finish only",
        },
    )
    rows = collect_grid(roads, ws, out, paths, weights, BASE, LIMIT)
    eligible = inventory(rows)
    if cpu_seconds() >= LIMIT:
        raise RuntimeError("teacher collection budget exceeded")
    freeze(
        out / "summary.json",
        {"plan_sha256": plan, "rows": rows, "eligible": eligible, "cpu_s": cpu_seconds()},
    )
    print(eligible)


if __name__ == "__main__":
    tyro.cli(run)
