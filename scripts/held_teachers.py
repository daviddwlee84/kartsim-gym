"""Collect post-release teacher labels only from changed and verified source runs."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import tyro
from gap_student import DONOR
from ground_loss import RUNS
from independent_duels import policy
from novel_roads import freeze
from pass_forks import checked
from recovery_rescues import build, check_counter
from retention_anchor import inputs
from road_vote import cpu_seconds
from source_distill import SINGLE
from stall_trace import control
from teacher_disagreement import SOURCES, TARGET, sources
from verified_teachers import replay

from kartsim_gym import KARTSIM_COMMIT, actions, runtime
from kartsim_gym.baselines.student import greedy
from kartsim_gym.build import Workspace
from kartsim_gym.manifest import file_sha256

CUTS = (256, 768)
HOLD = 8
WINDOW = 96
LIMIT = 260


class Held:
    def __init__(self, actor, cut):
        self.actor = actor
        self.cut = cut
        self.previous = None
        self.changed = 0
        self.step = 0

    def __call__(self, obs):
        cmd = self.actor(obs)
        if self.cut is not None and self.cut <= self.step < self.cut + HOLD:
            if self.previous is None:
                raise ValueError("hold requires a previous action")
            self.changed += int(not np.array_equal(cmd, self.previous))
            cmd = self.previous.copy()
        self.previous = cmd.copy()
        self.step += 1
        return cmd


def eligible(row):
    return (
        row["cut"] in CUTS
        and row["outcome"] == "finished"
        and row["rescues"] == 0
        and row["changed"] > 0
        and row["decisions"] >= row["cut"] + HOLD + WINDOW
        and row["verified"]
    )


def summarize(rows):
    if [(r["track"], r["cut"]) for r in rows] != [(t, c) for t in SOURCES for c in (None, *CUTS)]:
        raise ValueError("missing source run")
    if any(eligible(r) != ("demo_sha256" in r) for r in rows):
        raise ValueError("wrong label admission")
    tracks = [t for t in SOURCES if any(r["track"] == t and eligible(r) for r in rows)]
    return {
        "roads": tracks,
        "labels": WINDOW * sum(eligible(r) for r in rows),
        "pass": len(tracks) >= 4,
    }


@torch.inference_mode()
def run(out: Path):
    torch.set_num_threads(1)
    out = out.resolve()
    if out.parent != RUNS or not out.name.startswith("held-teachers"):
        raise ValueError("use a fresh held-teachers directory")
    bank, tracks, weights, _ = inputs()
    _, paths, refs = sources()
    if refs != weights:
        raise ValueError("teacher lineage changed")
    src = runtime.workspace(auto_setup=False, allow_node_download=False)
    roads = Workspace(src.upstream, RUNS / "fold-screen-a/workspace", src.node_bin)
    out.mkdir(exist_ok=False)
    plan = freeze(
        out / "plan.json",
        {
            "pin": KARTSIM_COMMIT,
            "tracks": tracks,
            "teachers": weights,
            "cuts": CUTS,
            "hold": HOLD,
            "window": WINDOW,
            "cpu_limit": LIMIT,
            "kart": 0,
            "seed": 999,
            "gate": "Admit only changed zero-rescue stock-replayed finishes with 96 full post-release decisions. Require at least four sources.",
        },
    )
    ws = build(out, tracks, roads=roads)
    rows = []
    for track in SOURCES:
        name = DONOR if track == TARGET else SINGLE
        net = policy(
            torch.load(checked(paths[name], weights[name]), weights_only=True, map_location="cpu")
        )
        ordinary, labels = bank[track]
        original = actions.encode(greedy(labels).numpy()).tolist()
        for cut in (None, *CUTS):
            actor = Held(net.as_policy(True), cut)
            row, packets = control(ws, track, name, actor, start_limit=LIMIT - 15)
            logs = (ws.client / "counts.jsonl").read_text().splitlines()
            if len(logs) != len(rows) + 1:
                raise ValueError("wrong rescue ledger")
            commands = [c for c, _, _ in packets[1:]]
            states = np.stack([x for _, x, _ in packets[:-1]])
            n = len(original) if cut is None else cut
            if commands[:n] != original[:n] or not np.array_equal(states[:n], ordinary[:n].numpy()):
                raise ValueError("teacher history changed")
            rescues = check_counter(json.loads(logs[-1]), 0, len(commands))
            if cut is None and (row["outcome"] != "finished" or rescues or commands != original):
                raise ValueError("ordinary control changed")
            if cut is not None and commands[cut : cut + HOLD] != [commands[cut - 1]] * min(
                HOLD, len(commands) - cut
            ):
                raise ValueError("incorrect hold")
            replay(roads, track, commands, row)
            stem = f"{track}-{cut}"
            row.update(
                cut=cut,
                changed=actor.changed,
                verified=True,
                rescues=len(rescues),
                tape_sha256=freeze(out / f"{stem}.json", commands),
            )
            if cut is not None and eligible(row):
                section = slice(cut + HOLD, cut + HOLD + WINDOW)
                x = torch.from_numpy(states[section])
                y = net.actor(net.norm(x))
                if (
                    not torch.isfinite(y).all()
                    or actions.encode(greedy(y).numpy()).tolist() != commands[section]
                ):
                    raise ValueError("post-hold labels differ from tape")
                dest = out / f"{stem}.npz"
                np.savez(dest, states=x.numpy(), logits=y.numpy())
                row["demo_sha256"] = file_sha256(dest)
            rows.append(row)
    report = summarize(rows)
    if cpu_seconds() >= LIMIT:
        raise RuntimeError("CPU limit")
    print(
        freeze(
            out / "summary.json",
            {"plan_sha256": plan, "rows": rows, **report, "cpu_s": cpu_seconds()},
        ),
        report,
    )


if __name__ == "__main__":
    tyro.cli(run)
