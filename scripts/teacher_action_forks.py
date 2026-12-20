"""Compare one teacher command with full takeover on verified student histories."""

from __future__ import annotations

import json
from itertools import product
from pathlib import Path

import numpy as np
import torch
import tyro
from anchor_transfer import LOG
from ground_loss import RUNS
from independent_duels import policy
from novel_roads import freeze
from pass_forks import checked
from recovery_rescues import build, check_counter
from retention_anchor import ROOT, inputs
from road_vote import cpu_seconds
from source_width import SEEDS
from stall_trace import control
from student_recovery_coverage import prefix
from student_state_labels import teacher_for
from student_state_rehearsal import COLLECTION, LABELS, read, visits
from target_only_fit import load
from teacher_disagreement import SOURCES, sources
from verified_teachers import replay

from kartsim_gym import KARTSIM_COMMIT, actions, observation, runtime
from kartsim_gym.baselines.student import greedy
from kartsim_gym.build import Workspace
from kartsim_gym.manifest import file_sha256

PANELS = ("first", "wall")
ARMS = ("student", "once", "takeover")
WALL = observation.index("wall_contact")
HORIZON = 96
LIMIT = 480


def select(tape, proposals, walls):
    """Pick the first different command in each risk set, with no look-ahead."""
    n = len(proposals)
    if len(tape) < n or len(walls) != n:
        raise ValueError("misaligned query history")
    changed = np.asarray(tape[:n]) != np.asarray(proposals)

    def first(mask):
        found = np.flatnonzero(mask)
        return int(found[0]) if len(found) else None

    return {"first": first(changed), "wall": first(changed & np.asarray(walls, dtype=bool))}


class Fork:
    def __init__(self, tape, cut, student, teacher, arm):
        if arm not in ARMS[1:] or not 0 <= cut < len(tape):
            raise ValueError("invalid fork")
        self.tape, self.cut, self.student, self.teacher, self.arm = tape, cut, student, teacher, arm
        self.index = 0

    def __call__(self, obs):
        i = self.index
        self.index += 1
        if i < self.cut:
            return np.asarray([actions.decode(self.tape[i])], dtype=np.int64)
        if i == self.cut or self.arm == "takeover":
            return self.teacher(obs)
        return self.student(obs)


def measure(row, packets, events, cut):
    if (
        not 0 <= cut < row["decisions"]
        or len(packets) != row["decisions"] + 1
        or any(t < 2 * cut for t in events)
    ):
        raise ValueError("invalid or assisted prefix")
    end = min(cut + HORIZON, row["decisions"])
    future = packets[cut + 1 : end + 1]
    return {
        "prefix": prefix(packets, cut),
        "action": packets[cut + 1][0],
        "steps": end - cut,
        "metres": packets[end][2] - packets[cut][2],
        "wall_flags": sum(bool(obs[WALL]) for _, obs, _ in future),
        "early_rescues": sum(t < 2 * end for t in events),
        "rescues": len(events),
        "outcome": row["outcome"],
        "decisions": row["decisions"],
        "seconds": row["seconds"],
        "strict": row["outcome"] == "finished" and not events,
    }


def summarize(rows):
    if [(r["seed"], r["track"]) for r in rows] != list(product(SEEDS, SOURCES)):
        raise ValueError("missing or reordered source history")
    reports = {}
    for panel in PANELS:
        cases = []
        for row in rows:
            cut = row["cuts"][panel]
            if cut is None:
                continue
            case = row["forks"][str(cut)]
            if (
                set(case) != set(ARMS)
                or len({v["prefix"] for v in case.values()}) != 1
                or case["once"]["action"] != case["takeover"]["action"]
                or case["student"]["action"] == case["once"]["action"]
            ):
                raise ValueError("unmatched fork")
            cases.append(case)
        full = [c for c in cases if all(v["steps"] == HORIZON for v in c.values())]
        report = {"triggered": len(cases), "missed": len(rows) - len(cases), "full": len(full)}
        for arm in ARMS:
            report[arm] = {
                "strict": sum(c[arm]["strict"] for c in cases),
                "gains": sum(c[arm]["strict"] and not c["student"]["strict"] for c in cases),
                "losses": sum(not c[arm]["strict"] and c["student"]["strict"] for c in cases),
                "rescues": sum(c[arm]["rescues"] for c in cases),
                "wall_flags": sum(c[arm]["wall_flags"] for c in full),
                "early_rescues": sum(c[arm]["early_rescues"] for c in full),
                "farther": sum(c[arm]["metres"] > c["student"]["metres"] for c in full),
                "shorter": sum(c[arm]["metres"] < c["student"]["metres"] for c in full),
            }
        report["pass"] = report["once"]["gains"] > 0 and report["once"]["losses"] == 0
        reports[panel] = report
    return {"panels": reports, "pass": all(r["pass"] for r in reports.values())}


def prepare():
    bank, tracks, weights, previous = inputs()
    parents = {f"w256-{s}": previous["models"][f"w256-{s}"]["sha256"] for s in SEEDS}
    labelled = visits(tracks, weights, parents)
    _, paths, refs = sources()
    if refs != weights:
        raise ValueError("teacher lineage changed")
    teachers = {
        k: policy(torch.load(checked(paths[k], sha), map_location="cpu", weights_only=True))
        for k, sha in weights.items()
    }
    report = read(COLLECTION / "summary.json", LABELS)
    rows = []
    for record in report["rows"]:
        seed, t = record["seed"], record["track"]
        x, y = labelled[seed][t]
        tape = read(COLLECTION / "{model}-{track}.json".format(**record), record["tape_sha256"])
        proposals = actions.encode(greedy(y).numpy())
        cuts = select(tape, proposals, x[:, WALL].numpy())
        rows.append(
            {
                "seed": seed,
                "track": t,
                "cuts": cuts,
                "actions": {
                    str(i): int(proposals[i])
                    for i in sorted({i for i in cuts.values() if i is not None})
                },
            }
        )
    return bank, tracks, weights, parents, teachers, report["rows"], labelled, rows


@torch.inference_mode()
def run(out: Path):
    torch.set_num_threads(1)
    out = out.resolve()
    if out.parent != RUNS or not out.name.startswith("teacher-action-forks"):
        raise ValueError("use a fresh teacher-action-forks directory")
    out.mkdir(exist_ok=False)
    plan = freeze(
        out / "plan.json",
        {
            "pin": KARTSIM_COMMIT,
            "source": LABELS,
            "seeds": SEEDS,
            "roads": SOURCES,
            "reset": 999,
            "kart": 0,
            "horizon": HORIZON,
            "limit": LIMIT,
            "panels": PANELS,
            "arms": ARMS,
            "rule": "First disagreement and first wall-flagged disagreement before rescue. One teacher command must add at least one strict finish and lose none per panel. Takeover is diagnostic only.",
        },
    )
    bank, tracks, weights, parents, teachers, controls, labels, selection = prepare()
    cuts_sha = freeze(
        out / "cuts.json", {"parents": parents, "teachers": weights, "rows": selection}
    )
    src = runtime.workspace(auto_setup=False, allow_node_download=False)
    stock = Workspace(src.upstream, RUNS / "fold-screen-a/workspace", src.node_bin)
    ws = build(out, tracks, roads=stock)
    ledger = []

    def drive(t, name, actor):
        row, packets = control(ws, t, name, actor, start_limit=LIMIT - 15)
        logs = (ws.client / "counts.jsonl").read_bytes().splitlines()
        if len(logs) != len(ledger) + 1:
            raise ValueError("counter mismatch")
        events = check_counter(json.loads(logs[-1]), 0, row["decisions"])
        commands = [c for c, _, _ in packets[1:]]
        replay(stock, t, commands, row)
        ledger.append(
            {**row, "events": events, "tape_sha256": freeze(out / f"{name}-{t}.json", commands)}
        )
        return row, packets, events, commands

    rows = []
    for record, item in zip(controls, selection, strict=True):
        seed, t, name = item["seed"], item["track"], record["model"]
        student = load(ROOT / f"{name}.pt", parents[name]).as_policy(True)
        teacher = teachers[teacher_for(t)].as_policy(True)
        old = read(COLLECTION / f"{name}-{t}.json", record["tape_sha256"])
        base, history, events, tape = drive(t, name, student)
        x, _ = labels[seed][t]
        if (
            old != tape
            or events != record["events"]
            or any(base[k] != record[k] for k in base)
            or not np.array_equal(x.numpy(), np.stack([o for _, o, _ in history[: len(x)]]))
        ):
            raise ValueError("R55 control changed")
        forks = {}
        for key, proposed in item["actions"].items():
            cut = int(key)
            arms = {"student": measure(base, history, events, cut)}
            for arm in ARMS[1:]:
                actor = Fork(tape, cut, student, teacher, arm)
                row, packets, rescues, commands = drive(t, f"{name}-{cut}-{arm}", actor)
                case = measure(row, packets, rescues, cut)
                if case["prefix"] != arms["student"]["prefix"] or case["action"] != proposed:
                    raise ValueError("prefix or live teacher mismatch")
                if arm == "takeover" and cut == item["cuts"]["first"]:
                    canonical = actions.encode(greedy(bank[t][1]).numpy()).tolist()
                    if commands != canonical or not case["strict"]:
                        raise ValueError(
                            "first-disagreement takeover differs from autonomous teacher"
                        )
                arms[arm] = case
            forks[key] = arms
        rows.append({**item, "forks": forks})
    scores = summarize(rows)
    if cpu_seconds() >= LIMIT:
        raise RuntimeError("CPU budget exhausted")
    print(
        freeze(
            out / "summary.json",
            {
                "plan_sha256": plan,
                "cuts_sha256": cuts_sha,
                "rows": rows,
                "ledger": ledger,
                "counters_sha256": file_sha256(out / LOG),
                **scores,
                "cpu_s": cpu_seconds(),
            },
        ),
        scores,
    )


if __name__ == "__main__":
    tyro.cli(run)
