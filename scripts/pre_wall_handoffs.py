"""Locate bounded intervention windows relative to a student's first wall observation."""

from __future__ import annotations

import json
from itertools import product
from pathlib import Path

import numpy as np
import torch
import tyro
from anchor_transfer import LOG
from gap_student import DONOR, TARGET
from ground_loss import RUNS
from novel_roads import freeze
from recovery_rescues import build, check_counter
from retention_anchor import ROOT
from road_vote import cpu_seconds
from source_width import SEEDS
from stall_trace import control
from student_recovery_coverage import prefix
from student_state_rehearsal import COLLECTION, LABELS, read
from target_only_fit import load
from teacher_action_forks import HORIZON, WALL, prepare
from verified_teachers import replay

from kartsim_gym import KARTSIM_COMMIT, actions, runtime
from kartsim_gym.build import Workspace
from kartsim_gym.manifest import file_sha256

REFERENCE = "593e04da609c13585eaf545d22a6209b7a4f8af058d9d844d16934e63abb36e3"
LEADS = (0, 8, 16, 32, 64)
DURATIONS = (1, 8, 32, None)
LIMIT = 420


def first_wall(states):
    indices = np.flatnonzero(states[:, WALL])
    if not len(indices) or indices[0] < max(LEADS):
        raise ValueError("missing or too early first wall observation")
    return int(indices[0])


class Intervention:
    def __init__(self, tape, cut, duration, student, teacher):
        if cut < 0 or cut >= len(tape) or duration not in DURATIONS:
            raise ValueError("invalid intervention")
        self.tape = tape
        self.cut = cut
        self.end = None if duration is None else cut + duration
        self.student = student
        self.teacher = teacher
        self.step = 0
        self.changes = []

    def __call__(self, obs):
        i = self.step
        self.step += 1
        if i < self.cut:
            return np.asarray([actions.decode(self.tape[i])], dtype=np.int64)
        if self.end is not None and i >= self.end:
            return self.student(obs)
        choice = self.teacher(obs)
        if not np.array_equal(choice, self.student(obs)):
            self.changes.append(i)
        return choice


def window(packets, events, wall):
    # Keep the original race clock even when the branch no longer touches a wall.
    stop = min(len(packets) - 1, wall + HORIZON)
    flags = [i for i, (_, obs, _) in enumerate(packets[: stop + 1]) if obs[WALL]]
    return {
        "first_wall": flags[0] if flags else None,
        "observed": stop,
        "flags": len(flags),
        "early_rescues": sum(t < 2 * stop for t in events),
        "progress_m": packets[stop][2] if stop == wall + HORIZON else None,
    }


def summarize(bases, rows):
    if [b["seed"] for b in bases] != list(SEEDS) or any(
        b["outcome"] != "noProgress" for b in bases
    ):
        raise ValueError("changed student controls")
    if [(r["seed"], r["lead"], r["duration"]) for r in rows] != list(
        product(SEEDS, LEADS, DURATIONS)
    ):
        raise ValueError("missing or reordered interventions")
    table = {}
    for r in rows:
        seed, lead, duration = r["seed"], r["lead"], r["duration"]
        base = bases[SEEDS.index(seed)]
        if r["cut"] != base["wall"] - lead or r["prefix"] != base["prefixes"][str(lead)]:
            raise ValueError("unmatched prefix")
        if r["changes"] != sorted(set(r["changes"])) or any(
            not r["cut"]
            <= i
            < (r["decisions"] if duration is None else min(r["cut"] + duration, r["decisions"]))
            for i in r["changes"]
        ):
            raise ValueError("invalid changed action indices")
        table[seed, lead, duration] = r

    def strict(r):
        return r["outcome"] == "finished" and not r["events"]

    cells = []
    for lead, duration in product(LEADS, DURATIONS):
        group = [table[s, lead, duration] for s in SEEDS]
        effective = [
            r
            for r in group
            if r["changes"] and (duration is None or r["decisions"] > r["cut"] + duration)
        ]
        gains = [
            r["seed"] for r in effective if strict(r) and not strict(table[r["seed"], 0, duration])
        ]
        losses = [
            s
            for s in SEEDS
            if strict(table[s, 0, duration]) and not strict(table[s, lead, duration])
        ]
        cells.append(
            {
                "lead": lead,
                "duration": duration,
                "effective": len(effective),
                "noops": sum(not r["changes"] for r in group),
                "strict": [r["seed"] for r in group if strict(r)],
                "gains": gains,
                "losses": losses,
                "pass": lead > 0 and duration is not None and len(gains) >= 2 and not losses,
            }
        )
    return {"cells": cells, "pass": any(c["pass"] for c in cells)}


@torch.inference_mode()
def run(out: Path):
    torch.set_num_threads(1)
    out = out.resolve()
    if out.parent != RUNS or not out.name.startswith("pre-wall-handoffs"):
        raise ValueError("use a fresh pre-wall-handoffs directory")
    prior = read(RUNS / "teacher-action-forks-r56/summary.json", REFERENCE)
    _, tracks, weights, parents, teachers, records, labels, selection = prepare()
    histories = [r for r in records if r["track"] == TARGET]
    if [r["seed"] for r in histories] != list(SEEDS):
        raise ValueError("incomplete source panel")
    markers = {}
    for r, old in zip(selection, prior["rows"], strict=True):
        if any(old[k] != v for k, v in r.items()):
            raise ValueError("R56 cut drift")
        if r["track"] == TARGET:
            s = r["seed"]
            wall = first_wall(labels[s][TARGET][0].numpy())
            markers[s] = {
                "wall": wall,
                "disagreement": r["cuts"]["wall"],
                "cuts": [wall - lead for lead in LEADS],
            }
    out.mkdir(exist_ok=False)
    plan = freeze(
        out / "plan.json",
        {
            "pin": KARTSIM_COMMIT,
            "source": LABELS,
            "prior": REFERENCE,
            "parents": parents,
            "teacher": weights[DONOR],
            "track": TARGET,
            "track_sha256": tracks[TARGET],
            "reset": 999,
            "kart": 0,
            "markers": markers,
            "leads": LEADS,
            "durations": DURATIONS,
            "horizon": HORIZON,
            "cpu_limit": LIMIT,
            "gate": "For one positive lead and bounded duration, require two changed and released strict gains over the failed student and lead zero at the same duration, without any strict losses. Full takeover is diagnostic.",
        },
    )
    src = runtime.workspace(auto_setup=False, allow_node_download=False)
    roads = Workspace(src.upstream, RUNS / "fold-screen-a/workspace", src.node_bin)
    ws = build(out, {TARGET: tracks[TARGET]}, roads=roads)
    teacher = teachers[DONOR].as_policy(True)
    bases, rows = [], []

    def drive(name, actor, wall):
        row, packets = control(ws, TARGET, name, actor, start_limit=LIMIT - 15)
        counters = (ws.client / "counts.jsonl").read_bytes().splitlines()
        if len(counters) != len(bases) + len(rows) + 1:
            raise ValueError("wrong counter count")
        events = check_counter(json.loads(counters[-1]), 0, row["decisions"])
        tape = [a for a, _, _ in packets[1:]]
        replay(roads, TARGET, tape, row)
        row.update(
            events=events,
            tape_sha256=freeze(out / f"{name}.json", tape),
            window=window(packets, events, wall),
        )
        return row, packets, tape

    for ref in histories:
        s, name = ref["seed"], ref["model"]
        wall = markers[s]["wall"]
        student = load(ROOT / f"{name}.pt", parents[name]).as_policy(True)
        base, history, tape = drive(name, student, wall)
        states = labels[s][TARGET][0].numpy()
        if (
            read(COLLECTION / f"{name}-{TARGET}.json", ref["tape_sha256"]) != tape
            or any(
                base[k] != ref[k]
                for k in ("events", "decisions", "outcome", "progress_m", "seconds")
            )
            or not np.array_equal(states, np.stack([o for _, o, _ in history[: len(states)]]))
        ):
            raise ValueError("R55 control mismatch")
        base.update(
            seed=s, wall=wall, prefixes={str(lead): prefix(history, wall - lead) for lead in LEADS}
        )
        bases.append(base)
        for lead, duration in product(LEADS, DURATIONS):
            cut = wall - lead
            actor = Intervention(tape, cut, duration, student, teacher)
            row, packets, commands = drive(f"{name}-{lead}-{duration}", actor, wall)
            if prefix(packets, cut) != base["prefixes"][str(lead)] or any(
                t < cut * 2 for t in row["events"]
            ):
                raise ValueError("assisted or different prefix")
            if not actor.changes and (commands != tape or row["events"] != base["events"]):
                raise ValueError("no-op drift")
            if lead == 0 and wall == markers[s]["disagreement"] and duration in (1, None):
                arm = "once" if duration == 1 else "takeover"
                old_name = f"{name}-{cut}-{arm}"
                old = next(
                    x for x in prior["ledger"] if x["model"] == old_name and x["track"] == TARGET
                )
                if row["tape_sha256"] != old["tape_sha256"] or row["events"] != old["events"]:
                    raise ValueError("different R56 branch")
            row.update(
                seed=s,
                lead=lead,
                duration=duration,
                cut=cut,
                changes=actor.changes,
                prefix=prefix(packets, cut),
            )
            rows.append(row)
    result = summarize(bases, rows)
    if cpu_seconds() >= LIMIT:
        raise RuntimeError("CPU allowance exhausted")
    print(
        freeze(
            out / "summary.json",
            {
                "plan_sha256": plan,
                "controls": bases,
                "rows": rows,
                **result,
                "counters_sha256": file_sha256(out / LOG),
                "cpu_s": cpu_seconds(),
            },
        ),
        result["pass"],
    )


if __name__ == "__main__":
    tyro.cli(run)
