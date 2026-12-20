"""Verify teacher suffixes after frozen student prefixes on one training source."""

from __future__ import annotations

import hashlib
import json
import struct
from itertools import product
from pathlib import Path

import numpy as np
import torch
import tyro
from fresh_score import panel
from ground_loss import RUNS
from novel_roads import freeze
from pace_grid import checked
from recovery_rescues import build, check_counter
from road_vote import cpu_seconds
from stall_trace import control
from target_only_fit import load
from teacher_disagreement import DONOR, GAP_REPORT, TARGET, sources
from verified_teachers import replay

from kartsim_gym import KARTSIM_COMMIT, actions, evaluate
from kartsim_gym.baselines.student import greedy
from kartsim_gym.manifest import file_sha256

REFERENCE = "a2554e1fc555fdadc888b44c36736b2e0cb8da7a49be93d7dbca84f46769b902"
STUDENTS = ("quarter-281", "quarter-282", "quarter-283")
CUTS = (256, 1024, 2048, 3072)
LIMIT = 210


def prefix(packets, cut):
    """Hash the reset, first cut commands and the observation at takeover."""
    if cut < 0 or cut >= len(packets) or packets[0][0] != "start":
        raise ValueError("incomplete prefix")
    h = hashlib.sha256()
    for i, (a, obs, progress) in enumerate(packets[: cut + 1]):
        if (
            obs.shape != (82,)
            or obs.dtype != np.float32
            or not np.isfinite(obs).all()
            or not np.isfinite(progress)
        ):
            raise ValueError("invalid prefix state")
        h.update(struct.pack("<Bd", 255 if i == 0 else a, progress))
        h.update(obs.astype("<f4", copy=False).tobytes())
    return h.hexdigest()


class Handoff:
    def __init__(self, commands, teacher):
        self.commands = commands
        self.teacher = teacher
        self.step = 0

    def __call__(self, obs):
        i = self.step
        self.step += 1
        if i < len(self.commands):
            return np.asarray([actions.decode(self.commands[i])], dtype=np.int64)
        return self.teacher(obs)


def suffix(packets, cut, teacher):
    if not 0 <= cut < len(packets) - 1:
        raise ValueError("empty teacher suffix")
    states = np.stack([o for _, o, _ in packets[cut:-1]])
    x = torch.from_numpy(states)
    logits = teacher.actor(teacher.norm(x))
    commands = [a for a, _, _ in packets[cut + 1 :]]
    if (
        not np.isfinite(states).all()
        or not torch.isfinite(logits).all()
        or actions.encode(greedy(logits).numpy()).tolist() != commands
    ):
        raise ValueError("teacher commands do not match suffix")
    return states, logits.detach().numpy()


def summarize(rows, expected):
    keys = set(product(STUDENTS, CUTS))
    if (
        len(rows) != len(keys)
        or {(r["model"], r["cut"]) for r in rows} != keys
        or set(expected) != keys
    ):
        raise ValueError("incomplete handoff grid")
    for r in rows:
        if (
            r["prefix"] != expected[r["model"], r["cut"]]
            or r["decisions"] <= r["cut"]
            or type(r["rescues"]) is not int
            or r["rescues"] < 0
            or r["status"] != "evaluated"
        ):
            raise ValueError("unverified handoff")
        finished = r["outcome"] == "finished"
        if finished != bool(r.get("tape_sha256")):
            raise ValueError("unverified finish")
        admitted = finished and r["rescues"] == 0
        if admitted != bool(r.get("demo_sha256")) or r["examples"] != (
            r["decisions"] - r["cut"] if admitted else 0
        ):
            raise ValueError("invalid suffix membership")
    return {
        cut: {
            "finished": sum(r["outcome"] == "finished" for r in rows if r["cut"] == cut),
            "strict": sum(bool(r["examples"]) for r in rows if r["cut"] == cut),
            "examples": sum(r["examples"] for r in rows if r["cut"] == cut),
        }
        for cut in CUTS
    }


def inputs():
    root = RUNS / "auxiliary-weight-r31"
    data = json.loads(checked(root / "summary.json", REFERENCE))
    plan = json.loads(checked(root / "plan.json", data["plan_sha256"]))
    exports = json.loads(checked(root / "exports.json", data["exports_sha256"]))
    _, paths, weights = sources()
    roads, groups, _, hashes = panel(RUNS / "fold-screen-a", RUNS / "fold-drive-a")
    if (
        plan["pin"] != KARTSIM_COMMIT
        or plan["weights"] != weights
        or plan["target"] != TARGET
        or plan["tracks"][TARGET] != hashes[TARGET]
        or TARGET in groups
        or plan["kart"] != 0
        or plan["reset"] != evaluate.EVAL_SEED
        or evaluate.EVAL_SEED != 999
        or plan["auxiliary_multiplier"] != 0.25
        or plan["width"] != 256
    ):
        raise ValueError("different source or actor registration")
    refs = {r["model"]: r for r in data["rows"] if r["track"] == TARGET and r["model"] in STUDENTS}
    donor_root = RUNS / "teacher-gaps-r26"
    donor_report = json.loads(checked(donor_root / "summary.json", GAP_REPORT))
    refs[DONOR] = next(
        r for r in donor_report["rows"] if r["track"] == TARGET and r["model"] == DONOR
    )
    donor_tape = json.loads(
        checked(donor_root / f"{TARGET}-{DONOR}.json", refs[DONOR]["tape_sha256"])
    )
    students = {name: load(root / f"{name}.pt", exports[name]) for name in STUDENTS}
    teacher = load(paths[DONOR], weights[DONOR])
    actors = {DONOR: weights[DONOR], **{n: exports[n] for n in STUDENTS}}
    return roads, {TARGET: hashes[TARGET]}, refs, donor_tape, teacher, students, actors


@torch.inference_mode()
def run(out: Path):
    torch.set_num_threads(1)
    out = out.resolve()
    if out.parent != RUNS or not out.name.startswith("student-recovery-coverage"):
        raise ValueError("use a fresh runs/student-recovery-coverage* directory")
    roads, tracks, refs, donor_tape, teacher, students, actors = inputs()
    out.mkdir(exist_ok=False)
    plan = freeze(
        out / "plan.json",
        {
            "pin": KARTSIM_COMMIT,
            "actors": actors,
            "cuts": CUTS,
            "student_reference": REFERENCE,
            "teacher_reference": GAP_REPORT,
            "tracks": tracks,
            "kart": 0,
            "reset": 999,
            "limit": LIMIT,
            "rule": "admit only exact-prefix, stock-replayed zero-rescue teacher suffixes; never count a handoff as autonomous student driving",
        },
    )
    ws = build(out, tracks, roads=roads)
    controls = []
    rows = []

    def drive(name, act):
        row, packets = control(ws, TARGET, name, act, start_limit=LIMIT - 15)
        logs = (ws.client / "counts.jsonl").read_text().splitlines()
        if len(logs) != len(controls) + len(rows) + 1:
            raise ValueError("counter count mismatch")
        row["rescues"] = len(check_counter(json.loads(logs[-1]), 0, row["decisions"]))
        return row, packets

    live = teacher.as_policy(True)
    row, packets = drive(DONOR, live)
    commands = [a for a, _, _ in packets[1:]]
    if (
        commands != donor_tape
        or row["rescues"]
        or row["outcome"] != "finished"
        or any(row[k] != refs[DONOR][k] for k in ("decisions", "seconds", "progress_m"))
    ):
        raise ValueError("teacher baseline mismatch")
    replay(roads, TARGET, commands, row)
    row["tape_sha256"] = freeze(out / "teacher.json", commands)
    controls.append(row)
    expected = {}
    tapes = {}
    for name, student in students.items():
        row, packets = drive(name, student.as_policy(True))
        if (
            row["decisions"] != refs[name]["steps"]
            or row["decisions"] <= max(CUTS)
            or row["rescues"]
            or any(row[k] != refs[name][k] for k in ("outcome", "seconds", "rescues"))
        ):
            raise ValueError("student baseline mismatch")
        tapes[name] = [a for a, _, _ in packets[1:]]
        row["commands_sha256"] = freeze(out / f"{name}.json", tapes[name])
        controls.append(row)
        for cut in CUTS:
            expected[name, cut] = prefix(packets, cut)
    frozen = freeze(
        out / "prefixes.json",
        {
            "controls": controls,
            "prefixes": [{"model": n, "cut": c, "sha256": h} for (n, c), h in expected.items()],
        },
    )
    for (name, cut), digest in expected.items():
        row, packets = drive(name, Handoff(tapes[name][:cut], live))
        row.update(cut=cut, prefix=prefix(packets, cut), examples=0)
        if row["prefix"] != digest or row["decisions"] <= cut:
            raise ValueError("prefix divergence")
        if row["outcome"] == "finished":
            commands = [a for a, _, _ in packets[1:]]
            replay(roads, TARGET, commands, row)
            row["tape_sha256"] = freeze(out / f"{name}-{cut}.json", commands)
            if not row["rescues"]:
                states, logits = suffix(packets, cut, teacher)
                dest = out / f"{name}-{cut}.npz"
                np.savez(dest, states=states, logits=logits)
                row.update(examples=len(states), demo_sha256=file_sha256(dest))
        rows.append(row)
    result = summarize(rows, expected)
    if cpu_seconds() >= LIMIT:
        raise RuntimeError("budget exhausted")
    print(
        freeze(
            out / "summary.json",
            {
                "plan_sha256": plan,
                "prefixes_sha256": frozen,
                "rows": rows,
                "by_cut": result,
                "cpu_s": cpu_seconds(),
            },
        ),
        result,
    )


if __name__ == "__main__":
    tyro.cli(run)
