"""Isolate the effect of substituting one live teacher head on source roads."""

from __future__ import annotations

import json
from itertools import product
from pathlib import Path

import torch
import tyro
from fresh_score import panel, policy
from ground_loss import RUNS
from novel_roads import freeze
from pace_grid import checked
from recovery_rescues import build, check_counter
from road_vote import cpu_seconds
from stall_trace import control
from teacher_disagreement import BANK, DONOR, GAP_REPORT, HEADS, SINGLE, SOURCES, TARGET, sources
from verified_teachers import replay

from kartsim_gym import KARTSIM_COMMIT, actions, evaluate

AUDIT = "ac574847f5475bbd88a6f245cf5620cbc5ed0e3a74ee1cfdc493b10fa2246a93"
ARMS = ("original", "booster", "exceed")
LIMIT = 220


class Swap:
    def __init__(self, base, other, arm):
        if arm not in ARMS:
            raise ValueError("unregistered arm")
        self.base, self.other = base, other
        self.index = None if arm == "original" else HEADS.index(arm)
        self.changed = 0
        self.first = None
        self.steps = 0

    def __call__(self, obs):
        choice = self.base(obs).copy()
        k = self.index
        if k is not None:
            replacement = self.other(obs)[0, k]
            if replacement != choice[0, k]:
                if self.first is None:
                    self.first = self.steps
                self.changed += 1
                choice[0, k] = replacement
        self.steps += 1
        return choice


def verify(row, commands, reference, tape):
    if row["steps"] != row["decisions"] or len(commands) != row["steps"]:
        raise ValueError("different action horizon")
    first = row["first"]
    if row["model"] == "original" or first is None:
        if (
            commands != tape
            or row["changed"]
            or first is not None
            or any(
                row[k] != reference[k]
                for k in ("seconds", "outcome", "progress_m", "rescues", "decisions")
            )
        ):
            raise ValueError("control mismatch")
    else:
        if not (
            0 <= first < min(len(tape), len(commands))
            and 0 < row["changed"] <= len(commands) - first
            and commands[:first] == tape[:first]
        ):
            raise ValueError("prefix mismatch")
        a, b = actions.decode(commands[first]), actions.decode(tape[first])
        if [k for k, x, y in zip(HEADS, a, b, strict=True) if x != y] != [row["model"]]:
            raise ValueError("wrong first change")


def summarize(rows):
    grid = {(r["track"], r["model"]): r for r in rows}
    if len(grid) != len(rows) or set(grid) != set(product(SOURCES, ARMS)):
        raise ValueError("incomplete grid")
    result = {}
    for arm in ARMS:
        group = [grid[t, arm] for t in SOURCES]
        finishes = [r for r in group if r["outcome"] == "finished"]
        if any(not r.get("tape_sha256") for r in finishes) or any(
            type(r["rescues"]) is not int or r["rescues"] < 0 for r in group
        ):
            raise ValueError("unverified race")
        strict = [r["track"] for r in finishes if not r["rescues"]]
        effective = sum(r["changed"] > 0 for r in group)
        result[arm] = {
            "strict": strict,
            "standard": len(finishes),
            "effective": effective,
            "changed": sum(r["changed"] for r in group),
            "steps": sum(r["steps"] for r in group),
            "preserved": len(strict) == len(SOURCES) == effective,
        }
    if result["original"]["strict"] != list(SOURCES) or result["original"]["effective"]:
        raise ValueError("missing baseline")
    del result["original"]["preserved"]
    return result


@torch.inference_mode()
def run(out: Path):
    import io

    torch.set_num_threads(1)
    out = out.resolve()
    if out.parent != RUNS or not out.name.startswith("button-swap"):
        raise ValueError("use a fresh runs/button-swap* folder")
    root = RUNS / "teacher-disagreement-r27"
    audit = json.loads(checked(root / "summary.json", AUDIT))
    prior = json.loads(checked(root / "plan.json", audit["plan_sha256"]))
    _, paths, weights = sources()
    if weights != prior["weights"] or evaluate.EVAL_SEED != 999 or prior["pin"] != KARTSIM_COMMIT:
        raise ValueError("different actors or simulator")
    drivers = {
        name: policy(io.BytesIO(checked(paths[name], digest))) for name, digest in weights.items()
    }
    roads, _, _, hashes = panel(RUNS / "fold-screen-a", RUNS / "fold-drive-a")
    tracks = {t: hashes[t] for t in SOURCES}
    out.mkdir(exist_ok=False)
    plan = freeze(
        out / "plan.json",
        {
            "audit": AUDIT,
            "weights": weights,
            "pin": KARTSIM_COMMIT,
            "tracks": tracks,
            "seed": 999,
            "kart": 0,
            "arms": ARMS,
            "limit": LIMIT,
            "gate": "each head requires effective changes and strict finishes on every road",
        },
    )
    ws = build(out, tracks, roads=roads)
    rows = []
    for track in SOURCES:
        name, other = (DONOR, SINGLE) if track == TARGET else (SINGLE, DONOR)
        folder, digest = (
            (RUNS / "teacher-gaps-r26", GAP_REPORT)
            if track == TARGET
            else (RUNS / "verified-teachers-r25", BANK)
        )
        report = json.loads(checked(folder / "summary.json", digest))
        ref = next(r for r in report["rows"] if r["track"] == track and r["model"] == name)
        tape = json.loads(checked(folder / f"{track}-{name}.json", ref["tape_sha256"]))
        for arm in ARMS:
            act = Swap(drivers[name], drivers[other], arm)
            row, packets = control(ws, track, arm, act, start_limit=LIMIT - 15)
            logs = (ws.client / "counts.jsonl").read_text().splitlines()
            if len(logs) != len(rows) + 1:
                raise ValueError("counter record mismatch")
            row.update(
                steps=act.steps,
                first=act.first,
                changed=act.changed,
                rescues=len(check_counter(json.loads(logs[-1]), 0, act.steps)),
            )
            commands = [a for a, _, _ in packets[1:]]
            verify(row, commands, ref, tape)
            if row["outcome"] == "finished":
                replay(roads, track, commands, row)
                row["tape_sha256"] = freeze(out / f"{track}-{arm}.json", commands)
            rows.append(row)
    result = summarize(rows)
    if cpu_seconds() >= LIMIT:
        raise RuntimeError("budget exceeded")
    print(
        freeze(
            out / "summary.json",
            {"plan_sha256": plan, "rows": rows, "scores": result, "cpu_s": cpu_seconds()},
        ),
        result,
    )


if __name__ == "__main__":
    tyro.cli(run)
