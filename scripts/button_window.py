"""Separate opening and later resource substitutions on the verified R26 source."""

from __future__ import annotations

import io
import json
from pathlib import Path

import torch
import tyro
from button_swap import ARMS, AUDIT, Swap, verify
from fresh_score import panel, policy
from ground_loss import RUNS
from novel_roads import freeze
from pace_grid import checked
from recovery_rescues import build, check_counter
from road_vote import cpu_seconds
from stall_trace import control
from teacher_disagreement import DONOR, SINGLE, TARGET, sources
from verified_teachers import replay

from kartsim_gym import KARTSIM_COMMIT, evaluate

REFERENCE = "eaf84cdbdaa6b64e7f815066c9606edf243cb6b96df350b5a0c60dbf2e4f2335"
CUT = 32
LIMIT = 90
WINDOWS = ("full", "early", "late")
GRID = [(a, "full") for a in ARMS] + [(a, w) for a in ARMS[1:] for w in WINDOWS[1:]]


class Window(Swap):
    def __init__(self, base, other, arm, window):
        if (arm, window) not in GRID:
            raise ValueError("unknown intervention")
        super().__init__(base, other, arm)
        self.window = window
        self.active = 0

    def __call__(self, obs):
        if self.window == "full" or (self.window == "early") == (self.steps < CUT):
            self.active += 1
            return super().__call__(obs)
        self.steps += 1
        return self.base(obs)


def validate(rows):
    if [(r["model"], r["window"]) for r in rows] != GRID:
        raise ValueError("incomplete comparison")
    results = {}
    for r in rows:
        steps, changed, first = r["steps"], r["changed"], r["first"]
        start = CUT if r["window"] == "late" else 0
        stop = min(steps, CUT) if r["window"] == "early" else steps
        active = max(0, stop - start)
        if (
            active != r["active"]
            or not 0 <= changed <= active
            or (first is None) != (changed == 0)
            or (first is not None and not start <= first <= stop - changed)
        ):
            raise ValueError("change outside window")
        if (
            type(r["rescues"]) is not int
            or r["rescues"] < 0
            or (r["outcome"] == "finished" and not r.get("tape_sha256"))
        ):
            raise ValueError("unverified outcome")
        if r["window"] != "full":
            results[f"{r['model']}-{r['window']}"] = (
                "short"
                if steps < CUT
                else "no-op"
                if not changed
                else "strict"
                if r["outcome"] == "finished" and r["rescues"] == 0
                else "assisted"
                if r["outcome"] == "finished"
                else r["outcome"]
            )
    return results


@torch.inference_mode()
def run(out: Path):
    torch.set_num_threads(1)
    out = out.resolve()
    if out.parent != RUNS or not out.name.startswith("button-window"):
        raise ValueError("use fresh runs/button-window* directory")
    root = RUNS / "button-swap-r27"
    report = json.loads(checked(root / "summary.json", REFERENCE))
    plan = json.loads(checked(root / "plan.json", report["plan_sha256"]))
    originals = {r["model"]: r for r in report["rows"] if r["track"] == TARGET}
    ref = originals["original"]
    tape = json.loads(checked(root / f"{TARGET}-original.json", ref["tape_sha256"]))
    _, paths, weights = sources()
    roads, _, _, hashes = panel(RUNS / "fold-screen-a", RUNS / "fold-drive-a")
    if (
        plan["audit"] != AUDIT
        or plan["pin"] != KARTSIM_COMMIT
        or plan["weights"] != weights
        or plan["tracks"][TARGET] != hashes[TARGET]
        or plan["seed"] != evaluate.EVAL_SEED
        or plan["kart"] != 0
        or tuple(originals) != ARMS
    ):
        raise ValueError("different controls")
    base, other = [policy(io.BytesIO(checked(paths[n], weights[n]))) for n in (DONOR, SINGLE)]
    out.mkdir(exist_ok=False)
    digest = freeze(
        out / "plan.json",
        {
            "reference": REFERENCE,
            "grid": GRID,
            "cut": CUT,
            "pin": KARTSIM_COMMIT,
            "target": TARGET,
            "seed": evaluate.EVAL_SEED,
            "kart": 0,
            "limit": LIMIT,
            "rule": "verify all full controls before scoring effective early and late interventions separately",
        },
    )
    ws = build(out, {TARGET: hashes[TARGET]}, roads=roads)
    rows = []
    for arm, window in GRID:
        driver = Window(base, other, arm, window)
        row, packets = control(ws, TARGET, arm, driver, start_limit=LIMIT - 12)
        logs = (ws.client / "counts.jsonl").read_text().splitlines()
        if len(logs) != len(rows) + 1:
            raise ValueError("wrong counter count")
        row.update(
            steps=driver.steps,
            first=driver.first,
            changed=driver.changed,
            rescues=len(check_counter(json.loads(logs[-1]), 0, driver.steps)),
        )
        commands = [a for a, _, _ in packets[1:]]
        verify(row, commands, ref, tape)
        if row["outcome"] == "finished":
            replay(roads, TARGET, commands, row)
        tape_hash = freeze(out / f"{arm}-{window}.json", commands)
        if row["outcome"] == "finished":
            row["tape_sha256"] = tape_hash
        if window == "full" and row != originals[arm]:
            raise ValueError("R27 control mismatch")
        row.update(window=window, active=driver.active, commands_sha256=tape_hash)
        rows.append(row)
    result = validate(rows)
    if cpu_seconds() >= LIMIT:
        raise RuntimeError("budget exceeded")
    print(
        freeze(
            out / "summary.json",
            {"plan_sha256": digest, "rows": rows, "outcomes": result, "cpu_s": cpu_seconds()},
        ),
        result,
    )


if __name__ == "__main__":
    tyro.cli(run)
