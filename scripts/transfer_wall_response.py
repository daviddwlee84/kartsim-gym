"""Compare immediate and delayed student control at the first wall flag on R29 roads."""

from __future__ import annotations

import json
import time
from collections import Counter
from itertools import product
from pathlib import Path

import numpy as np
import torch
import transfer_feedback as transfer
import tyro
from anchor_transfer import LOG, R29
from ground_loss import RUNS
from novel_roads import freeze
from recovery_rescues import build, check_counter
from road_vote import cpu_seconds
from source_width import SEEDS
from stall_trace import control
from student_recovery_coverage import prefix
from student_state_rehearsal import read
from verified_teachers import replay

from kartsim_gym import KARTSIM_COMMIT, actions, observation
from kartsim_gym.manifest import file_sha256

MODELS = tuple(f"w256-{seed}" for seed in SEEDS)
WALL = observation.index("wall_contact")
HOLD = 8
LIMIT = 420


def select(packets, events):
    # The terminal observation has no next command. Exclude rescue ticks through the cut.
    cut = next((i for i, (_, obs, _) in enumerate(packets[:-1]) if obs[WALL]), None)
    if cut is None:
        return None, "miss"
    if any(t < 2 * cut for t in events):
        return cut, "assisted"
    if cut == 0 or len(packets) - 1 <= cut + HOLD:
        return cut, "short"
    return cut, "ready"


class Hold:
    """Use the prefix and last applied command only, never the donor's future inputs."""

    def __init__(self, before, policy):
        if not before:
            raise ValueError("missing previous command")
        self.commands = iter([*before, *([before[-1]] * HOLD)])
        self.policy = policy

    def __call__(self, obs):
        command = next(self.commands, None)
        if command is None:
            return self.policy(obs)
        return np.asarray([actions.decode(command)], dtype=np.int64)


R64 = RUNS / "transfer-wall-response-r64"
REFERENCE = "fc2b4765a877721257cb7931ba5748dd6a3d0ee7e4c91fd1cc9cb64b663d0288"


class MaskWall:
    """Trigger once on a real flag; compare proposals on the same current state."""

    def __init__(self, policy):
        self.policy = policy
        self.step = 0
        self.cut = None
        self.flags = []
        self.changes = []

    def __call__(self, obs):
        i = self.step
        self.step += 1
        if not obs[0, WALL]:
            return self.policy(obs)
        if self.cut is None:
            self.cut = i
        if i >= self.cut + HOLD:
            return self.policy(obs)
        self.flags.append(i)
        masked = obs.copy()
        masked[0, WALL] = 0
        choice = self.policy(masked)
        if not np.array_equal(choice, self.policy(obs)):
            self.changes.append(i)
        return choice


def compare(live, held, cut):
    if live["prefix"] != held["prefix"] or any(t < 2 * cut for t in held["events"]):
        raise ValueError("unmatched wall prefix")
    if held["decisions"] <= cut + HOLD:
        return "short"
    if held["tape_sha256"] == live["tape_sha256"]:
        if any(
            held[k] != live[k] for k in ("events", "outcome", "seconds", "progress_m", "decisions")
        ):
            raise ValueError("no-op drift")
        return "noop"
    return "changed"


def strict(run):
    return run["outcome"] == "finished" and not run["events"]


def summarize(rows, tracks, *, alternative="held"):
    if alternative not in ("held", "masked"):
        raise ValueError("unknown comparison arm")
    if (
        len(tracks) != 10
        or len(set(tracks)) != 10
        or [(r["model"], r["track"]) for r in rows] != list(product(MODELS, tracks))
    ):
        raise ValueError("incomplete R29 panel")
    scores = {}
    for model in MODELS:
        group = [r for r in rows if r["model"] == model]
        counts = Counter(r["status"] for r in group)
        if set(counts) - {"miss", "assisted", "short", "noop", "changed"}:
            raise ValueError("invalid pair status")
        changed = [r for r in group if r["status"] == "changed"]
        wins = [r["track"] for r in changed if strict(r["live"]) and not strict(r[alternative])]
        losses = [r["track"] for r in changed if strict(r[alternative]) and not strict(r["live"])]
        arms = ("live", alternative)
        rescues = [sum(len(r[arm]["events"]) for r in changed) for arm in arms]
        scores[model] = {
            "inventory": dict(counts),
            "live_only": wins,
            f"{alternative}_only": losses,
            "strict": [sum(strict(r[arm]) for r in changed) for arm in arms],
            "rescues": rescues,
            "pass": len(changed) >= 4 and len(wins) > len(losses) and rescues[0] <= rescues[1],
        }
    return {"scores": scores, "pass": all(s["pass"] for s in scores.values())}


def check_original(row, tape, counter, reference):
    expected, old_counter = reference
    if (
        counter != old_counter
        or row["decisions"] != expected["steps"]
        or any(row[k] != expected[k] for k in ("track", "model", "outcome", "seconds"))
    ):
        raise ValueError("R29 control drift")
    if row["outcome"] == "finished":
        saved = read(R29 / "{model}-{track}.json".format(**row), expected["tape_sha256"])
        if saved["actions"] != tape:
            raise ValueError("R29 command drift")


def r64_controls(source):
    report = read(R64 / "summary.json", REFERENCE)
    plan = read(R64 / "plan.json", report["plan_sha256"])
    expected = {
        "pin": KARTSIM_COMMIT,
        "archive": transfer.ARCHIVE,
        "counters": transfer.COUNTERS,
        "models": {m: source["models"][m] for m in MODELS},
        "tracks": source["tracks"],
        "groups": source["groups"],
        "hold": HOLD,
        "reset": 999,
        "kart": 0,
        "engine": "js",
    }
    if any(plan[k] != v for k, v in expected.items()):
        raise ValueError("R64 plan drift")
    verdict = summarize(report["rows"], source["tracks"])
    if any(report[k] != v for k, v in verdict.items()):
        raise ValueError("R64 score drift")
    return {(r["model"], r["track"]): r for r in report["rows"]}


def check_mask(actor, cut, packets, tape, commands):
    stop = min(cut + HOLD, len(commands))
    flags = [i for i in range(cut, stop) if packets[i][1][WALL]]
    if actor.cut != cut or actor.step != len(commands) or actor.flags != flags:
        raise ValueError("mask window drift")
    if actor.changes != sorted(set(actor.changes)) or not set(actor.changes) <= set(flags):
        raise ValueError("invalid masked changes")
    if actor.changes:
        first = actor.changes[0]
        if commands[:first] != tape[:first] or commands[first] == tape[first]:
            raise ValueError("first masked command drift")
    elif commands != tape:
        raise ValueError("mask no-op drift")


class ReplayLedger:
    """Record one counter and one verified stock replay for each completed race."""

    def __init__(self, out, tracks, stock, limit):
        self.out, self.stock, self.limit = out, stock, limit
        self.ws = build(out, tracks, roads=stock)
        self.races = 0

    def drive(self, track, model, actor, arm):
        row, packets = control(self.ws, track, model, actor, start_limit=self.limit - 15)
        self.races += 1
        lines = (self.out / LOG).read_bytes().splitlines()
        if len(lines) != self.races:
            raise ValueError("missing or duplicate counter")
        counter = json.loads(lines[-1])
        events = check_counter(counter, 0, row["decisions"])
        tape = [a for a, _, _ in packets[1:]]
        replay(self.stock, track, tape, row)
        path = self.out / f"{model}-{track}-{arm}.json"
        row.update(events=events, tape_sha256=freeze(path, tape))
        return row, packets, tape, counter

    def branch(self, item, tape, policy, alternative):
        cut = item["cut"]
        if item["status"] != "ready" or cut is None or cut <= 0:
            raise ValueError("missing wall cut")
        if alternative not in ("held", "masked"):
            raise ValueError("unknown comparison arm")
        actor = MaskWall(policy) if alternative == "masked" else Hold(tape[:cut], policy)
        branch, packets, commands, _ = self.drive(item["track"], item["model"], actor, alternative)
        branch["prefix"] = prefix(packets, cut)
        stop = min(cut + HOLD, len(commands))
        result = {**item, alternative: branch}
        if isinstance(actor, MaskWall):
            check_mask(actor, cut, packets, tape, commands)
            result.update(flags=actor.flags, changes=actor.changes)
        elif commands[cut:stop] != [tape[cut - 1]] * (stop - cut):
            raise ValueError("hold mismatch")
        result["status"] = compare(item["live"], branch, cut)
        if result["status"] == "changed" and commands[cut:stop] == tape[cut:stop]:
            raise ValueError("divergence only after release")
        return result


@torch.inference_mode()
def run(out: Path, mask_wall: bool = False):
    start = time.monotonic()
    torch.set_num_threads(1)
    out = out.resolve()
    stem = "wall-flag-ablation" if mask_wall else "transfer-wall-response"
    alternative = "masked" if mask_wall else "held"
    if out.parent != RUNS or not out.name.startswith(stem + "-") or out.exists():
        raise ValueError(f"use a fresh runs/{stem}-* directory")
    panels = {m: transfer.inputs(m) for m in MODELS}
    stock, source, _, _ = panels[MODELS[0]]
    tracks = source["tracks"]
    if len(tracks) != 10 or any(
        spec != source or list(refs) != list(tracks) for _, spec, refs, _ in panels.values()
    ):
        raise ValueError("different road panels")
    prior = r64_controls(source) if mask_wall else None
    out.mkdir(exist_ok=False)
    plan = freeze(
        out / "plan.json",
        {
            "pin": KARTSIM_COMMIT,
            "archive": transfer.ARCHIVE,
            "counters": transfer.COUNTERS,
            "models": {m: source["models"][m] for m in MODELS},
            "tracks": tracks,
            "groups": source["groups"],
            **(
                {"r64": REFERENCE, "mask_steps": HOLD, "column": WALL}
                if mask_wall
                else {"hold": HOLD}
            ),
            "reset": 999,
            "kart": 0,
            "engine": "js",
            "cpu_limit": LIMIT,
            "gate": f"Per seed: at least four changed pairs, more live-only than {alternative}-only strict finishes and no extra live rescue events. Retain all scheduled starts.",
        },
    )
    ledger = ReplayLedger(out, tracks, stock, LIMIT)
    rows = []
    for model, track in product(MODELS, tracks):
        _, _, refs, policy = panels[model]
        live, history, tape, counter = ledger.drive(track, model, policy, "live")
        check_original(live, tape, counter, refs[track])
        cut, status = select(history, live["events"])
        item = {"model": model, "track": track, "cut": cut, "status": status, "live": live}
        if cut is not None:
            live["prefix"] = prefix(history, cut)
        if prior is not None:
            original = prior[model, track]
            if (
                original["live"] != live
                or original["cut"] != cut
                or ("held" in original) != (status == "ready")
            ):
                raise ValueError("R64 live control drift")
        if status == "ready":
            item = ledger.branch(item, tape, policy, alternative)
        rows.append(item)
    result = summarize(rows, tracks, alternative=alternative)
    cpu = cpu_seconds()
    if cpu >= LIMIT:
        raise RuntimeError("CPU allowance exhausted")
    print(
        freeze(
            out / "summary.json",
            {
                "plan_sha256": plan,
                "counters_sha256": file_sha256(out / LOG),
                "rows": rows,
                "races": ledger.races,
                **result,
                "cpu_s": cpu,
                "wall_s": time.monotonic() - start,
            },
        ),
        result,
    )


if __name__ == "__main__":
    tyro.cli(run)
