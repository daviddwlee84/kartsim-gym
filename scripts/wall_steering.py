"""Expand the R85 first-contact library with short left and right pulses."""

from __future__ import annotations

import time
from collections import Counter
from pathlib import Path
from statistics import mean

import torch
import tyro
import wall_advantage as archive
import wall_counterfactual as baseline
from ground_loss import RUNS
from novel_roads import freeze
from road_vote import cpu_seconds
from student_state_rehearsal import read
from transfer_wall_response import LOG, WALL, ReplayLedger, strict

from kartsim_gym import actions
from kartsim_gym.manifest import file_sha256

ARMS = ("left", "right")
DURATION = 8
LIMIT = 560


class Steer:
    def __init__(self, policy, arm):
        self.policy = policy
        self.steer = actions.STEER.index(arm)
        self.cut = None
        self.step = 0
        self.proposals = []

    def __call__(self, obs):
        if self.cut is None and obs[0, WALL]:
            self.cut = self.step
        choice = self.policy(obs)
        if self.cut is not None and self.step < self.cut + DURATION:
            self.proposals.append(int(actions.encode(choice)[0]))
            choice = choice.copy()
            choice[0, 0] = self.steer
        self.step += 1
        return choice


def check_actions(arm, cut, proposals, commands, live):
    if commands[:cut] != live[:cut]:
        raise ValueError("pre-contact command drift")
    edits = []
    applied = commands[cut : cut + DURATION]
    for k, (a, b) in enumerate(zip(proposals, applied, strict=True), cut):
        if not edits and a != live[k]:
            raise ValueError("proposal drift before first edit")
        if actions.decode(b) != (actions.STEER.index(arm), *actions.decode(a)[1:]):
            raise ValueError("not a steering-only edit")
        if a != b:
            edits.append(k)
    if not edits and commands != live:
        raise ValueError("no-op command drift")
    return edits


def trial(ledger, out, policy, old):
    m, t, cut = old["model"], old["track"], old["cut"]
    live = old["live"]
    tape = read(archive.R85 / f"{m}-{t}-live.json", live["tape_sha256"])
    detail = read(archive.R85 / f"{m}-{t}-detail.json", old["detail_sha256"])
    history = detail["progress"][0]
    item = {"model": m, "track": t, "cut": cut, "back_gain_m": old["gain_m"]}
    for arm in ARMS:
        actor = Steer(policy, arm)
        run, packets, commands, _ = ledger.drive(t, m, actor, arm)
        progress = [p for _, _, p in packets]
        if (
            actor.cut != cut
            or packets[cut][1].tolist() != detail["state"]
            or progress[: cut + 1] != history[: cut + 1]
            or [e for e in run["events"] if e < 2 * cut]
            != [e for e in live["events"] if e < 2 * cut]
        ):
            raise ValueError("different first wall contact")
        edits = check_actions(arm, cut, actor.proposals, commands, tape)
        if not edits and (run != live or progress != history):
            raise ValueError("no-op replay drift")
        status, gain = baseline.local(cut, edits, live, run, [history, progress])
        item[arm] = {
            **run,
            "proposals": actor.proposals,
            "changes": edits,
            "status_local": status,
            "gain_m": gain,
            "progress_sha256": freeze(out / f"{m}-{t}-{arm}-progress.json", progress),
        }
    return item


def summarize(rows, pairs):
    if (
        not pairs
        or len(set(pairs)) != len(pairs)
        or [(r["model"], r["track"]) for r in rows] != pairs
    ):
        raise ValueError("incomplete steering grid")
    scores = {}
    roads = set()
    for arm in ARMS:
        wins = [
            [r["model"], r["track"]]
            for r in rows
            if r[arm]["changes"] and r[arm]["decisions"] > r["cut"] + DURATION and strict(r[arm])
        ]
        roads.update(t for _, t in wins)
        scores[arm] = {
            "wins": wins,
            "outcomes": dict(Counter(r[arm]["outcome"] for r in rows)),
            "statuses": dict(Counter(r[arm]["status_local"] for r in rows)),
            "rescues": sum(len(r[arm]["events"]) for r in rows),
            "edits": sum(len(r[arm]["changes"]) for r in rows),
        }
    complete = [
        r
        for r in rows
        if r["back_gain_m"] is not None and all(r[a]["gain_m"] is not None for a in ARMS)
    ]
    gains = {a: [r[a]["gain_m"] for r in complete] for a in ARMS}
    gains["back"] = [r["back_gain_m"] for r in complete]
    gains["old_oracle"] = [max(0, x) for x in gains["back"]]
    gains["new_oracle"] = [
        max(v) for v in zip(gains["old_oracle"], gains["left"], gains["right"], strict=True)
    ]
    return {
        "scores": scores,
        "directions": sorted(roads),
        "pass": len(roads) >= 2,
        "common": len(complete),
        "mean_m": {k: mean(v) if v else None for k, v in gains.items()},
        "positive": {k: sum(x > 0 for x in v) for k, v in gains.items()},
    }


@torch.inference_mode()
def run(out: Path):
    torch.set_num_threads(1)
    start = time.monotonic()
    out = out.resolve()
    if out.parent != RUNS or not out.name.startswith("wall-steering-") or out.exists():
        raise ValueError("use a fresh runs/wall-steering-* directory")
    old, original, _, _ = archive.inputs()
    stock, actors, source, _ = baseline.inputs()
    out.mkdir(exist_ok=False)
    plan = freeze(
        out / "plan.json",
        {
            **old,
            "r85": archive.REPORT,
            "arms": ARMS,
            "duration": DURATION,
            "cpu_limit": LIMIT,
            "gate": "Require changed and released rescue-free finishes on two distinct directions across both steering arms. Compare local gains only on common complete unassisted windows.",
        },
    )
    ledger = ReplayLedger(out, source["tracks"], stock, LIMIT)
    rows = [trial(ledger, out, actors[r["model"]], r) for r in original]
    result = summarize(rows, source["pairs"])
    cpu = cpu_seconds()
    if cpu >= LIMIT or ledger.races != 108:
        raise RuntimeError("incomplete study or CPU allowance exhausted")
    print(
        freeze(
            out / "summary.json",
            {
                "plan_sha256": plan,
                "counters_sha256": file_sha256(out / LOG),
                "rows": rows,
                **result,
                "cpu_s": cpu,
                "wall_s": time.monotonic() - start,
            },
        ),
        result["pass"],
    )


if __name__ == "__main__":
    tyro.cli(run)
