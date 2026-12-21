"""Test response to a rival coasting, with and without live peer measurements."""

from __future__ import annotations

import time
from pathlib import Path
from statistics import mean

import grid_visibility as grid
import numpy as np
import torch
import tyro
from ground_loss import RUNS
from novel_roads import freeze
from pack_mixed_grid import drive
from road_vote import cpu_seconds
from student_state_rehearsal import read

from kartsim_gym import actions, observation
from kartsim_gym.pack_env import PackEnv

ROOT = RUNS / "grid-presence-r92"
REPORT = "70e5d2db19037766d26890a6daeaf2668778cd36b880d6362290637bfaa49ad8"
ARMS = ("visible", "visible_lift", "presence", "presence_lift")
HOLD = 16
LIMIT = 740
SPEED = observation.index("forward_speed")


def inputs():
    ws, parent, model, rival, refs = grid.inputs()
    expected, _ = grid.presence_inputs(parent)
    report = read(ROOT / "summary.json", REPORT)
    if read(ROOT / "plan.json", report["plan_sha256"]) != expected or any(
        report[k] != v for k, v in grid.summarize(report["rows"]).items()
    ):
        raise ValueError("R92 lineage drift")
    plan = {
        **parent,
        "r92": REPORT,
        "arms": list(ARMS),
        "hold": HOLD,
        "cpu_limit": LIMIT,
        "geometry": "First after opening: 4\u201315 m ahead, lateral <=2.5 m, vertical <=1.5 m, closing >=0.5 m/s, unique reciprocal distance within 1 mm.",
        "gate": "At each size at least one Visible-only response before impact under actual slowing, positive mean spacing interaction, no extra focal or field contacts or lost strict seats versus Presence under lift.",
    }
    return ws, plan, model, rival, refs


def approach(obs, slot):
    """Recover a rival identity for the experiment only, never for the actor."""
    if not obs["active"][slot]:
        return None
    peers, mask = obs["peers"], obs["mask"]
    distances = np.linalg.norm(peers[:, :, :3].astype(float), axis=2) * 30
    for k in np.flatnonzero(mask[slot]):
        row = peers[slot, k].astype(float)
        f, lateral, height = row[:3] * 30
        closing = -row[3] * 60
        if not (4 <= f <= 15 and abs(lateral) <= 2.5 and abs(height) <= 1.5 and closing >= 0.5):
            continue
        # A pair contributes one distance in each direction, even when rows reorder.
        same = mask & (np.abs(distances - distances[slot, k]) <= 0.001)
        same[slot, k] = False
        matches = np.argwhere(same)
        if len(matches) == 1 and matches[0, 0] != slot:
            return {
                "rival": int(matches[0, 0]),
                "forward": float(f),
                "lateral": float(lateral),
                "height": float(height),
                "closing": float(closing),
            }
    return None


class Driver:
    def __init__(self, model, rival, slot, arm):
        self.model, self.rival, self.slot, self.arm = model, rival, slot, arm
        self.step = 0
        self.event = None
        self.proposals = []
        self.speeds = []

    def __call__(self, obs):
        i = self.slot
        active = obs["active"]
        others = active.copy()
        others[i] = False
        commands = np.zeros((len(active), 5), dtype=np.int64)
        if others.any():
            commands[others] = self.rival(obs["state"][others])
        if self.event is None and self.step >= grid.CUT:
            found = approach(obs, i)
            if found is not None:
                self.event = {**found, "cut": self.step}
        if active[i]:
            ego = {k: v[i : i + 1] for k, v in obs.items()}
            if self.event is not None and self.arm.startswith("presence"):
                ego["peers"] = np.zeros_like(ego["peers"])
            commands[i] = self.model.greedy(ego)[0]
        if self.event is not None and self.step - self.event["cut"] < HOLD:
            j = self.event["rival"]
            self.speeds.append(float(obs["state"][j, SPEED]) * 60 if active[j] else None)
            self.proposals.append(int(actions.encode(commands[j : j + 1])[0]))
            if self.arm.endswith("_lift") and commands[j, 1] == 1:
                commands[j, 1] = 0
        self.step += 1
        return commands


def check_lift(normal, lift, cut, j, proposals):
    edits = []
    for step, (cmd, proposal) in enumerate(
        zip(lift["commands"][cut : cut + HOLD], proposals, strict=True), cut
    ):
        requested = list(actions.decode(proposal))
        if requested[1] == 1:
            requested[1] = 0
            edits.append(step)
        if list(actions.decode(cmd[j])) != requested:
            raise ValueError("not a throttle lift")
    if not edits:
        if lift != normal:
            raise ValueError("no-op drift")
        return None
    first = edits[0]
    if (
        normal["frames"][: first + 1] != lift["frames"][: first + 1]
        or normal["commands"][:first] != lift["commands"][:first]
    ):
        raise ValueError("pre-lift drift")
    changed = [
        k
        for k, (a, b) in enumerate(
            zip(normal["commands"][first], lift["commands"][first], strict=True)
        )
        if a != b
    ]
    if changed != [j] or normal["commands"][first][j] != proposals[first - cut]:
        raise ValueError("first change was not rival only")
    return first


def compare(records, details, slot, event):
    cut, j = event["cut"], event["rival"]
    end = cut + HOLD
    complete = all(
        len(r["commands"]) >= end and all(r["frames"][end]["active"][s] for s in (slot, j))
        for r in records.values()
    )
    result = {}
    for mode in ("visible", "presence"):
        arm = mode + "_lift"
        normal, lift = records[mode], records[arm]
        first = check_lift(normal, lift, cut, j, details[arm]["proposals"])
        response = None
        if first is not None:
            for k in range(first + 1, min(end, len(normal["commands"]), len(lift["commands"]))):
                if any(
                    not r["frames"][k]["active"][s]
                    or any(
                        r["frames"][k][key][s] != r["frames"][cut][key][s]
                        for key in ("hits", "rescues")
                    )
                    for r in (normal, lift)
                    for s in (slot, j)
                ):
                    break
                if lift["commands"][k][slot] != normal["commands"][k][slot]:
                    response = k
                    break
        result[mode] = {"first": first, "response": response}
        if complete:

            def gap(f):
                return f["route"][j] - f["route"][slot]

            result[mode]["gap_delta"] = mean(
                gap(lift["frames"][k]) - gap(normal["frames"][k]) for k in range(cut + 1, end + 1)
            )
            result[mode]["speed_delta"] = mean(
                a - b for a, b in zip(details[arm]["speeds"], details[mode]["speeds"], strict=True)
            )
    eligible = complete and all(
        v["first"] is not None and v["speed_delta"] < 0 for v in result.values()
    )
    delta = result["visible"]["gap_delta"] - result["presence"]["gap_delta"] if eligible else None
    return {"modes": result, "complete": complete, "spacing": delta}


def trial(env, out, model, rival, ref):
    n, i = ref["size"], ref["slot"]
    original = read(grid.order.ROOT / f"{n}-{i}-set.json", ref["sha256"])
    grid.order.verify(original, ref)
    records = {}
    details = {}
    event = None
    for arm in ARMS:
        actor = Driver(model, rival, i, arm)
        if arm == "visible":
            record = drive(env, controller=actor, tape=original["commands"])
            if record != original:
                raise ValueError("R79 control drift")
            event = actor.event
            if event is None:
                return {"size": n, "slot": i, "event": None}
            digest = ref["sha256"]
        else:
            if event is None:
                raise ValueError("missing reference approach")
            record = drive(env, controller=actor)
            cut = event["cut"]
            if (
                actor.event != event
                or record["commands"][:cut] != original["commands"][:cut]
                or record["frames"][: cut + 1] != original["frames"][: cut + 1]
            ):
                raise ValueError("approach prefix drift")
            if drive(env, tape=record["commands"]) != record:
                raise ValueError("grid replay drift")
            digest = freeze(out / f"{n}-{i}-{arm}.json", record)
        records[arm] = record
        details[arm] = {
            "sha256": digest,
            "proposals": actor.proposals,
            "speeds": actor.speeds,
            **grid.order.grid.classify(record, n, i),
        }
    return {
        "size": n,
        "slot": i,
        "event": event,
        "details": details,
        **compare(records, details, i, event),
    }


def summarize(rows):
    if [(r["size"], r["slot"]) for r in rows] != [
        (n, i) for n in grid.order.grid.SIZES for i in range(n)
    ]:
        raise ValueError("incomplete grid")
    scores = {}
    for n in grid.order.grid.SIZES:
        group = [r for r in rows if r["size"] == n and r["event"] is not None]
        eligible = [r for r in group if r["spacing"] is not None]
        visible_only = sum(
            r["modes"]["visible"]["response"] is not None
            and r["modes"]["presence"]["response"] is None
            for r in eligible
        )
        spacing = mean(r["spacing"] for r in eligible) if eligible else None
        totals = {
            a: {k: sum(r["details"][a][k] for r in group) for k in ("impacts", "contacts")}
            for a in ARMS
        }
        lost = [
            [r["slot"], s]
            for r in group
            for s in r["details"]["presence_lift"]["strict"]
            if s not in r["details"]["visible_lift"]["strict"]
        ]
        scores[str(n)] = {
            "miss": n - len(group),
            "eligible": len(eligible),
            "visible_only": visible_only,
            "spacing": spacing,
            "totals": totals,
            "lost": lost,
            "noop": {
                m: sum(r["modes"][m]["first"] is None for r in group)
                for m in ("visible", "presence")
            },
            "pass": visible_only > 0
            and spacing is not None
            and spacing > 0
            and not lost
            and all(
                totals["visible_lift"][k] <= totals["presence_lift"][k]
                for k in ("impacts", "contacts")
            ),
        }
    return {"scores": scores, "pass": all(s["pass"] for s in scores.values())}


@torch.inference_mode()
def run(out: Path):
    torch.set_num_threads(1)
    start = time.monotonic()
    out = out.resolve()
    if out.parent != RUNS or not out.name.startswith("grid-rival-lift-") or out.exists():
        raise ValueError("use a fresh runs/grid-rival-lift-* directory")
    ws, plan, model, rival, refs = inputs()
    out.mkdir(exist_ok=False)
    digest = freeze(out / "plan.json", plan)
    rows = []
    for n in grid.order.grid.SIZES:
        with PackEnv(track=plan["track"], racers=n, workspace=ws) as env:
            for ref in refs:
                if ref["size"] == n:
                    rows.append(trial(env, out, model, rival, ref))
        if cpu_seconds() >= LIMIT:
            raise RuntimeError("CPU allowance exhausted")
    result = summarize(rows)
    print(
        freeze(
            out / "summary.json",
            {
                "plan_sha256": digest,
                "rows": rows,
                **result,
                "cpu_s": cpu_seconds(),
                "wall_s": time.monotonic() - start,
            },
        ),
        result["pass"],
    )


if __name__ == "__main__":
    tyro.cli(run)
