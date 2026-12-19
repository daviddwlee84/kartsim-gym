"""Paired, frozen two-kart probe of relative peer information, not mask visibility."""

from __future__ import annotations

import json
from dataclasses import dataclass
from itertools import groupby, product
from math import hypot
from operator import itemgetter
from pathlib import Path

import numpy as np
import torch
import tyro
from pack_eval import load_adapter, play

from kartsim_gym import KARTSIM_COMMIT
from kartsim_gym.baselines import ppo
from kartsim_gym.manifest import file_sha256
from kartsim_gym.pack_env import PackEnv

HOLD = 16
HORIZON = 96
MODES = ("visible", "presence")
RIVALS = tuple(f"{kind}-{seed}.pt" for seed in (2, 3) for kind in ("single", "eight"))


@dataclass(frozen=True)
class Frame:
    gap: float  # positive when the focal driver leads on the common route
    forward: float
    right: float
    up: float
    alignment: float
    contacts: int
    moving: bool

    @property
    def trailing(self):
        return (
            self.moving
            and -20 <= self.gap <= -3
            and 3 <= self.forward <= 20
            and abs(self.right) <= 2
            and abs(self.up) <= 2
            and self.alignment >= 0.9
        )

    @property
    def distance(self):
        return hypot(self.forward, self.right, self.up)


class ObservedRace:
    """Tap the true pre-action states for pack_eval.play; change only the focal input."""

    def __init__(self, env, slot, presence):
        self.env, self.slot, self.presence = env, slot, presence
        self.frames: list[Frame] = []
        self.previous = None

    def observe(self, obs, info):
        if not obs["active"].all():
            return obs
        i = self.slot
        route = info["route_m"]
        # Reject stationary starts, stalls and rescue jumps for either kart.
        moving = (
            self.previous is not None
            and bool(np.all(route - self.previous["route_m"] >= 0.32))
            and np.array_equal(info["rescues"], self.previous["rescues"])
        )
        self.previous = info
        peer = obs["peers"][i, 0]
        self.frames.append(
            Frame(
                float(route[i] - route[1 - i]),
                *(float(x) * 30 for x in peer[:3]),
                float(peer[6]),
                info["contacts"],
                moving,
            )
        )
        if not self.presence:
            return obs
        peers = obs["peers"].copy()
        peers[i] = 0
        return {**obs, "peers": peers}

    def reset(self, seed):
        obs, info = self.env.reset(seed=seed)
        return self.observe(obs, info), info

    def step(self, actions):
        obs, reward, term, trunc, info = self.env.step(actions)
        return self.observe(obs, info), reward, term, trunc, info


def sustained(flags):
    """Lengths of qualifying runs, including the first HOLD samples of each."""
    return [n for yes, run in groupby(flags) if yes and (n := sum(run)) >= HOLD]


def encounters(frames, side):
    """Non-overlapping windows per role: +1 defend a lead, -1 challenge from behind."""
    end = HOLD
    while end <= len(frames):
        start = end - HOLD
        setup = frames[start:end]
        if side * (setup[0].gap - setup[-1].gap) < 1 or not all(
            f.moving and 5 <= side * f.gap <= 20 and f.distance <= 22 for f in setup
        ):
            end += 1
            continue
        future = frames[end : end + HORIZON]
        if len(future) < HORIZON:
            yield {"start": start, "status": "short"}
            break
        if not all(f.moving for f in future):
            yield {"start": start, "status": "interrupted"}
        else:
            ahead = all(f.gap >= 5 for f in future[-HOLD:])
            if side == 1:
                success = ahead and not sustained(f.gap <= -5 for f in future)
            else:
                success = ahead and any(abs(f.gap) <= 2 and f.distance <= 8 for f in future)
            yield {
                "start": start,
                "status": "scored",
                "success": success,
                "clean": future[-1].contacts == setup[0].contacts,
            }
        end += HORIZON + HOLD


def measure(frames):
    runs = sustained(f.trailing for f in frames)
    return {
        "joint": len(frames),
        "behind": sum(f.moving and -20 <= f.gap <= -3 for f in frames),
        "following": sum(runs),
        "bouts": len(runs),
        "longest": max(runs, default=0),
        "pass": list(encounters(frames, -1)),
        "retain": list(encounters(frames, 1)),
    }


def summarize(rows):
    cases = {(r["rival"], r["slot"], r["mode"]): r for r in rows}
    pairs = list(product(range(len(RIVALS)), (0, 1)))
    if len(rows) != len(cases) or cases.keys() != {(*p, m) for p in pairs for m in MODES}:
        raise ValueError("incomplete or duplicate racecraft grid")
    # A retirement in either arm removes that pair from both behavioral denominators.
    matched = [p for p in pairs if all(None not in cases[*p, m]["ms"].values() for m in MODES)]
    result = {}
    for mode in MODES:
        races = [cases[*p, mode] for p in pairs]
        behavior = [cases[*p, mode]["behavior"] for p in matched]
        cell = {
            "races": len(races),
            "driver_dnf": sum(r["ms"]["driver"] is None for r in races),
            "rival_dnf": sum(r["ms"]["rival"] is None for r in races),
            "contacts": sum(r["contacts"] for r in races),
            "wins_both_finish": sum(
                r["winner"] == "driver" and None not in r["ms"].values() for r in races
            ),
            "ties": sum(r["winner"] == "tie" for r in races),
            "matched": len(matched),
            **{k: sum(b[k] for b in behavior) for k in ("joint", "behind", "following", "bouts")},
        }
        for role in ("pass", "retain"):
            events = [e for b in behavior for e in b[role]]
            scored = [e for e in events if e["status"] == "scored"]
            cell[role] = {
                "short": sum(e["status"] == "short" for e in events),
                "interrupted": sum(e["status"] == "interrupted" for e in events),
                "exposed": len(scored),
                "success": sum(e["success"] for e in scored),
                "clean_exposed": sum(e["clean"] for e in scored),
                "clean_success": sum(e["clean"] and e["success"] for e in scored),
            }
        result[mode] = cell
    return result


def verify_controls(reference, controls):
    expected = [r for r in reference["rows"] if r["draft"]]
    key = itemgetter("rival", "slot", "mode")
    grid = set(product(range(len(RIVALS)), (0, 1), ("masked", "visible")))
    if (
        len(controls) != len(grid)
        or {key(row) for row in controls} != grid
        or sorted(expected, key=key) != sorted(controls, key=key)
    ):
        raise ValueError("draft-on controls differ from traffic-transfer; stopping before ablation")


def run(
    init: Path,
    adapter: Path = Path("runs/r4-train-visible/last.pt"),
    rivals: Path = Path("runs/r5-rivals"),
    reference: Path = Path("runs/r5-traffic/summary.json"),
    out: Path = Path("runs/racecraft-probe"),
):
    """Replay the draft-on historical panel before a presence-only intervention."""
    torch.set_num_threads(1)
    history = json.loads(reference.read_text())
    paths = [rivals / name for name in RIVALS]
    plan = {
        "pin": KARTSIM_COMMIT,
        "init": file_sha256(init),
        "adapter": file_sha256(adapter),
        "rivals": [file_sha256(p) for p in paths],
        "track": "village_R01",
        "seed": 999,
        "contact": True,
    }
    if history["schema"] != "traffic-transfer-v1" or any(history[k] != v for k, v in plan.items()):
        raise ValueError("historical panel or checkpoint mismatch")
    base = ppo.load(init)[0].eval()
    drivers = [ppo.load(p)[0].eval().as_policy(True) for p in paths]
    rows, controls = [], []
    with PackEnv(track=plan["track"], racers=2, collisions=True, slipstream=True) as env:
        obs, _ = env.reset(seed=999)
        model = load_adapter(adapter, base, plan["init"], obs["peers"].shape[1:])
        if model.blind:
            raise ValueError("expected peer-aware adapter")
        for mode in ("masked", *MODES):
            if mode == "presence":
                verify_controls(history, controls)
                print(f"Reproduced all {len(controls)} draft-on control rows", flush=True)
            for i, slot in product(range(len(drivers)), (0, 1)):
                race = ObservedRace(env, slot, mode == "presence")
                policy_mode = "masked" if mode == "masked" else "visible"
                row = play(race, model, drivers[i], slot, policy_mode)
                if mode != "presence":
                    controls.append({"draft": True, "rival": i, **row})
                if mode != "masked":
                    behavior = measure(race.frames)
                    rows.append({**row, "mode": mode, "rival": i, "behavior": behavior})
    report = {
        "schema": "racecraft-probe-v1",
        **plan,
        "draft": True,
        "rival_names": RIVALS,
        "reference_sha256": file_sha256(reference),
        "controls": controls,
        "rows": rows,
        "summary": summarize(rows),
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    tyro.cli(run)
