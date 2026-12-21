"""Evaluate frozen four-seat adapters on matched Home grids of other sizes."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
import tyro
from ground_loss import RUNS
from independent_duels import PARENT
from novel_roads import freeze
from pack_mixed_grid import drive
from pack_ppo import PackPolicy
from pass_feasibility import prepared_workspace
from pass_forks import checked, solo
from road_vote import cpu_seconds
from set_opponents import SHAPE, TRACK, SetAdapter

from kartsim_gym import KARTSIM_COMMIT, actions
from kartsim_gym.manifest import file_sha256
from kartsim_gym.pack_env import PackEnv

SOURCE = RUNS / "set-opponents/seed-41"
REPORT = "3efab236462a86ecc5996f8ac550a8fee3c6b044811c11344e897806a031026e"
SIZES = (3, 5, 8)
ARMS = ("flat", "set")
LIMIT = 600


def schedule():
    return [(n, slot, arm) for n in SIZES for slot in range(n) for arm in ARMS]


def inputs():
    saved = json.loads(checked(SOURCE / "summary.json", REPORT).read_bytes())
    expected = {
        "schema": "set-opponents-v1",
        "pin": KARTSIM_COMMIT,
        "parent_sha256": PARENT,
        "track": TRACK,
        "seed": 41,
        "sample_seed": 42,
        "eval_seed": 999,
        "racers": 4,
        "rounds": 8,
        "rollout": 128,
        "epochs": 4,
        "lr": 0.0003,
    }
    if any(saved[k] != v for k, v in expected.items()) or set(saved["arms"]) != set(ARMS):
        raise ValueError("changed pilot protocol")
    base = solo(checked(RUNS / "r2-state-a-send/init.pt", PARENT))
    models = {}
    hashes = {}
    for arm in ARMS:
        model = PackPolicy(base, SHAPE)
        if arm == "set":
            model.adapter = SetAdapter()
        ref = saved["arms"][arm]
        hashes[arm] = ref["adapter_sha256"]
        path = checked(SOURCE / f"{arm}.pt", hashes[arm])
        model.adapter.load_state_dict(
            torch.load(path, map_location="cpu", weights_only=True), strict=True
        )
        if sum(p.numel() for p in model.adapter.parameters()) != ref[
            "adapter_parameters"
        ] or not all(torch.isfinite(p).all() for p in model.parameters()):
            raise ValueError("unexpected adapter")
        models[arm] = model.requires_grad_(False).eval()
    return base.as_policy(True), models, hashes


def reverse(ego, *, padding):
    # grid_sweep.audit verifies the nearest-first contiguous mask before each query.
    order = np.arange(SHAPE[0])
    count = SHAPE[0] if padding else int(ego["mask"].sum())
    order[:count] = order[:count][::-1].copy()
    return {**ego, "peers": ego["peers"][:, order, :], "mask": ego["mask"][:, order]}


class Focal:
    def __init__(self, model, rival, slot):
        self.model, self.rival, self.slot = model, rival, slot
        self.probe = {
            "samples": 0,
            "multiple": 0,
            "padded": 0,
            "valid_changes": 0,
            "all_changes": 0,
        }

    def __call__(self, obs):
        active = obs["active"]
        commands = np.zeros((len(active), len(actions.HEADS)), dtype=np.int64)
        others = active.copy()
        others[self.slot] = False
        if others.any():
            commands[others] = self.rival(obs["state"][others])
        if active[self.slot]:
            ego = {k: v[self.slot : self.slot + 1] for k, v in obs.items()}
            choice = self.model.greedy(ego)[0]
            commands[self.slot] = choice
            count = int(ego["mask"].sum())
            self.probe["samples"] += 1
            self.probe["multiple"] += int(count >= 2)
            self.probe["padded"] += int(count < SHAPE[0])
            for padding, key in ((False, "valid_changes"), (True, "all_changes")):
                alternate = self.model.greedy(reverse(ego, padding=padding))[0]
                self.probe[key] += int(not np.array_equal(choice, alternate))
        return commands


def classify(record, n, slot):
    last = record["frames"][-1]
    outcomes = record["outcomes"]
    if (
        not 0 <= slot < n
        or len(record["frames"]) != len(record["commands"]) + 1
        or len(outcomes) != n
        or any(len(last[k]) != n for k in ("active", "ms", "hits", "rescues"))
        or any(last["active"])
    ):
        raise ValueError("incomplete shared grid")
    times = [
        ms if status == "finished" else None
        for ms, status in zip(last["ms"], outcomes, strict=True)
    ]
    if any(ms is not None and not 0 < ms <= 16 * last["tick"] for ms in times):
        raise ValueError("invalid finish time")
    focal = times[slot]
    rank = None if focal is None else 1 + sum(t is not None and t < focal for t in times)
    strict = [i for i, t in enumerate(times) if t is not None and last["rescues"][i] == 0]
    return {
        "rank": rank,
        "ms": focal,
        "strict": strict,
        "finished": sum(t is not None for t in times),
        "impacts": last["hits"][slot],
        "contacts": last["contacts"],
        "rescues": sum(last["rescues"]),
        "decisions": len(record["commands"]),
        "packet_sha256": record["packet_sha256"],
    }


def summarize(rows):
    if [(r["size"], r["slot"], r["arm"]) for r in rows] != schedule():
        raise ValueError("incomplete or reordered panel")
    scores = {}
    for n in SIZES:
        group = [r for r in rows if r["size"] == n]
        pairs = list(zip(group[::2], group[1::2], strict=True))
        better, worse, lost = [], [], []
        for flat, pooled in pairs:
            for r in (flat, pooled):
                if (
                    not r["verified"]
                    or not 0 < r["probe"]["multiple"] <= r["probe"]["samples"] <= r["decisions"]
                ):
                    raise ValueError("unverified race or missing multi-peer queries")
            # Two DNFs tie for this comparison only; neither is assigned a finishing rank.
            a, b = flat["rank"] or n + 1, pooled["rank"] or n + 1
            if b < a:
                better.append(flat["slot"])
            elif b > a:
                worse.append(flat["slot"])
            lost.extend(
                [flat["slot"], seat] for seat in sorted(set(flat["strict"]) - set(pooled["strict"]))
            )
        totals = {}
        for arm in ARMS:
            races = [r for r in group if r["arm"] == arm]
            totals[arm] = {
                k: sum(r[k] for r in races)
                for k in ("impacts", "contacts", "rescues", "finished", "decisions")
            }
            totals[arm].update(
                strict=sum(len(r["strict"]) for r in races),
                wins=sum(r["rank"] == 1 for r in races),
                probe={k: sum(r["probe"][k] for r in races) for k in races[0]["probe"]},
            )
        flat, pooled = totals["flat"], totals["set"]
        invariant = all(pooled["probe"][k] == 0 for k in ("valid_changes", "all_changes"))
        driving = (
            len(better) > len(worse)
            and not lost
            and all(pooled[k] <= flat[k] for k in ("impacts", "contacts"))
        )
        scores[str(n)] = {
            "better": better,
            "worse": worse,
            "ties": n - len(better) - len(worse),
            "lost_strict": lost,
            "totals": totals,
            "invariant": invariant,
            "driving": driving,
        }
    return {
        "scores": scores,
        "invariant": all(r["invariant"] for r in scores.values()),
        "driving": all(r["driving"] for r in scores.values()),
        "pass": all(r["invariant"] and r["driving"] for r in scores.values()),
    }


@torch.inference_mode()
def run(out: Path):
    torch.set_num_threads(1)
    start = time.monotonic()
    out = out.resolve()
    if out.parent != RUNS or not out.name.startswith("set-grid-transfer-") or out.exists():
        raise ValueError("use a fresh runs/set-grid-transfer-* directory")
    ws = prepared_workspace()
    rival, models, hashes = inputs()
    out.mkdir(exist_ok=False)
    plan = freeze(
        out / "plan.json",
        {
            "pin": KARTSIM_COMMIT,
            "track": TRACK,
            "track_sha256": file_sha256(ws.track_file(TRACK)),
            "pilot": REPORT,
            "parent": PARENT,
            "adapters": hashes,
            "seed": 41,
            "reset": 999,
            "schedule": schedule(),
            "collisions": True,
            "slipstream": True,
            "catchup": False,
            "cpu_limit": LIMIT,
            "gate": "Set must improve ranks more often than it loses at each size without added focal impacts, field contacts or strict seat losses. Check Set command invariance separately.",
        },
    )
    rows = []
    for n in SIZES:
        cost, opened = cpu_seconds(), time.monotonic()
        with PackEnv(track=TRACK, racers=n, workspace=ws, collisions=True, slipstream=True) as env:
            for size, slot, arm in schedule():
                if size != n:
                    continue
                if cost + time.monotonic() - opened >= LIMIT - 40:
                    raise RuntimeError("insufficient worker CPU headroom")
                actor = Focal(models[arm], rival, slot)
                record = drive(env, controller=actor)
                if drive(env, tape=record["commands"]) != record:
                    raise ValueError("shared-world replay drift")
                result = classify(record, n, slot)
                if actor.probe["samples"] != sum(f["active"][slot] for f in record["frames"][:-1]):
                    raise ValueError("missing focal decisions")
                digest = freeze(out / f"{n}-{slot}-{arm}.json", record)
                rows.append(
                    {
                        "size": n,
                        "slot": slot,
                        "arm": arm,
                        "probe": actor.probe,
                        "verified": True,
                        "sha256": digest,
                        **result,
                    }
                )
    result = summarize(rows)
    cpu = cpu_seconds()
    if cpu >= LIMIT:
        raise RuntimeError("CPU allowance exhausted")
    print(
        freeze(
            out / "summary.json",
            {
                "plan_sha256": plan,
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
