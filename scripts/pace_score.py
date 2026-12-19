"""Evaluate a single pace-matched pool without adapting or picking opponents by duel outcome."""

from __future__ import annotations

import json
from itertools import product
from pathlib import Path

import torch
import tyro
from fresh_score import policy
from novel_roads import freeze
from pace_grid import FOCAL, HOME, TRAINER, checked, exposure, inputs, select
from pace_train import BASE, SEEDS
from pace_train import TRAINER as TRAINER_SHA
from pack_eval import load_adapter, play
from racecraft_probe import ObservedRace

from kartsim_gym import KARTSIM_COMMIT, runtime
from kartsim_gym.baselines.ppo import Policy
from kartsim_gym.manifest import file_sha256
from kartsim_gym.pack_env import PackEnv

MODES = ("blind", "visible", "masked")
RIVALS = ("eight-141", "single-143", "eight-143")


def summarize(rows, seeds=SEEDS, rivals=RIVALS):
    grid = {(r["seed"], r["rival"], r["slot"], r["arm"]): r for r in rows}
    if len(grid) != len(rows) or grid.keys() != set(product(seeds, rivals, (0, 1), MODES)):
        raise ValueError("missing or duplicate starts")
    common = [
        p
        for p in product(seeds, rivals, (0, 1))
        if all(None not in grid[*p, m]["ms"].values() for m in MODES)
    ]
    result = {}
    for mode in MODES:
        cases = [r for r in rows if r["arm"] == mode]
        qualified = [grid[*p, mode] for p in common]
        cell = {
            "starts": len(cases),
            "wins": sum(r["winner"] == "driver" and None not in r["ms"].values() for r in cases),
            "ties": sum(r["winner"] == "tie" and None not in r["ms"].values() for r in cases),
            "driver_dnf": sum(r["ms"]["driver"] is None for r in cases),
            "rival_dnf": sum(r["ms"]["rival"] is None for r in cases),
            "contacts": sum(r["contacts"] for r in cases),
            "common": len(common),
            "draft_bursts": sum(r["draft_bursts"] for r in qualified),
            "following": sum(r["behavior"]["following"] for r in qualified),
            "behind": sum(r["behavior"]["behind"] for r in qualified),
        }
        for event in ("pass", "retain"):
            cell[event] = [
                sum(r["behavior"][event][k] for r in qualified) for k in ("clean_success", "clean")
            ]
        result[mode] = cell
    return result


def models(study, base, shape, *, challenge=False):
    plan = json.loads((study / "plan.json").read_text())
    hashes = json.loads((study / "summary.json").read_text())
    if (
        plan["schema"] != ("challenge-train-v1" if challenge else "pace-train-v1")
        or plan["base"] != BASE
        or plan["trainer"] != TRAINER_SHA
        or plan["pin"] != KARTSIM_COMMIT
        or tuple(plan["seeds"]) != SEEDS
        or set(hashes) != {f"{s}-{k}" for s, k in product(SEEDS, ("visible", "blind"))}
    ):
        raise ValueError("unexpected pace training plan")
    if challenge:
        from challenge_train import validate_starts, validate_updates

        validate_starts(plan)
    adapters = {}
    for seed, arm in product(SEEDS, ("visible", "blind")):
        name = f"{seed}-{arm}"
        folder = study / name
        meta = json.loads((folder / "summary.json").read_text())
        path = folder / "last.pt"
        if (
            meta["parent_sha256"] != plan["wrapped"][0]
            or meta["opponents_sha256"] != plan["wrapped"][1:]
            or meta["last_sha256"] != hashes[name]
            or meta["seed"] != seed
            or meta["contact_cost"] != 0
            or meta["relative"]
            or meta["active_decisions"] != 16384
            or meta["updates"] != 512
            or meta["reward_scale"] != 1
        ):
            raise ValueError("unexpected adapter controls")
        if challenge:
            validate_updates(meta, plan)
        elif meta.get("challenge"):
            raise ValueError("unexpected challenge adapter")
        checked(path, hashes[name])
        model = load_adapter(path, base, meta["parent_sha256"], shape)
        if model.blind != (arm == "blind"):
            raise ValueError("wrong peer visibility")
        adapters[seed, arm] = model
    return adapters, hashes


def closing_sources(race):
    from racecraft_probe import encounters

    starts = [e["start"] for e in encounters(race.frames, -1)]
    return starts[:3], len(starts) - len(starts[:3])


def evaluate_forks(env, base, opponents, adapters, out):
    from head_start import fork
    from pass_forks import HOLD, RecordedRace, totals

    rows = []
    setups = []
    focal = base.as_policy(True)
    for name, slot in product(RIVALS, (0, 1)):
        opponent = opponents[name]
        source = RecordedRace(env, slot)
        obs, _ = source.reset(seed=999)
        while obs["active"].all():
            commands = opponent(obs["state"]).copy()
            commands[slot] = focal(obs["state"][slot : slot + 1])[0]
            obs, *_ = source.step(commands)
        starts, omitted = closing_sources(source)
        setups.append({"rival": name, "slot": slot, "included": starts, "omitted": omitted})
        for start in reversed(starts):
            source.commands = source.commands[: start + HOLD - 1]
            for seed in SEEDS:
                model = adapters[seed, "visible"]
                arms = {
                    m: fork(source, model, opponent, m) for m in ("visible", "presence", "masked")
                }
                rows.append(
                    {"seed": seed, "rival": name, "slot": slot, "start": start, "arms": arms}
                )
    report = {
        "setups": setups,
        "rows": rows,
        "all": totals(rows),
        "by_rival": {n: totals([r for r in rows if r["rival"] == n]) for n in RIVALS},
    }
    freeze(out / "forks.json", report)
    print(report["all"], setups)


def run(study: Path, out: Path, forks: bool = False, challenge: bool = False):
    torch.set_num_threads(1)
    ws = runtime.workspace((HOME,), auto_setup=False, allow_node_download=False)
    actors, paths = inputs(Path("runs"), file_sha256(ws.track_file(HOME)))
    if (
        ws.upstream.commit != KARTSIM_COMMIT
        or actors[FOCAL]["sha256"] != BASE
        or actors[TRAINER]["sha256"] != TRAINER_SHA
        or {k for k, v in select(actors).items() if v == "held-out"} != set(RIVALS)
    ):
        raise ValueError("unexpected training or opponent panel")
    base = Policy().eval()
    base.load_state_dict(torch.load(paths[FOCAL], weights_only=True, map_location="cpu"))
    opponents = {name: policy(paths[name]) for name in RIVALS}
    rows = []
    out.mkdir(parents=True, exist_ok=False)
    with PackEnv(track=HOME, racers=2, collisions=True, slipstream=True, workspace=ws) as env:
        state, _ = env.reset(seed=999)
        adapters, hashes = models(study, base, state["peers"].shape[1:], challenge=challenge)
        freeze(
            out / "plan.json",
            {
                "pin": KARTSIM_COMMIT,
                "actors": actors,
                "rivals": RIVALS,
                "adapters": hashes,
                "forks": forks,
                "challenge": challenge,
                "max_windows_per_grid": 3,
                "seed": 999,
                "gate": "visible beats blind and masked on wins and clean pass rate without extra contact or DNF",
            },
        )
        if forks:
            return evaluate_forks(env, base, opponents, adapters, out)
        for seed, rival, slot, arm in product(SEEDS, RIVALS, (0, 1), MODES):
            model = adapters[seed, "blind" if arm == "blind" else "visible"]
            race = ObservedRace(env, slot, False)
            result = play(
                race, model, opponents[rival], slot, "masked" if arm == "masked" else "visible"
            )
            rows.append(
                {
                    **result,
                    "arm": arm,
                    "rival": rival,
                    "seed": seed,
                    "behavior": exposure(race.frames),
                }
            )
    report = {
        "rows": rows,
        "overall": summarize(rows),
        "by_seed": {s: summarize([r for r in rows if r["seed"] == s], (s,)) for s in SEEDS},
        "by_rival": {
            n: summarize([r for r in rows if r["rival"] == n], rivals=(n,)) for n in RIVALS
        },
    }
    freeze(out / "summary.json", report)
    print(report["overall"])


if __name__ == "__main__":
    tyro.cli(run)
