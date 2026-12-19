"""Does progress-only PPO use peers better after training in two-seat grids?"""

from __future__ import annotations

import json
from itertools import product
from pathlib import Path

import torch
import tyro
from pack_eval import load_adapter, play
from pack_ppo import train
from racecraft_probe import RIVALS, ObservedRace, measure

from kartsim_gym import KARTSIM_COMMIT
from kartsim_gym.baselines import ppo
from kartsim_gym.manifest import file_sha256
from kartsim_gym.pack_env import PackEnv

ARMS = ("blind", "visible", "masked")
SEEDS = (81, 82, 83)


def summarize(rows):
    cases = {(r["arm"], r["rival"], r["slot"]): r for r in rows}
    if len(cases) != len(rows) or cases.keys() != set(product(ARMS, RIVALS, (0, 1))):
        raise ValueError("incomplete or duplicate duel grid")
    common = [
        (r, s)
        for r, s in product(RIVALS, (0, 1))
        if all(None not in cases[a, r, s]["ms"].values() for a in ARMS)
    ]
    metrics = {}
    for arm in ARMS:
        trials = [r for r in rows if r["arm"] == arm]
        paired = [cases[arm, r, s]["behavior"] for r, s in common]
        cell = {
            "finished": sum(r["ms"]["driver"] is not None for r in trials),
            "rival_finished": sum(r["ms"]["rival"] is not None for r in trials),
            "wins": sum(r["winner"] == "driver" and None not in r["ms"].values() for r in trials),
            "ties": sum(r["winner"] == "tie" for r in trials),
            "contacts": sum(r["contacts"] for r in trials),
            "common": len(common),
            "following": sum(b["following"] for b in paired),
            "behind": sum(b["behind"] for b in paired),
        }
        for key in ("pass", "retain"):
            events = [e for b in paired for e in b[key] if e["status"] == "scored"]
            cell[key] = {"success": sum(e["success"] for e in events), "opportunities": len(events)}
        metrics[arm] = cell
    return metrics


def actor_equal(left, right):
    return all(
        torch.equal(a, b)
        for a, b in zip(left.actor.parameters(), right.actor.parameters(), strict=True)
    )


def study(
    init: Path,
    trainer: Path,
    rivals: Path,
    out: Path,
    rounds: int = 128,
    *,
    relative: bool = False,
    contact_cost: float = 0.0,
    seeds: tuple[int, ...] = SEEDS,
):
    """Use trusted individual PPO policies. Do not select by evaluation score."""
    if rounds < 1 or not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("positive budget required")
    torch.set_num_threads(1)
    paths = {"parent": init, "trainer": trainer, **{key: rivals / key for key in RIVALS}}
    policies = {key: ppo.load(path)[0].eval() for key, path in paths.items()}
    for i, left in enumerate(policies.values()):
        if any(actor_equal(left, right) for right in list(policies.values())[:i]):
            raise ValueError("duplicate actor in training/evaluation panel")
    out.mkdir(parents=True, exist_ok=False)
    digests = {key: file_sha256(path) for key, path in paths.items()}
    plan = {
        "schema": "relative-duels-v1" if relative else "matched-duels-v1",
        "relative": relative,
        "contact_cost": contact_cost,
        "pin": KARTSIM_COMMIT,
        "sources": digests,
        "seeds": seeds,
        "rounds": rounds,
        "rollout": 128,
        "track": "village_R01",
        "evaluation_seed": 999,
    }
    (out / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    for seed in seeds:
        trained = {}
        for arm in ("blind", "visible"):
            folder = out / f"{seed}-{arm}"
            meta = train(
                init,
                folder,
                relative=relative,
                contact_cost=contact_cost,
                racers=2,
                opponents=(trainer,),
                blind=arm == "blind",
                seed=seed,
                rounds=rounds,
                rollout=128,
            )
            if (
                meta["contact_cost"] != contact_cost
                or meta["relative"] != relative
                or meta["active_decisions"] != 128 * rounds
                or meta["opponents_sha256"] != [digests["trainer"]]
                or meta["last_sha256"] != file_sha256(folder / "last.pt")
            ):
                raise RuntimeError("training budget, rival or checkpoint changed")
            trained[arm] = folder / "last.pt"
        rows = []
        with PackEnv(racers=2, collisions=True, slipstream=True) as env:
            obs, _ = env.reset(seed=999)
            models = {
                a: load_adapter(p, policies["parent"], digests["parent"], obs["peers"].shape[1:])
                for a, p in trained.items()
            }
            for arm, rival, slot in product(ARMS, RIVALS, (0, 1)):
                model = models["visible" if arm == "masked" else arm]
                race = ObservedRace(env, slot, False)
                result = play(
                    race,
                    model,
                    policies[rival].as_policy(True),
                    slot,
                    "masked" if arm == "masked" else "visible",
                )
                rows.append(
                    {"arm": arm, "rival": rival, **result, "behavior": measure(race.frames)}
                )
        summary = summarize(rows)
        (out / f"seed-{seed}.json").write_text(
            json.dumps({"seed": seed, "rows": rows, "metrics": summary}, allow_nan=False, indent=2)
            + "\n"
        )
        print("MEASURED", seed, summary, flush=True)


if __name__ == "__main__":
    tyro.cli(study)
