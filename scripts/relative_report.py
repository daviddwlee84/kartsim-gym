"""Check retrieved 1v1 pairs and compute a common six-condition behavior panel."""

from __future__ import annotations

import json
from itertools import product
from pathlib import Path

import tyro
from matched_duels import ARMS, RIVALS, summarize
from relative_duels import SEEDS

from kartsim_gym import KARTSIM_COMMIT
from kartsim_gym.manifest import file_sha256

REWARDS = ("own", "relative")


def metrics(rows, seeds=SEEDS, rewards=REWARDS):
    cases = {(r["seed"], r["rival"], r["slot"], r["reward"], r["arm"]): r for r in rows}
    pairs = list(product(seeds, RIVALS, (0, 1)))
    if len(rows) != len(cases) or set(cases) != set(product(seeds, RIVALS, (0, 1), rewards, ARMS)):
        raise ValueError("missing or duplicate race")
    common = [
        p
        for p in pairs
        if all(None not in cases[*p, r, a]["ms"].values() for r, a in product(rewards, ARMS))
    ]
    cells = {}
    for reward, arm in product(rewards, ARMS):
        races = [cases[*p, reward, arm] for p in pairs]
        behavior = [cases[*p, reward, arm]["behavior"] for p in common]
        cell = {
            "starts": len(races),
            "common": len(common),
            "contacts": sum(x["contacts"] for x in races),
            "wins": sum(x["winner"] == "driver" and None not in x["ms"].values() for x in races),
            "ties": sum(x["winner"] == "tie" and None not in x["ms"].values() for x in races),
            "dnfs": sum(list(x["ms"].values()).count(None) for x in races),
        }
        for key in ("pass", "retain"):
            clean = [e for b in behavior for e in b[key] if e["status"] == "scored" and e["clean"]]
            cell[key] = [sum(e["success"] for e in clean), len(clean)]
        cells[f"{reward}-{arm}"] = cell
    return cells


def run(studies: tuple[Path, Path, Path], reference: Path, out: Path, contact: bool = False):
    from contact_duels import SEEDS as CONTACT_SEEDS

    seeds = CONTACT_SEEDS if contact else SEEDS
    rewards = ("own", "contact") if contact else REWARDS
    sources = json.loads(reference.read_text())["sources"]
    if set(sources) != {"parent", "trainer", *RIVALS} or len(set(sources.values())) != 6:
        raise ValueError("invalid source panel")
    rows = []
    for root, seed in zip(studies, seeds, strict=True):
        for reward in rewards:
            path = root / reward
            plan = json.loads((path / "plan.json").read_text())
            relative = reward == "relative"
            expected_cost = 0.05 if reward == "contact" else 0.0
            if (
                plan.get("contact_cost", 0) != expected_cost
                or plan["sources"] != sources
                or plan["pin"] != KARTSIM_COMMIT
                or plan["relative"] != relative
                or plan["seeds"] != [seed]
                or plan["rounds"] != 128
                or plan["rollout"] != 128
                or plan["evaluation_seed"] != 999
                or plan["track"] != "village_R01"
            ):
                raise ValueError("unexpected protocol")
            for arm in ("visible", "blind"):
                folder = path / f"{seed}-{arm}"
                meta = json.loads((folder / "summary.json").read_text())
                if (
                    meta.get("contact_cost", 0) != expected_cost
                    or meta["last_sha256"] != file_sha256(folder / "last.pt")
                    or not meta["last_sha256"]
                    or meta["seed"] != seed
                    or meta["parent_sha256"] != sources["parent"]
                    or meta["opponents_sha256"] != [sources["trainer"]]
                    or meta["blind"] != (arm == "blind")
                    or meta["relative"] != relative
                    or meta["active_decisions"] != 16384
                    or meta["updates"] != 512
                ):
                    raise ValueError("weights or training mismatch")
            result = json.loads((path / f"seed-{seed}.json").read_text())
            if result["seed"] != seed or summarize(result["rows"]) != result["metrics"]:
                raise ValueError("metric mismatch")
            rows.extend({**r, "seed": seed, "reward": reward} for r in result["rows"])
    report = {
        "all": metrics(rows, seeds, rewards),
        "seeds": {
            seed: metrics([r for r in rows if r["seed"] == seed], (seed,), rewards)
            for seed in seeds
        },
    }
    out.mkdir(parents=True, exist_ok=False)
    (out / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(report["all"])


if __name__ == "__main__":
    tyro.cli(run)
