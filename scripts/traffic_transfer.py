"""Change rival, grid, visibility and drafting while holding the adapter fixed."""

from __future__ import annotations

import json
from itertools import product
from pathlib import Path

import torch
import tyro
from pack_eval import load_adapter, play

from kartsim_gym import KARTSIM_COMMIT
from kartsim_gym.baselines import ppo
from kartsim_gym.manifest import file_sha256
from kartsim_gym.pack_env import PackEnv


def summarize(rows, count):
    by_case = {(r["rival"], r["slot"], r["draft"], r["mode"]): r for r in rows}
    keys = set(product(range(count), (0, 1), (False, True), ("masked", "visible")))
    if count < 1 or len(rows) != len(by_case) or keys != by_case.keys():
        raise ValueError("incomplete or duplicate grid")
    result = {}
    for draft in (False, True):
        cells = {}
        for mode in ("masked", "visible"):
            runs = [r for r in rows if r["draft"] == draft and r["mode"] == mode]
            if not draft and any(r["draft_bursts"] for r in runs):
                raise ValueError("unexpected draft event")
            cells[mode] = {
                "wins": sum(r["winner"] == "driver" for r in runs),
                "wins_both_finish": sum(
                    r["winner"] == "driver" and r["ms"]["rival"] is not None for r in runs
                ),
                "finished": sum(r["ms"]["driver"] is not None for r in runs),
                "rival_finished": sum(r["ms"]["rival"] is not None for r in runs),
                "contacts": sum(r["contacts"] for r in runs),
                "bursts": sum(r["draft_bursts"] for r in runs),
                "gained": sum(r["order_changes"]["gained"] for r in runs),
                "lost": sum(r["order_changes"]["lost"] for r in runs),
            }
        result["draft" if draft else "no_draft"] = cells
    return result


def run(init: Path, adapter: Path, rivals: tuple[Path, ...], out: Path):
    """Use trusted local weights. Previously trained opponents are not new evaluation rivals."""
    torch.set_num_threads(1)
    digest = file_sha256(init)
    hashes = [file_sha256(p) for p in rivals]
    saved = torch.load(adapter, map_location="cpu", weights_only=True)
    if (
        not hashes
        or None in hashes
        or len(set(hashes)) != len(hashes)
        or saved["blind"]
        or set(hashes).intersection([digest, *saved.get("opponents_sha256", ())])
    ):
        raise ValueError("expected distinct non-training rivals and a sighted adapter")
    out.mkdir(parents=True, exist_ok=False)
    plan = {
        "pin": KARTSIM_COMMIT,
        "init": digest,
        "adapter": file_sha256(adapter),
        "rivals": hashes,
        "track": "village_R01",
        "seed": 999,
        "contact": True,
    }
    (out / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    base = ppo.load(init)[0].eval()
    drivers = [ppo.load(p)[0].eval().as_policy(True) for p in rivals]
    rows = []
    for draft in (False, True):
        with PackEnv(track=plan["track"], racers=2, collisions=True, slipstream=draft) as env:
            obs, _ = env.reset(seed=999)
            model = load_adapter(adapter, base, digest, obs["peers"].shape[1:])
            for i, slot, mode in product(range(len(rivals)), (0, 1), ("masked", "visible")):
                row = play(env, model, drivers[i], slot, mode)
                rows.append({"draft": draft, "rival": i, **row})
    report = {
        "schema": "traffic-transfer-v1",
        **plan,
        "rows": rows,
        "summary": summarize(rows, len(rivals)),
    }
    (out / "summary.json").write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
    print(report["summary"])


if __name__ == "__main__":
    tyro.cli(run)
