"""Controlled one-factor screens for forgetting on an expanded development panel."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import tyro

# The 11 admitted first-visit roads are now development data, not fresh holdouts.
EXTRA = (
    "china_R06",
    "village_R06",
    "village_R05",
    "ice_R04",
    "china_R05",
    "wkc_R05",
    "wkc_R02",
    "mine_R04",
    "moonhill_R02",
    "village_R13",
    "mine_R03",
)


def variants(control):
    if control.lr != 1e-4 or control.entropy != 0.01:
        raise ValueError("control defaults changed")
    return {
        name: replace(control, out=control.out.parent / name, **changes)
        for name, changes in {
            "control": {},
            "slow": {"lr": 3e-5},
            "quiet": {"entropy": 0.002},
        }.items()
    }


def delta(parent, child, panel):
    def solved(races):
        if any(
            (races[t]["outcome"] == "finished") != (races[t]["seconds"] is not None) for t in panel
        ):
            raise ValueError("inconsistent finish")
        return {t for t in panel if races[t]["outcome"] == "finished"}

    old, new = solved(parent), solved(child)
    return {"finished": len(new), "gained": sorted(new - old), "lost": sorted(old - new)}


def run(init: Path, out: Path, seed: int, rounds: int = 64):
    import torch
    from road_diversity import ADDED, BASE, DEV, PARENT, plan

    from kartsim_gym import KARTSIM_COMMIT, runtime
    from kartsim_gym.baselines import ppo
    from kartsim_gym.manifest import file_sha256

    arms = variants(plan(init, out, seed, rounds, True)["default"])
    tracks = BASE + ADDED + DEV + EXTRA
    if len(set(tracks)) != 32 or file_sha256(init) != PARENT:
        raise ValueError("unexpected split or parent")
    ws = runtime.workspace(BASE + ADDED + DEV, auto_setup=False, allow_node_download=False)
    hashes = {t: file_sha256(ws.track_file(t)) for t in BASE + ADDED + DEV}
    if (
        ws.upstream.commit != KARTSIM_COMMIT
        or None in hashes.values()
        or len(set(hashes.values())) != 21
    ):
        raise ValueError("check pin and road inputs")
    out.mkdir(parents=True, exist_ok=False)
    protocol = {
        "schema": "road-updates-v1",
        "seed": seed,
        "parent": PARENT,
        "pin": KARTSIM_COMMIT,
        "rounds": rounds,
        "hashes": hashes,
        "training": BASE + ADDED,
        "development": DEV + EXTRA,
        "arms": {k: [a.lr, a.entropy] for k, a in arms.items()},
    }
    (out / "plan.json").write_text(json.dumps(protocol, indent=2) + "\n")

    results = {}
    for name, args in arms.items():
        if file_sha256(init) != PARENT:
            raise RuntimeError("changed parent")
        totals = ppo.train(args, transfer_controls=True)
        if totals["decisions"] != 8192 * rounds or totals["decisions_by_track"] != dict.fromkeys(
            BASE + ADDED, 512 * rounds
        ):
            raise RuntimeError("budget mismatch")
        path = args.out / "last.pt"
        policy = ppo.load(path)[0].eval()
        if not all(torch.isfinite(t).all() for t in policy.state_dict().values()):
            raise ValueError("nonfinite policy")
        compact = args.out / "actor.pt"
        torch.save(policy.state_dict(), compact)
        results[name] = {
            "sha256": file_sha256(path),
            "actor_sha256": file_sha256(compact),
            "decisions": totals["decisions"],
        }
        (out / "summary.json").write_text(json.dumps(results, allow_nan=False, indent=2) + "\n")
        print(name, results[name]["decisions"], flush=True)


if __name__ == "__main__":
    tyro.cli(run)
