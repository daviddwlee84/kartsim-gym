"""Score two paired PPO screens on one prepared, frozen JS workspace."""

from __future__ import annotations

import json
from pathlib import Path

import tyro
from road_clusters import load_panel
from road_updates import EXTRA, delta

from kartsim_gym import KARTSIM_COMMIT, runtime
from kartsim_gym.build import Workspace
from kartsim_gym.manifest import file_sha256

ARMS = {"control": [1e-4, 0.01], "slow": [3e-5, 0.01], "quiet": [1e-4, 0.002]}


def audit(study, seed, expected):
    plan = json.loads((study / "plan.json").read_text())
    report = json.loads((study / "summary.json").read_text())
    if plan != {**expected, "seed": seed} or set(report) != set(expected.get("arms", ARMS)):
        raise ValueError("plan mismatch or missing arm")
    paths = {}
    for name, row in report.items():
        folder = study / name
        training = json.loads((folder / "summary.json").read_text())
        path = folder / "actor.pt"
        if (
            not path.is_file()
            or not (folder / "last.pt").is_file()
            or file_sha256(path) != row["actor_sha256"]
            or file_sha256(folder / "last.pt") != row["sha256"]
            or row["decisions"] != 524288
            or training["decisions_by_track"] != dict.fromkeys(plan["training"], 32768)
        ):
            raise ValueError("invalid checkpoint or training budget")
        if expected.get("schema") == "road-anchor-v1" and row["kl_updates"] != (
            512 if name == "anchor" else 0
        ):
            raise ValueError("invalid KL updates")
        paths[f"{name}-{seed}"] = path
    return paths


def score(init: Path, studies: tuple[Path, ...], visits: Path, out: Path, anchor: bool = False):
    import torch
    from novel_roads import drive, freeze
    from road_diversity import ADDED, BASE, DEV, PARENT

    from kartsim_gym.baselines import ppo

    torch.set_num_threads(1)
    source = runtime.workspace(auto_setup=False, allow_node_download=False)
    ws = Workspace(source.upstream, (visits / "workspace").resolve(), source.node_bin)
    if source.upstream.commit != KARTSIM_COMMIT or file_sha256(init) != PARENT:
        raise ValueError("wrong parent or pin")
    reference = {r["track"]: r for r in load_panel(visits) if r["model"] == "parent"}
    screen = json.loads((visits / "screen.json").read_text())
    hashes = {t: file_sha256(ws.track_file(t)) for t in BASE + ADDED + DEV + EXTRA}
    if set(reference) != set(EXTRA) or any(
        not h or screen["hashes"][t] != h for t, h in hashes.items()
    ):
        raise ValueError("expected original panel")
    expected = {
        "schema": "road-updates-v1",
        "parent": PARENT,
        "pin": KARTSIM_COMMIT,
        "rounds": 64,
        "hashes": {t: hashes[t] for t in BASE + ADDED + DEV},
        "training": list(BASE + ADDED),
        "development": list(DEV + EXTRA),
        "arms": ARMS,
    }
    seeds = (91, 92)
    if anchor:
        from anchor_study import BATCH, DEMOS, WEIGHT

        seeds = (101, 102, 103)
        expected.update(
            schema="road-anchor-v1",
            hashes={t: hashes[t] for t in BASE + ADDED},
            arms={"control": 0.0, "anchor": WEIGHT},
            batch=BATCH,
            demos=list(DEMOS),
        )
        donors = [json.loads((folder / "donors.json").read_text()) for folder in studies]
        if (
            not donors
            or any(d != donors[0] for d in donors)
            or set(donors[0]["races"]) != set(DEMOS)
        ):
            raise ValueError("inconsistent demonstrations")
    paths = {}
    for folder, seed in zip(studies, seeds, strict=True):
        paths.update(audit(folder, seed, expected))
    out.mkdir(parents=True, exist_ok=False)
    freeze(
        out / "plan.json",
        {
            "training": expected,
            "actors": {k: file_sha256(v) for k, v in paths.items()},
            "engine": "js",
            "hashes": hashes,
        },
    )
    policies = {"parent": ppo.load(init)[0].eval().as_policy(True)}
    for name, path in paths.items():
        policy = ppo.Policy()
        policy.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        if not all(torch.isfinite(t).all() for t in policy.state_dict().values()):
            raise ValueError("nonfinite tensor")
        policies[name] = policy.eval().as_policy(True)
    roads = [
        {"track": t, "status": "eligible", "track_sha256": hashes[t]}
        for t in (*EXTRA, *DEV, BASE[0], *ADDED)
    ]
    rows = drive(ws, roads, policies, out)
    if any(x["status"] != "evaluated" for x in rows):
        raise RuntimeError("incomplete run")
    table = {k: {r["track"]: r for r in rows if r["model"] == k} for k in policies}
    parent = table["parent"]
    if any(parent[t] != ref for t, ref in reference.items()):
        raise ValueError("parent replay mismatch")
    metrics = {
        k: {
            "dev": delta(parent, v, DEV + EXTRA),
            "added": delta(parent, v, ADDED),
            "home": v[BASE[0]]["seconds"],
        }
        for k, v in table.items()
    }
    freeze(out / "summary.json", {"rows": rows, "metrics": metrics})
    print(metrics)


if __name__ == "__main__":
    tyro.cli(score)
