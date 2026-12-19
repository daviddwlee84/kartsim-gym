"""Register unseen layouts *within development themes*. Not the final sealed test."""

from __future__ import annotations

import json
import re
import subprocess
from hashlib import sha256
from pathlib import Path

import tyro
from novel_roads import MAX_SIMILARITY, drive, freeze, screen
from road_scout import isolated
from support_audit import MAPS, MEMBERSHIP, admission, registry

from kartsim_gym import KARTSIM_COMMIT, evaluate, runtime
from kartsim_gym.build import Workspace
from kartsim_gym.manifest import file_sha256

LEVELS = (2, 3, 4, 5)


def choose(rows, development, history):
    """Fixed salt and rank. Never replace a road rejected by the later geometry gate."""
    used = {t.casefold().removesuffix("_rvs") for t in history}
    pool = {level: [] for level in LEVELS}
    for item in rows:
        t = item["track"]
        if t not in development or not re.fullmatch(r"[a-z]+_R[0-9]+", t) or t.casefold() in used:
            continue
        level = item.get("difficulty")
        if level in pool and admission(item, False) == "catalog_trainable":
            pool[level].append(t)
    plan = []
    for level, options in pool.items():
        if len(set(options)) != len(options) or len(options) < 3:
            raise ValueError("insufficient or duplicate development layouts")
        ranked = sorted(options, key=lambda t: sha256(("layout-panel-v1:" + t).encode()).digest())
        plan.extend((t, level) for t in ranked[:3])
    return plan


def panel(upstream, history):
    def read(key):
        raw = subprocess.check_output(
            ["git", "--no-lazy-fetch", "-C", str(upstream), "show", f"{KARTSIM_COMMIT}:{key}"]
        )
        return json.loads(raw)

    directory = read(registry.CATALOG + "track-directory.json")["tracks"]
    accepted = read(registry.CATALOG + "tracks.json")["tracks"]
    split = registry.inventory(directory, accepted, folds=2, include_development_ids=True)
    if split["speed"]["reserved"]["membership_sha256"] != MEMBERSHIP:
        raise ValueError("reserved pool changed")
    development = {t for fold in split["development_validation_ids"] for t in fold}
    return choose(read(MAPS), development, history)


def register(init, studies, parent, history):
    if file_sha256(init) != parent:
        raise ValueError("unexpected parent")
    paths = {"parent": init}
    hashes = {"parent": parent}
    for directory in studies:
        plan = json.loads((directory / "plan.json").read_text())
        scores = json.loads((directory / "summary.json").read_text())
        if (
            plan["schema"] != "road-start-study-v1"
            or plan["pin"] != KARTSIM_COMMIT
            or plan["parent"] != parent
            or plan["rounds"] != 128
            or tuple(plan["source"] + plan["added"] + plan["development"]) != history
        ):
            raise ValueError("wrong start-study lineage")
        for arm in ("default", "official75"):
            name = f"{arm}-{plan['seed']}"
            path = directory / arm / "last.pt"
            digest = file_sha256(path)
            if name in paths or not digest or digest != scores[arm]["sha256"]:
                raise ValueError("duplicate seed or altered checkpoint")
            paths[name] = path
            hashes[name] = digest
    if set(paths) != {
        "parent",
        *(f"{arm}-{seed}" for arm in ("default", "official75") for seed in (61, 62, 63)),
    }:
        raise ValueError("need all three paired seeds")
    return paths, hashes


def run(init: Path, studies: tuple[Path, ...], previous: Path, packs: Path, out: Path):
    """Use only trusted local checkpoints and the prepared second-scout workspace."""
    import torch
    from road_diversity import ADDED, BASE, DEV, PARENT

    from kartsim_gym.baselines import ppo

    source = runtime.workspace(auto_setup=False, allow_node_download=False)
    if source.upstream.commit != KARTSIM_COMMIT:
        raise ValueError("simulator pin mismatch")
    history = BASE + ADDED + DEV
    chosen = panel(source.upstream.root, history)
    paths, hashes = register(init, studies, PARENT, history)
    out.mkdir(parents=True, exist_ok=False)
    plan = {
        "schema": "first-visits-v1",
        "split": "development",
        "pin": KARTSIM_COMMIT,
        "layouts": chosen,
        "prior": history,
        "policy_sha256": hashes,
        "engine": "js",
        "seed": evaluate.EVAL_SEED,
        "exclude_similarity_at_least": MAX_SIMILARITY,
        "reserved_sha256": MEMBERSHIP,
    }
    registered = freeze(out / "plan.json", plan)
    prior = Workspace(source.upstream, previous.resolve(), source.node_bin)
    ws = isolated(source, packs, out)
    checked = screen(ws, prior, history=history, candidates=[t for t, _ in chosen])
    screened = freeze(out / "screen.json", {"plan_sha256": registered, **checked})
    if hashes != {name: file_sha256(p) for name, p in paths.items()}:
        raise ValueError("checkpoint changed during preparation")
    torch.set_num_threads(1)
    policies = {name: ppo.load(p)[0].eval().as_policy(True) for name, p in paths.items()}
    rows = drive(ws, checked["roads"], policies, out)
    freeze(out / "summary.json", {"screen_sha256": screened, "rows": rows})


if __name__ == "__main__":
    tyro.cli(run)
