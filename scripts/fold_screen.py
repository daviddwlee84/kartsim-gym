"""Geometry and JS startup checks only. Never load weights or run a policy."""

from __future__ import annotations

import json
from pathlib import Path

import tyro
from novel_roads import MAX_SIMILARITY, freeze, screen
from road_clusters import load_panel
from road_scout import isolated

from kartsim_gym import KARTSIM_COMMIT, EnvConfig, evaluate, runtime
from kartsim_gym.backend import BackendError, KRL1Process
from kartsim_gym.build import Workspace
from kartsim_gym.manifest import file_sha256

REGISTRATION = "9d6a31e1e5ca2da4e98b9b45b93e52fc295c298852030bdb5be542bcf6bd753c"
PARENT = "36b5a5e11e9814f1c701bd58d2167f92fe802080635f3359d42aafb6ea00baa7"
CANDIDATE = "19361c83f6e5818309ec6e09fdbff649ebf4707d272cb71432f9fb736e5c344a"


def conflicts(rows, groups, hashes):
    rejected = set()
    for row in rows:
        track = row["track"]
        key = groups[track]
        if row["status"] == "setup_failed" or not row["startup"]:
            rejected.add(key)
        for prior, similarity in row.get("similarity", {}).items():
            if groups.get(prior) == key:
                continue
            if similarity >= MAX_SIMILARITY or hashes[prior] == hashes[track]:
                rejected.add(key)
                if prior in groups:
                    rejected.add(groups[prior])
    return sorted(rejected)


def run(registration: Path, visits: Path, packs: Path, init: Path, candidate: Path, out: Path):
    if (
        file_sha256(registration) != REGISTRATION
        or file_sha256(init) != PARENT
        or file_sha256(candidate) != CANDIDATE
    ):
        raise ValueError("unregistered panel or policy")
    plan = json.loads(registration.read_text())
    source = runtime.workspace(auto_setup=False, allow_node_download=False)
    if plan["pin"] != KARTSIM_COMMIT or source.upstream.commit != KARTSIM_COMMIT:
        raise ValueError("wrong pin")
    load_panel(visits)
    old = json.loads((visits / "screen.json").read_text())["hashes"]
    prior = Workspace(source.upstream, (visits / "workspace").resolve(), source.node_bin)
    if any(file_sha256(prior.track_file(t)) != h for t, h in old.items()):
        raise ValueError("prior geometry mismatch")
    tracks = [t for fold in plan["folds"] for t in fold]
    groups = {r["id"]: r["proxy"] for r in plan["ledger"] if r["id"] in tracks}
    if len(set(tracks)) != 59 or set(old) & set(tracks) or len(set(groups.values())) != 52:
        raise ValueError("unexpected development panel")
    out.mkdir(parents=True, exist_ok=False)
    digest = freeze(
        out / "plan.json",
        {
            "parent": PARENT,
            "candidate": CANDIDATE,
            "registration": REGISTRATION,
            "pin": KARTSIM_COMMIT,
            "history": old,
            "folds": plan["folds"],
            "threshold": MAX_SIMILARITY,
        },
    )
    ws = isolated(source, packs, out)
    results = screen(ws, prior, history=tuple(old), candidates=tracks)
    if any(results["hashes"][k] != v for k, v in old.items()):
        raise RuntimeError("prior inputs changed")
    for row in results["roads"]:
        row["startup"] = False
        if row["status"] == "setup_failed":
            continue
        try:
            with KRL1Process(
                ws, row["track"], 1, evaluate.EVAL_SEED, EnvConfig(), mode="eval", engine="js"
            ) as proc:
                row["startup"] = proc.reset().shape == (1, 82)
        except BackendError:
            row["error"] = "BackendError"
    rejected = conflicts(results["roads"], groups, results["hashes"])
    blocked = [track for track in tracks if groups[track] in rejected]
    digest = freeze(out / "screen.json", {"registration": digest, **results, "excluded": blocked})
    print(
        "screen",
        digest,
        "rejected proxies",
        len(rejected),
        "directions",
        len(blocked),
        "startup",
        sum(r["startup"] for r in results["roads"]),
    )


if __name__ == "__main__":
    tyro.cli(run)
