"""Frozen first drives under a separately registered, geometry-grouped split."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

import tyro
from fold_screen import CANDIDATE, PARENT, REGISTRATION, conflicts
from novel_roads import drive, freeze

from kartsim_gym import KARTSIM_COMMIT, runtime
from kartsim_gym.build import Workspace
from kartsim_gym.manifest import file_sha256

SCREEN = "68acdc26af313585b57f8de8139165c3359db42a0d69eed86d43a746b881898c"
MERGED = {"village_I02", "village_I02_rvs", "village_R10"}


def revise(plan, screen):
    if set(screen["excluded"]) != MERGED:
        raise ValueError("unexpected conflicts")
    assignments = {t: i for i, fold in enumerate(plan["folds"], 1) for t in fold}
    groups = {
        r["id"]: {
            "fold": assignments[r["id"]],
            "proxy": r["proxy"],
            "code": r["code"],
            "reverse": r["reverse"],
        }
        for r in plan["ledger"]
        if r["id"] in assignments
    }
    if not groups.keys() >= MERGED or {r["track"] for r in screen["roads"]} != groups.keys():
        raise ValueError("missing directions")
    for t in MERGED:
        groups[t].update(fold=assignments["village_I02"], proxy="village_I02")
    if conflicts(screen["roads"], {t: v["proxy"] for t, v in groups.items()}, screen["hashes"]):
        raise ValueError("unresolved geometry")
    return groups


def metrics(rows, groups):
    models = ("parent", "candidate")
    cases = {(r["model"], r["track"]): r for r in rows}
    if (
        len(rows) != len(cases)
        or set(cases) != {(m, t) for m in models for t in groups}
        or any(r["status"] != "evaluated" for r in rows)
    ):
        raise ValueError("incomplete grid")
    report = {}
    wins = {}
    for m in models:
        proxies = defaultdict(list)
        strata = defaultdict(list)
        wins[m] = set()
        for t, g in groups.items():
            success = cases[m, t]["outcome"] == "finished"
            if success:
                wins[m].add(t)
            proxies[g["fold"], g["proxy"]].append(success)
            strata["code-" + str(g["code"])].append(success)
            strata["reverse" if g["reverse"] else "forward"].append(success)
        folds = {i: mean(mean(v) for (j, _), v in proxies.items() if j == i) for i in range(1, 6)}
        report[m] = {
            "finishes": len(wins[m]),
            "folds": folds,
            "primary": min(folds.values()),
            "pooled": mean(map(mean, proxies.values())),
            "worst_proxy": min(map(mean, proxies.values())),
            "strata": {k: [sum(v), len(v)] for k, v in strata.items()},
        }
    report["gained"] = sorted(wins["candidate"] - wins["parent"])
    report["lost"] = sorted(wins["parent"] - wins["candidate"])
    return report


def run(registration: Path, screened: Path, init: Path, candidate: Path, out: Path):
    import torch

    from kartsim_gym.baselines import ppo

    if (
        file_sha256(registration) != REGISTRATION
        or file_sha256(screened / "screen.json") != SCREEN
        or file_sha256(init) != PARENT
        or file_sha256(candidate) != CANDIDATE
    ):
        raise ValueError("expected frozen inputs")
    screen = json.loads((screened / "screen.json").read_text())
    if screen["registration"] != file_sha256(screened / "plan.json"):
        raise ValueError("broken screen registration")
    groups = revise(json.loads(registration.read_text()), screen)
    source = runtime.workspace(auto_setup=False, allow_node_download=False)
    ws = Workspace(source.upstream, (screened / "workspace").resolve(), source.node_bin)
    if (
        source.upstream.commit != KARTSIM_COMMIT
        or len(groups) != 59
        or len({v["proxy"] for v in groups.values()}) != 51
    ):
        raise ValueError("pin or split mismatch")
    out.mkdir(parents=True, exist_ok=False)
    digest = freeze(
        out / "plan.json",
        {
            "schema": "fold-drive-v2",
            "pin": KARTSIM_COMMIT,
            "seed": 999,
            "groups": groups,
            "parent": PARENT,
            "candidate": CANDIDATE,
            "screen": SCREEN,
            "primary": "minimum fold mean over proxy means",
        },
    )
    torch.set_num_threads(1)
    model = ppo.Policy()
    model.load_state_dict(torch.load(candidate, weights_only=True, map_location="cpu"))
    policies = {
        "parent": ppo.load(init)[0].eval().as_policy(True),
        "candidate": model.eval().as_policy(True),
    }
    roads = [{**r, "status": "eligible"} for r in screen["roads"]]
    rows = drive(ws, roads, policies, out)
    freeze(out / "rows.json", rows)
    report = metrics(rows, groups)
    freeze(out / "summary.json", {"plan_sha256": digest, "metrics": report})
    print(report)


if __name__ == "__main__":
    tyro.cli(run)
