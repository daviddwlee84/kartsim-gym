"""Reassemble and validate matched training seeds across three scratch studies."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import tyro
from fold_drive import metrics
from fresh_driver import SCHEDULES
from fresh_score import ARMS, PLAN, SCREEN, SERVER, SOURCES, audit, panel, policy
from novel_roads import drive, freeze
from road_diversity import DEV

from kartsim_gym import KARTSIM_COMMIT
from kartsim_gym.manifest import file_sha256


def read(path):
    return json.loads(path.read_text())


def verify_settings(manifest, seed):
    args = manifest["command"]["args"]
    expected = {
        "lr": 0.0003,
        "hidden": 256,
        "chain": "race",
        "rounds": 128,
        "num_workers": 8,
        "envs_per_worker": 20,
        "rollout": 256,
        "max_kl": 0.0,
        "home_weight": 1,
        "seed": seed,
    }
    if any(args.get(k) != v for k, v in expected.items()) or manifest.get("transfer_controls") != {
        "warmup_per_env": 150,
        "snapshot_interval": 8,
        "seed": seed,
    }:
        raise ValueError("nonmatching schedule or warm-up")


def matched(grid, groups):
    if set(grid) != {(s, k) for s in (141, 142, 143) for k in ARMS}:
        raise ValueError("expected all six actors by training seed")
    reports = {}
    for seed in (141, 142, 143):
        rows = [r for k in ARMS for r in grid[seed, k]]
        reports[seed] = metrics(rows, groups)
    passed = all(
        v["candidate"]["finishes"] > v["parent"]["finishes"]
        and v["candidate"]["primary"] > v["parent"]["primary"]
        for v in reports.values()
    )
    return {
        "seeds": reports,
        "pass": passed,
        "direction_totals": {k: sum(v[k]["finishes"] for v in reports.values()) for k in ARMS},
    }


def run(
    studies: tuple[Path, Path, Path],
    scores: tuple[Path, Path, Path],
    screened: Path,
    baseline: Path,
    out: Path,
    legacy: bool = False,
):
    ws, groups, _, hashes = panel(screened, baseline)
    grid = {}
    manifests = []
    actors = set()
    paths = {}
    for schedule, study, score in zip(SCHEDULES, studies, scores, strict=True):
        digest = audit(study, hashes, schedule)
        plan = read(score / "plan.json")
        report = read(score / "summary.json")
        rows = read(score / "rows.json")
        if (
            plan["schema"] != "fresh-score-v1"
            or plan["arms"] != ARMS
            or plan.get("schedule", "original") != schedule
            or plan.get("mirror", False)
            or plan["server"] != SERVER
            or plan["fold_plan"] != PLAN
            or plan["screen"] != SCREEN
            or plan["pin"] != KARTSIM_COMMIT
            or plan["engine"] != "js"
            or plan["kart"] != 0
            or plan["seed"] != 999
            or plan["study_plan"] != file_sha256(study / "plan.json")
            or plan["checkpoints"] != digest
            or report["plan_sha256"] != file_sha256(score / "plan.json")
            or report["rows_sha256"] != file_sha256(score / "rows.json")
        ):
            raise ValueError("changed scoring protocol")
        if Counter(r["model"] for r in rows) != dict.fromkeys(ARMS, 59) or Counter(
            r["model"] for r in report["home"]
        ) != dict.fromkeys(ARMS, 1):
            raise ValueError("unexpected counts")
        for r in rows + report["home"]:
            if r["outcome"] == "finished":
                path = score / (r["track"] + "-" + r["model"] + ".json")
                if not path.is_file() or r["verified_actions_sha256"] != file_sha256(path):
                    raise ValueError("invalid replay")
        for key, name in ARMS.items():
            seed = SCHEDULES[schedule][name]
            manifest = read(study / name / "manifest.json")
            verify_settings(manifest, seed)
            args = manifest["command"]["args"]
            if (
                args["init"] is not None
                or manifest.get("init_sha256") is not None
                or args["seed"] != seed
                or [args["track"], *args["extra_tracks"]] != SOURCES[name]
                or args["engine"] != "native"
                or "delayed_training" in manifest
                or "sticky_training" in manifest
            ):
                raise ValueError("source, seed or initialization mismatch")
            manifests.append(
                {k: v for k, v in args.items() if k not in ("out", "seed", "extra_tracks")}
            )
            actors.add(digest[name]["actor_sha256"])
            paths[f"{name}-{seed}"] = study / name / "actor.pt"
            grid[seed, key] = [r for r in rows if r["model"] == key]
    if len(actors) != 6 or any(v != manifests[0] for v in manifests):
        raise ValueError("duplicate weights or inconsistent training settings")
    report = matched(grid, groups)
    out.mkdir(parents=True, exist_ok=False)
    freeze(
        out / "summary.json",
        {"scores": [file_sha256(p / "summary.json") for p in scores], **report},
    )
    if legacy:
        import torch

        torch.set_num_threads(1)
        history = read(screened / "screen.json")["hashes"]
        roads = [{"track": t, "track_sha256": history[t], "status": "eligible"} for t in DEV]
        freeze(
            out / "legacy-plan.json",
            {
                "tracks": DEV,
                "models": {k: file_sha256(p) for k, p in paths.items()},
                "pin": KARTSIM_COMMIT,
                "seed": 999,
            },
        )
        rows = drive(ws, roads, {k: policy(p) for k, p in paths.items()}, out)
        if len(rows) != 30 or any(x["status"] != "evaluated" for x in rows):
            raise ValueError("incomplete legacy test")
        freeze(out / "legacy.json", rows)
    for seed, r in report["seeds"].items():
        print(
            seed,
            [(r[k]["finishes"], r[k]["primary"], r[k]["pooled"]) for k in ARMS],
            len(r["gained"]),
            len(r["lost"]),
        )
    print(report["direction_totals"], report["pass"])


if __name__ == "__main__":
    tyro.cli(run)
