"""Audit R24 fleets, score frozen actors on unseen kart profiles and replay finishes."""

from __future__ import annotations

import hashlib
import io
import json
from dataclasses import asdict
from itertools import product
from pathlib import Path

import torch
import tyro
from fresh_score import panel, policy
from ground_loss import ROOT, RUNS
from kart_diversity import (
    ARMS,
    GATE,
    HELD,
    PANEL,
    PARENT,
    ROUNDS,
    SEEDS,
    SLOTS,
    STEPS,
    TRACKS,
    WORKERS,
    config,
    profile_hashes,
    verify_workers,
)
from novel_roads import freeze
from recovery_rescues import PROFILES, build, check_counter
from rescue_free import verified
from road_vote import cpu_seconds

from kartsim_gym import KARTSIM_COMMIT, EnvConfig, evaluate
from kartsim_gym.manifest import file_sha256

KARTS = (0, *HELD)
LIMIT = 600


def directions(groups):
    chosen = []
    seen = set()
    for fold, code in product(range(1, 6), ("2", "3", "4")):
        options = [
            t
            for t, g in groups.items()
            if g["fold"] == fold and g["code"] == code and g["proxy"] not in seen
        ]
        if not options:
            raise ValueError("missing evaluation stratum")
        track = min(options, key=lambda t: hashlib.sha256(("r24:" + t).encode()).hexdigest())
        seen.add(groups[track]["proxy"])
        chosen.append(track)
    if tuple(chosen) != PANEL or set(chosen).intersection(TRACKS):
        raise ValueError("changed development panel")
    return chosen


def check_manifest(record, summary, plan, arm):
    seed, rounds = plan["seed"], plan["rounds"]
    args = record["command"]["args"]
    expected = asdict(config(Path("."), Path("init.pt"), seed, rounds, arm))
    for k in ("out", "init"):
        expected.pop(k)
    amount = 2 * SLOTS * STEPS * rounds
    if (
        record["kind"] != "train-ppo"
        or not args["init"]
        or record["init_sha256"] != plan["init"]
        or record["kartsim"]["checkout_commit"] != KARTSIM_COMMIT
        or record["kartsim"]["pinned_commit"] != KARTSIM_COMMIT
        or {k: v for k, v in args.items() if k not in ("init", "out")}
        != json.loads(json.dumps(expected))
        or record["seeds"]
        != {"torch": seed, "numpy": seed, "stage_resets": [seed * 1000], "eval": 999}
        or record["transfer_controls"]
        != {"warmup_per_env": 150, "snapshot_interval": 8, "seed": seed}
        or record["results"] != summary
        or summary["rounds"] != rounds
        or summary["worker_tracks"] != list(TRACKS * 2)
        or summary["decisions"] != len(TRACKS) * amount
        or summary["decisions_by_track"] != dict.fromkeys(TRACKS, amount)
        or [(t["id"], t["track_1s_sha256"]) for t in record["training_tracks"]]
        != list(plan["tracks"].items())
        or [(e["mode"], e["engines"], len(e["processes"])) for e in record["envs"]]
        != [("train", ["js"], WORKERS), ("eval", ["js"], 1)]
    ):
        raise ValueError("unexpected training budget or settings")
    for i, proc in enumerate(record["envs"][0]["processes"]):
        kart = ARMS[arm][i // len(TRACKS)]
        if (
            proc["seed"] != seed * 100000 + i
            or proc["track"] != TRACKS[i % len(TRACKS)]
            or proc["num_envs"] != SLOTS
            or proc["engine"] != "js"
            or int(proc["argv"][13]) != kart
            or proc.get("kart", kart) != kart
        ):
            raise ValueError("wrong worker assignment")


def validate_registration(plan, pair, hashes, profiles, *, smoke=False):
    seed = plan["seed"]
    if (
        seed not in SEEDS
        or plan["smoke"] is not smoke
        or plan["rounds"] != (1 if smoke else ROUNDS)
        or plan["pin"] != KARTSIM_COMMIT
        or plan["parent"] != PARENT
        or plan["gate"] != GATE
        or plan["tracks"] != hashes
        or tuple(plan["tracks"]) != TRACKS
        or tuple(plan["panel"]) != PANEL
        or plan["profiles"] != {str(k): profiles[str(k)] for k in ARMS["mixed"]}
        or plan["arms"] != {a: list(v) for a, v in ARMS.items()}
        or tuple(plan["held"]) != HELD
        or plan["observer"] != file_sha256(ROOT / "src/kartsim_gym/_js/kartsim-gym-kart-check.ts")
        or set(pair["arms"]) != set(ARMS)
    ):
        raise ValueError("unexpected kart study registration")
    for arm, fleet in ARMS.items():
        expected = {str(k): fleet.count(k) * len(TRACKS) for k in set(fleet)}
        if pair["arms"][arm]["workers"] != expected:
            raise ValueError("unexpected observed worker counts")
    return seed


def audit(study, hashes, profiles, *, smoke=False):
    pair = json.loads((study / "pair.json").read_bytes())
    plan = json.loads(verified(study / "plan.json", pair["plan_sha256"]))
    seed = validate_registration(plan, pair, hashes, profiles, smoke=smoke)
    actors = {}
    for arm, report in pair["arms"].items():
        root = study / arm
        files = report["files"]
        logs = json.loads(verified(root / "fleet.json", files["fleet.json"]))
        if {str(k): n for k, n in verify_workers(logs, arm, seed).items()} != report["workers"]:
            raise ValueError("different observed fleet")
        check_manifest(
            json.loads(verified(root / "manifest.json", files["manifest.json"])),
            json.loads(verified(root / "summary.json", files["summary.json"])),
            plan,
            arm,
        )
        actors[arm] = verified(root / "actor.pt", files["actor.pt"])
    return plan, pair, actors


def summarize(rows):
    grid = {(r["kart"], r["arm"], r["track"]): r for r in rows}
    if len(rows) != len(grid) or set(grid) != set(product(KARTS, ARMS, PANEL)):
        raise ValueError("incomplete or duplicate kart grid")
    if any(
        type(r["rescues"]) is not int
        or r["rescues"] < 0
        or (r["outcome"] == "finished" and not r.get("tape_sha256"))
        for r in rows
    ):
        raise ValueError("missing rescue measurement or verified tape")
    cells = {}
    for kart in KARTS:
        cell = {}
        wins = {}
        for arm in ARMS:
            group = [grid[kart, arm, t] for t in PANEL]
            finished = [r for r in group if r["outcome"] == "finished"]
            wins[arm] = {r["track"] for r in finished if not r["rescues"]}
            cell[arm] = {
                "standard": len(finished),
                "strict": len(wins[arm]),
                "rescues": sum(r["rescues"] for r in group),
            }
        cell["gained"] = sorted(wins["mixed"] - wins["practice"])
        cell["lost"] = sorted(wins["practice"] - wins["mixed"])
        cells[kart] = cell
    delta = {k: len(v["gained"]) - len(v["lost"]) for k, v in cells.items()}
    passed = (
        min(delta.values()) >= 0
        and sum(delta[k] for k in HELD) > 0
        and cells[0]["mixed"]["standard"] >= cells[0]["practice"]["standard"]
    )
    return {"cells": cells, "pass": passed}


def baseline_counts(rows):
    if len(rows) != len(PANEL) * len(KARTS) or {
        (r["kart"], r["track"], r["arm"]) for r in rows
    } != set(product(KARTS, PANEL, ("baseline",))):
        raise ValueError("incomplete baseline")
    cells = {}
    for kart in KARTS:
        group = [r for r in rows if r["kart"] == kart]
        finishes = [r for r in group if r["outcome"] == "finished"]
        if any(not r.get("tape_sha256") for r in finishes) or any(
            type(r["rescues"]) is not int or r["rescues"] < 0 for r in group
        ):
            raise ValueError("unverified baseline")
        cells[kart] = {
            "standard": len(finishes),
            "strict": sum(r["rescues"] == 0 for r in finishes),
            "rescues": sum(r["rescues"] for r in group),
        }
    return {"baseline": cells}


def parent_changes(baseline_rows, rows):
    """Supplementary, paired against one parent, never three extra training seeds."""
    baseline_counts(baseline_rows)
    summarize(rows)

    def wins(records, kart, arm):
        return {
            r["track"]
            for r in records
            if r["kart"] == kart
            and r["arm"] == arm
            and r["outcome"] == "finished"
            and r["rescues"] == 0
        }

    changes = {}
    for kart in KARTS:
        before = wins(baseline_rows, kart, "baseline")
        changes[kart] = {}
        for arm in ARMS:
            after = wins(rows, kart, arm)
            changes[kart][arm] = {
                "retained": sorted(before & after),
                "gained": sorted(after - before),
                "lost": sorted(before - after),
            }
    return changes


def run(
    study: Path,
    out: Path,
    aggregate: bool = False,
    baseline: bool = False,
    parent_scores: Path | None = None,
):
    """Pass the frozen actor as study with --baseline, never as a training pair."""
    if parent_scores is not None and not aggregate:
        raise ValueError("parent scores require aggregate mode")
    if aggregate and baseline:
        raise ValueError("baseline cannot enter the paired aggregate")
    torch.set_num_threads(1)
    roads, groups, inventory, hashes = panel(RUNS / "fold-screen-a", RUNS / "fold-drive-a")
    directions(groups)
    tracks = {r["track"]: r["track_sha256"] for r in inventory if r["track"] in PANEL}
    profiles = profile_hashes(roads, (*ARMS["mixed"], *HELD))
    if (
        evaluate.EVAL_SEED != 999
        or len(tracks) != len(PANEL)
        or file_sha256(roads.client / "kart-profiles.json") != PROFILES
    ):
        raise ValueError("changed evaluation workspace")
    if aggregate:
        return combine(study, out, tracks, profiles, hashes, parent_scores)
    if baseline:
        actors = {"baseline": verified(study, PARENT)}
        plan = {"seed": 143, "parent": PARENT, "baseline": True}
        pair = None
    else:
        plan, pair, actors = audit(study, hashes, profiles)
    out = out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    ws = build(out, tracks, roads=roads)
    registration = freeze(
        out / "plan.json",
        {
            "training": plan,
            "pair": pair,
            "profiles": profiles,
            "tracks": tracks,
            "eval_seed": 999,
            "gate": GATE,
            "cpu_limit": LIMIT,
        },
    )
    drivers = {arm: policy(io.BytesIO(data)) for arm, data in actors.items()}
    rows = []
    for kart, arm, t in product(KARTS, drivers, PANEL):
        if cpu_seconds() >= LIMIT - 20:
            raise RuntimeError("insufficient scoring budget")
        cfg = EnvConfig(kart=kart)
        race = evaluate.race(drivers[arm], ws, t, cfg, engine="js")
        records = (ws.client / "counts.jsonl").read_text().splitlines()
        if len(records) != len(rows) + 1:
            raise ValueError("incomplete counter stream")
        events = check_counter(json.loads(records[-1]), kart, race.decisions)
        row = {
            "track": t,
            "arm": arm,
            "kart": kart,
            "outcome": race.outcome,
            "seconds": race.seconds,
            "progress_m": race.progress,
            "steps": race.decisions,
            "rescues": len(events),
        }
        if race.finished:
            path = out / f"{kart}-{arm}-{t}.json"
            evaluate.save_actions(race, path, track=t, config=cfg)
            replay = evaluate.replay(path, roads)
            if (race.actions, race.outcome, race.progress, race.seconds) != (
                replay.actions,
                replay.outcome,
                replay.progress,
                replay.seconds,
            ):
                raise ValueError("stock replay mismatch")
            row["tape_sha256"] = file_sha256(path)
        rows.append(row)
    result = baseline_counts(rows) if baseline else summarize(rows)
    if cpu_seconds() >= LIMIT:
        raise RuntimeError("budget exceeded")
    freeze(
        out / "summary.json",
        {
            "seed": plan["seed"],
            "plan_sha256": registration,
            "rows": rows,
            **result,
            "cpu_s": cpu_seconds(),
        },
    )
    print(plan["seed"], result, cpu_seconds())


def verify_finish(folder, row):
    path = folder / "{kart}-{arm}-{track}.json".format(**row)
    tape = json.loads(verified(path, row["tape_sha256"]))
    commands = tape["actions"]
    config = EnvConfig(kart=row["kart"])
    if (
        tape["format"] != "kartsim-gym-actions-v1"
        or tape["track"] != row["track"]
        or tape["config"] != json.loads(json.dumps(asdict(config)))
        or tape["repeat"] != config.repeat
        or tape["outcome"] != "finished"
        or tape["seconds"] != row["seconds"]
        or not isinstance(commands, list)
        or not commands
        or len(commands) != row["steps"]
        or any(type(a) is not int or not 0 <= a < 96 for a in commands)
    ):
        raise ValueError("wrong tape")


def verify_records(folder, rows):
    logs = (folder / "workspace/webclone/KartSim-src/client/counts.jsonl").read_text().splitlines()
    for row, line in zip(rows, logs, strict=True):
        if len(check_counter(json.loads(line), row["kart"], row["steps"])) != row["rescues"]:
            raise ValueError("counter mismatch")
        if row["outcome"] == "finished":
            verify_finish(folder, row)


def combine(study, out, tracks, profiles, hashes, parent_scores=None):
    reference = None
    if parent_scores is not None:
        reference = json.loads((parent_scores / "summary.json").read_bytes())
        plan = json.loads(verified(parent_scores / "plan.json", reference["plan_sha256"]))
        if (
            plan["training"] != {"seed": 143, "parent": PARENT, "baseline": True}
            or reference["seed"] != 143
            or plan["pair"] is not None
            or plan["tracks"] != tracks
            or plan["profiles"] != profiles
            or plan["eval_seed"] != 999
            or reference["baseline"]
            != json.loads(json.dumps(baseline_counts(reference["rows"])["baseline"]))
        ):
            raise ValueError("wrong parent panel")
        verify_records(parent_scores, reference["rows"])
    versions = set()
    pairs = []
    seen = set()
    for seed in SEEDS:
        folder = study / f"seed-{seed}"
        path = folder / "summary.json"
        data = json.loads(path.read_bytes())
        plan = json.loads(verified(folder / "plan.json", data["plan_sha256"]))
        training = plan["training"]
        validate_registration(training, plan["pair"], hashes, profiles)
        if (
            data["seed"] != seed
            or training["seed"] != seed
            or training["smoke"]
            or training["rounds"] != ROUNDS
            or training["parent"] != PARENT
            or plan["gate"] != GATE
            or plan["eval_seed"] != 999
            or plan["tracks"] != tracks
            or plan["profiles"] != profiles
        ):
            raise ValueError("mismatched seed or protocol")
        versions.add((training["normalized_worker"], training["observer"], training["stock"]))
        for arm in ARMS:
            actor = plan["pair"]["arms"][arm]["files"]["actor.pt"]
            if actor in seen:
                raise ValueError("reused actor")
            seen.add(actor)
        result = summarize(data["rows"])
        if any(json.loads(json.dumps(v)) != data[k] for k, v in result.items()):
            raise ValueError("score mismatch")
        verify_records(folder, data["rows"])
        entry = {"seed": seed, "source": file_sha256(path), **result}
        if reference is not None:
            entry["vs_parent"] = parent_changes(reference["rows"], data["rows"])
        pairs.append(entry)
    if len(versions) != 1:
        raise ValueError("mixed workers")
    out.mkdir(parents=True, exist_ok=False)
    report = {"pairs": pairs, "pass": all(p["pass"] for p in pairs)}
    if reference is not None:
        report["baseline"] = reference["baseline"]
        report["baseline_sha256"] = file_sha256(parent_scores / "summary.json")
    freeze(out / "summary.json", report)
    print("passing seeds", [p["seed"] for p in pairs if p["pass"]])


if __name__ == "__main__":
    tyro.cli(run)
