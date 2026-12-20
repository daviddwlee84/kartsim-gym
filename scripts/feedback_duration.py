"""Compare 256 and 512 ms holds on the same frozen student-road pairs."""

from __future__ import annotations

import json
import time
from pathlib import Path

import feedback_replication as replication
import torch
import transfer_feedback as pilot
import tyro
from ground_loss import RUNS
from novel_roads import freeze
from pace_grid import checked
from road_vote import cpu_seconds

from kartsim_gym import KARTSIM_COMMIT
from kartsim_gym.manifest import file_sha256

REFERENCE = "748418795161eb604fb188f097c7f0f2141201104b9fe5bcded3052c905aa0e5"
MODELS = (pilot.MODEL, *replication.MODELS)
RELEASE = 416
LIMIT = 750
RULE = (
    "Repeat decision 399 for 400:416, then compare live and time-indexed tails at the donor deadline. "
    "Require at least one live-only strict win with no frozen-only strict win in each seed. "
    "Compare durations separately on the intersection of changed cases. Never count exhaustion as a loss."
)


def contrast(short, long):
    a, b = short["scores"], long["scores"]
    common = set(a["changed"]) & set(b["changed"])

    def restrict(result):
        return {
            k: sorted(common.intersection(result[k])) for k in ("live_only", "frozen_only", "both")
        }

    paired = {key: sorted(common.intersection(a[key], b[key])) for key in ("live", "eventual")}
    return {
        "common": sorted(common),
        "short_only": sorted(set(a["changed"]) - common),
        "long_only": sorted(set(b["changed"]) - common),
        "short": restrict(short),
        "long": restrict(long),
        "retained": paired,
        "lost": {k: sorted((common & set(a[k])) - set(b[k])) for k in paired},
        "gained": {k: sorted((common & set(b[k])) - set(a[k])) for k in paired},
        "censored_short": sorted(common & set(a["exhausted"])),
        "censored_long": sorted(common & set(b["exhausted"])),
    }


def prior_runs(tracks, actors):
    root = RUNS / "feedback-replication-r35"
    summary = json.loads(checked(root / "summary.json", REFERENCE))
    plan = json.loads(checked(root / "plan.json", summary["plan_sha256"]))
    if (
        plan["actors"] != actors
        or plan["tracks"] != tracks
        or plan["pin"] != KARTSIM_COMMIT
        or plan["pilot"] != replication.REFERENCE
        or plan["hold"] != [400, 408]
        or tuple(plan["models"]) != replication.MODELS
        or set(summary["reports"]) != set(replication.MODELS)
    ):
        raise ValueError("different R35 registration")
    runs = {}
    for name in MODELS:
        if name == pilot.MODEL:
            folder, digest, expected = (
                RUNS / "transfer-feedback-r34",
                replication.REFERENCE,
                summary["pilot"],
            )
        else:
            folder, digest, expected = (
                root / name,
                summary["reports"][name],
                summary["replications"][name],
            )
        if replication.verify(folder, digest, name, tracks, actors[name]) != expected:
            raise ValueError("different short-hold score")
        runs[name] = (folder, digest, expected)
    return runs


def verify_donors(old_dir, old_digest, new_dir, new_digest):
    old = json.loads(checked(old_dir / "summary.json", old_digest))
    new = json.loads(checked(new_dir / "summary.json", new_digest))
    for before, after in zip(old["rows"], new["rows"], strict=True):
        if before["track"] != after["track"] or before["donor"] != after["donor"]:
            raise ValueError("different donor across durations")
        track = after["track"]
        for folder, row, release in ((old_dir, before, 408), (new_dir, after, RELEASE)):
            tapes = {}
            for arm in ("donor", "live", "frozen"):
                if arm not in row:
                    continue
                race = row[arm]
                tape = json.loads(checked(folder / f"{track}-{arm}.json", race["tape_sha256"]))
                if (
                    tape["track"] != track
                    or tape["outcome"] != race["outcome"]
                    or tape["seconds"] != race["seconds"]
                    or len(tape["actions"]) != race["steps"]
                    or pilot.check_counter(race["counter"], 0, race["steps"]) != race["events"]
                ):
                    raise ValueError("different archived outcome")
                tapes[arm] = tape["actions"]
            forced = pilot.held(tapes["donor"], release=release)
            if forced is None:
                if row["status"] != "short" or set(tapes) != {"donor"}:
                    raise ValueError("wrong short donor")
                continue
            stop = min(release, len(tapes["live"]), len(tapes["frozen"]))
            changed = sum(
                x != y for x, y in zip(forced[400:stop], tapes["donor"][400:stop], strict=True)
            )
            if (
                tapes["live"][:stop] != forced[:stop]
                or tapes["frozen"] != forced[: len(tapes["frozen"])]
                or changed != row["changed"]
            ):
                raise ValueError("different intervention")


def run(out: Path):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    out = out.resolve()
    if out.parent != RUNS or not out.name.startswith("feedback-duration"):
        raise ValueError("use a fresh runs/feedback-duration* directory")
    if (pilot.OFFSET, pilot.RELEASE, RELEASE) != (400, 408, 416):
        raise ValueError("changed input hold")
    _, source, _, _ = pilot.inputs()
    tracks = source["tracks"]
    actors = {m: source["models"][m] for m in MODELS}
    prior = prior_runs(tracks, actors)
    out.mkdir(exist_ok=False)
    digest = freeze(
        out / "plan.json",
        {
            "pin": KARTSIM_COMMIT,
            "reference": REFERENCE,
            "actors": actors,
            "tracks": tracks,
            "models": MODELS,
            "rule": RULE,
            "limit": LIMIT,
            "hold": [400, RELEASE],
            "kart": 0,
            "reset": 999,
            "runner": file_sha256(Path(__file__).with_name("transfer_feedback.py")),
        },
    )
    results = {}
    for name in MODELS:
        folder = out / name
        sha = pilot.run_model(folder, name, RULE, LIMIT, time.monotonic(), release=RELEASE)
        long = replication.verify(folder, sha, name, tracks, actors[name], release=RELEASE)
        old_dir, old_digest, short = prior[name]
        verify_donors(old_dir, old_digest, folder, sha)
        results[name] = {
            "report": sha,
            "long": long,
            "short": short,
            "contrast": contrast(short, long),
        }
    if cpu_seconds() >= LIMIT:
        raise RuntimeError("no partial duration score")
    passed = all(r["long"]["pass"] for r in results.values())
    print(
        freeze(
            out / "summary.json",
            {"plan_sha256": digest, "models": results, "pass": passed, "cpu_s": cpu_seconds()},
        ),
        passed,
    )


if __name__ == "__main__":
    tyro.cli(run)
