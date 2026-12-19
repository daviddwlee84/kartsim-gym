"""Complete the frozen 2v2 placebo panel with the previous valid peer."""

from __future__ import annotations

import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import partner_placebo as placebo
import team_transfer as transfer
import torch
import tyro
from pass_forks import checked, solo

from kartsim_gym import KARTSIM_COMMIT
from kartsim_gym.manifest import file_sha256
from kartsim_gym.pack_env import MAX_PEERS, TeamRaceEnv

SOURCE = Path("runs/partner-placebo/summary.json")
SOURCE_SHA = "1c391b708e618230f7164475b93bc3306275cb59e8f6485e270d760317730416"
ARMS = ("normal", "wrong", "reverse")
GATE = "Pooled true points strictly higher and focal-team DNFs no higher than each rotation."


def rotate_back(own):
    """Update both private copies, skipping padding and the appended radio channels."""
    flags = own["teammates"][0]
    if not own["active"][0] or not flags.any():
        return
    valid = np.flatnonzero(own["mask"][0, :MAX_PEERS])
    if len(valid) < 2:
        return
    index = flags[valid].argmax()
    flags[valid[index]] = False
    flags[valid[index - 1]] = True
    own["peers"][0, MAX_PEERS + 1, :MAX_PEERS] = flags


class ReverseDriver:
    def __init__(self, model):
        self.model = model

    def greedy(self, own):
        rotate_back(own)
        return self.model.greedy(own)


def controls(source, reference, reference_sha, hashes):
    original = placebo.controls(reference, hashes)
    if (
        source["schema"] != "partner-placebo-v1"
        or source["pin"] != KARTSIM_COMMIT
        or source["track"] != transfer.TRACK
        or source["sha256"] != hashes
        or source["reference_sha256"] != reference_sha
        or source["matched_controls"] != 24
        or len(source["rows"]) != 24
    ):
        raise ValueError("incompatible placebo source")
    rows = {(r["partner"], r["seed"], r["rival"], tuple(r["team"])): r for r in source["rows"]}
    if set(rows) != set(original) or len(rows) != 24:
        raise ValueError("missing or duplicate placebo setup")

    def outcome(arm):
        # The earlier probes differ (zero flag vs shifted flag), not the race.
        return {k: v for k, v in arm.items() if k not in ("changes", "exposures")}

    for key, row in rows.items():
        if outcome(row["normal"]) != outcome(original[key]):
            raise ValueError(f"control mismatch: {key}")
    return [rows[key] for key in placebo.PANEL]


def totals(rows):
    arms = {
        arm: {
            "points": sum(r[arm]["points"][0] for r in rows),
            "dnf": [sum(r[arm]["dnf"][i] for r in rows) for i in range(2)],
            "contacts": sum(r[arm]["contacts"] for r in rows),
        }
        for arm in ARMS
    }
    comparisons = {}
    for arm in ARMS[1:]:
        deltas = [r["normal"]["points"][0] - r[arm]["points"][0] for r in rows]
        comparisons[arm] = {
            "delta_points": sum(deltas),
            "delta_contacts": arms["normal"]["contacts"] - arms[arm]["contacts"],
            "better_equal_worse": [
                sum(d > 0 for d in deltas),
                deltas.count(0),
                sum(d < 0 for d in deltas),
            ],
        }
    return {"setups": len(rows), **arms, "true_minus": comparisons}


def summarize(rows):
    clean = [r for r in rows if not any(any(r[a]["dnf"]) for a in ARMS)]
    pooled = totals(rows)
    passed = all(
        pooled["normal"]["points"] > pooled[a]["points"]
        and pooled["normal"]["dnf"][0] <= pooled[a]["dnf"][0]
        for a in ARMS[1:]
    )
    return {
        "pooled": pooled,
        "all_finished": totals(clean),
        "partners": {p: totals([r for r in rows if r["partner"] == p]) for p in transfer.PARTNERS},
        "gate_passed": passed,
    }


def save(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def run(
    init: Path = Path("runs/r2-state-a-send/init.pt"), out: Path = Path("runs/partner-rotation")
):
    """Run only the reverse arm in a prepared local workspace."""
    start = perf_counter()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    source = json.loads(checked(SOURCE, SOURCE_SHA).read_text())
    reference_sha = file_sha256(placebo.REFERENCE)
    reference = json.loads(placebo.REFERENCE.read_text())
    directories = {s: Path(f"runs/team-gauge-r4-{s}") for s in transfer.SEEDS}
    paths = {name: Path(f"runs/r2-clean/{name}.pt") for name in transfer.RIVALS}
    hashes = {"expert": file_sha256(init)}
    hashes.update({f"radio-{s}": file_sha256(d / "radio.pt") for s, d in directories.items()})
    hashes.update({name: file_sha256(path) for name, path in paths.items()})
    rows = controls(source, reference, reference_sha, hashes)
    base = solo(init).requires_grad_(False)
    drivers = {
        s: ReverseDriver(transfer.load_adapter(base, hashes["expert"], d, s)[0])
        for s, d in directories.items()
    }
    rivals = {
        name: solo(path).requires_grad_(False).as_policy(True) for name, path in paths.items()
    }
    out.mkdir(parents=True, exist_ok=False)
    plan = {
        "schema": "partner-rotation-v1",
        "pin": KARTSIM_COMMIT,
        "track": transfer.TRACK,
        "reset": 999,
        "sha256": hashes,
        "placebo_sha256": SOURCE_SHA,
        "transfer_sha256": reference_sha,
        "gate": GATE,
        "offsets": {"normal": 0, "wrong": 1, "reverse": -1},
        "setups": [{k: r[k] for k in ("partner", "seed", "rival", "team")} for r in rows],
    }
    save(out / "plan.json", plan)
    plan_sha = file_sha256(out / "plan.json")
    with TeamRaceEnv(track=transfer.TRACK) as env:
        for row in rows:
            mate = base.as_policy(True) if row["partner"] == "expert" else None
            driver, rival = drivers[row["seed"]], rivals[row["rival"]]
            result = transfer.race(env, driver, rival, mate, tuple(row["team"]), masked=False)
            # Discard the unrelated zero-flag probe, as in the forward arm.
            del result["changes"], result["exposures"]
            row["reverse"] = result
    summary = summarize(rows)
    report = {
        **plan,
        "plan_sha256": plan_sha,
        "seconds": perf_counter() - start,
        "cpu_seconds": sum(os.times()[:4]),  # Include the reaped JS worker.
        "summary": summary,
        "rows": rows,
    }
    save(out / "summary.json", report)
    print(json.dumps(summary))


if __name__ == "__main__":
    tyro.cli(run)
