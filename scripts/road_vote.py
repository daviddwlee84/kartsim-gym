"""One fixed seven-driver vote on the already exposed R7 development panel."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import tyro
from first_visits import register
from novel_roads import drive, freeze

from kartsim_gym import KARTSIM_COMMIT, evaluate, runtime
from kartsim_gym.actions import HEADS
from kartsim_gym.build import Workspace
from kartsim_gym.manifest import file_sha256

# Published first-visits registration, geometry screen and all 77 JS rows.
R7 = {
    "plan": "edde379fe2bd1f929a6987a5a0368f8ce7d68b5a5f01e5f83daeba1d7c83c651",
    "screen": "9d5c4bb9c091ef5c11eff0ac0e219ee0075ba5258200ceffa5da946d036d233c",
    "summary": "a65689524b5f89872d40547346be5fa392eb4f07175978f6aa5d0e982b980876",
}


def vote(ballots):
    """One row per voter, parent first. Resolve plurality ties independently."""
    if ballots.shape != (7, len(HEADS)):
        raise ValueError("expected seven five-head ballots")
    winners = []
    for column, size in zip(ballots.T, HEADS, strict=True):
        counts = np.bincount(column, minlength=size)
        if len(counts) != size:
            raise ValueError("invalid head choice")
        best = counts.argmax()
        parent = column[0]
        winners.append(parent if counts[parent] == counts[best] else best)
    return np.array([winners])


class RoadVote:
    def __init__(self, policies):
        self.voters = [policies["parent"], *(p for k, p in policies.items() if k != "parent")]
        self.decisions = self.changed = self.synthetic = 0

    def __call__(self, obs):
        ballots = np.concatenate([policy(obs) for policy in self.voters])
        result = vote(ballots)
        self.decisions += 1
        self.changed += int((ballots[0] != result).any())
        self.synthetic += int(not (ballots == result).all(axis=1).any())
        return result


def check_parent(rows, reference):
    expected = [row for row in reference if row["model"] == "parent"]
    if len(expected) != 11 or rows != expected:
        raise ValueError("local JS parent differs from R7; stop before voting")


def compare(rows, tracks, models):
    """Compare finish sets, never select an action or model from a track score."""
    records = [r for r in rows if r["track"] in tracks]
    expected = {(t, m) for t in tracks for m in models}
    actual = {(r["track"], r["model"]) for r in records if r["status"] == "evaluated"}
    if actual != expected or len(records) != len(expected):
        raise ValueError("incomplete or duplicate comparison")
    finishes = {m: set() for m in models}
    for row in records:
        if row["outcome"] == "finished":
            if not row.get("verified_actions_sha256"):
                raise ValueError("unverified finish")
            finishes[row["model"]].add(row["track"])
    parent = finishes["parent"]
    return {
        m: {"finishes": len(f), "gains": len(f - parent), "losses": len(parent - f)}
        for m, f in finishes.items()
    }


def cpu_seconds():
    times = os.times()
    return times.user + times.system + times.children_user + times.children_system


def retention_times(archive, tracks, hashes, screen):
    """Only parent and child JS times, never the retention probe's mixture results."""
    if (
        archive["schema"] != "retention-probe-v1"
        or archive["pin"] != KARTSIM_COMMIT
        or archive["engine"] != "js"
        or archive["seed"] != evaluate.EVAL_SEED
        or archive["parent"] != hashes["parent"]
        or any(archive["hashes"][t] != screen["hashes"][t] for t in tracks)
        or any(r["track"] in tracks for r in archive["control_mismatches"])
    ):
        raise ValueError("incompatible retention controls")
    times = {t: {} for t in tracks}
    for row in archive["rows"]:
        if row["track"] not in times:
            continue
        table = times[row["track"]]
        name = f"{row['arm']}-{row['seed']}"
        if (
            name in table
            or hashes[name] != row["child"]
            or table.setdefault("parent", row["parent_finish"]) != row["parent_finish"]
        ):
            raise ValueError("inconsistent retention row")
        table[name] = row["child_finish"]
    if any(table.keys() != hashes.keys() for table in times.values()):
        raise ValueError("missing retention controls")
    return times


def run(
    init: Path,
    studies: tuple[Path, ...],
    visits: Path,
    out: Path,
    retention: Path,
    summarize_only: bool = False,
):
    """Use trusted local weights, the first-visits directory and retention JS summary."""
    inputs = {}
    for name, digest in R7.items():
        path = visits / f"{name}.json"
        if file_sha256(path) != digest:
            raise ValueError(f"R7 {name} changed")
        inputs[name] = json.loads(path.read_text())
    prior, screen = inputs["plan"], inputs["screen"]
    history = tuple(prior["prior"])
    paths, hashes = register(init, studies, prior["policy_sha256"]["parent"], history)
    if (
        prior["pin"] != KARTSIM_COMMIT
        or prior["seed"] != evaluate.EVAL_SEED
        or prior["policy_sha256"] != hashes
    ):
        raise ValueError("R7 simulator or policy mismatch")
    panel = [r["track"] for r in screen["roads"] if r["status"] == "eligible"]
    # The hash-pinned R7 history is eight sources, eight additions, then five DEV.
    groups = {"panel": panel, "home": [history[0]], "dev": list(history[16:])}
    secondary = groups["home"] + groups["dev"]
    tracks = panel + secondary
    archived = retention_times(json.loads(retention.read_text()), secondary, hashes, screen)
    plan = {
        "schema": "road-vote-v1",
        "r7_sha256": R7,
        "pin": KARTSIM_COMMIT,
        "engine": "js",
        "kart": 0,
        "seed": evaluate.EVAL_SEED,
        "policy_sha256": hashes,
        "development": groups,
        "rule": "equal head plurality; parent if tied for first, else lowest tied ID",
        "control": "exact R7 parent rows before vote; replay every new finish",
        "primary": "panel finishes gained and lost vs parent; report home and DEV separately",
    }
    reference = inputs["summary"]["rows"]
    if not summarize_only:
        collect(out, plan, paths, visits, screen, reference, panel, tracks)
    if json.loads((out / "plan.json").read_text()) != plan:
        raise ValueError("different vote protocol")
    control = json.loads((out / "control.json").read_text())
    check_parent(control, reference)
    rows = json.loads((out / "vote.json").read_text())
    if [r["track"] for r in rows] != tracks or any(r["model"] != "vote" for r in rows):
        raise ValueError("wrong vote panel")
    for row in control + rows:
        if row["outcome"] == "finished":
            tape = out / f"{row['track']}-{row['model']}.json"
            if not tape.is_file() or file_sha256(tape) != row["verified_actions_sha256"]:
                raise ValueError("missing or modified tape")
        if row["model"] == "vote" and row["track"] in archived:
            archived[row["track"]]["vote"] = row["seconds"]
    counts = compare(reference + rows, panel, [*paths, "vote"])
    summary = {
        "plan_sha256": file_sha256(out / "plan.json"),
        "retention_sha256": file_sha256(retention),
        "panel": counts,
        "secondary_seconds": archived,
        "vote_decisions": sum(r["decisions"] for r in rows),
    }
    freeze(out / "summary.json", summary)
    print(counts, "CPU seconds", cpu_seconds())


def collect(out, plan, paths, visits, screen, reference, panel, tracks):
    import torch

    from kartsim_gym.baselines import ppo

    source = runtime.workspace(auto_setup=False, allow_node_download=False)
    ws = Workspace(source.upstream, (visits / "workspace").resolve(), source.node_bin)
    if source.upstream.commit != KARTSIM_COMMIT or not all(ws.is_ready(t) for t in tracks):
        raise ValueError("expected pinned and prepared workspace")
    out.mkdir(parents=True, exist_ok=False)
    registration = freeze(out / "plan.json", plan)
    print("registered", registration, flush=True)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    policies = {k: ppo.load(p)[0].eval().as_policy(True) for k, p in paths.items()}
    voter = RoadVote(policies)

    def score(layouts, name, driver):
        rows = []
        for track in layouts:
            road = {"track": track, "status": "eligible", "track_sha256": screen["hashes"][track]}
            # Leave room for the last race, its JS replay and process overhead.
            if cpu_seconds() > 135:
                raise RuntimeError("CPU budget exhausted; do not score a partial panel")
            rows.extend(drive(ws, [road], {name: driver}, out))
            if rows[-1]["status"] != "evaluated":
                raise RuntimeError("JS evaluation failed")
        return rows

    control = score(panel, "parent", policies["parent"])
    freeze(out / "control.json", control)
    check_parent(control, reference)
    rows = score(tracks, "vote", voter)
    freeze(out / "vote.json", rows)
    freeze(
        out / "commands.json",
        {"different_from_parent": voter.changed, "no_whole_ballot_match": voter.synthetic},
    )


if __name__ == "__main__":
    tyro.cli(run)
