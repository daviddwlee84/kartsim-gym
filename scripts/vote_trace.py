"""Can a short change of controller reverse the three previously observed vote flips?"""

from __future__ import annotations

import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import tyro
from first_visits import register
from novel_roads import freeze
from road_vote import R7, check_parent, cpu_seconds, vote

from kartsim_gym import KARTSIM_COMMIT, EnvConfig, evaluate, runtime
from kartsim_gym.build import Workspace
from kartsim_gym.manifest import file_sha256

VOTES = "9a97cd8e37cb4f6e9a2b350a4f0abf51de3e316f1452dd41d549895452e10ebf"
PLAN = "193fcf5de6ff2f0fc040e8dbd4f48242d9bd06aaa00a75b574c7d003220ace2e"
TRACKS = ("wkc_R02", "mine_R04", "mine_R03")
STREAK, WIDTH = 3, 8


def checked(path, digest):
    if file_sha256(path) != digest:
        raise ValueError("unexpected reference digest")
    return json.loads(path.read_text())


class Intervention:
    """Read both proposals on each state; start on the last confirming step."""

    def __init__(self, voters, recipient, enabled):
        self.voters = voters
        self.recipient = recipient
        self.enabled = enabled
        self.decisions = self.streak = self.applied = self.changed = 0
        self.synthetic = self.synthetic_before = self.steer_changes = 0
        self.cut = None
        self.prefix = sha256()

    def __call__(self, obs):
        i = self.decisions
        ballots = np.concatenate([act(obs) for act in self.voters])
        result = vote(ballots)
        parent = ballots[:1]
        differs = bool(parent[0, 0] != result[0, 0])
        self.steer_changes += int(differs)
        synthetic = not (ballots == result).all(axis=1).any()
        self.synthetic += int(synthetic)
        if self.cut is None:
            self.prefix.update(obs.tobytes())
            self.streak = self.streak + 1 if differs else 0
            if self.streak == STREAK:
                self.cut = i
            else:
                self.synthetic_before += int(synthetic)
        own, other = (parent, result) if self.recipient == "parent" else (result, parent)
        use_other = self.enabled and self.cut is not None and i - self.cut < WIDTH
        if use_other:
            self.applied += 1
            self.changed += int(not np.array_equal(own, other))
        self.decisions += 1
        return other if use_other else own


def verify_prefix(base, branch, live, swap):
    cut = live.cut
    if (
        cut is None
        or swap.cut != cut
        or live.prefix.digest() != swap.prefix.digest()
        or base.actions[:cut] != branch.actions[:cut]
    ):
        raise ValueError("unmatched intervention history")
    if base.actions[cut] == branch.actions[cut] or swap.applied != min(
        WIDTH, len(branch.actions) - cut
    ):
        raise ValueError("ineffective or mistimed swap")


def describe(race, ctrl, ws, track, path):
    data = {
        "outcome": race.outcome,
        "seconds": race.seconds,
        "progress_m": race.progress,
        "decisions": race.decisions,
        "cut": ctrl.cut,
        "steer_changes": ctrl.steer_changes,
        "synthetic": ctrl.synthetic,
        "synthetic_before": ctrl.synthetic_before,
        "applied": ctrl.applied,
        "changed": ctrl.changed,
        "prefix": ctrl.prefix.hexdigest(),
    }
    if race.finished:
        evaluate.save_actions(race, path, track=track, config=EnvConfig())
        replay = evaluate.replay(path, ws)
        if (race.outcome, race.seconds, race.actions) != (
            replay.outcome,
            replay.seconds,
            replay.actions,
        ):
            raise ValueError("finish replay mismatch")
        data["verified_actions_sha256"] = file_sha256(path)
    return data


def run(init: Path, studies: tuple[Path, ...], visits: Path, archive: Path, out: Path):
    import torch

    from kartsim_gym.baselines import ppo

    start = cpu_seconds()
    torch.set_num_threads(1)
    prior = {k: checked(visits / f"{k}.json", v) for k, v in R7.items()}
    plan = checked(archive / "plan.json", PLAN)
    original = checked(archive / "vote.json", VOTES)
    controls = json.loads((archive / "control.json").read_text())
    check_parent(controls, prior["summary"]["rows"])
    paths, hashes = register(
        init, studies, plan["policy_sha256"]["parent"], tuple(prior["plan"]["prior"])
    )
    source = runtime.workspace(auto_setup=False, allow_node_download=False)
    ws = Workspace(source.upstream, (visits / "workspace").resolve(), source.node_bin)
    if (
        source.upstream.commit != KARTSIM_COMMIT
        or hashes != plan["policy_sha256"]
        or any(file_sha256(ws.track_file(t)) != prior["screen"]["hashes"][t] for t in TRACKS)
    ):
        raise ValueError("changed policy or workspace")
    refs = {(r["model"], r["track"]): r for r in controls + original}
    flips = {
        r["track"]
        for r in controls
        if (r["outcome"] == "finished") != (refs["vote", r["track"]]["outcome"] == "finished")
    }
    if flips != set(TRACKS):
        raise ValueError("changed flip panel")
    out.mkdir(parents=True, exist_ok=False)
    freeze(
        out / "plan.json",
        {
            "vote_digest": VOTES,
            "pin": KARTSIM_COMMIT,
            "seed": evaluate.EVAL_SEED,
            "tracks": TRACKS,
            "weights": hashes,
            "streak": STREAK,
            "window": WIDTH,
            "gate": "change finish status on at least two distinct roads",
        },
    )
    voters = [
        ppo.load(paths[name])[0].eval().as_policy(True)
        for name in ["parent", *(k for k in paths if k != "parent")]
    ]
    rows = []
    for track in TRACKS:
        for recipient in ("parent", "vote"):
            live = Intervention(voters, recipient, False)
            base = evaluate.race(live, ws, track, engine="js")
            label = f"{track}-{recipient}"
            before = describe(base, live, ws, track, out / f"{label}-control.json")
            ref = refs[recipient, track]
            if any(before[k] != v for k, v in ref.items() if k not in ("track", "status", "model")):
                raise ValueError("control mismatch")
            record = {
                "track": track,
                "recipient": recipient,
                "control": before,
                "swap": None,
                "flip": False,
            }
            if live.cut is not None:
                swap = Intervention(voters, recipient, True)
                branch = evaluate.race(swap, ws, track, engine="js")
                verify_prefix(base, branch, live, swap)
                record["swap"] = describe(branch, swap, ws, track, out / f"{label}-swap.json")
                record["flip"] = base.finished != branch.finished
            rows.append(record)
            print(
                label,
                live.cut,
                base.outcome,
                record["swap"]["outcome"] if record["swap"] else "not triggered",
                flush=True,
            )
    changed = sorted({r["track"] for r in rows if r["flip"]})
    freeze(
        out / "summary.json",
        {
            "rows": rows,
            "flipped_tracks": changed,
            "pass": len(changed) >= 2,
            "cpu_s": cpu_seconds() - start,
        },
    )


if __name__ == "__main__":
    tyro.cli(run)
