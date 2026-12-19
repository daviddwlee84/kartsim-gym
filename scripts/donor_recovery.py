"""Paired steering interventions on the frozen slow-91 Village R05 finish."""

from __future__ import annotations

import hashlib
import io
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import tyro

from kartsim_gym import KARTSIM_COMMIT, EnvConfig, actions, evaluate, runtime
from kartsim_gym.backend import KRL1Process
from kartsim_gym.build import Workspace
from kartsim_gym.manifest import file_sha256
from kartsim_gym.protocol import OUTCOMES

TRACK = "village_R05"
MODEL = "slow-91"
ACTOR_SHA = "6df3d4dd8b32f32ba4c2fb718ede79bbf4d19a79dac0079c69d886538bc561d3"
SCORE_SHA = "b47799c5ae23751bcceb5279d6fdad0910be5e45433003a0b665ac5a8ea36406"
OFFSETS = (32, 64, 100, 160, 240)
SIDES = ("left", "right")
WIDTH = 8
HORIZON = 375
TARGET = 100
CUTOFF = "tape_exhausted"


def intervene(clean, offset, side):
    stop = offset + WIDTH
    if stop + HORIZON > len(clean):
        raise ValueError("clean tape cannot cover the local window")
    tape = clean.copy()
    window = actions.decode_many(tape[offset:stop])
    window[:, 0] = actions.STEER.index(side)
    tape[offset:stop] = actions.encode(window).tolist()
    changed = sum(a != b for a, b in zip(tape[offset:stop], clean[offset:stop], strict=True))
    return tape, changed


@dataclass
class Trace:
    race: evaluate.Race
    observations: list[bytes]  # includes reset
    progress: list[float]  # after each decision

    def check_prefix(self, other, count):
        if (
            min(self.race.decisions, other.race.decisions) < count
            or self.race.actions[:count] != other.race.actions[:count]
            or self.observations[: count + 1] != other.observations[: count + 1]
            or self.progress[:count] != other.progress[:count]
        ):
            raise RuntimeError(f"prefix mismatch through decision {count}")

    def score(self, stop):
        origin = self.progress[stop - 1]
        gain = max(self.progress[stop - 1 : stop + HORIZON]) - origin
        return {"release_m": origin, "peak_gain_12s_m": gain, "local_100m": gain >= TARGET}


def drive(proc, tape, policy=None):
    """Only a live policy may continue beyond the supplied inputs."""
    obs = proc.reset()
    observations = [obs.tobytes()]
    progress, taken = [], []
    outcome, seconds = CUTOFF, None
    while len(taken) < len(tape) or policy is not None:
        if len(taken) < len(tape):
            command = tape[len(taken)]
        else:
            command = int(actions.encode(policy(obs))[0])
        taken.append(command)
        block = proc.step(np.array([command], dtype=np.uint8))
        obs = block.obs
        observations.append(obs.tobytes())
        progress.append(float(block.progress[0]))
        if block.done[0]:
            outcome = OUTCOMES[int(block.outcome[0])]
            if outcome == "finished":
                seconds = float(block.race_ms[0]) / 1000
            break
    race = evaluate.Race(outcome, seconds, progress[-1], len(taken), actions=taken)
    return Trace(race, observations, progress)


def trial(ws, out, name, tape=(), policy=None):
    def run(inputs, driver=None):
        with KRL1Process(
            ws, TRACK, 1, evaluate.EVAL_SEED, EnvConfig(), mode="eval", engine="js"
        ) as proc:
            return drive(proc, inputs, driver)

    trace = run(tape, policy)
    race = trace.race
    row = {
        "outcome": race.outcome,
        "seconds": race.seconds,
        "decisions": race.decisions,
        "progress_m": race.progress,
    }
    if race.finished:
        path = evaluate.save_actions(race, out / f"{name}.json", track=TRACK, config=EnvConfig())
        replay = run(json.loads(path.read_text())["actions"])
        trace.check_prefix(replay, race.decisions)
        if replay.race != race:
            raise RuntimeError(f"{name}: JS replay diverged")
        row["verified_actions_sha256"] = file_sha256(path)
    return trace, row


def passes_gate(pairs):
    return all(
        any(
            row["side"] == side
            and row["ppo"]["local_100m"]
            and row["ppo"]["outcome"] == "finished"
            and row["ppo"].get("verified_actions_sha256")
            for row in pairs
        )
        for side in SIDES
    )


def run(
    actor: Path = Path("runs/r9-retry-91/out/study/slow/actor.pt"),
    score: Path = Path("runs/r9-score"),
    workspace: Path = Path("runs/first-visits-b/workspace"),
    out: Path = Path("runs/donor-recovery"),
):
    started = time.monotonic()
    import torch

    from kartsim_gym.baselines import ppo

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    source = runtime.workspace(auto_setup=False, allow_node_download=False)
    ws = Workspace(source.upstream, workspace.resolve(), source.node_bin)
    plan = json.loads((score / "plan.json").read_text())
    weights = actor.read_bytes()
    if (
        hashlib.sha256(weights).hexdigest() != ACTOR_SHA
        or plan["actors"][MODEL] != ACTOR_SHA
        or file_sha256(score / "summary.json") != SCORE_SHA
        or plan["engine"] != "js"
        or plan["training"]["pin"] != KARTSIM_COMMIT
        or ws.upstream.commit != KARTSIM_COMMIT
        or not ws.is_ready(TRACK)
        or file_sha256(ws.track_file(TRACK)) != plan["hashes"][TRACK]
        or EnvConfig().repeat != 2
    ):
        raise ValueError("unexpected donor, score, pin or JS workspace")
    rows = json.loads((score / "summary.json").read_text())["rows"]
    (reference,) = [r for r in rows if r["model"] == MODEL and r["track"] == TRACK]
    digest = reference["verified_actions_sha256"]
    if file_sha256(score / f"{TRACK}-{MODEL}.json") != digest:
        raise ValueError("reference recording mismatch")
    net = ppo.Policy()
    net.load_state_dict(torch.load(io.BytesIO(weights), map_location="cpu", weights_only=True))
    if not all(torch.isfinite(t).all() for t in net.state_dict().values()):
        raise ValueError("nonfinite donor")
    policy = net.eval().as_policy(True)
    paired(
        ws,
        out,
        policy,
        reference,
        ACTOR_SHA,
        plan["training"]["parent"],
        started,
        "deterministic PPO",
    )


def paired(ws, out, policy, reference, actor_sha, parent, started, label):
    out.mkdir(parents=True, exist_ok=False)
    protocol = {
        "track": TRACK,
        "track_sha256": file_sha256(ws.track_file(TRACK)),
        "actor_sha256": actor_sha,
        "parent": parent,
        "reference_sha256": reference["verified_actions_sha256"],
        "pin": KARTSIM_COMMIT,
        "engine": "js",
        "seed": evaluate.EVAL_SEED,
        "clean_drives": 2,
        "offsets": OFFSETS,
        "sides": SIDES,
        "forced_decisions": WIDTH,
        "tails": [label, "aligned clean tape until exhausted"],
        "exclude_unchanged": True,
        "peak_gain_m_from_release": TARGET,
        "horizon_decisions": HORIZON,
        "gate": "at least one changed PPO local pass AND verified finish per side",
    }
    (out / "plan.json").write_text(json.dumps(protocol, indent=2))
    clean_runs, pairs, no_ops = [], [], []
    for i in range(protocol["clean_drives"]):
        clean, result = trial(ws, out, f"clean-{i}", policy=policy)
        if not clean.race.finished or any(reference[k] != v for k, v in result.items()):
            raise RuntimeError("clean drive did not reproduce the original verified finish")
        clean_runs.append(result)
    for offset in OFFSETS:
        stop = offset + WIDTH
        for side in SIDES:
            tape, changed = intervene(clean.race.actions, offset, side)
            row = {"offset": offset, "side": side, "changed": changed}
            if not changed:
                no_ops.append(row)
                continue
            name = f"{offset}-{side}"
            feedback, ppo_row = trial(ws, out, f"{name}-ppo", tape[:stop], policy)
            playback, fixed_row = trial(ws, out, f"{name}-fixed", tape)
            clean.check_prefix(feedback, offset)
            feedback.check_prefix(playback, stop)
            row["ppo"] = ppo_row | feedback.score(stop)
            row["fixed"] = fixed_row | playback.score(stop)
            pairs.append(row)
    drives = clean_runs + [p[mode] for p in pairs for mode in ("ppo", "fixed")]
    repeats = [r for r in drives if "verified_actions_sha256" in r]
    cost = {
        "drives": len(drives),
        "replays": len(repeats),
        "decisions_including_replays": sum(r["decisions"] for r in drives + repeats),
        "wall_s": round(time.monotonic() - started, 3),
    }
    report = {"clean": clean_runs, "pairs": pairs, "no_ops": no_ops, "gate": passes_gate(pairs)}
    (out / "summary.json").write_text(
        json.dumps(report | {"cost": cost}, indent=2, allow_nan=False)
    )
    print({"gate": report["gate"], **cost})


if __name__ == "__main__":
    tyro.cli(run)
