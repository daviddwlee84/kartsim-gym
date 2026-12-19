"""Counterfactual control changes with persistent input delay, never clearing the queue."""

from __future__ import annotations

import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import tyro

from kartsim_gym import (
    KARTSIM_COMMIT,
    EnvConfig,
    KartSimEnv,
    actions,
    benchmark,
    observation,
    runtime,
    wrappers,
)
from kartsim_gym.manifest import file_sha256

if __package__:
    from . import recovery_forks as rf
else:
    import recovery_forks as rf

SEED = 20700
PREV = observation.index("prev_steer")
MODES = ("queue", "reverse", "drift", "release")


def forecast(obs, pending):
    """Replace only the input echo in a policy-local copy, not the simulator state."""
    predicted = obs.copy()
    for steer, accel, drift, booster, exceed in pending:
        prior = predicted[PREV]
        side = prior if abs(prior) == 2 else (-2 if prior == 1 else 2)
        predicted[PREV : PREV + 5] = (
            (0, -1, 1, side)[steer],
            (0, 1, -1)[accel],
            drift,
            booster,
            exceed,
        )
    return predicted


class EchoDelay:
    """Infer a constant integer delay from requested controls and subsequent input echoes."""

    def __init__(self, maximum=6):
        self.candidates = set(range(maximum + 1))
        self.commands = []
        self.identified_at = None

    def observe(self, before, command, after):
        self.commands.append(command)
        if len(self.candidates) <= 1:
            return
        echo = slice(PREV, PREV + 5)
        for d in tuple(self.candidates):
            applied = self.commands[max(0, len(self.commands) - 1 - d)]
            if not np.array_equal(forecast(before, [applied])[echo], after[echo]):
                self.candidates.remove(d)
        if len(self.candidates) == 1:
            self.identified_at = len(self.commands)

    @property
    def estimate(self):
        return next(iter(self.candidates)) if len(self.candidates) == 1 else None

    def pending(self):
        d = self.estimate
        return self.commands[-d:] if d else []


def correct(mode, proposal):
    """Stateless action guards. No clock, track position, expert or simulator reset."""
    adjusted = proposal.copy()
    if mode == "reverse":
        adjusted[1] = 2
    elif mode == "drift":
        adjusted[2] = 1
    elif mode == "release":
        adjusted[0] = 0
    return adjusted


def prefix_hash(trace):
    digest = sha256()
    for s in trace:
        digest.update(bytes((s.proposed, s.applied)))
        digest.update(s.post_obs)
    return digest.hexdigest()


def drive(base, policy, delay, mode, prefix=()):
    monitor = rf.Monitor(base)
    env = wrappers.DelayedActions(monitor, delay=delay)
    obs, _ = env.reset(seed=SEED)
    trace, pending = [], []
    inference = EchoDelay() if mode == "inferred" else None
    edits, triggers = [], 0
    while True:
        i = len(trace)
        if i < len(prefix):
            proposal = actions.decode(prefix[i].proposed)
        else:
            proposal = policy(obs[None])[0]
            if mode != "baseline" and obs[rf.WALL] and abs(float(obs[rf.SPEED]) * 216) < 20:
                triggers += 1
                adjusted = (
                    policy(forecast(obs, inference.pending() if inference else pending)[None])[0]
                    if mode in ("queue", "inferred")
                    else correct(mode, proposal)
                )
                if not np.array_equal(adjusted, proposal):
                    edits.append([i, int(actions.encode(proposal)), int(actions.encode(adjusted))])
                proposal = adjusted
        # Independently check the applied commands, including both pending commands at a fork.
        command = tuple(map(int, proposal))
        if not pending:
            pending = [command] * delay
        pending.append(command)
        expected = pending.pop(0)
        previous = obs
        obs, _, term, trunc, info = env.step(command)
        if inference is not None:
            inference.observe(previous, command, obs)
        step = rf.Step(
            int(actions.encode(command)),
            monitor.applied,
            obs.tobytes(),
            info["progress"],
            bool(obs[rf.WALL]),
            float(obs[rf.SPEED]) * 216,
            info.get("outcome"),
            info["race_time"],
        )
        if expected != actions.decode(monitor.applied) or (i < len(prefix) and step != prefix[i]):
            raise RuntimeError(f"delay or prefix mismatch at {i}")
        trace.append(step)
        if term or trunc:
            if len(trace) < len(prefix):
                raise RuntimeError("prefix ended early")
            break
    report = {"trigger_decisions": triggers, "changed_proposals": len(edits), "edits": edits}
    if inference is not None:
        report.update(estimate=inference.estimate, identified_at=inference.identified_at)
    return trace, report


def transfer_panel(ws, policy):
    """One fixed 64 ms fault, no prefix override and no removal of difficult cases."""
    rows = []
    for track in (rf.TRACK, *benchmark.ZERO_SHOT_TRACKS):
        for kart in (0, 1398, 83):
            with KartSimEnv(
                track,
                config=EnvConfig(kart=kart),
                mode="eval",
                workspace=ws,
                engine="native",
                engine_fallback=False,
                auto_setup=False,
            ) as env:
                baseline, _ = drive(env, policy, 2, "baseline")
                queue, counts = drive(env, policy, 2, "queue")
                inferred, observed = drive(env, policy, 2, "inferred")
                cut = counts["edits"][0][0] if counts["edits"] else len(baseline)
                if baseline[:cut] != queue[:cut] or (not counts["edits"] and baseline != queue):
                    raise RuntimeError("feedback changed the history before its first edit")
                rows.append(
                    {
                        "track": track,
                        "kart": kart,
                        "known": track == rf.TRACK and kart == 0,
                        "prefix_sha256": prefix_hash(baseline[:cut]),
                        **counts,
                        "baseline": rf.score(baseline, 0, baseline),
                        "queue": rf.score(queue, 0, baseline),
                        "inferred": rf.score(inferred, 0, baseline),
                        "identification": observed,
                        "inferred_matches_known": inferred == queue,
                    }
                )
    return rows


def run(generalist: Path, out: Path = Path("runs/delay-recovery"), transfer: bool = False):
    """Only the trusted historical eight-track generalist; all interventions are external."""
    if out.exists():
        raise FileExistsError(out)
    if file_sha256(generalist) != rf.GENERALIST:
        raise ValueError("expected the eight-track parent")
    import torch

    from kartsim_gym.baselines import ppo

    torch.set_num_threads(1)
    tracks = (rf.TRACK, *benchmark.ZERO_SHOT_TRACKS) if transfer else (rf.TRACK,)
    ws = runtime.workspace(tracks, auto_setup=False, allow_node_download=False)
    if ws.upstream.commit != KARTSIM_COMMIT:
        raise ValueError("wrong simulator version")
    policy = ppo.load(generalist)[0].eval().as_policy(True)
    if transfer:
        report = {
            "schema": "delay-transfer-v2",
            "seed": SEED,
            "pin": KARTSIM_COMMIT,
            "delay_ms": 64,
            "checkpoint_sha256": rf.GENERALIST,
            "engine": "native",
            "track_hashes": {track: file_sha256(ws.track_file(track)) for track in tracks},
            "rows": transfer_panel(ws, policy),
        }
        out.mkdir(parents=True, exist_ok=False)
        (out / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        return
    rows = []
    with KartSimEnv(
        rf.TRACK,
        mode="eval",
        workspace=ws,
        engine="native",
        engine_fallback=False,
        auto_setup=False,
    ) as env:
        for delay in (2, 1, 3, 4, 5, 6):
            ref, _ = drive(env, policy, delay, "baseline")
            cuts = {"live": 0}
            if delay == 2:
                if ref != rf.drive(env, SEED, policy):
                    raise RuntimeError("original trajectory did not reproduce")
                check = rf.score(ref, 0, ref)
                if (
                    check["decisions"],
                    check["progress_m"],
                    check["changed_by_wrapper"],
                ) != rf.FAILURES[SEED]:
                    raise RuntimeError("failed to reproduce historical failure")
                cuts.update(rf.forks(ref))
            for label, cut in cuts.items():
                if cut is None:
                    raise RuntimeError(f"missing historical fork: {label}")
                prefix = ref[:cut]
                for mode in ("baseline", *MODES, "inferred"):
                    trace, counts = drive(env, policy, delay, mode, prefix)
                    if mode == "baseline" and trace != ref:
                        raise RuntimeError("unchanged policy diverged")
                    row = {
                        "delay_ms": delay * 32,
                        "condition": label,
                        "mode": mode,
                        "cut": cut,
                        "prefix_sha256": prefix_hash(prefix),
                        "pending": [s.proposed for s in prefix[-delay:]],
                        "wall_decisions": sum(s.wall for s in trace[cut:]),
                        **counts,
                        **rf.score(trace, cut, ref),
                    }
                    rows.append(row)
                    print(
                        delay,
                        label,
                        mode,
                        row["outcome"],
                        row["progress_m"],
                        row["finish_s"],
                        counts["changed_proposals"],
                        flush=True,
                    )
    report = {
        "schema": "persistent-delay-v2",
        "seed": SEED,
        "pin": KARTSIM_COMMIT,
        "track": rf.TRACK,
        "track_sha256": file_sha256(ws.track_file(rf.TRACK)),
        "engine": "native",
        "checkpoint_sha256": rf.GENERALIST,
        "rows": rows,
    }
    out.mkdir(parents=True, exist_ok=False)
    (out / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    tyro.cli(run)
