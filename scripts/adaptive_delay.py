"""Matched native continuations under persistent changes of actuator latency."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import tyro

from kartsim_gym import KARTSIM_COMMIT, EnvConfig, KartSimEnv, actions, runtime
from kartsim_gym.manifest import file_sha256

if __package__:
    from . import delay_recovery as dr
    from . import recovery_forks as rf
else:
    import delay_recovery as dr
    import recovery_forks as rf

PARENT = "36b5a5e11e9814f1c701bd58d2167f92fe802080635f3359d42aafb6ea00baa7"
MAX_LAG = 6
ECHO = slice(dr.PREV, dr.PREV + 5)
# Evaluator only. Each entry is (first zero-based decision, target lag).
MODES = ("baseline", "once", "adaptive")
PROFILES = {
    "fixed": ((0, 2),),
    "rise": ((0, 1), (537, 3)),
    "fall": ((0, 3), (1009, 1)),
    "return": ((0, 2), (733, 4), (1649, 2)),
    # Follow-up after the positive-to-positive profiles: an initially clean link.
    "onset": ((0, 0), (865, 2)),
}
PAIRS = (
    ("village_R01", 0),
    ("village_R01", 1398),
    ("wkc_R04", 1398),
    ("china_R07", 0),
    ("village_R12", 83),
)


class AdaptiveEcho(dr.EchoDelay):
    """Validate even a unique lag. Never rewind the history on a mismatch."""

    def __init__(self):
        super().__init__(MAX_LAG)
        self.settling = 0

    def observe(self, before, command, after):
        if self.settling:
            self.commands.append(command)
            self.settling -= 1
        elif self.estimate is None:
            super().observe(before, command, after)
        else:
            self.commands.append(command)
            predicted = self.commands[max(0, len(self.commands) - 1 - self.estimate)]
            if not np.array_equal(dr.forecast(before, [predicted])[ECHO], after[ECHO]):
                self.candidates.clear()
        if not self.candidates:
            # A hold can temporarily echo intermediate lags. Discard this sample
            # and the next MAX_LAG - 1 echoes, but keep the commands in flight.
            self.candidates = set(range(MAX_LAG + 1))
            self.identified_at = None
            self.settling = MAX_LAG - 1


def propose(policy, obs, estimator, *, continuous=False):
    """The guard sees only sensor observations and the driver's local history."""
    raw = policy(obs[None])[0]
    contact = bool(obs[rf.WALL]) and abs(float(obs[rf.SPEED]) * 216) < 20
    command = raw
    if (continuous or contact) and estimator is not None and estimator.estimate is not None:
        command = policy(dr.forecast(obs, estimator.pending())[None])[0]
    return tuple(map(int, command)), int(actions.encode(raw)), contact


class Actuator:
    """Evaluator-side playout cursor: never apply an older proposal after a newer one."""

    def __init__(self):
        self.history = []
        self.cursor = 0
        self.holds = self.skips = 0

    def apply(self, command, target):
        i = len(self.history)
        self.history.append(command)
        previous = self.cursor
        self.cursor = max(previous, i - target)
        self.holds += int(i > 0 and self.cursor == previous)
        self.skips += max(0, self.cursor - previous - 1)
        return self.history[self.cursor]


def identification(estimates, profile):
    """Score after the race. Count observations including the first affected step."""
    events = []
    for j, (start, lag) in enumerate(profile):
        stop = profile[j + 1][0] if j + 1 < len(profile) else len(estimates)
        segment = estimates[start:stop]
        prior = estimates[start - 1] if start and start <= len(estimates) else None
        detected = next((k for k, d in enumerate(segment, 1) if d != prior), None)
        # Returning to the initial lag without noticing either switch is not a relock.
        locked = next((k for k, d in enumerate(segment, 1) if d == lag), None)
        events.append(
            {
                "start": start,
                "target": lag,
                "observations": len(segment),
                "prior": prior,
                "detect_n": detected if prior is not None else None,
                "lock_n": locked if prior != lag else None,
                "wrong_n": sum(d is not None and d != lag for d in segment),
                "unknown_n": segment.count(None),
                "final": segment[-1] if segment else None,
            }
        )
    return events


def drive(env, policy, profile, mode, prefix=()):
    factory = {
        "baseline": None,
        "once": dr.EchoDelay,
        "adaptive": AdaptiveEcho,
        "continuous": AdaptiveEcho,
    }[mode]
    estimator = factory() if factory else None
    actuator = Actuator()
    trace, estimates, edits, contacts = [], [], [], []
    obs, _ = env.reset(seed=dr.SEED)
    changes = dict(profile)
    target = changes[0]
    while True:
        i = len(trace)
        if i < len(prefix):
            command = actions.decode(prefix[i].proposed)
        else:
            command, raw, contact = propose(policy, obs, estimator, continuous=mode == "continuous")
            if contact:
                contacts.append(i)
            if raw != int(actions.encode(command)):
                edits.append([i, raw, int(actions.encode(command)), estimator.estimate])
        target = changes.get(i, target)
        applied = actuator.apply(command, target)
        before = obs
        obs, _, term, trunc, info = env.step(applied)
        if not np.array_equal(dr.forecast(before, [applied])[ECHO], obs[ECHO]):
            raise RuntimeError(f"unexpected native input echo at {i}")
        if estimator is not None:
            estimator.observe(before, command, obs)
            estimates.append(estimator.estimate)
        step = rf.Step(
            int(actions.encode(command)),
            int(actions.encode(applied)),
            obs.tobytes(),
            info["progress"],
            bool(obs[rf.WALL]),
            float(obs[rf.SPEED]) * 216,
            info.get("outcome"),
            info["race_time"],
        )
        if i < len(prefix) and prefix[i] != step:
            raise RuntimeError(f"prefix mismatch at {i}")
        trace.append(step)
        if term or trunc:
            if len(trace) < len(prefix):
                raise RuntimeError("prefix ended early")
            break
    cut = profile[1][0] if len(profile) > 1 else 0
    triggers = [i for i in contacts if i >= cut]
    return trace, {
        "holds_including_fill": actuator.holds,
        "skips": actuator.skips,
        "identification": identification(estimates, profile) if estimator else None,
        "triggers": len(triggers),
        "first_trigger": triggers[0] if triggers else None,
        "edits": edits,
    }


def compare(env, policy, profile):
    ref, baseline = drive(env, policy, profile, "baseline")
    cut = profile[1][0] if len(profile) > 1 else 0
    prefix = ref[:cut]
    wall = baseline["first_trigger"]
    result = {"prefix_n": len(prefix), "prefix_sha256": dr.prefix_hash(prefix)}
    for mode in MODES:
        trace, report = (
            (ref, baseline) if mode == "baseline" else drive(env, policy, profile, mode, prefix)
        )
        edits = report["edits"]
        first = edits[0][0] if edits else len(ref)
        if trace[:first] != ref[:first] or (not edits and trace != ref):
            raise RuntimeError("diverged before first intervention")
        if report["first_trigger"] != wall:
            raise RuntimeError("unmatched first slow contact")
        last = trace[-1]
        result[mode] = {
            **report,
            "trace_sha256": dr.prefix_hash(trace),
            "decisions": len(trace),
            "outcome": last.outcome,
            "finish_s": last.race_s if last.outcome == "finished" else None,
            "progress_m": round(last.progress, 3),
            "wall_decisions": sum(s.wall for s in trace[cut:]),
            "from_first_trigger": rf.score(trace, wall, ref) if wall is not None else None,
        }
    return result


def run(
    generalist: Path = Path("runs/r3-inputs/eight.pt"),
    out: Path = Path("runs/adaptive-delay/full"),
    timing: bool = False,
):
    """Run the complete paired development panel on an already prepared native workspace."""
    if out.exists():
        raise FileExistsError(out)
    if file_sha256(generalist) != PARENT:
        raise ValueError("expected the frozen eight-track parent")
    import torch

    from kartsim_gym.baselines import ppo

    started = time.monotonic()
    torch.set_num_threads(1)
    tracks = tuple(dict.fromkeys(track for track, _ in PAIRS))
    ws = runtime.workspace(tracks, auto_setup=False, allow_node_download=False)
    if ws.upstream.commit != KARTSIM_COMMIT:
        raise ValueError("wrong simulator version")
    policy = ppo.load(generalist)[0].eval().as_policy(True)
    rows = []
    for track, kart in PAIRS:
        with KartSimEnv(
            track,
            config=EnvConfig(kart=kart),
            mode="eval",
            workspace=ws,
            engine="native",
            engine_fallback=False,
            auto_setup=False,
        ) as env:
            for name, profile in PROFILES.items():
                if timing:
                    # Both branches start from reset. Never copy an action from the other arm.
                    row = {}
                    for control in ("baseline", "adaptive", "continuous"):
                        trial, report = drive(env, policy, profile, control)
                        last = trial[-1]
                        row[control] = {
                            "outcome": last.outcome,
                            "progress_m": round(last.progress, 3),
                            "finish_s": last.race_s if last.outcome == "finished" else None,
                            "decisions": len(trial),
                            "changed": len(report["edits"]),
                            "trace_sha256": dr.prefix_hash(trial),
                        }
                else:
                    row = compare(env, policy, profile)
                rows.append({"track": track, "kart": kart, "profile": name, **row})
                scores = [
                    row[m]["finish_s"] or row[m]["outcome"]
                    for m in (("baseline", "adaptive", "continuous") if timing else MODES)
                ]
                print(track, kart, name, scores, flush=True)
    report = {
        "schema": "adaptive-delay-timing-v1" if timing else "adaptive-delay-v1",
        "checkpoint_sha256": PARENT,
        "pin": KARTSIM_COMMIT,
        "track_hashes": {t: file_sha256(ws.track_file(t)) for t in tracks},
        "seed": dr.SEED,
        "engine": "native",
        "profiles": PROFILES,
        "rows": rows,
        "wall_s": round(time.monotonic() - started, 2),
    }
    out.mkdir(parents=True)
    (out / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    tyro.cli(run)
