"""Counterfactual continuations of three historical native development failures."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import gymnasium as gym
import tyro

from kartsim_gym import KARTSIM_COMMIT, KartSimEnv, actions, observation, runtime, wrappers
from kartsim_gym.manifest import file_sha256

TRACK = "village_R01"
GENERALIST = "21699ee944088bb104d969aa49bb8a8e2eeaa584135759a18b3deb277b3fdbd6"
EXPERT = "222295679c578abc0aee74bb74700f7b94d35dc88110e4a47c003733a9784786"
# (decisions, terminal progress, decisions whose executed input differed from the proposal)
FAILURES = {
    20402: (3046, 6037.8809, 551),
    20411: (3024, 6037.7690, 524),
    20700: (3408, 6030.8984, 2342),
}
WALL = observation.index("wall_contact")
SPEED = observation.index("forward_speed")
HORIZON = 375  # 12 seconds at 32 ms per decision


@dataclass(frozen=True)
class Step:
    proposed: int
    applied: int
    post_obs: bytes
    progress: float
    wall: bool
    kmh: float
    outcome: str | None
    race_s: float


class Monitor(gym.Wrapper):
    """Capture the actual command inside the disturbance wrapper."""

    def step(self, action):
        self.applied = int(actions.encode(action))
        return self.env.step(action)


def drive(base, seed, policy, *, disturb=True, prefix=(), tape=None):
    """Replay proposals, not just applied actions, to reconstruct the RNG and delay queue."""
    monitor = Monitor(base)
    env = (
        wrappers.DelayedActions(monitor, delay=2)
        if seed == 20700
        else wrappers.StickyActions(monitor, p=0.25)
    )
    obs, _ = env.reset(seed=seed)
    result = []
    while True:
        i = len(result)
        replay = i < len(prefix)
        if replay:
            proposal = actions.decode(prefix[i].proposed)
        elif tape is not None:
            if i - len(prefix) == len(tape):
                break  # Out of inputs, not a simulator DNF.
            proposal = actions.decode(tape[i - len(prefix)].applied)
        else:
            proposal = policy(obs[None])[0]
        obs, _, term, trunc, info = (env if replay or disturb else monitor).step(proposal)
        step = Step(
            int(actions.encode(proposal)),
            monitor.applied,
            obs.tobytes(),
            info["progress"],
            bool(obs[WALL]),
            float(obs[SPEED]) * 216,
            info.get("outcome"),
            info["race_time"],
        )
        if replay and prefix[i] != step:
            raise RuntimeError(f"seed {seed}: prefix mismatch at {i}")
        result.append(step)
        if term or trunc:
            if len(result) < len(prefix):
                raise RuntimeError("prefix ended early")
            break
    return result


def forks(trace):
    """Each cut is the number of completed decisions; never branch from a terminal state."""
    approach = next((i for i, s in enumerate(trace[:-1], 1) if s.progress >= 5900), None)
    hit = next((i for i, s in enumerate(trace[:-1], 1) if s.progress >= 6000 and s.wall), None)
    return {
        "approach": approach,
        "wall": hit,
        "wall_plus_32": hit + 32 if hit and hit + 32 < len(trace) else None,
    }


def score(trace, cut, reference):
    tail = trace[cut:]
    origin = trace[cut - 1].progress if cut else 0.0
    peak = max([origin, *(s.progress for s in tail[:HORIZON])]) - origin
    first = next(
        (
            i
            for i, (a, b) in enumerate(zip(tail, reference[cut:], strict=False))
            if a.applied != b.applied
        ),
        None,
    )
    last = trace[-1]
    return {
        "outcome": last.outcome or "tape_exhausted",
        "finish_s": last.race_s if last.outcome == "finished" else None,
        "progress_m": round(last.progress, 4),
        "decisions": len(trace),
        "changed_by_wrapper": sum(s.proposed != s.applied for s in tail),
        "first_change_vs_failure": first,
        "same_commands": first is None and len(trace) == len(reference),
        "local_100m": peak >= 100,
        "peak_gain_12s_m": round(peak, 3),
    }


def study(env, seed, generalist, expert):
    clean = drive(env, seed, generalist, disturb=False)
    failed = drive(env, seed, generalist)
    ref = score(failed, 0, failed)
    if (ref["decisions"], ref["progress_m"], ref["changed_by_wrapper"]) != FAILURES[seed] or (
        ref["outcome"] != "noProgress" or clean[-1].outcome != "finished"
    ):
        raise RuntimeError(f"seed {seed}: baseline did not reproduce: {ref}")
    results = {}
    for label, cut in forks(failed).items():
        if cut is None:
            results[label] = None
            continue
        prefix = failed[:cut]
        state = prefix[-1]
        # Align once at the closest clean route progress. No subsequent rematching.
        index = min(range(len(clean) - 1), key=lambda i: abs(clean[i].progress - state.progress))
        row = {
            "cut": cut,
            "progress_m": round(state.progress, 4),
            "wall": state.wall,
            "forward_kmh": round(state.kmh, 3),
            "obs_sha256": sha256(state.post_obs).hexdigest(),
            "tape_cut": index + 1,
            "tape_offset_m": round(clean[index].progress - state.progress, 3),
            "generalist_on": score(failed, cut, failed),
        }
        for key, policy, disturb, tape in (
            ("generalist_off", generalist, False, None),
            ("expert_off", expert, False, None),
            ("expert_on", expert, True, None),
            ("tape_off", None, False, clean[index + 1 :]),
        ):
            trace = drive(env, seed, policy, prefix=prefix, disturb=disturb, tape=tape)
            row[key] = score(trace, cut, failed)
        results[label] = row
    return {"clean": score(clean, 0, failed), "failure": ref, "forks": results}


def run(expert: Path, generalist: Path, out: Path = Path("runs/recovery-forks")):
    """Use the exact historical checkpoints and the pinned, prepared simulator."""
    if out.exists():
        raise FileExistsError(out)
    if file_sha256(expert) != EXPERT or file_sha256(generalist) != GENERALIST:
        raise ValueError("expected source checkpoints from the home stress panel")
    import torch

    from kartsim_gym.baselines import ppo

    torch.set_num_threads(1)
    ws = runtime.workspace((TRACK,), auto_setup=False, allow_node_download=False)
    if ws.upstream.commit != KARTSIM_COMMIT:
        raise ValueError("expected pinned simulator")
    started = time.monotonic()
    driver, teacher = [ppo.load(p)[0].eval().as_policy(True) for p in (generalist, expert)]
    cases = {}
    with KartSimEnv(
        TRACK, mode="eval", workspace=ws, engine="native", engine_fallback=False, auto_setup=False
    ) as env:
        for seed in FAILURES:
            cases[seed] = study(env, seed, driver, teacher)
            print(seed, cases[seed]["failure"], flush=True)
    result = {
        "schema": "recovery-forks-v1",
        "pin": KARTSIM_COMMIT,
        "track": TRACK,
        "track_sha256": file_sha256(ws.track_file(TRACK)),
        "kart": 0,
        "engine": "native",
        "generalist": GENERALIST,
        "expert": EXPERT,
        "cases": cases,
        "wall_s": round(time.monotonic() - started, 2),
    }
    out.mkdir(parents=True)
    (out / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    tyro.cli(run)
