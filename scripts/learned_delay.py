"""Learn realized input age, not driving. Compare continuous compensation from reset."""

from __future__ import annotations

import json
import resource
import time
from collections import deque
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
import tyro
from torch import nn

from kartsim_gym import KARTSIM_COMMIT, EnvConfig, KartSimEnv, actions, runtime
from kartsim_gym.manifest import file_sha256

if __package__:
    from . import adaptive_delay as ad
    from . import delay_recovery as dr
else:
    import adaptive_delay as ad
    import delay_recovery as dr

SEED = 31173
WIDTH = ad.MAX_LAG + 1
MODES = ("raw", "adaptive", "gru")
PROFILES = {
    "clean": ((0, 0),),
    "pulse": ((0, 0), (347, 3), (1261, 0)),
    "step": ((0, 3), (283, 1), (1129, 4)),
}


def synthetic(commands, targets):
    """Batched action IDs. The five echo fields uniquely encode the played ID."""
    t = np.arange(commands.shape[1])
    cursor = np.maximum.accumulate(np.maximum(0, t - targets), axis=1)
    echo = np.take_along_axis(commands, cursor, axis=1)
    history = commands[:, np.maximum(0, t[:, None] - np.arange(WIDTH))]
    return torch.from_numpy(history == echo[..., None]).float(), torch.from_numpy(t - cursor)


def held(rng, choices, change):
    draws = rng.integers(choices, size=(64, 64))
    indices = np.where(rng.random(draws.shape) < change, np.arange(64), 0)
    return np.take_along_axis(draws, np.maximum.accumulate(indices, axis=1), axis=1)


class AgeModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.gru = nn.GRU(WIDTH, 16, batch_first=True)
        self.head = nn.Linear(16, WIDTH)

    def forward(self, matches, state=None):
        output, state = self.gru(matches, state)
        return self.head(output), state


def train():
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    model = AgeModel()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    for _ in range(300):
        x, ages = synthetic(held(rng, actions.N_ACTIONS, 0.3), held(rng, WIDTH, 0.04))
        logits, _ = model(x)
        loss = nn.functional.cross_entropy(logits.flatten(0, 1), ages.flatten())
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return model.eval().requires_grad_(False)


class LearnedEcho:
    """One episode of causal inference. No access to actuator state or race telemetry."""

    def __init__(self, model):
        self.model = model
        self.state = None
        self.commands = deque(maxlen=WIDTH)
        self.estimate = 0

    def observe(self, command, echo):
        self.commands.appendleft(command)
        steer, accel, drift, boost, exceed = map(int, echo)
        # Either signed chord (±2) means the same steering action.
        played = ({0: 0, -1: 1, 1: 2, -2: 3, 2: 3}[steer], 2 if accel == -1 else accel)
        matches = [c == (*played, drift, boost, exceed) for c in self.commands]
        matches.extend([matches[-1]] * (WIDTH - len(matches)))
        x = torch.tensor(matches, dtype=torch.float32).view(1, 1, WIDTH)
        logits, self.state = self.model(x, self.state)
        self.estimate = int(logits.argmax())

    def pending(self):
        return list(reversed(list(self.commands)[: self.estimate]))


def cpu_seconds():
    children = resource.getrusage(resource.RUSAGE_CHILDREN)
    return time.process_time() + children.ru_utime + children.ru_stime


class QueueCheck:
    """Independent FIFO of indexed proposals, retaining its front during holds."""

    def __init__(self):
        self.queue = deque()

    def verify(self, i, command, target, line, applied, before, after):
        self.queue.append((i, command))
        while len(self.queue) > target + 1:
            self.queue.popleft()
        if self.queue[0] != (line.cursor, applied):
            raise RuntimeError(f"playout mismatch at {i}")
        if not np.array_equal(dr.forecast(before, [applied])[ad.ECHO], after[ad.ECHO]):
            raise RuntimeError(f"native echo mismatch at {i}")
        return len(self.queue) - 1


@torch.inference_mode()
def race(env, policy, mode, model, profile, *, lead=None):
    estimator = {"raw": None, "adaptive": ad.AdaptiveEcho, "gru": lambda: LearnedEcho(model)}[mode]
    observer = estimator() if estimator else None
    line, check = ad.Actuator(), QueueCheck()
    changes = dict(profile)
    target = changes[0]
    digest = sha256()
    correct = unknown = i = 0
    start = time.monotonic()
    obs, _ = env.reset(seed=dr.SEED)
    while True:
        # The open server is not yet in RUSAGE_CHILDREN. Bound its CPU by elapsed time.
        if i % 128 == 0 and cpu_seconds() + time.monotonic() - start >= 175:
            raise TimeoutError("CPU reserve reached")
        pending = observer.pending() if observer is not None else []
        local = dr.forecast(obs, pending) if pending else obs
        proposal = policy(local[None]) if lead is None else lead(obs[None], len(pending))
        command = tuple(map(int, proposal[0]))
        target = changes.get(i, target)
        applied = line.apply(command, target)
        after, _, term, trunc, info = env.step(applied)
        age = check.verify(i, command, target, line, applied, obs, after)
        if isinstance(observer, LearnedEcho):
            observer.observe(command, after[ad.ECHO])
        elif observer is not None:
            observer.observe(obs, command, after)
        if observer is not None:
            correct += int(observer.estimate == age)
            unknown += int(observer.estimate is None)
        digest.update(bytes((*command, *applied)))
        digest.update(after.tobytes())
        obs = after
        i += 1
        if term or trunc:
            return {
                "outcome": info["outcome"],
                "finish_s": info["race_time"] if info["outcome"] == "finished" else None,
                "progress_m": info["progress"],
                "verified_steps": i,
                "holds": line.holds,
                "skips": line.skips,
                "age_correct": correct if observer else None,
                "unknown": unknown if observer else None,
                "trace_sha256": digest.hexdigest(),
            }


def score(rows):
    panel = {(r["track"], r["kart"], r["profile"], r["mode"]): r for r in rows}
    expected = {(t, k, p, m) for t, k in ad.PAIRS for p in PROFILES for m in MODES}
    if panel.keys() != expected or len(rows) != len(expected):
        return {"gate": "incomplete"}
    finishes = {key for key, row in panel.items() if row["outcome"] == "finished"}
    counts = {
        p: {m: sum((t, k, p, m) in finishes for t, k in ad.PAIRS) for m in MODES} for p in PROFILES
    }
    changes = {}
    for control in ("raw", "adaptive"):
        delta = {"gains": [], "losses": []}
        for t, k in ad.PAIRS:
            for p in ("pulse", "step"):
                won = (t, k, p, "gru") in finishes
                if won != ((t, k, p, control) in finishes):
                    delta["gains" if won else "losses"].append([t, k, p])
        changes[control] = delta
    paired = changes["adaptive"]
    clean = counts["clean"]
    passed = len(paired["gains"]) > len(paired["losses"]) and clean["gru"] == max(clean.values())
    return {"gate": "pass" if passed else "fail", "finishes": counts, "switch_changes": changes}


def run(out: Path = Path("runs/learned-delay"), frozen: Path | None = None):
    """Reproduce the pre-registered development panel in a fresh directory."""
    from kartsim_gym.baselines import ppo

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    parent = Path("runs/r3-inputs/eight.pt")
    if file_sha256(parent) != ad.PARENT:
        raise ValueError("wrong parent")
    tracks = tuple(dict.fromkeys(t for t, _ in ad.PAIRS))
    ws = runtime.workspace(tracks, auto_setup=False, allow_node_download=False)
    if ws.upstream.commit != KARTSIM_COMMIT:
        raise ValueError("wrong simulator pin")
    out.mkdir(parents=True, exist_ok=False)
    profiles = (
        PROFILES
        if frozen is None
        else {
            "clean": PROFILES["clean"],
            "pulse": ((0, 0), (189, 3), (597, 0), (965, 3), (1487, 0)),
            "step": ((0, 1), (225, 4), (481, 2), (937, 5), (1337, 1)),
        }
    )
    rows = []
    report = {
        "schema": "learned-delay-v1",
        "protocol_sha256": file_sha256(Path("docs/research/learned-delay.md")),
        "checkpoint_sha256": ad.PARENT,
        "pin": KARTSIM_COMMIT,
        "engine": "native",
        "track_hashes": {t: file_sha256(ws.track_file(t)) for t in tracks},
        "train_seed": SEED,
        "eval_seed": dr.SEED,
        "profiles": profiles,
        "frozen_sha256": file_sha256(frozen) if frozen is not None else None,
        "pairs": ad.PAIRS,
        "rows": rows,
    }

    def save():
        report.update(score(rows), cpu_s=round(cpu_seconds(), 3))
        (out / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")

    save()
    if frozen is None:
        model = train()
        torch.save(model.state_dict(), out / "estimator.pt")
    else:
        model = AgeModel().eval().requires_grad_(False)
        model.load_state_dict(torch.load(frozen, weights_only=True, map_location="cpu"))
    policy = ppo.load(parent)[0].eval().requires_grad_(False).as_policy(True)
    try:
        for track, kart in ad.PAIRS:
            for name, profile in profiles.items():
                for mode in MODES:
                    with KartSimEnv(
                        track,
                        config=EnvConfig(kart=kart),
                        mode="eval",
                        workspace=ws,
                        engine="native",
                        engine_fallback=False,
                        auto_setup=False,
                    ) as env:
                        result = race(env, policy, mode, model, profile)
                    rows.append(dict(track=track, kart=kart, profile=name, mode=mode, **result))
                    save()
                    outcome = result["finish_s"] or result["outcome"]
                    print(track, kart, name, mode, outcome, flush=True)
    except TimeoutError as exc:
        report["stop"] = str(exc)
        save()
        raise
    print(score(rows), report["cpu_s"])


if __name__ == "__main__":
    tyro.cli(run)
