"""Development only: compare two frozen state policies on prepared tracks, without rescue."""

from __future__ import annotations

import json
import time
from collections import Counter
from dataclasses import replace
from pathlib import Path
from statistics import mean

import gymnasium as gym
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
)
from kartsim_gym.backend import Engine
from kartsim_gym.manifest import file_sha256

if __package__:
    from .cross_kart_probe import DT, KARTS
    from .steering_panel import SEED, STARTS, WINDOW
else:
    from cross_kart_probe import DT, KARTS
    from steering_panel import SEED, STARTS, WINDOW

TRACKS = (benchmark.HOME_TRACK, *benchmark.ZERO_SHOT_TRACKS)
KM = observation.index("km_to_finish")
HORIZON = round(12 / DT)


def evaluate(env, policy, starts=(100,), width=WINDOW):
    """Run every scheduled episode, even if clean fails before the intervention."""
    prefix = []

    def race(start=None, direction="clean"):
        obs, _ = env.reset(seed=SEED)
        initial_km = float(obs[KM])
        forced = changed = i = 0
        progress = baseline = peak = None
        while True:
            choice = policy(obs[None])[0].copy()
            if i <= (max(starts) if start is None else start):
                signature = (obs.tobytes(), tuple(choice), progress)
                if start is None:
                    prefix.append(signature)
                elif i >= len(prefix) or signature != prefix[i]:
                    raise RuntimeError(f"clean prefix mismatch at decision {i}")
            if start is not None and start <= i < start + width:
                steer = actions.STEER.index(direction)
                forced += 1
                changed += int(choice[0] != steer)
                choice[0] = steer
            obs, _, term, trunc, info = env.step(choice)
            i += 1
            progress = float(info["progress"])
            if start is not None:
                elapsed = i - (start + width)
                if elapsed == 0:
                    baseline = peak = progress
                elif 0 < elapsed <= HORIZON:
                    peak = max(peak, progress)
            if term or trunc:
                break
        row = {
            "direction": direction,
            "start": start,
            "decisions": i,
            "outcome": info["outcome"],
            "finished": info["finished"],
            "finish_s": info["race_time"] if info["finished"] else None,
            "progress_m": progress,
            "completion": benchmark.completion(info["finished"], initial_km, float(obs[KM])),
        }
        if start is None:
            return {**row, "status": "clean"}
        if not forced:
            status = "unreachable"
        elif forced < width:
            status = "partial"
        else:
            status = "effective" if changed else "no_op"
        gain = peak - baseline if baseline is not None else None
        return {
            **row,
            "status": status,
            "prefix_matched": True,
            "forced": forced,
            "changed": changed,
            "release_m": baseline,
            "peak_gain_12s_m": gain,
            "local_100m": gain >= 100 if gain is not None else None,
        }

    clean = race()
    rows = [clean]
    for start in starts:
        for direction in ("left", "right"):
            row = race(start, direction)
            if not row["changed"] and any(
                clean[k] != row[k] for k in ("decisions", "outcome", "progress_m", "finish_s")
            ):
                raise RuntimeError("unchanged trial diverged from clean")
            rows.append(row)
    return rows


def paired(rows):
    """Match conditions across models, not clean successes or individual decisions."""

    def index(model):
        return {
            (r["track"], r["kart"], r["start"], r["direction"]): r
            for r in rows
            if r["model"] == model
        }

    def label(expert_ok, generalist_ok):
        if expert_ok and generalist_ok:
            return "both"
        if expert_ok or generalist_ok:
            return "expert_only" if expert_ok else "generalist_only"
        return "neither"

    expert, generalist = index("expert"), index("generalist")
    if expert.keys() != generalist.keys() or len(rows) != 2 * len(expert):
        raise ValueError("missing or duplicate pair")
    finishes, local, deltas = Counter(), Counter(), []
    for key, a in expert.items():
        b = generalist[key]
        finishes[label(a["finished"], b["finished"])] += 1
        if a["finished"] and b["finished"]:
            deltas.append(b["finish_s"] - a["finish_s"])
        if a["status"] == b["status"] == "effective":
            local[label(a["local_100m"], b["local_100m"])] += 1
    return {
        "pairs": len(expert),
        "finish": finishes,
        "both_effective": sum(local.values()),
        "local_100m": local,
        "mean_generalist_minus_expert_s": mean(deltas) if deltas else None,
    }


def scope(home_only: bool):
    return ((benchmark.HOME_TRACK,), (0,)) if home_only else (TRACKS, KARTS)


def stress_suite(track, kart):
    """Use v1 severity levels, not its previously inspected random streams or scores."""
    tasks = benchmark.suite_v1(track).select(
        ("sticky-actions", "action-noise", "action-delay", "random-start", "flying-start")
    )
    return benchmark.Suite(
        "driving-stress-v1",
        track,
        tuple(replace(task, kart=kart, seed=20_000 + task.seed) for task in tasks),
    )


def stress_races(suite, policy, factory):
    """Record the difference between a proposal and what reaches the simulator."""
    counts = []
    proposed = None

    class Applied(gym.Wrapper):
        def reset(self, **kwargs):
            counts.append(0)
            return self.env.reset(**kwargs)

        def step(self, action):
            counts[-1] += int(not np.array_equal(action, proposed))
            return self.env.step(action)

    def act(obs):
        nonlocal proposed
        result = policy(obs)
        proposed = np.asarray(result).reshape(-1).copy()
        return result

    trials = benchmark.run(suite, act, None, lambda task, home: Applied(factory(task, home)))
    episodes = [(run.task.name, ep) for run in trials for ep in run.episodes]
    return [
        {"condition": name, **ep.to_json(), "changed": changed}
        for (name, ep), changed in zip(episodes, counts, strict=True)
    ]


def panel(
    expert: Path,
    generalist: Path,
    out: Path = Path("runs/panel-r2"),
    starts: tuple[int, ...] = (100,),
    width: int = WINDOW,
    engine: Engine = "native",
    regression: bool = False,
    stress: bool = False,
    home_only: bool = False,
):
    """Trusted local state checkpoints only. --regression selects the historical five windows."""
    if out.exists() or out.is_symlink():
        raise FileExistsError(out)
    if stress and (regression or starts != (100,) or width != WINDOW):
        raise ValueError("stress uses separate tasks, not steering windows")
    if regression:
        if starts != (100,) or width != WINDOW:
            raise ValueError("do not combine --regression with custom windows")
        starts = STARTS
    if not starts or min(starts) < 0 or len(set(starts)) != len(starts) or width < 1:
        raise ValueError("need distinct non-negative starts and a positive width")
    import torch

    from kartsim_gym.baselines import ppo

    torch.set_num_threads(1)
    tracks, karts = scope(home_only)
    ws = runtime.workspace(tracks, auto_setup=False, allow_node_download=False)
    if ws.upstream.commit != KARTSIM_COMMIT:
        raise ValueError("requires pinned simulator")
    profiles = ws.client / "kart-profiles.json"
    prepared = json.loads(profiles.read_text())["profiles"]
    if missing := [k for k in karts if str(k) not in prepared]:
        raise ValueError(f"missing prepared kart profiles: {missing}")
    checkpoints = {"expert": expert, "generalist": generalist}
    hashes = {name: file_sha256(path) for name, path in checkpoints.items()}
    rows = []
    begin = time.monotonic()
    for name, path in checkpoints.items():
        model, _ = ppo.load(path)
        policy = model.eval().as_policy(deterministic=True)
        for track in tracks:
            for kart in karts:
                if stress:
                    factory = benchmark.kartsim_env_factory(ws, engine)
                    for row in stress_races(stress_suite(track, kart), policy, factory):
                        rows.append({"model": name, "track": track, "kart": kart, **row})
                    continue
                with KartSimEnv(
                    track,
                    config=EnvConfig(kart=kart),
                    mode="eval",
                    engine=engine,
                    engine_fallback=False,
                    workspace=ws,
                    auto_setup=False,
                ) as env:
                    for row in evaluate(env, policy, starts, width):
                        rows.append({"model": name, "track": track, "kart": kart, **row})
            print(name, track, len(rows), flush=True)
    report = {
        "schema": "state-driving-panel-v1",
        "split": "development",
        "external_rescue": False,
        "pin": KARTSIM_COMMIT,
        "engine": engine,
        "decision_s": DT,
        "checkpoint_sha256": hashes,
        "profile_sha256": file_sha256(profiles),
        "track_sha256": {t: file_sha256(ws.track_file(t)) for t in tracks},
        "wall_s": time.monotonic() - begin,
        "decisions": sum(r["decisions"] for r in rows),
        "rows": rows,
    }
    if stress:
        report["schema"] = "state-driving-stress-v1"
        report["suites"] = [stress_suite(t, k).definition() for t in tracks for k in karts]
    else:
        report.update(seed=SEED, starts=starts, width=width)
        report["pairs"] = {
            "clean": paired([r for r in rows if r["start"] is None]),
            "forced": paired([r for r in rows if r["start"] is not None]),
        }
    text = json.dumps(report, indent=2, allow_nan=False)
    out.mkdir(parents=True, exist_ok=False)
    (out / "summary.json").write_text(text + "\n")
    print(report.get("pairs", {"episodes": len(rows)}))


if __name__ == "__main__":
    tyro.cli(panel)
