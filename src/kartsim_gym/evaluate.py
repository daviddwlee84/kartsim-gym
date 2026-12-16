"""Timed races from the official start, the way KartSim scores a model.

A *policy* here is any callable ``obs[N, 82] -> head choices [N, 5]`` (or flat ids ``[N]``).
Races run in ``eval`` mode: official start, the track's lap count, a 300 s game-time limit.
"""

from __future__ import annotations

import dataclasses
import json
import os
import statistics
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from kartsim_gym import actions as action_ids
from kartsim_gym.backend import Engine, KRL1Process
from kartsim_gym.build import Workspace
from kartsim_gym.config import EnvConfig
from kartsim_gym.protocol import OUTCOMES

Policy = Callable[[NDArray[np.float32]], NDArray[np.int64]]

EVAL_SEED = 999
"""Seed of the one-race env server a timed race runs in."""


@dataclass
class Race:
    outcome: str
    seconds: float | None
    """Race time when finished, else None."""
    progress: float
    decisions: int
    telemetry: dict[str, float] = field(default_factory=dict)
    actions: list[int] = field(default_factory=list, repr=False)
    """Flat action ids, one per decision (for fingering export)."""
    engine: str = "js"
    """The engine that actually ran the race."""

    @property
    def finished(self) -> bool:
        return self.outcome == "finished"


def race(
    policy: Policy,
    workspace: Workspace,
    track: str,
    config: EnvConfig | None = None,
    *,
    engine: Engine = "js",
    fallback: bool = False,
    ksv: Path | None = None,
    ksv_name: str = "kartsim-gym",
    ksv_partial: bool = False,
) -> Race:
    """One race from the official start. ``ksv`` records it as a KartSim ghost file (JS engine only).

    ``engine="native"`` raises when the C++ engine cannot run the race, unless ``fallback``.
    The ghost is written only for a finished race unless ``ksv_partial`` is set.
    """
    config = config or EnvConfig()
    extra: dict[str, str] = {}
    if ksv is not None:
        if engine == "native" and not fallback:
            raise ValueError("a KSV ghost is recorded by the JS engine only; pass engine='js'")
        look = workspace.client / "result_r01.ksv"
        extra = {
            "KART_KSV": str(Path(ksv).resolve()),
            "KART_KSV_LOOK": str(look),
            "KART_KSV_NAME": ksv_name,
            "KART_KSV_KART": str(config.kart),
        }
        if ksv_partial:
            extra["KART_KSV_PARTIAL"] = "1"
        engine = "js"
    with KRL1Process(
        workspace,
        track,
        1,
        EVAL_SEED,
        config,
        mode="eval",
        engine=engine,
        fallback=fallback,
        extra_env=extra,
    ) as proc:
        obs = proc.reset()
        taken: list[int] = []
        while True:
            choice = np.asarray(policy(obs))
            flat = (
                action_ids.encode(choice.reshape(1, -1))
                if choice.size == 5
                else choice.astype(np.uint8).reshape(1)
            )
            taken.append(int(flat[0]))
            block = proc.step(flat)
            if block.done[0]:
                outcome = OUTCOMES[int(block.outcome[0])]
                seconds = float(block.race_ms[0]) / 1000.0 if outcome == "finished" else None
                return Race(
                    outcome,
                    seconds,
                    float(block.progress[0]),
                    len(taken),
                    proc.telemetry(),
                    taken,
                    proc.engine,
                )
            obs = block.obs


@dataclass
class Report:
    track: str
    races: list[Race]

    def summary(self) -> dict[str, Any]:
        times = sorted(r.seconds for r in self.races if r.seconds is not None)
        q = lambda p: times[min(len(times) - 1, int(p * len(times)))] if times else None  # noqa: E731
        return {
            "track": self.track,
            "races": len(self.races),
            "finish_rate": len(times) / max(1, len(self.races)),
            "best_s": times[0] if times else None,
            "p50_s": statistics.median(times) if times else None,
            "p95_s": q(0.95),
            "deterministic_s": self.races[0].seconds if self.races else None,
            "deterministic_outcome": self.races[0].outcome if self.races else None,
            "mean_progress_m": float(np.mean([r.progress for r in self.races]))
            if self.races
            else 0.0,
            "telemetry": self.races[0].telemetry if self.races else {},
        }

    def to_json(self) -> str:
        return json.dumps(self.summary(), indent=2, ensure_ascii=False)


def evaluate(
    deterministic: Policy,
    workspace: Workspace,
    track: str,
    config: EnvConfig | None = None,
    *,
    sampled: Policy | None = None,
    sampled_races: int = 0,
    engine: Engine = "js",
) -> Report:
    """One deterministic race (the reproducible score) plus ``sampled_races`` stochastic ones (robustness)."""
    races = [race(deterministic, workspace, track, config, engine=engine)]
    if sampled is not None:
        races += [
            race(sampled, workspace, track, config, engine=engine) for _ in range(sampled_races)
        ]
    return Report(track, races)


def save_actions(result: Race, path: Path, *, track: str, config: EnvConfig) -> Path:
    """The race's decisions as JSON: enough to replay it bit-exactly with :func:`replay`."""
    payload = {
        "format": "kartsim-gym-actions-v1",
        "track": track,
        "repeat": config.repeat,
        "config": dataclasses.asdict(config),
        "outcome": result.outcome,
        "seconds": result.seconds,
        "actions": result.actions,
    }
    Path(path).write_text(json.dumps(payload), "utf-8")
    return Path(path)


def replay(path: Path, workspace: Workspace) -> Race:
    """Run a saved action sequence open-loop (TAS style) and return the race it produces."""
    payload = json.loads(Path(path).read_text("utf-8"))
    config = EnvConfig(**payload["config"])
    sequence = iter(payload["actions"])

    def scripted(_: NDArray[np.float32]) -> NDArray[np.int64]:
        return np.array([next(sequence, action_ids.FORWARD)], dtype=np.int64)

    return race(scripted, workspace, payload["track"], config)


def cpu_count() -> int:
    affinity = getattr(os, "sched_getaffinity", None)  # Linux: the cores this process may use
    return len(affinity(0)) if affinity else (os.cpu_count() or 1)
