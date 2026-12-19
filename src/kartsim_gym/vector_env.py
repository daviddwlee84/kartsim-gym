"""``KartSimVectorEnv``: many races in a few env-server processes, as a Gymnasium ``VectorEnv``.

Each worker process simulates ``envs_per_worker`` races; a step sends every worker its
actions first and then reads the answers, so the workers simulate in parallel.
With ``extra_tracks``, workers cycle through the home track and the extra tracks.
``home_weight`` is the number of home workers per one of each other track.
With ``extra_karts``, each kart (starting with ``config.kart``) gets a full weighted
track cycle. Worker assignments stay fixed across resets. Automatic workspace setup
prepares these profiles; callers supplying a workspace must prepare them first.
``lap_length`` and ``laps`` refer to worker 0. Worker
``i`` is seeded with ``seed * 100 + i`` like KartSim's trainer.

Autoreset is ``SAME_STEP`` (what the simulator does natively): when a race ends, the
returned observation is already the first one of the next episode, and the last
observation of the finished episode is in ``infos["final_obs"]`` (mask ``infos["_final_obs"]``).

Per-step ``infos`` always hold ``progress`` (m), ``race_time`` (s) and ``episode_steps``;
for races that ended this step, ``infos["episode"]`` holds ``r`` (return), ``l`` (length),
``t`` (race seconds) and ``outcome`` / ``finished``, masked by ``infos["_episode"]``.
"""

from __future__ import annotations

import contextlib
from pathlib import Path
from typing import Any

import numpy as np
from gymnasium.vector import AutoresetMode, VectorEnv
from gymnasium.vector.utils import batch_space
from numpy.typing import NDArray

from kartsim_gym import runtime, spaces
from kartsim_gym.backend import Engine, KRL1Process
from kartsim_gym.build import Workspace
from kartsim_gym.config import EnvConfig, Mode, preset
from kartsim_gym.protocol import OUTCOMES, StepBlock


def assign_tracks(
    track: str, extra_tracks: tuple[str, ...], workers: int, home_weight: int = 1
) -> tuple[str, ...]:
    """One fixed track per process, with optional home-track rehearsal."""
    tracks = (track, *extra_tracks)
    if any(not t.strip() for t in tracks) or len(set(tracks)) != len(tracks):
        raise ValueError("training tracks must be non-empty and distinct")
    if home_weight < 1 or (not extra_tracks and home_weight != 1):
        raise ValueError("home_weight must be positive and requires extra_tracks when not 1")
    slots = home_weight + len(extra_tracks)
    if workers < 1 or workers % slots:
        raise ValueError(
            f"num_workers must be a positive multiple of the weighted track count ({slots})"
        )
    return ((track,) * home_weight + extra_tracks) * (workers // slots)


def assign_karts(
    kart: int, extra_karts: tuple[int, ...], workers: int, track_slots: int = 1
) -> tuple[int, ...]:
    """Give each kart one full weighted track cycle before repeating the block."""
    karts = (kart, *extra_karts)
    if extra_karts and (
        any(type(k) is not int or k < 0 for k in karts) or len(set(karts)) != len(karts)
    ):
        raise ValueError("training kart IDs must be distinct non-negative integers")
    slots = track_slots * len(karts)
    if slots < 1 or workers < 1 or workers % slots:
        raise ValueError(
            f"num_workers must be a positive multiple of the weighted track x kart count ({slots})"
        )
    return tuple(k for k in karts for _ in range(track_slots)) * (workers // slots)


class KartSimVectorEnv(VectorEnv):
    metadata = {  # noqa: RUF012  (Gymnasium declares it as an instance attribute)
        "autoreset_mode": AutoresetMode.SAME_STEP,
        "render_modes": [],
    }

    def __init__(
        self,
        track: str = "village_R01",
        *,
        extra_tracks: tuple[str, ...] = (),
        extra_karts: tuple[int, ...] = (),
        home_weight: int = 1,
        num_workers: int = 1,
        envs_per_worker: int = 8,
        config: EnvConfig | str = "default",
        mode: Mode = "train",
        engine: Engine = "js",
        engine_fallback: bool = False,
        action_mode: spaces.ActionMode = "multidiscrete",
        seed: int = 0,
        workspace: Workspace | None = None,
        auto_setup: bool = True,
        log_dir: Path | None = None,
    ):
        if num_workers < 1 or envs_per_worker < 1:
            raise ValueError("num_workers and envs_per_worker must be >= 1")
        self.track = track
        self.worker_tracks = assign_tracks(track, extra_tracks, num_workers, home_weight)
        self.config = preset(config) if isinstance(config, str) else config
        self.extra_karts = extra_karts
        self.worker_karts = assign_karts(
            self.config.kart, extra_karts, num_workers, home_weight + len(extra_tracks)
        )
        self.mode: Mode = mode
        self.engine_requested: Engine = engine
        self.engine_fallback = engine_fallback
        self.action_mode: spaces.ActionMode = action_mode
        self.num_workers, self.envs_per_worker = num_workers, envs_per_worker
        self.num_envs = num_workers * envs_per_worker
        self.workspace = workspace or runtime.workspace(
            (track, *extra_tracks), auto_setup=auto_setup
        )
        if workspace is None and auto_setup and extra_karts:
            self.workspace.kart_profiles((self.config.kart, *extra_karts))
        self.log_dir = log_dir
        self.single_observation_space = spaces.observation_space()
        self.single_action_space = spaces.action_space(action_mode)
        self.observation_space = batch_space(self.single_observation_space, self.num_envs)
        self.action_space = batch_space(self.single_action_space, self.num_envs)
        self._seed = seed
        self.workers: list[KRL1Process] = []
        self._returns = np.zeros(self.num_envs, dtype=np.float64)
        self._lengths = np.zeros(self.num_envs, dtype=np.int64)
        self._started = False

    # ---- process management ---------------------------------------------------------
    def _spawn(self) -> None:
        self._close_workers()
        self._started = False
        try:
            for i, track in enumerate(self.worker_tracks):
                kart = self.worker_karts[i]
                worker = KRL1Process(
                    self.workspace,
                    track,
                    self.envs_per_worker,
                    self._seed * 100 + i,
                    self.config if kart == self.config.kart else self.config.replace(kart=kart),
                    mode=self.mode,
                    engine=self.engine_requested,
                    fallback=self.engine_fallback,
                    log_dir=self.log_dir,
                )
                self.workers.append(worker)
        except BaseException:
            self._close_workers()
            raise

    @property
    def engines(self) -> set[str]:
        return {w.engine for w in self.workers}

    @property
    def lap_length(self) -> float:
        return self.workers[0].lap_length if self.workers else float("nan")

    @property
    def laps(self) -> int:
        return self.workers[0].laps if self.workers else 0

    # ---- VectorEnv API ----------------------------------------------------------------
    def reset(
        self, *, seed: int | list[int] | None = None, options: dict[str, Any] | None = None
    ) -> tuple[NDArray[np.float32], dict[str, Any]]:
        if isinstance(seed, list):
            seed = seed[0]
        if seed is not None:
            self._seed = int(seed)
            self._np_random_seed = int(seed)
        if seed is not None or not self.workers:
            self._spawn()
        obs = np.concatenate([w.reset() for w in self.workers])
        self._returns[:] = 0
        self._lengths[:] = 0
        self._started = True
        return obs, {}

    def step(
        self, actions: Any
    ) -> tuple[
        NDArray[np.float32],
        NDArray[np.float64],
        NDArray[np.bool_],
        NDArray[np.bool_],
        dict[str, Any],
    ]:
        if not self._started:
            raise RuntimeError("call reset() before step()")
        flat = spaces.to_flat(actions, self.action_mode, self.num_envs)
        k = self.envs_per_worker
        for i, worker in enumerate(self.workers):
            worker.step_async(flat[i * k : (i + 1) * k])
        blocks = [worker.step_wait() for worker in self.workers]
        return self._merge(blocks)

    def _merge(self, blocks: list[StepBlock]):
        cat = lambda name: np.concatenate([getattr(b, name) for b in blocks])  # noqa: E731
        obs, final_obs = cat("obs"), cat("final_obs")
        reward = cat("reward").astype(np.float64)
        done = cat("done")
        terminated, truncated = done == 1, done == 2
        ended = terminated | truncated
        self._returns += reward
        self._lengths += 1
        progress, race_ms, steps, outcome = (
            cat("progress"),
            cat("race_ms"),
            cat("steps"),
            cat("outcome"),
        )
        infos: dict[str, Any] = {
            "progress": progress,
            "race_time": race_ms / 1000.0,
            "episode_steps": steps,
        }
        if ended.any():
            infos["final_obs"] = np.where(ended[:, None], final_obs, 0.0).astype(np.float32)
            infos["_final_obs"] = ended
            infos["episode"] = {
                "r": np.where(ended, self._returns, 0.0),
                "l": np.where(ended, self._lengths, 0),
                "t": np.where(ended, race_ms / 1000.0, 0.0),
                "outcome": np.array(
                    [OUTCOMES[o] if e else "" for o, e in zip(outcome, ended, strict=True)]
                ),
                "finished": ended & (outcome == 1),
                "progress": np.where(ended, progress, 0.0),
            }
            infos["_episode"] = ended
            self._returns[ended] = 0
            self._lengths[ended] = 0
        return obs, reward, terminated, truncated, infos

    def telemetry(self) -> dict[str, float]:
        """Driving check-up of worker 0 race 0's last finished episode."""
        return self.workers[0].telemetry() if self.workers else {}

    def _close_workers(self) -> None:
        for worker in self.workers:
            with contextlib.suppress(Exception):
                worker.close()
        self.workers = []

    def close_extras(self, **kwargs: Any) -> None:
        self._close_workers()
