"""``KartSimEnv``: one race as a standard ``gymnasium.Env`` (``KartSim/TimeAttack-v0``).

Use :class:`~kartsim_gym.vector_env.KartSimVectorEnv` for training: it runs many races per
process. This class is for ``check_env``, evaluation, and libraries that want a plain Env.

The simulator resets a finished race by itself. ``step`` returns the finished episode's last
observation, and the next ``reset()`` hands out the already-started next episode without
another round trip. ``reset(seed=...)`` restarts the process, because the simulator's RNG
is seeded only at start: the same seed always gives the same episode.
"""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np
from numpy.typing import NDArray

from kartsim_gym import runtime, spaces
from kartsim_gym.backend import Engine, KRL1Process
from kartsim_gym.build import Workspace
from kartsim_gym.config import EnvConfig, Mode, preset
from kartsim_gym.protocol import OUTCOMES


class KartSimEnv(gym.Env[NDArray[np.float32], Any]):
    metadata = {"render_modes": []}  # noqa: RUF012  (Gymnasium declares it per instance)

    def __init__(
        self,
        track: str = "village_R01",
        *,
        config: EnvConfig | str = "default",
        mode: Mode = "train",
        engine: Engine = "js",
        engine_fallback: bool = False,
        action_mode: spaces.ActionMode = "multidiscrete",
        workspace: Workspace | None = None,
        auto_setup: bool = True,
        render_mode: str | None = None,
    ):
        if render_mode is not None:
            raise ValueError(
                "KartSimEnv has no renderer yet; export a KSV and replay it in KartSim"
            )
        self.track = track
        self.config = preset(config) if isinstance(config, str) else config
        self.mode: Mode = mode
        self.engine: Engine = engine
        self.engine_fallback = engine_fallback
        self.action_mode: spaces.ActionMode = action_mode
        self.workspace = workspace or runtime.workspace((track,), auto_setup=auto_setup)
        self.observation_space = spaces.observation_space()  # ty: ignore[invalid-assignment]
        self.action_space = spaces.action_space(action_mode)
        self._proc: KRL1Process | None = None
        self._seed = 0
        self._next_obs: NDArray[np.float32] | None = None
        self._return = 0.0

    def _spawn(self) -> None:
        if self._proc is not None:
            self._proc.close()
        self._proc = KRL1Process(
            self.workspace,
            self.track,
            1,
            self._seed,
            self.config,
            mode=self.mode,
            engine=self.engine,
            fallback=self.engine_fallback,
        )
        self._next_obs = None

    @property
    def lap_length(self) -> float:
        return self._proc.lap_length if self._proc else float("nan")

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[NDArray[np.float32], dict[str, Any]]:
        super().reset(seed=seed)
        if seed is not None:
            self._seed = int(seed)
        if seed is not None or self._proc is None:
            self._spawn()
        assert self._proc is not None
        if self._next_obs is not None:
            obs, self._next_obs = self._next_obs, None
        else:
            obs = self._proc.reset()[0]
        self._return = 0.0
        return obs, {}

    def step(self, action: Any) -> tuple[NDArray[np.float32], float, bool, bool, dict[str, Any]]:
        if self._proc is None:
            raise RuntimeError("call reset() before step()")
        if self._next_obs is not None:
            raise RuntimeError("the episode is over; call reset()")
        block = self._proc.step(spaces.to_flat(action, self.action_mode, 1))
        reward = float(block.reward[0])
        self._return += reward
        done = int(block.done[0])
        info: dict[str, Any] = {
            "progress": float(block.progress[0]),
            "race_time": float(block.race_ms[0]) / 1000.0,
            "episode_steps": int(block.steps[0]),
        }
        if done:
            outcome = OUTCOMES[int(block.outcome[0])]
            info.update(
                outcome=outcome, finished=outcome == "finished", episode_return=self._return
            )
            self._next_obs = block.obs[0]
            return block.final_obs[0], reward, done == 1, done == 2, info
        return block.obs[0], reward, False, False, info

    def telemetry(self) -> dict[str, float]:
        return self._proc.telemetry() if self._proc else {}

    def close(self) -> None:
        if self._proc is not None:
            self._proc.close()
            self._proc = None
