"""Stable-Baselines3 ``VecEnv`` over :class:`~kartsim_gym.KartSimVectorEnv` (needs the ``sb3`` extra).

SB3 does not consume Gymnasium ``VectorEnv`` objects, and wrapping every race in its own
process (``SubprocVecEnv``) would throw away the simulator's batching. This adapter keeps
one env-server process per worker and translates the conventions:

* ``infos[i]["terminal_observation"]`` and ``infos[i]["TimeLimit.truncated"]`` at episode end;
* ``infos[i]["episode"] = {"r", "l", "t"}`` so SB3 logs ``rollout/ep_rew_mean``;
* ``infos[i]["is_success"]`` = finished the race, logged as ``rollout/success_rate``.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from stable_baselines3.common.vec_env.base_vec_env import VecEnv, VecEnvIndices, VecEnvStepReturn

from kartsim_gym.vector_env import KartSimVectorEnv


class KartSimSB3VecEnv(VecEnv):
    def __init__(self, env: KartSimVectorEnv | None = None, **kwargs: Any):
        self.env = env if env is not None else KartSimVectorEnv(**kwargs)
        super().__init__(
            self.env.num_envs, self.env.single_observation_space, self.env.single_action_space
        )
        self._actions: np.ndarray | None = None
        self._seed: int | None = None

    def reset(self):
        obs, _ = self.env.reset(seed=self._seed)
        self._seed = None
        return obs

    def seed(self, seed: int | None = None) -> Sequence[int | None]:  # type: ignore[override]
        self._seed = seed
        return [seed] * self.num_envs

    def step_async(self, actions: np.ndarray) -> None:
        self._actions = actions

    def step_wait(self) -> VecEnvStepReturn:
        assert self._actions is not None
        obs, reward, terminated, truncated, info = self.env.step(self._actions)
        dones = terminated | truncated
        infos: list[dict[str, Any]] = [{} for _ in range(self.num_envs)]
        if dones.any():
            episode = info["episode"]
            for i in np.nonzero(dones)[0]:
                infos[i] = {
                    "terminal_observation": info["final_obs"][i],
                    "TimeLimit.truncated": bool(truncated[i]),
                    "episode": {
                        "r": float(episode["r"][i]),
                        "l": int(episode["l"][i]),
                        "t": float(episode["t"][i]),
                    },
                    "is_success": bool(episode["finished"][i]),
                    "outcome": str(episode["outcome"][i]),
                    "progress": float(episode["progress"][i]),
                }
        return obs, reward.astype(np.float32), dones, infos

    def close(self) -> None:
        self.env.close()

    def get_attr(self, attr_name: str, indices: VecEnvIndices = None) -> list[Any]:
        return [getattr(self.env, attr_name)] * len(list(self._get_indices(indices)))

    def set_attr(self, attr_name: str, value: Any, indices: VecEnvIndices = None) -> None:
        setattr(self.env, attr_name, value)

    def env_method(
        self,
        method_name: str,
        *method_args: Any,
        indices: VecEnvIndices = None,
        **method_kwargs: Any,
    ) -> list[Any]:
        result = getattr(self.env, method_name)(*method_args, **method_kwargs)
        return [result] * len(list(self._get_indices(indices)))

    def env_is_wrapped(self, wrapper_class: type, indices: VecEnvIndices = None) -> list[bool]:
        return [False] * len(list(self._get_indices(indices)))

    def get_images(self) -> Sequence[np.ndarray | None]:
        return [None] * self.num_envs
