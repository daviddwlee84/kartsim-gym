"""Gymnasium wrappers that disturb a policy's actions or observations, for robustness tests.

They wrap any single ``gymnasium.Env`` with a ``MultiDiscrete`` or ``Discrete`` action space
(``KartSimEnv`` in either action mode) and keep their own random generator, seeded by
``reset(seed=...)``: the same seed always gives the same disturbance. Without a seed the
first reset seeds it from fresh entropy, like Gymnasium's own ``np_random``.

* :class:`StickyActions` - with probability ``p`` the previous action is applied again
  instead of the new one (Machado et al. 2018, "Revisiting the ALE").
* :class:`ActionNoise` - with probability ``p`` the action is replaced by a uniformly
  random one.
* :class:`DelayedActions` - every action reaches the simulator ``delay`` decisions late
  (latency); the first ``delay`` decisions repeat the episode's first action.
* :class:`ObservationNoise` - zero-mean Gaussian noise (``sigma``, in the simulator's own
  scaled units) on chosen features; by default :data:`SENSOR_FEATURES`.

The ``prev_*`` observation features always echo the action the simulator really applied,
so a policy can in principle notice a disturbance.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from numpy.typing import NDArray

from kartsim_gym import observation

MOTION = (
    "forward_speed",
    "lateral_speed",
    "vertical_speed",
    "yaw_rate",
    "pitch",
    "roll",
    "slip_angle",
)
SENSOR_FEATURES: tuple[str, ...] = MOTION + observation.GATES + observation.RAYS
"""Continuous measurements: kart motion, the next route gates and the road rays (54 of 82).

Flags, gauges, the echo of the previous action and the finish context are left exact."""


class _Seeded(gym.Wrapper):
    """A wrapper with its own generator, reseeded by ``reset(seed=...)``."""

    salt = 0

    def __init__(self, env: gym.Env):
        super().__init__(env)
        self.rng: np.random.Generator | None = None

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[Any, dict[str, Any]]:
        if seed is not None:
            self.rng = np.random.default_rng([int(seed), self.salt])
        elif self.rng is None:
            self.rng = np.random.default_rng()
        return super().reset(seed=seed, options=options)

    @property
    def _rng(self) -> np.random.Generator:
        if self.rng is None:
            raise RuntimeError("call reset() before step()")
        return self.rng


def random_action(space: spaces.Space, rng: np.random.Generator) -> Any:
    """A uniformly random action of a ``MultiDiscrete`` / ``Discrete`` space, from ``rng``."""
    if isinstance(space, spaces.MultiDiscrete):
        return rng.integers(0, space.nvec).astype(space.dtype)
    if isinstance(space, spaces.Discrete):
        return np.int64(space.start + rng.integers(space.n))
    raise TypeError(f"needs a MultiDiscrete or Discrete action space, not {space}")


def _check_probability(p: float) -> float:
    if not 0.0 <= p <= 1.0:
        raise ValueError(f"probability must be in [0, 1], got {p}")
    return float(p)


class StickyActions(_Seeded):
    """With probability ``p`` repeat the previously applied action instead of the new one."""

    salt = 1

    def __init__(self, env: gym.Env, p: float = 0.25):
        super().__init__(env)
        self.p = _check_probability(p)
        self._last: Any = None
        self.repeated = 0
        """Decisions of the current episode where the old action was kept."""

    def reset(self, **kwargs: Any) -> tuple[Any, dict[str, Any]]:
        self._last, self.repeated = None, 0
        return super().reset(**kwargs)

    def step(self, action: Any):
        draw = self._rng.random()  # one draw per decision, also the first: a fixed stream
        if self._last is not None and draw < self.p:
            action = self._last
            self.repeated += 1
        self._last = np.array(action, copy=True)
        return self.env.step(action)


class ActionNoise(_Seeded):
    """With probability ``p`` replace the action with a uniformly random one."""

    salt = 2

    def __init__(self, env: gym.Env, p: float = 0.05):
        super().__init__(env)
        self.p = _check_probability(p)
        self.replaced = 0

    def reset(self, **kwargs: Any) -> tuple[Any, dict[str, Any]]:
        self.replaced = 0
        return super().reset(**kwargs)

    def step(self, action: Any):
        rng = self._rng
        noisy = random_action(self.env.action_space, rng)  # always drawn: a fixed stream
        if rng.random() < self.p:
            action = noisy
            self.replaced += 1
        return self.env.step(action)


class DelayedActions(gym.Wrapper):
    """Apply each action ``delay`` decisions late; the first ``delay`` steps repeat the first action."""

    def __init__(self, env: gym.Env, delay: int = 1):
        super().__init__(env)
        if delay < 0:
            raise ValueError(f"delay must be >= 0, got {delay}")
        self.delay = int(delay)
        self._queue: deque[Any] = deque()

    def reset(self, **kwargs: Any) -> tuple[Any, dict[str, Any]]:
        self._queue.clear()
        return super().reset(**kwargs)

    def step(self, action: Any):
        action = np.array(action, copy=True)
        if not self._queue:
            self._queue.extend([action] * self.delay)
        self._queue.append(action)
        return self.env.step(self._queue.popleft())


class ObservationNoise(_Seeded):
    """Add ``N(0, sigma^2)`` to the named observation features (simulator-scaled units)."""

    salt = 3

    def __init__(
        self, env: gym.Env, sigma: float = 0.05, features: Sequence[str] = SENSOR_FEATURES
    ):
        super().__init__(env)
        if sigma < 0:
            raise ValueError(f"sigma must be >= 0, got {sigma}")
        self.sigma = float(sigma)
        self.features = tuple(features)
        self.index = np.array([observation.index(name) for name in self.features], dtype=np.int64)

    def _noisy(self, obs: NDArray[np.float32]) -> NDArray[np.float32]:
        out = np.array(obs, dtype=np.float32, copy=True)
        noise = self._rng.normal(0.0, self.sigma, size=self.index.shape)
        out[..., self.index] += noise.astype(np.float32)
        return out

    def reset(self, **kwargs: Any) -> tuple[Any, dict[str, Any]]:
        obs, info = super().reset(**kwargs)
        return self._noisy(obs), info

    def step(self, action: Any):
        obs, reward, terminated, truncated, info = self.env.step(action)
        return self._noisy(obs), reward, terminated, truncated, info


WRAPPERS: dict[str, type[gym.Wrapper]] = {
    "sticky": StickyActions,
    "action_noise": ActionNoise,
    "delay": DelayedActions,
    "obs_noise": ObservationNoise,
}
"""Disturbance name -> wrapper class (used by :mod:`kartsim_gym.benchmark`)."""


def disturb(env: gym.Env, kind: str, **params: Any) -> gym.Env:
    """``env`` wrapped in the named disturbance (see :data:`WRAPPERS`)."""
    try:
        wrapper = WRAPPERS[kind]
    except KeyError:
        raise ValueError(f"unknown disturbance {kind!r}; choose from {sorted(WRAPPERS)}") from None
    return wrapper(env, **params)
