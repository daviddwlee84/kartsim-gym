"""Observation and action spaces shared by the single and vector environments."""

from __future__ import annotations

from typing import Literal

import numpy as np
from gymnasium import spaces
from numpy.typing import NDArray

from kartsim_gym import actions
from kartsim_gym.protocol import OBS_DIM

ActionMode = Literal["multidiscrete", "discrete"]


def observation_space() -> spaces.Box:
    return spaces.Box(-1000.0, 1000.0, shape=(OBS_DIM,), dtype=np.float32)


def action_space(mode: ActionMode) -> spaces.Space:
    if mode == "multidiscrete":
        return spaces.MultiDiscrete(np.array(actions.HEADS, dtype=np.int64))
    if mode == "discrete":
        return spaces.Discrete(actions.N_ACTIONS)
    raise ValueError(f"action_mode must be 'multidiscrete' or 'discrete', not {mode!r}")


def to_flat(batch: object, mode: ActionMode, num_envs: int) -> NDArray[np.uint8]:
    """Policy actions for ``num_envs`` races -> KRL1 flat action ids."""
    a = np.asarray(batch)
    if mode == "multidiscrete":
        a = a.reshape(num_envs, len(actions.HEADS))
        return actions.encode(a)
    a = a.reshape(num_envs).astype(np.int64)
    if np.any(a < 0) or np.any(a >= actions.N_ACTIONS):
        raise ValueError(f"discrete actions must be in [0, {actions.N_ACTIONS}): {a}")
    return a.astype(np.uint8)
