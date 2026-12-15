"""Driving actions: five factorised heads, or one flat id in 0..95.

The flat ids are KartSim's (``kart-train/webclone/rl/action_space.py``) and must not be
re-invented: ids 0..71 are the original three-choice steering layout, 72..95 the
left+right chords added later. Models and fingering files depend on this numbering.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

HEADS = (4, 3, 2, 2, 2)
"""steer (none, left, right, both), accel (none, forward, back), drift, booster, exceed."""
HEAD_NAMES = ("steer", "accel", "drift", "booster", "exceed")
N_ACTIONS = 96

STEER = ("none", "left", "right", "both")
ACCEL = ("none", "forward", "back")


def encode(choices: ArrayLike) -> NDArray[np.uint8]:
    """``[..., 5]`` head choices -> flat action ids (uint8)."""
    a = np.asarray(choices, dtype=np.int64)
    if a.shape[-1] != len(HEADS):
        raise ValueError(f"expected a trailing dimension of {len(HEADS)} heads, got {a.shape}")
    if np.any(a < 0) or np.any(a >= np.asarray(HEADS)):
        raise ValueError(f"head choice out of range {HEADS}: {a}")
    steer, accel, drift, boost, exceed = np.moveaxis(a, -1, 0)
    old = steer + 3 * accel + 9 * drift + 18 * boost + 36 * exceed
    both = 72 + accel + 3 * drift + 6 * boost + 12 * exceed
    return np.where(steer == 3, both, old).astype(np.uint8)


def decode(action: int) -> tuple[int, int, int, int, int]:
    """Flat action id -> head choices."""
    action = int(action)
    if not 0 <= action < N_ACTIONS:
        raise ValueError(f"invalid driving action {action}")
    if action >= 72:
        chord = action - 72
        return (3, chord % 3, chord // 3 % 2, chord // 6 % 2, chord // 12 % 2)
    return (action % 3, action // 3 % 3, action // 9 % 2, action // 18 % 2, action // 36 % 2)


def decode_many(actions: ArrayLike) -> NDArray[np.int64]:
    a = np.asarray(actions, dtype=np.int64).ravel()
    return np.array([decode(int(x)) for x in a], dtype=np.int64).reshape(
        *np.shape(actions), len(HEADS)
    )


FORWARD = int(encode([0, 1, 0, 0, 0]))
"""Hold the accelerator, nothing else."""
