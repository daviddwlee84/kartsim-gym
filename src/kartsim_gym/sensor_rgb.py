"""Current road-ray observations as RGB pixels, not a camera or a track map.

Only the 11 distance/drop pairs contribute to the image. No kart state (including
speed and previous controls), future gates, finish context, reward, HUD, assets or
telemetry. The space between rays and behind the agent is unknown, not free road.
"""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np
from numpy.typing import NDArray

from kartsim_gym.observation import RAY_DEGREES, RAYS, index
from kartsim_gym.protocol import OBS_DIM

_ANGLES = np.deg2rad(RAY_DEGREES)
_DIRECTIONS = np.stack((-np.cos(_ANGLES), np.sin(_ANGLES)))
_RAYS = slice(index(RAYS[0]), index(RAYS[-1]) + 1)
_TIPS = np.array([[93, 219, 255], [255, 139, 49]], dtype=np.uint8)
_INNER = 5  # Keep even zero-range tips distinct and outside the marker.


def _check_size(size: int) -> None:
    if isinstance(size, bool) or not isinstance(size, int):
        raise TypeError("size must be an integer")
    if not 32 <= size <= 1024:
        raise ValueError("size must be in [32, 1024]")


def sensor_frame(obs: NDArray[np.float32], size: int = 96) -> NDArray[np.uint8]:
    """Project one raw float32 (82,) observation into a fresh square HWC uint8 array.

    Size is an integer in [32, 1024]. The white agent points up (decreasing row);
    positive angles point right (increasing column). From the marker at row 3*size//4,
    column size//2, normalized distances [0, 1] map linearly to radii 5 through
    (size-1)//2 pixels. Rounding loses subpixel changes. Cyan tips mean drop=0,
    orange tips drop=1. Invalid ray values raise rather than being clipped; the
    other 60 features are not read. No interpolation across rays or time.
    """
    _check_size(size)
    if not isinstance(obs, np.ndarray) or obs.dtype != np.float32:
        raise TypeError("expected a float32 observation array")
    if obs.shape != (OBS_DIM,):
        raise ValueError(f"expected a single ({OBS_DIM},) observation")
    distances, drops = obs[_RAYS].reshape(2, -1)
    if not np.all((distances >= 0) & (distances <= 1)):
        raise ValueError("ray distances must be finite and in [0, 1]")
    if not np.all((drops == 0) | (drops == 1)):
        raise ValueError("ray drop flags must be 0 or 1")

    row, col = 3 * size // 4, size // 2
    radius = (size - 1) // 2
    lengths = _INNER + distances * (radius - _INNER)
    # Sample at most half a pixel apart along each ray, then round to the grid.
    samples = np.linspace(_INNER, lengths, 2 * radius + 1)
    dy, dx = np.rint(_DIRECTIONS[:, None, :] * samples).astype(np.intp)
    frame = np.zeros((size, size, 3), dtype=np.uint8)
    frame[row + dy, col + dx] = (45, 108, 148)
    frame[row + dy[-1], col + dx[-1]] = _TIPS[drops.astype(np.intp)]
    frame[row - 2 : row + 2, col] = 255
    frame[row : row + 2, col - 1 : col + 2] = 255
    return frame


class SensorRGB(gym.ObservationWrapper[NDArray[np.uint8], Any, NDArray[np.float32]]):
    """Wrap a single KartSimEnv, replacing raw observations with :func:`sensor_frame`.

    Reset and step each project exactly the observation returned by the base env,
    including its final observation on termination or truncation. No extra steps,
    resets or rendering; actions, reward, episode flags and info pass through.
    """

    def __init__(self, env: gym.Env[NDArray[np.float32], Any], size: int = 96):
        _check_size(size)
        space = env.observation_space
        if (
            not isinstance(space, gym.spaces.Box)
            or space.shape != (OBS_DIM,)
            or space.dtype != np.float32
        ):
            raise ValueError(f"expected a single float32 Box with shape ({OBS_DIM},)")
        super().__init__(env)
        self.size = size
        self.observation_space = gym.spaces.Box(0, 255, (size, size, 3), dtype=np.uint8)

    def observation(self, observation: NDArray[np.float32]) -> NDArray[np.uint8]:
        return sensor_frame(observation, self.size)
