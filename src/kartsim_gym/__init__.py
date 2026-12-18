"""Gymnasium environments for the KartSim KartRider simulator.

>>> import gymnasium as gym, kartsim_gym
>>> env = gym.make("KartSim/TimeAttack-v0", track="village_R01")
>>> vec = kartsim_gym.KartSimVectorEnv("village_R01", num_workers=2, envs_per_worker=32)

The first use clones the pinned KartSim commit, installs its npm packages and downloads
the few resource packs the track needs (about 70 MB) into ``~/.cache/kartsim-gym``.
"""

from importlib.metadata import PackageNotFoundError, version
from typing import Literal

from gymnasium.envs.registration import register

from kartsim_gym._upstream import KARTSIM_COMMIT
from kartsim_gym.config import PRESETS, EnvConfig, preset
from kartsim_gym.env import KartSimEnv
from kartsim_gym.vector_env import KartSimVectorEnv

try:
    __version__ = version("kartsim-gym")
except PackageNotFoundError:  # pragma: no cover - running from a plain source tree
    __version__ = "0.0.0+unknown"

register(
    id="KartSim/TimeAttack-v0",
    entry_point="kartsim_gym.env:KartSimEnv",
    vector_entry_point="kartsim_gym.vector_env:KartSimVectorEnv",
    disable_env_checker=False,
)


def make_eval_env(
    track: str = "village_R01",
    *,
    observation_mode: Literal["state", "sensor_rgb", "camera_rgb"] = "state",
    action_mode: Literal["multidiscrete", "discrete"] = "multidiscrete",
    auto_setup: bool = True,
):
    """Compare three observations on the same JS official-start task, without fallback."""
    if observation_mode == "camera_rgb":
        from kartsim_gym.camera_rgb import CameraRGBEnv

        return CameraRGBEnv(track, action_mode=action_mode, auto_setup=auto_setup)
    if observation_mode not in ("state", "sensor_rgb"):
        raise ValueError(f"unknown observation_mode: {observation_mode}")
    env = KartSimEnv(track, mode="eval", action_mode=action_mode, auto_setup=auto_setup)
    if observation_mode == "sensor_rgb":
        from kartsim_gym.sensor_rgb import SensorRGB

        return SensorRGB(env)
    return env


__all__ = [
    "KARTSIM_COMMIT",
    "PRESETS",
    "EnvConfig",
    "KartSimEnv",
    "KartSimVectorEnv",
    "__version__",
    "make_eval_env",
    "preset",
]
