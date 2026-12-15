"""Gymnasium environments for the KartSim KartRider simulator.

>>> import gymnasium as gym, kartsim_gym
>>> env = gym.make("KartSim/TimeAttack-v0", track="village_R01")
>>> vec = kartsim_gym.KartSimVectorEnv("village_R01", num_workers=2, envs_per_worker=32)

The first use clones the pinned KartSim commit, installs its npm packages and downloads
the few resource packs the track needs (about 70 MB) into ``~/.cache/kartsim-gym``.
"""

from importlib.metadata import PackageNotFoundError, version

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

__all__ = [
    "KARTSIM_COMMIT",
    "PRESETS",
    "EnvConfig",
    "KartSimEnv",
    "KartSimVectorEnv",
    "__version__",
    "preset",
]
