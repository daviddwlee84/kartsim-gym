"""Current-frame sensor projection, independent of game graphics or a camera."""

import gymnasium as gym
import numpy as np
import pytest

from kartsim_gym import observation, spaces
from kartsim_gym.config import EnvConfig
from kartsim_gym.env import KartSimEnv
from kartsim_gym.protocol import OBS_DIM
from kartsim_gym.sensor_rgb import SensorRGB, sensor_frame


def _obs(distance: float):
    obs = np.zeros(OBS_DIM, dtype=np.float32)
    for angle in observation.RAY_DEGREES:
        obs[observation.index(f"ray{angle:+d}_distance")] = distance
    return obs


def test_axes_range_and_drop_tips() -> None:
    obs = _obs(0.0)
    obs[observation.index("ray-90_distance")] = 0.5
    obs[observation.index("ray+0_distance")] = 1.0
    obs[observation.index("ray+90_drop")] = 1
    frame = sensor_frame(obs)
    assert frame.shape == (96, 96, 3)
    assert frame.dtype == np.uint8
    # At size 96, radii 5, 26 and 47 represent distances 0, 0.5 and 1.
    np.testing.assert_array_equal(frame[72, 48], [255, 255, 255])
    np.testing.assert_array_equal(frame[72, 22], [93, 219, 255])
    np.testing.assert_array_equal(frame[25, 48], [93, 219, 255])
    np.testing.assert_array_equal(frame[72, 53], [255, 139, 49])
    assert not frame[74:].any()
    assert not frame[72, :22].any()


def test_all_drop_flags_visible_even_at_zero_range() -> None:
    obs = _obs(0)
    baseline = sensor_frame(obs, 32)
    for angle in observation.RAY_DEGREES:
        changed = obs.copy()
        changed[observation.index(f"ray{angle:+d}_drop")] = 1
        difference = np.any(sensor_frame(changed, 32) != baseline, axis=2)
        assert difference.sum() == 1


def test_only_rays_matter_and_frames_are_independent() -> None:
    obs = _obs(0.7)
    original = obs.copy()
    frame = sensor_frame(obs, 65)
    np.testing.assert_array_equal(obs, original)
    for name in observation.CAR + observation.GATES + observation.FINISH:
        obs[observation.index(name)] = 1
    again = sensor_frame(obs, 65)
    np.testing.assert_array_equal(frame, again)
    assert not np.shares_memory(frame, again)


@pytest.mark.parametrize("size", [31, 1025, 0, -1, True, 96.0])
def test_invalid_size(size) -> None:
    with pytest.raises((TypeError, ValueError), match="size"):
        sensor_frame(_obs(1), size)
    with pytest.raises((TypeError, ValueError), match="size"):
        SensorRGB(_Race(), size)


@pytest.mark.parametrize("shape, dtype", [((1, OBS_DIM), np.float32), ((OBS_DIM,), np.float64)])
def test_invalid_observation_contract(shape, dtype) -> None:
    env = _Race()
    env.observation_space = gym.spaces.Box(-1, 1, shape, dtype=dtype)
    with pytest.raises(ValueError, match="Box"):
        SensorRGB(env)
    with pytest.raises((TypeError, ValueError), match="observation"):
        sensor_frame(np.zeros(shape, dtype=dtype))


@pytest.mark.parametrize(
    "feature, value",
    [("distance", np.nan), ("distance", -0.1), ("distance", 1.1), ("drop", 0.5), ("drop", np.inf)],
)
def test_invalid_ray(feature, value) -> None:
    obs = _obs(1)
    obs[observation.index(f"ray+90_{feature}")] = value
    with pytest.raises(ValueError, match="ray"):
        sensor_frame(obs)


class _Race(gym.Env):
    def __init__(self, truncated=False):
        self.observation_space = spaces.observation_space()
        self.action_space = gym.spaces.Discrete(2)
        self.truncated = truncated
        self.resets = self.steps = 0

    def reset(self, *, seed=None, options=None):
        self.resets += 1
        self.steps = 0
        return _obs(0.1 * self.resets), {"seed": seed, "options": options}

    def step(self, action):
        self.steps += 1
        done = self.steps == 2
        return (
            _obs(0.5 * self.steps),
            -0.25,
            done and not self.truncated,
            done and self.truncated,
            {"action": action},
        )


@pytest.mark.parametrize("truncated", [False, True])
def test_wrapper_uses_current_and_final_observations(truncated) -> None:
    base = _Race(truncated)
    env = SensorRGB(base, size=64)
    assert env.action_space is base.action_space
    assert env.observation_space.shape == (64, 64, 3)
    frame, info = env.reset(seed=3, options={"test": True})
    assert info == {"seed": 3, "options": {"test": True}}
    assert env.observation_space.contains(frame)
    np.testing.assert_array_equal(frame, sensor_frame(_obs(0.1), 64))
    current, *transition = env.step(1)
    assert transition == [-0.25, False, False, {"action": 1}]
    np.testing.assert_array_equal(current, sensor_frame(_obs(0.5), 64))
    final, *transition = env.step(0)
    assert transition == [-0.25, not truncated, truncated, {"action": 0}]
    assert (base.steps, base.resets) == (2, 1)
    next_frame, _ = env.reset()
    np.testing.assert_array_equal(final, sensor_frame(_obs(1), 64))
    np.testing.assert_array_equal(next_frame, sensor_frame(_obs(0.2), 64))


@pytest.mark.kartsim
def test_short_race(workspace) -> None:
    base = KartSimEnv(
        workspace=workspace, config=EnvConfig(episode_steps=2), action_mode="discrete"
    )
    with SensorRGB(base) as env:
        frame, _ = env.reset(seed=7)
        assert env.observation_space.contains(frame)
        for step in (1, 2):
            frame, _, terminated, truncated, _ = env.step(0)
            assert env.observation_space.contains(frame)
            assert not terminated and truncated == (step == 2)
        frame, _ = env.reset()
        assert env.observation_space.contains(frame)
