"""Observable feedback must never change the delay line itself."""

from dataclasses import replace
from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest


@pytest.fixture
def study(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import delay_recovery

    return delay_recovery


def test_forecast_only_changes_previous_command(study):
    obs = np.arange(82, dtype=np.float32)
    copy = obs.copy()
    prediction = study.forecast(obs, [(2, 1, 0, 1, 1), (3, 2, 1, 0, 0)])
    np.testing.assert_array_equal(obs, copy)
    copy[study.PREV : study.PREV + 5] = [-2, -1, 1, 0, 0]
    np.testing.assert_array_equal(prediction, copy)


class Wall(gym.Env):
    def __init__(self, wall):
        self.wall = wall

    def reset(self, *, seed=None, options=None):
        self.i = 0
        return np.zeros(82, np.float32), {}

    def step(self, action):
        self.i += 1
        obs = np.zeros(82, np.float32)
        obs[self.wall] = self.i >= 3
        return obs, 0, self.i == 8, False, {"progress": self.i, "race_time": 0.032 * self.i}


def left(obs):
    return np.array([[1, 1, 0, 0, 0]])


def test_pending_commands_survive_contact(study):
    env = Wall(study.rf.WALL)
    ref, _ = study.drive(env, left, 2, "baseline")
    fork, counts = study.drive(env, left, 2, "release", ref[:3])
    assert ref[:3] == fork[:3]
    assert counts["changed_proposals"] == 5
    assert fork[3].proposed != ref[3].proposed
    assert [s.applied for s in ref[:5]] == [s.applied for s in fork[:5]]
    assert fork[5].applied == fork[3].proposed != ref[5].applied
    assert study.prefix_hash(ref[:3]) == study.prefix_hash(fork[:3])
    assert study.prefix_hash(ref) != study.prefix_hash(fork)


def test_tampered_prefix_rejected(study):
    env = Wall(study.rf.WALL)
    ref, _ = study.drive(env, left, 2, "baseline")
    with pytest.raises(RuntimeError, match="prefix mismatch"):
        study.drive(env, left, 2, "queue", [replace(ref[0], post_obs=b"different")])


@pytest.mark.parametrize("lag", range(7))
def test_infer_only_when_proposals_disambiguate(study, lag):
    estimator = study.EchoDelay()
    x = np.zeros(82, np.float32)
    commands = [(0, 1, 0, 0, 0)] * 4 + [(1, 1, 1, 0, 0)] * 8
    for i, action in enumerate(commands):
        after = study.forecast(x, [commands[max(0, i - lag)]])
        estimator.observe(x, action, after)
        if i < 4:
            assert estimator.estimate is None and not estimator.pending()
        x = after
    assert estimator.estimate == lag
    assert len(estimator.pending()) == lag
