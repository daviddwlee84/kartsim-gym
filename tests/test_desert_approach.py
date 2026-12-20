"""First approach only: trigger from past progress and keep every paired arm."""

from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def study(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import desert_approach

    return desert_approach


class Race:
    def __init__(self, progress):
        self.progress = progress

    def reset(self, *, seed):
        self.i = 0
        return np.array([0]), {}

    def step(self, command):
        self.i += 1
        info = {
            "progress": self.progress[self.i],
            "episode_steps": self.i,
            "outcome": "fell",
            "finished": False,
        }
        return np.array([self.i]), 0, self.i == len(self.progress) - 1, False, info


def act(obs):
    return np.array([[1, 1, obs[0, 0] % 2, 0, 0]])


def inputs(study):
    progress = [0, 2799, 2800, 2790, 2801, *range(2802, 2812)]
    packets = [("start", np.array([0]), 0)]
    for i, p in enumerate(progress[1:], 1):
        a = int(study.actions.encode(act(np.array([[i - 1]])))[0])
        packets.append((a, np.array([i]), p))
    return Race(progress), packets


def test_trigger_is_live_one_shot_and_only_changes_steering(study):
    env, packets = inputs(study)
    row, tape, _ = study.trial(env, act, "right", packets, [25])
    assert (row["offset"], row["trigger_m"], row["changed"]) == (2, 2800, 8)
    for i, command in enumerate(tape):
        steer, *other = study.actions.decode(command)
        assert steer == (2 if 2 <= i < 10 else 1)
        assert other == [1, i % 2, 0, 0]


@pytest.mark.parametrize("rescue", [1, 4])
def test_missed_first_approach_is_not_retried(study, rescue):
    env, packets = inputs(study)
    row, _, _ = study.trial(env, act, "right", packets, [rescue])
    assert row["offset"] is None and row["changed"] == 0 and not row["requested"]


def test_noop_stays_in_grid_and_must_reproduce_control(study):
    env, packets = inputs(study)
    row, _, _ = study.trial(env, act, "left", packets, [25])
    assert row["changed"] == 0 and row["requested"] == [1] * 8
    row["rescue_ticks"] = [25]
    study.check_pair(row, row.copy())
    with pytest.raises(ValueError, match="no-op drift"):
        study.check_pair(row, dict(row, rescue_ticks=[26]))
    with pytest.raises(ValueError, match="post-rescue"):
        study.check_pair(row, dict(row, rescue_ticks=[4]))


def test_prefix_includes_observation_at_trigger(study):
    env, packets = inputs(study)
    packets[2][1][0] = 42
    with pytest.raises(ValueError, match="pre-pulse state"):
        study.trial(env, act, "right", packets, [])


@pytest.mark.parametrize("tick", [5, 6])
def test_strict_progress_excludes_rescue_decision_and_later_finish(study, tick):
    result = study.measure([0, 2799, 2850, 2851, 4000], [tick], "finished")
    assert not result["strict_pass"] and not result["strict_finish"]
    passed = study.measure([0, 2850.1, 2719], [3], "fell")
    assert passed["strict_pass"] and not passed["strict_finish"]
    clean = study.measure([0, 2851], [], "finished")
    assert clean["strict_pass"] and clean["strict_finish"]
