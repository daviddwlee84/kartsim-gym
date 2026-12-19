"""Synthetic SAME_STEP vectors; no simulator or training required."""

from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def pilot(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1]))
    from scripts import stall_penalty

    return stall_penalty


def step(transform, progress, outcomes=None, truncated=None):
    n = len(progress)
    rewards = np.full(n, 2.5)
    info = {"progress": np.array(progress, dtype=float)}
    cut = np.zeros(n, dtype=bool) if truncated is None else np.array(truncated)
    term = np.zeros(n, dtype=bool)
    if outcomes is not None:
        term = (np.array(outcomes) != "") & ~cut
        info["episode"] = {"outcome": np.array(outcomes)}
        info["final_obs"] = np.zeros((n, 82))
    result = transform(rewards, term, cut, info, np.ones((n, 82)))
    np.testing.assert_array_equal(rewards, 2.5)
    assert result.shape == rewards.shape
    return result - rewards


@pytest.mark.parametrize("arm", ["identity", "penalty", "penalty_bonus"])
def test_eligible_vs_applied_and_slot_independence(pilot, arm):
    penalty, bonus = pilot.ARMS[arm]
    transform = pilot.StallReward(7, penalty, bonus)
    for _ in range(pilot.WINDOW + 1):
        step(transform, [20] * 7)
    result = step(
        transform,
        [120] * 7,
        ["stuck", "noProgress", "fell", "finished", "truncated", "stuck", ""],
        [False, False, False, False, True, True, False],
    )
    np.testing.assert_array_equal(result, [penalty, penalty, 0, 0, 0, 0, bonus])
    assert transform.counts["stalls"] == 2
    assert transform.counts["penalties"] == (2 if penalty else 0)
    assert transform.counts["recoveries"] == 1
    assert transform.counts["bonuses"] == (1 if bonus else 0)
    # No credit for crossing in the next episode, nor a second payment in the same one.
    np.testing.assert_array_equal(step(transform, [200] * 7), 0)
    for _ in range(pilot.WINDOW):
        step(transform, [200] * 7)
    np.testing.assert_array_equal(step(transform, [300] * 7), [bonus] * 6 + [0])
    assert transform.counts["windows"] == 13


def test_no_launch_wall_motion_short_pause_or_reset_history(pilot):
    transform = pilot.StallReward(4, -3, 1)
    for i in range(pilot.WINDOW + 1):
        outcomes = ["", "", "", "fell"] if i == 1 else None
        step(transform, [0, 20 + 5 * (i % 2), 10 if i == 0 else 20, 20], outcomes)
    np.testing.assert_array_equal(step(transform, [150] * 4), 0)
    assert transform.counts["windows"] == 0


def test_exact_gain_and_inclusive_horizon_without_refresh(pilot):
    transform = pilot.StallReward(2, -3, 1)
    for _ in range(pilot.WINDOW + 1):
        step(transform, [20, 20])
    for _ in range(pilot.HORIZON - 1):
        step(transform, [20, 20])
    np.testing.assert_array_equal(step(transform, [120, 119.99]), [1, 0])
    np.testing.assert_array_equal(step(transform, [121, 120]), 0)
    assert transform.counts["windows"] == 2
    assert transform.counts["bonuses"] == 1


def test_standing_uses_ending_step_but_never_next_episode(pilot):
    class FakeEnv:
        def reset(self, seed):
            self.steps = 0
            return np.zeros((2, 82)), {}

        def step(self, action):
            self.steps += 1
            first = self.steps == 1
            info = {
                "progress": np.array([3, 99] if first else [180, 100]),
                "episode": {"outcome": ["stuck", ""] if first else ["", "truncated"]},
            }
            return action, None, np.array([first, False]), np.array([False, not first]), info

    trial = pilot.standing(FakeEnv(), lambda obs: obs, 7)
    assert trial["peak_m"] == [3, 100]
    assert trial["outcomes"] == ["stuck", "truncated"]
