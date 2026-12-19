"""Check fork chronology without starting a simulator or loading any weights."""

from dataclasses import replace
from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest


@pytest.fixture
def forks(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import recovery_forks

    return recovery_forks


class ShortRace(gym.Env):
    def reset(self, *, seed=None, options=None):
        self.n = 0
        return np.zeros(82), {}

    def step(self, action):
        self.n += 1
        obs = np.zeros(82)
        obs[0] = action[0]
        info = {"race_time": self.n * 0.032, "progress": self.n * 3}
        if self.n == 8:
            info["outcome"] = "noProgress"
        return obs, 0, self.n == 8, False, info


def steer(direction):
    return lambda obs: np.array([[direction, 1, 0, 0, 0]])


def test_switch_preserves_or_discards_queued_inputs(forks):
    old = forks.drive(ShortRace(), 20700, steer(1))
    for active, expected in ((True, 2), (False, 0)):
        trace = forks.drive(ShortRace(), 20700, steer(2), prefix=old[:3], disturb=active)
        assert trace[:3] == old[:3]
        assert forks.score(trace, 3, old)["first_change_vs_failure"] == expected
    assert forks.score(old, 3, old)["same_commands"]
    with pytest.raises(RuntimeError, match="prefix mismatch"):
        forks.drive(ShortRace(), 20700, steer(1), prefix=[replace(old[0], post_obs=b"wrong")])


def test_tape_exhaustion_is_not_no_progress_or_success(forks):
    old = forks.drive(ShortRace(), 20402, steer(1))
    trace = forks.drive(ShortRace(), 20402, None, prefix=old[:4], tape=old[:2], disturb=False)
    row = forks.score(trace, 4, old)
    assert row["outcome"] == "tape_exhausted"
    assert row["finish_s"] is None and not row["local_100m"]
    assert not row["same_commands"] and row["first_change_vs_failure"] is None


def test_branch_points_and_terminal_exclusion(forks):
    s = forks.drive(ShortRace(), 20700, steer(1))[0]
    seq = [replace(s, wall=True), replace(s, progress=5900), replace(s, wall=True, progress=6000)]
    assert forks.forks(seq) == {"approach": 2, "wall": None, "wall_plus_32": None}
    assert forks.forks(seq + [s] * 32)["wall_plus_32"] is None
    assert forks.forks(seq + [s] * 33) == {"approach": 2, "wall": 3, "wall_plus_32": 35}


def test_after_cut_progress_does_not_imply_finish(forks):
    s = forks.drive(ShortRace(), 20700, steer(1))[0]
    end = replace(s, progress=s.progress + 100, outcome="noProgress")
    for after, expected in ((375, True), (376, False)):
        seq = [s] * after + [end]
        row = forks.score(seq, 1, seq)
        assert row["local_100m"] is expected
        assert row["finish_s"] is None
