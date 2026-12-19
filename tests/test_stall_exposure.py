"""Check the intervention and offline scoring without launching any races."""

from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def exposure(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1]))
    from scripts import stall_exposure

    return stall_exposure


def test_release_and_terminal_state(exposure):
    class Fake:
        def reset(self, seed):
            self.actions = []
            return np.zeros((1, 82)), {}

        def step(self, action):
            self.actions.append(action[0, 1])
            i = len(self.actions)
            obs = np.ones((1, 82)) if i in (1, 5) else np.zeros((1, 82))
            info = {"progress": np.array([12.0]), "race_time": np.array([i * 0.032])}
            if i == 5:
                info.update(final_obs=np.zeros_like(obs), episode={"outcome": np.array(["stuck"])})
            return obs, np.array([1.0]), np.array([i == 5]), np.array([False]), info

    env = Fake()
    _, phases, transitions = exposure.drive(env, lambda obs: np.ones((1, 5)), 12, 2)
    assert env.actions == [1, 2, 0, 0, 1]
    row, trace = exposure.score(phases, transitions)
    assert row["teacher_resumes_step"] == 5
    assert row["raw_return"] == 5 and row["offline_return"] == 2
    assert row["bonus"] is None and trace["forward_mps"][-1] == 0


@pytest.mark.parametrize("gain,awarded", [(99.9, False), (100, True)])
def test_replay_gain_and_scoring(exposure, gain, awarded):
    transitions = []
    for i, p in enumerate([20] * 33 + [20 + gain, 125]):
        info = {"progress": np.array([p]), "race_time": np.array([0.032 * (i + 1)])}
        if i == 34:
            info["episode"] = {"outcome": np.array(["finished"])}
        transitions.append(
            (np.zeros(1), np.array([i == 34]), np.array([False]), info, np.zeros((1, 82)))
        )
    row, _ = exposure.score(["coast"] * 33 + ["teacher"] * 2, transitions)
    assert row["window"]["step"] == 33
    assert row["counts"]["bonuses"] == int(awarded)
    assert row["offline_return"] == int(awarded)
    if awarded:
        assert row["bonus"]["age"] == 1 and row["bonus"]["gain_m"] == 100
    else:
        assert row["bonus"] is None
