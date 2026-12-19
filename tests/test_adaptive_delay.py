"""Causality and same-history checks without a simulator or checkpoint."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def study(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import adaptive_delay

    return adaptive_delay


def test_playout_holds_and_skips_without_reversal(study):
    line = study.Actuator()
    lags = [1] * 4 + [4] * 5 + [1] * 2 + [0] * 2
    played = [line.apply(i, d) for i, d in enumerate(lags)]
    assert played == [0, 0, 1, 2, 2, 2, 2, 3, 4, 8, 9, 11, 12]
    assert (line.holds, line.skips) == (4, 4)


def feed(study, estimator, commands, lags):
    obs = np.zeros(82, np.float32)
    line = study.Actuator()
    estimates = []
    for command, lag in zip(commands, lags, strict=True):
        after = study.dr.forecast(obs, [line.apply(command, lag)])
        estimator.observe(obs, command, after)
        estimates.append(estimator.estimate)
        obs = after
    return estimates


@pytest.mark.parametrize(("start", "other"), [(0, 6), (6, 0), (1, 3), (4, 2)])
def test_reidentify_both_ways_without_transient_locks(study, start, other):
    lags = [start] * 20 + [other] * 20 + [start] * 20
    commands = [(0, 1, i % 2, i // 2 % 2, i // 4 % 2) for i in range(len(lags))]
    once = feed(study, study.dr.EchoDelay(), commands, lags)
    live = feed(study, study.AdaptiveEcho(), commands, lags)
    assert once[10:] == [start] * 50
    assert live[:20] == once[:20]
    for cut in (20, 40):
        assert live[cut : cut + 6] == [None] * 6
        assert live[cut + 6 : cut + 20] == lags[cut + 6 : cut + 20]


def test_no_oracle_when_echoes_repeat(study):
    commands = [(1, 1, 0, 0, 0)] * 40
    assert feed(study, study.AdaptiveEcho(), commands, [2] * 20 + [5] * 20) == [None] * 40
    commands[0] = (0, 1, 0, 0, 0)
    estimates = feed(study, study.AdaptiveEcho(), commands, [2] * 20 + [5] * 20)
    assert estimates[10:] == [2] * 30
    events = study.identification(estimates, ((0, 2), (20, 5), (30, 2), (41, 4)))
    assert events[1]["detect_n"] is None and events[1]["wrong_n"] == 10
    assert events[2]["lock_n"] is None
    assert events[3]["observations"] == 0


def test_observation_only_guard(study):
    obs = np.zeros(82, np.float32)
    estimator = study.AdaptiveEcho()
    estimator.candidates = {1}
    estimator.commands = [(1, 1, 0, 0, 0)]

    def policy(batch):
        return np.array([[int(batch[0, study.dr.PREV] != 0), 1, 0, 0, 0]])

    assert study.propose(policy, obs, estimator)[0][0] == 0
    assert study.propose(policy, obs, estimator, continuous=True)[0][0] == 1
    estimator.candidates = {1, 2}
    assert study.propose(policy, obs, estimator, continuous=True)[0][0] == 0
    estimator.candidates = {1}
    obs[study.rf.WALL] = 1
    obs[study.rf.SPEED] = -21 / 216
    assert study.propose(policy, obs, estimator)[0][0] == 0
    obs[study.rf.SPEED] = 0
    assert study.propose(policy, obs, estimator)[0][0] == 1
    assert obs[study.dr.PREV] == 0
    estimator.candidates = {1, 2}
    assert study.propose(policy, obs, estimator)[0][0] == 0


def test_prefix_warms_both_estimator_and_actuator(study):
    class Fake:
        def reset(self, *, seed):
            self.i = 0
            self.obs = np.zeros(82, np.float32)
            return self.obs, {}

        def step(self, action):
            self.i += 1
            self.obs = study.dr.forecast(self.obs, [action])
            self.obs[study.rf.WALL] = self.i >= 10
            return self.obs, 0, self.i == 30, False, {"progress": self.i, "race_time": self.i}

    def policy(batch):
        return np.array([[int(batch[0, study.dr.PREV] == 0), 1, 0, 0, 0]])

    profile = ((0, 1), (10, 3))
    env = Fake()
    ref, _ = study.drive(env, policy, profile, "baseline")
    trace, report = study.drive(env, policy, profile, "adaptive", ref[:10])
    assert report["identification"][1]["prior"] == 1
    assert report["first_trigger"] == 10
    assert trace[:10] == ref[:10]
    assert [s.applied for s in trace[10:13]] == [ref[8].proposed] * 2 + [ref[9].proposed]
    with pytest.raises(RuntimeError, match="prefix mismatch"):
        study.drive(env, policy, profile, "once", [replace(ref[0], post_obs=b"bad")])
