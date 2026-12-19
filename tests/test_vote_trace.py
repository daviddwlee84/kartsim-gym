"""Contracts for a single, causal handoff after three steering disagreements."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.fixture
def trace(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import vote_trace

    return vote_trace


def ballots():
    def parent(obs):
        return np.zeros((1, 5), dtype=np.int64)

    def other(obs):
        return np.array([[int(obs[0, 0]), 1, 0, 0, 0]])

    return [parent, *([other] * 6)]


@pytest.mark.parametrize(("recipient", "normal", "alternate"), [("parent", 0, 1), ("vote", 1, 0)])
def test_third_confirming_step_then_eight_only(trace, recipient, normal, alternate):
    act = trace.Intervention(ballots(), recipient, True)
    result = [int(act(np.array([[s]]))[0, 1]) for s in [1, 1, 0] + [1] * 15]
    assert act.cut == 5
    assert result == [normal] * 5 + [alternate] * 8 + [normal] * 5
    assert act.applied == act.changed == 8


def test_no_cut_on_other_heads(trace):
    act = trace.Intervention(ballots(), "parent", True)
    for _ in range(12):
        assert not act(np.zeros((1, 1))).any()
    assert act.cut is None and act.applied == 0


def test_match_observation_at_cut_and_earlier_commands(trace):
    live, swap = [trace.Intervention(ballots(), "parent", enabled) for enabled in (False, True)]
    for i in range(4):
        obs = np.array([[1, i]])
        live(obs)
        swap(obs)
    a = SimpleNamespace(actions=[0] * 4)
    b = SimpleNamespace(actions=[0, 0, 1, 1])
    trace.verify_prefix(a, b, live, swap)
    b.actions[1] = 1
    with pytest.raises(ValueError, match="history"):
        trace.verify_prefix(a, b, live, swap)
    b.actions[1] = 0
    swap.prefix.update(b"changed")
    with pytest.raises(ValueError, match="history"):
        trace.verify_prefix(a, b, live, swap)
