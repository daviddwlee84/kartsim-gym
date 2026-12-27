"""Rejected flag pairs must not partially commit a vector transition."""

import numpy as np
import pytest

from kartsim_gym import protocol
from kartsim_gym.baselines.start_stats import Counts, StartStats


def observations(a, b):
    result = np.zeros((2, protocol.OBS_DIM), np.float32)
    result[:, 26] = a, b
    return result


@pytest.mark.parametrize("slots", [0, -1, 1.5, True])
def test_invalid_slot_count(slots):
    with pytest.raises(ValueError, match="positive integer"):
        StartStats(slots, None)


def check_rejection(term, trunc, message):
    original = observations(1, 0)
    flipped = observations(0, 1)
    stats = StartStats(2, original)
    live = np.array([False, False])
    stats.step(np.array([True, False]), live, original)
    before = stats.snapshot()
    assert before == {
        "official": Counts(1, 0, 0, 1),
        "practice": Counts(0, 0, 1, 1),
        "unknown": Counts(),
    }
    with pytest.raises(ValueError, match=message):
        stats.step(term, trunc, flipped)
    assert stats.snapshot() == before
    assert stats._labels == ["official", "practice"]
    assert stats._active == [False, True]

    stats.step(np.array([False, True]), np.array([True, False]), flipped)
    assert stats.snapshot() == {
        "official": Counts(2, 1, 0, 2),
        "practice": Counts(1, 0, 0, 2),
        "unknown": Counts(),
    }
    assert stats._labels == ["practice", "official"]
    assert stats._active == [False, False]
    stats.step(live, live, observations(0, 0))
    assert stats.snapshot() == {
        "official": Counts(2, 1, 1, 3),
        "practice": Counts(1, 0, 1, 3),
        "unknown": Counts(),
    }
    assert stats._labels == ["practice", "official"]
    assert stats._active == [True, True]


@pytest.mark.parametrize("field", ["terminated", "truncated"])
@pytest.mark.parametrize(
    "bad",
    [
        pytest.param(np.array([0, 2], np.int8), id="integer-two"),
        pytest.param(np.array([0, 1], np.int64), id="integer-binary"),
        pytest.param(np.array([0, 1], float), id="float"),
        pytest.param(np.zeros((2, 1), bool), id="column"),
        pytest.param(np.zeros((1, 2), bool), id="row"),
        pytest.param(np.zeros(1, bool), id="short"),
        pytest.param(np.zeros(3, bool), id="long"),
        pytest.param(np.array(False), id="scalar"),
        pytest.param([False, True], id="list"),
        pytest.param(np.ma.array([False, True], mask=[False, True]), id="masked"),
    ],
)
def test_invalid_flags(field, bad):
    valid = np.array([True, False])
    pair = (bad, valid) if field == "terminated" else (valid, bad)
    check_rejection(*pair, message=f"{field} must be a boolean ndarray")


def test_conflict_in_second_slot():
    check_rejection(np.array([True, True]), np.array([False, True]), "mutually exclusive")
