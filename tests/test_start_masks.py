"""SAME_STEP reset evidence must be resolved before accounting for the old slots."""

import numpy as np
import pytest

from kartsim_gym.baselines.start_stats import Counts, StartStats


class Guarded(np.ma.MaskedArray):
    def __getitem__(self, key):
        if key in self.forbidden:
            raise AssertionError(f"unexpected observation access: {key}")
        if key == self.fault:
            raise RuntimeError("second reset unavailable")
        return super().__getitem__(key)


def observations(a, b, *, masked=(), live=(), fault=None):
    data = np.zeros((2, 82), np.float32)
    data[:, 26] = a, b
    obs = np.ma.array(data, mask=False).view(Guarded)
    obs.forbidden = {(i, 26) for i in (*masked, *live)}
    obs.fault = fault
    for i in masked:
        obs.mask[i, 26] = True
    return obs


def step(stats, codes, following):
    done = np.array(codes)
    stats.step(done == 1, done == 2, following)


def check(stats, t, ended, cuts, active, labels):
    counts = stats.snapshot().values()
    assert sum(c.steps for c in counts) == 2 * t
    assert sum(c.ended for c in counts) == ended
    assert sum(c.truncated for c in counts) == cuts
    assert sum(c.unfinished for c in counts) == sum(active)
    assert stats._active == active
    assert stats._labels == labels


@pytest.mark.parametrize("hidden", [0, 1])
def test_masked_explicit_reset_and_live_slot(hidden):
    stats = StartStats(2, observations(1, hidden, masked=(1,)))
    assert stats._labels == ["official", "unknown"]
    step(stats, [0, 2], observations(0, 1, live=(0,)))
    check(stats, 1, 1, 1, [True, False], ["official", "official"])
    assert stats.snapshot()["unknown"] == Counts(1, 1, 0, 1)
    step(stats, [1, 0], observations(0, hidden, masked=(1,), live=(1,)))
    check(stats, 2, 2, 1, [False, True], ["practice", "official"])
    step(stats, [0, 0], None)
    check(stats, 3, 2, 1, [True, True], ["practice", "official"])
    assert stats.snapshot() == {
        "official": Counts(1, 0, 1, 4),
        "practice": Counts(0, 0, 1, 1),
        "unknown": Counts(1, 1, 0, 1),
    }


@pytest.mark.parametrize("hidden", [0, 1])
def test_masked_second_autoreset(hidden):
    stats = StartStats(2, observations(1, 0))
    step(stats, [1, 1], observations(0, hidden, masked=(1,)))
    check(stats, 1, 2, 0, [False, False], ["practice", "unknown"])
    step(stats, [0, 0], observations(1, 1, live=(0, 1)))
    check(stats, 2, 2, 0, [True, True], ["practice", "unknown"])
    assert stats.snapshot() == {
        "official": Counts(1, 0, 0, 1),
        "practice": Counts(1, 0, 1, 2),
        "unknown": Counts(0, 0, 1, 1),
    }


def test_second_reset_error_is_atomic():
    stats = StartStats(2, observations(1, 0))
    step(stats, [0, 0], None)
    before = stats.snapshot()
    check(stats, 1, 0, 0, [True, True], ["official", "practice"])
    with pytest.raises(RuntimeError, match="second reset unavailable"):
        step(stats, [2, 1], observations(0, 1, fault=(1, 26)))
    assert stats.snapshot() == before
    check(stats, 1, 0, 0, [True, True], ["official", "practice"])
    step(stats, [2, 1], observations(0, 1))
    check(stats, 2, 2, 1, [False, False], ["practice", "official"])
    step(stats, [0, 0], None)
    check(stats, 3, 2, 1, [True, True], ["practice", "official"])
    assert stats.snapshot() == {
        "official": Counts(1, 1, 1, 3),
        "practice": Counts(1, 0, 1, 3),
        "unknown": Counts(),
    }


@pytest.mark.parametrize("slots", [2, np.int32(2), np.uint64(2)])
def test_positive_integral_slots(slots):
    stats = StartStats(slots, observations(1, 0))
    step(stats, [0, 0], None)
    check(stats, 1, 0, 0, [True, True], ["official", "practice"])


@pytest.mark.parametrize(
    "slots",
    [
        np.timedelta64(2, "D"),
        np.timedelta64("NaT", "D"),
        np.datetime64("2026-01-01"),
        np.bool_(True),
        np.float64(2),
        np.uint64(0),
        np.int32(-1),
    ],
)
def test_invalid_numpy_slots(slots):
    with pytest.raises(ValueError, match="positive integer"):
        StartStats(slots, None)
