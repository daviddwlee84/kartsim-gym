"""Test the first-rescue boundary, paired controls and live steering isolation."""

from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def study(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import desert_reentry

    return desert_reentry


@pytest.mark.parametrize(("side", "steer"), [("left", 1), ("right", 2)])
def test_live_pulse_only_changes_steering_for_next_eight(study, side, steer):
    requested = []
    drive = study.pulse(lambda obs: obs, side, 2, requested)
    for i in range(12):
        obs = np.array([[i % 4, i % 3, i % 2, 0, 1]])
        expected = obs.copy()
        if 2 <= i < 10:
            expected[0, 0] = steer
        np.testing.assert_array_equal(drive(obs), expected)
        assert obs[0, 0] == i % 4
    assert requested == [2, 3, 0, 1, 2, 3, 0, 1]


def test_original_requires_all_ticks_and_reset_progress(study):
    row = {"decisions": 4, "rescues": 2}
    events = [
        {"tick": 1, "decision": 1, "before_decision_m": 0, "after_decision_m": 1},
        {"tick": 8, "decision": 4, "before_decision_m": 3, "after_decision_m": 4},
    ]
    original = {**row, "events": [dict(e, cause="reset_surface") for e in events]}
    study.check_original(original, row, [1, 8], range(5))
    for ticks, progress in [([2, 8], range(5)), ([1, 7], range(5)), ([1, 8], [0, 2, 2, 3, 4])]:
        with pytest.raises(ValueError, match="rescue mismatch"):
            study.check_original(original, row, ticks, progress)
    with pytest.raises(ValueError, match="terminal"):
        study.check_original(original, dict(row, decisions=5), [1, 8], range(5))


@pytest.mark.parametrize("second", [7, 8])
def test_later_crossing_is_not_clean_reentry(study, second):
    result = study.measure([3, second], [0, 3000, 2719, 2845, 2900, 3000])
    assert result["peak_before_second_m"] == 2845
    assert not result["past_before_second"] and result["past_ever"]
    single = study.measure([4], [0, 3000, 2719, 2850])
    assert single["past_before_second"] and single["second_tick"] is None


def test_noop_and_changed_commands_are_not_trace_changes(study):
    base = ({}, [3, 22], [(1, np.array([i]), float(i)) for i in range(12)])
    trial = deepcopy(base)
    check = study.check_pair
    assert check(base, trial, "left", [1] * 8)["changed"] == 0
    effect = check(base, trial, "left", [1, 0] * 4)
    assert effect["changed"] == 4 and not effect["trace_changed"]
    trial[2][3][1][0] += 1
    assert check(base, trial, "left", [2] * 8)["trace_changed"]
    with pytest.raises(ValueError, match="no-op"):
        check(base, trial, "left", [1] * 8)
    trial[2][2][1][0] += 1
    with pytest.raises(ValueError, match="prefix"):
        check(base, trial, "left", [2] * 8)
    trial[1][0] += 1
    with pytest.raises(ValueError, match="first rescue"):
        check(base, trial, "left", [2] * 8)
