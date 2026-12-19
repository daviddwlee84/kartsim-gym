from pathlib import Path

import pytest


@pytest.fixture
def study(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import direction_gap

    return direction_gap


def test_match_exact_direction_not_another_forward_in_same_proxy(study):
    group = {"proxy": "A", "reverse": False, "fold": 4}
    groups = {"B": group, "A": group, "A_rvs": {**group, "reverse": True}}
    assert study.pairs(groups) == [("A", "A_rvs")]
    del groups["A"]
    with pytest.raises(ValueError, match="forward match"):
        study.pairs(groups)


def test_start_boundary_uses_peak_not_terminal_and_does_not_wrap(study):
    trace = [(200, False, 0), (194, True, 0)]
    row = study.diagnose(trace, 150, "noProgress")
    assert row["phase"] == "later"
    assert row["peak_lap_units"] == pytest.approx(4 / 3)
    assert row["first_slow_contact"] is None  # terminal observation is the next reset
    assert study.diagnose(trace[1:], 150, "stuck")["phase"] == "start"
    assert study.diagnose(trace, 150, "finished")["phase"] == "finished"


def test_first_contact_requires_wall_and_low_absolute_speed(study):
    trace = [(1, False, 0), (2, True, -20), (3, True, -19), (4, True, 0), (5, False, 0)]
    result = study.diagnose(trace, 100, "stuck")
    assert result["first_slow_contact"] == {
        "decision": 3,
        "progress_m": 3,
        "forward_kmh": -19,
        "lap_units": 0.03,
    }


@pytest.mark.parametrize("lap", [0, -1, float("nan"), float("inf")])
def test_bad_lap_cannot_normalize(study, lap):
    with pytest.raises(ValueError, match="lap length"):
        study.diagnose([(10, False, 0)], lap, "stuck")


def test_reject_even_single_control_difference(study):
    row = {
        "outcome": "finished",
        "decisions": 100,
        "seconds": 3.2,
        "progress_m": 150.123,
        "verified_actions_sha256": "digest",
    }
    study.verify(row, dict(row))
    for field in row:
        with pytest.raises(ValueError, match="terminal mismatch"):
            study.verify(row, {**row, field: None})
