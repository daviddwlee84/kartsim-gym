"""Synthetic 16 ms wheel traces; no game assets or model required."""

from pathlib import Path

import pytest


@pytest.fixture
def probe(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import ground_loss

    return ground_loss


def trace(pattern):
    return [{"ground": c == "+", "reset": c == "R", "y": 0} for c in pattern]


def test_spawn_landing_reset_and_unresolved_finish(probe):
    ticks = trace("--++--+--R--++--")
    assert probe.intervals(ticks, "finished") == [
        (4, 6, "landed"),
        (7, 9, "reset"),
        (14, 16, "censored"),
    ]
    assert not probe.intervals(trace("++R---"), "fell")
    row, _ = probe.measure(trace("++R---"), [False] * 3, [0] * 4, "fell")
    assert row["falls"] == 0
    assert "loss_tick" not in row


def test_repeated_low_rescue_first_onset_not_final_reset(probe):
    ticks = trace("++--R++--R++--R")
    ticks[4]["resetY"] = -6
    ticks[9]["resetY"] = -5
    ticks[14]["resetY"] = -8
    row, _ = probe.measure(ticks, [True] * 7, list(range(8)), "fell")
    assert row["loss_tick"] == 2
    assert row["falls"] == 2
    assert row["rescues"] == 3
    assert [d["kind"] for d in row["departures"]] == ["fall", "reset", "fall"]
    assert row["departures"][0]["height_change_m"] == -6


def test_one_tick_jump_then_fall_inside_decision(probe):
    ticks = trace("++-++" + "-" * 60)
    flags = [True, True, True, True] + [False] * 28
    row, alerts = probe.measure(ticks, flags, list(range(33)), "fell")
    assert alerts == [0, 4]
    assert row["landings"] == row["warned_landings"] == 1
    assert row["first_loss_tick"] == 2
    assert row["loss_tick"] == 5
    assert row["progress_m"] == 2
    assert row["first_after_ms"] == 16
    assert row["to_terminal_ms"] == 59 * 16
    assert row["lead_ms"] == 80
    assert row["scored_alerts"] == 2
    assert row["false_alerts"] == 0


def test_alert_at_loss_is_not_advance_warning(probe):
    ticks = trace("++++" + "-" * 61)
    flags = [False, False, True] + [False] * 29
    row, alerts = probe.measure(ticks, flags, list(range(33)), "fell")
    assert not alerts
    assert row["lead_ms"] is row["any_lead_ms"] is None
    assert row["first_after_ms"] == 0
    assert probe.lead([0, 2, 4, 48, 50], 48) == 736
    assert probe.lead([0, 48, 50], 48) is None


def test_exclude_incomplete_and_reset_horizons(probe):
    ticks = trace("++R" + "+" * 50)
    row, alerts = probe.measure(ticks, [True] * 26, list(range(27)), "finished")
    assert len(alerts) == 25
    assert row["scored_alerts"] == 1
    assert row["false_alerts"] is None


def test_terminal_proxy_excludes_earlier_reset(probe):
    row, _ = probe.measure(trace("++--R++--R"), [True] * 5, list(range(6)), "fell")
    finish = {"row": {"outcome": "finished"}, "progress": [0] * 30 + [4], "alerts": [58]}
    result = probe.terminal_proxy([{"row": row}, finish])
    assert result["terminal_reset_leads_ms"] == [16]
    assert result["finish_crossings"] == [{"offset_m": 1, "lead_ms": 32}]
    row["decisions"] += 1
    assert probe.terminal_proxy([{"row": row}, finish]) is None


def test_first_progress_crossing_no_cherry_picking(probe):
    progress = [0] * 30 + [11, 9, 10]
    assert probe.matched_control(progress, [58, 60], 10) == {"offset_m": 1, "lead_ms": 32}
    with pytest.raises(ValueError, match="crossing"):
        probe.matched_control([0] * 30 + [16, 10], [], 10)


def test_terminal_drift_fails_closed(probe, tmp_path):
    row = {"decisions": 1, "outcome": "fell", "progress_m": 10.0}
    with pytest.raises(ValueError, match="control"):
        probe.check_control(row, [None, None], dict(row, progress_m=10.01), tmp_path)
