"""Boundary cases for the frozen R7 stall diagnostic; no simulator assets needed."""

from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def trace(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import stall_trace

    return stall_trace


def samples(progress):
    return [
        {"step": i, "ms": i * 32, "progress_m": p, "rescues": 0} for i, p in enumerate(progress)
    ]


def test_first_record_before_rollback_not_last_or_highest(trace):
    points = samples([0] * 40 + [20, 22] + [11] * 31 + [100] * 33)
    onset = trace.first_stall(points)
    assert (onset["step"], onset["confirmed_step"]) == (40, 72)
    points[72]["progress_m"] = 22.01
    assert trace.first_stall(points)["step"] == 73
    points[73]["progress_m"] = 24
    assert trace.first_stall(points)["step"] == 41


def test_missing_window_is_not_a_stall(trace):
    assert trace.first_stall(samples([19] * 50)) is None
    assert trace.first_stall(samples([20] * 32)) is None
    points = samples([20] * 33)
    points[-1]["ms"] -= 16
    assert trace.first_stall(points) is None
    assert trace.first_stall(samples([20, 24] + [20] * 31)) is None


def test_wall_distance_includes_degenerate_edges(trace):
    walls = np.array([[[0, 0], [20, 0], [20, 0]], [[1, 1]] * 3])
    assert trace.wall_ids({"xyz": [10, 7, 2]}, walls) == [0]
    assert trace.wall_ids({"xyz": [10, 7, 2.01]}, walls) == []
    assert trace.wall_ids({"xyz": [1, 0, 1]}, walls) == [0, 1]


def quartet():
    return {
        name: {
            "lap": 1,
            "section": 1,
            "progress_m": 50,
            "xyz": [0, 0, 0],
            "heading_deg": 179,
            "rescues_through": 0,
            "wall_ids": [3, 4],
        }
        for name in ("parent", "default-61", "default-62", "official75-61")
    }


def test_all_three_arms_and_common_feature_required(trace):
    group = quartet()
    group["parent"].update(heading_deg=-136, xyz=[20, 0, 0], progress_m=70, wall_ids=[4, 5])
    assert trace.candidates(group)["mapped"][0]["wall_ids"] == [4]
    group["parent"]["wall_ids"] = [5]
    assert trace.candidates(group)["spatial"] and not trace.candidates(group)["mapped"]
    group["default-63"] = group.pop("parent")
    assert not trace.candidates(group)["spatial"]


@pytest.mark.parametrize(
    "change",
    [
        {"progress_m": 70.01},
        {"section": 2},
        {"lap": 2},
        {"xyz": [0, 2.01, 0]},
        {"heading_deg": -135},
        {"rescues_through": 1},
    ],
)
def test_each_filter_is_necessary(trace, change):
    group = quartet()
    group["parent"].update(change)
    assert not trace.candidates(group)["spatial"]


def test_no_chaining_or_replacing_missing_stalls(trace):
    group = quartet()
    group["parent"]["xyz"] = [-11, 0, 0]
    group["default-61"]["xyz"] = [11, 0, 0]
    assert not trace.candidates(group)["spatial"]
    group["parent"] = None
    assert not trace.candidates(group)["spatial"]


def test_exact_control_or_abort(trace):
    rows = [{"model": i, "progress_m": 1.0, "seconds": None} for i in range(14)]
    trace.check_control(rows, rows)
    with pytest.raises(ValueError, match="14"):
        trace.check_control(rows[:-1], rows[:-1])
    changed = [*rows[:-1], dict(rows[-1], progress_m=1.00000001)]
    with pytest.raises(ValueError, match="14"):
        trace.check_control(changed, rows)
