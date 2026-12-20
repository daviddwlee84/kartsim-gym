"""The full Desert panel must reconcile before an executed branch gets a label."""

from copy import deepcopy
from pathlib import Path

import pytest


@pytest.fixture
def study(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import desert_resets

    return desert_resets


@pytest.fixture
def grid(study):
    traces = {}
    for name in study.MODELS:
        row = {
            "track": study.TRACK,
            "model": name,
            "status": "evaluated",
            "outcome": "fell",
            "seconds": None,
            "progress_m": 3.0,
            "decisions": 4,
            "rescues": 3,
        }
        log = {"kart": 0, "start": 0, "end": 3, "steps": 4, "ticks": 8, "events": [0, 3, 7]}
        measured = {**row, "reset_heights": [10, 20, 30], "departures": []}
        hits = []
        for tick in (1, 4, 8):
            clock = {"tick": tick, "decision": (tick + 1) // 2}
            hits.extend(
                [
                    {**clock, "site": "reset_surface"},
                    {**clock, "site": "section_reset", "caller": "request"},
                    {**clock, "site": "rescue_increment"},
                ]
            )
        hits.append({"tick": 8, "decision": 4, "site": "rescue_limit"})
        traces[name] = row, log, measured, hits, [0, 1, 2, 4, 3]
    expected = {name: deepcopy(trace[:2]) for name, trace in traces.items()}
    return expected, traces


def test_separate_terminal_and_requests(study, grid):
    expected, traces = grid
    hits = traces["eight-151"][3]
    hits[0].update(site="rail_return", mode=5, hasRouteCheck=True)
    hits.insert(0, hits[0].copy())  # Repeated writes, one increment.
    result = study.reconcile(expected, traces)
    assert result["terminals"] == {"rescue_limit": 6}
    assert result["causes"] == {"rail_return": 1, "reset_surface": 17}
    events = result["rows"][0]["events"]
    assert events[0]["mode"] == 5 and events[0]["has_route_check"]
    assert [e["before_decision_m"] for e in events] == [0, 1, 4]
    assert [e["after_decision_m"] for e in events] == [1, 2, 3]


@pytest.mark.parametrize("fault", ["missing", "terminal", "counter", "call", "increment", "clock"])
def test_last_teacher_blocks_all_attribution(study, grid, monkeypatch, fault):
    expected, traces = grid
    name = next(reversed(traces))
    row, log, _, hits, _ = traces[name]
    if fault == "missing":
        del traces[name]
    elif fault == "terminal":
        row["progress_m"] += 0.001
    elif fault == "counter":
        log["events"][0] += 1
    elif fault == "call":
        hits[1]["tick"] += 1
    elif fault == "increment":
        del hits[2]
    else:
        hits[-1]["tick"] -= 1
    monkeypatch.setattr(study, "ledger", lambda *_: pytest.fail("premature attribution"))
    with pytest.raises(ValueError, match=r"incomplete|drift|alignment"):
        study.reconcile(expected, traces)


def test_unknown_request_is_not_a_mechanism(study, grid):
    expected, traces = grid
    del traces["sixteen-152"][3][0]
    with pytest.raises(ValueError, match="unresolved request"):
        study.reconcile(expected, traces)
