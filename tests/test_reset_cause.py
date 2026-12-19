"""Synthetic observer events only; no KartSim workspace or torch required."""

from pathlib import Path

import pytest


@pytest.fixture
def ledger(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    from reset_cause import ledger

    return ledger


def hit(site, tick, **extra):
    return {"site": site, "tick": tick, "decision": (tick + 1) // 2, **extra}


def rescue(tick, caller="request"):
    return [hit("section_reset", tick, caller=caller), hit("rescue_increment", tick)]


def row(n=1, outcome="finished"):
    return {
        "draw": 7110,
        "outcome": outcome,
        "decisions": 4,
        "rescues": n,
        "reset_heights": [100] * n,
        "departures": [],
    }


@pytest.mark.parametrize("writer", ["reset_surface", "rail_return", "rail_geometry"])
def test_writer_not_height_or_contact_labels_request(ledger, writer):
    hits = [hit(writer, 3), *rescue(3), hit("finished", 7)]
    event = ledger(hits, row())["events"][0]
    assert (event["tick"], event["decision"], event["cause"]) == (3, 2, writer)


@pytest.mark.parametrize(
    "writes",
    [[], [hit("reset_surface", 3)], [hit("reset_surface", 4), hit("rail_return", 4)]],
)
def test_missing_stale_or_conflicting_writers_stay_unknown(ledger, writes):
    hits = [*writes, *rescue(4), hit("finished", 8)]
    assert ledger(hits, row())["events"][0]["cause"] == "unknown_request"


def test_repeated_substeps_are_one_rescue_and_keep_mode(ledger):
    writer = hit("rail_return", 4, mode=5, hasRouteCheck=True)
    hits = [writer, writer.copy(), *rescue(4), hit("finished", 8)]
    (event,) = ledger(hits, row())["events"]
    assert (event["mode"], event["has_route_check"]) == (5, True)


def test_rescue_limit_does_not_relabel_resets_as_falls(ledger):
    hits = [
        *rescue(1, "low_height"),
        *rescue(4, "stall"),
        hit("reset_surface", 7),
        *rescue(7),
        hit("rescue_limit", 8),
    ]
    result = ledger(hits, row(3, "fell"))
    assert result["terminal"] == "rescue_limit"
    assert [e["cause"] for e in result["events"]] == ["low_height", "stall", "reset_surface"]
    hits[-1] = hit("engine_or_missing_ground", 8)
    assert ledger(hits, row(3, "fell"))["terminal"] == "engine_or_missing_ground"


@pytest.mark.parametrize(
    "hits",
    [
        [hit("finished", 8)],
        [*rescue(3), hit("rescue_limit", 8)],
        [*rescue(3), hit("finished", 6)],
        [*rescue(3), hit("finished", 8, decision=3)],
        [*rescue(3)],
        [hit("section_reset", 3, caller="request"), hit("rescue_increment", 4), hit("finished", 8)],
        [hit("rescue_increment", 2), hit("finished", 8)],
    ],
)
def test_fail_closed_on_bad_clock_count_or_branch(ledger, hits):
    with pytest.raises(ValueError):
        ledger(hits, row())


def test_ground_probe_clock_is_an_independent_check(ledger):
    expected = row()
    expected["departures"] = [{"tick": 1, "duration_ms": 32, "kind": "reset"}]
    with pytest.raises(ValueError, match="tick mismatch"):
        ledger([*rescue(4), hit("finished", 8)], expected)
