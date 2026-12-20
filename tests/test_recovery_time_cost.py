"""Check R37 timing selection separately from deadline coverage."""

from pathlib import Path

import pytest


@pytest.fixture
def study(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import recovery_time_cost

    return recovery_time_cost


def row(track, ticks, *, events=(), status="changed", frozen="stuck"):
    return {
        "track": track,
        "status": status,
        "donor": {"steps": 500},
        "live": {
            "outcome": "finished" if ticks else "stuck",
            "events": events,
            "counter": {"ticks": ticks},
            "seconds": ticks * 16 / 1000 if ticks else None,
            "steps": (ticks + 1) // 2,
        },
        "frozen": {"outcome": frozen},
    }


def test_clock_is_not_decision_count_and_censoring_is_not_a_loss(study):
    short = [row("a", 1000, frozen="tape_exhausted"), row("b", 1003)]
    long = [row("a", 1001), row("b", 1002)]
    contrast = {"common": ["a", "b"], "retained": {"eventual": ["a", "b"]}}
    a, b = study.matched(short, long, contrast)
    assert a["short"]["on_time"] and not a["long"]["on_time"]
    assert a["short"]["frozen"] == "tape_exhausted"
    assert a["long"]["steps_minus_deadline"] == 1 and a["delta_s"] == 0.016
    assert not b["short"]["on_time"] and not b["long"]["on_time"] and b["delta_s"] == -0.016
    assert study.stats([a, b])["median_s"] == 0


def test_exclude_unmatched_rescued_and_one_sided_finishes(study):
    short = [row("a", 998, status="no_op"), row("b", 1000), row("c", 0), row("d", 999)]
    long = [row("a", 997), row("b", 990, events=[3]), row("c", 1050), row("d", 0)]
    contrast = {"common": list("bcd"), "retained": {"eventual": []}}
    rows = study.matched(short, long, contrast)
    assert [r["track"] for r in rows] == list("bcd")
    assert all(r["delta_s"] is None for r in rows)
    assert rows[0]["long"]["strict_s"] is None and not rows[0]["long"]["on_time"]
    assert study.stats(rows)["mean_s"] is None and study.stats([])["median_s"] is None


def test_reject_inconsistent_pair_clock_or_denominator(study):
    a, b = row("a", 999), row("a", 1000)
    bad = {"common": ["a"], "retained": {"eventual": []}}
    with pytest.raises(ValueError, match="denominator"):
        study.matched([a], [b], bad)
    b["live"]["seconds"] = float("nan")
    with pytest.raises(ValueError, match="clock"):
        study.matched([a], [b], bad)
    b["donor"]["steps"] += 1
    with pytest.raises(ValueError, match="donor"):
        study.matched([a], [b], bad)


def test_private_archives_if_present(study):
    if not (study.RUNS / "feedback-duration-r36/summary.json").is_file():
        pytest.skip("requires private R34-R36 archives")
    report = study.audit()
    assert report["pooled"] == {
        "matched": 24,
        "paired": 11,
        "faster": 3,
        "tied": 0,
        "slower": 8,
        "mean_s": 1.186909,
        "median_s": 0.432,
    }
    assert report["by_road"]["mine_R02"]["paired"] == 0
    models = report["models"]
    assert models["w256-281"]["contrast"]["gained"]["eventual"] == ["china_R02_rvs"]
    assert models["w256-283"]["contrast"]["lost"]["eventual"] == ["mine_R02"]
    assert models["w256-282"]["stats"]["faster"] == 3
    rows = [r for m in models.values() for r in m["rows"]]
    for arm, deadline, censored in (("short", 8, 3), ("long", 4, 2)):
        assert sum(r[arm]["on_time"] for r in rows) == deadline
        assert sum(r[arm]["strict_s"] is not None for r in rows) == 12
        assert sum(r[arm]["frozen"] == "tape_exhausted" for r in rows) == censored
    lost = [r for r in rows if r["short"]["on_time"] and not r["long"]["on_time"]]
    assert len(lost) == 4 and all(r["delta_s"] > 0 for r in lost)
