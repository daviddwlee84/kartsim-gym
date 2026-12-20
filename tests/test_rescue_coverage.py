"""Keep the complete paired grid and count only observed rescues."""

from pathlib import Path

import pytest


@pytest.fixture
def study(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import rescue_coverage

    return rescue_coverage


@pytest.fixture
def panel():
    groups = {
        str(i): {"fold": i, "proxy": str(i), "code": 3, "reverse": False} for i in range(1, 6)
    }
    rows = [
        {
            "track": t,
            "model": m,
            "status": "evaluated",
            "outcome": "finished" if t == "1" else "stuck",
        }
        for t in groups
        for m in ("parent", "candidate")
    ]
    measured = [
        {"track": "1", "model": "parent", "rescues": 0},
        {"track": "1", "model": "candidate", "rescues": 2},
    ]
    return rows, groups, measured


def test_preserve_denominators(study, panel):
    rows = panel[0]
    result = study.score_pair(*panel)
    assert result["standard"]["candidate"]["finishes"] == 1
    assert result["metrics"]["lost"] == ["1"]
    assert result["metrics"]["parent"]["finishes"] == 1
    score = result["metrics"]["candidate"]
    assert score["starts"] == 5 and score["unresolved"] == 4
    assert score["assisted"] == 1 and score["rescue_events"] == 2
    assert score["strata"]["forward"] == [0, 5]
    assert rows[1]["outcome"] == "finished"


@pytest.mark.parametrize("value", [None, True, -1, 0.5])
def test_reject_bad_measurement(study, panel, value):
    panel[2][0]["rescues"] = value
    with pytest.raises(ValueError, match="invalid rescue"):
        study.score_pair(*panel)


def test_require_every_finish_exactly_once(study, panel):
    rows, groups, measurements = panel
    for bad in (
        measurements[1:],
        measurements + measurements,
        [measurements[0], dict(measurements[1], track="2")],
    ):
        with pytest.raises(ValueError, match="one measurement"):
            study.score_pair(rows, groups, bad)
    with pytest.raises(ValueError, match="incomplete grid"):
        study.score_pair(rows[:-1], groups, measurements)


def test_original_control_budget_unchanged(study, monkeypatch):
    import stall_trace

    monkeypatch.setattr(stall_trace, "cpu_seconds", lambda: 75)
    with pytest.raises(RuntimeError, match="budget exhausted"):
        stall_trace.budget()
    stall_trace.budget(study.CPU_LIMIT - 25)


def test_one_assist_changes_weakest_fold_not_the_denominator(study, panel):
    rows, groups, _ = panel
    for r in rows:
        r["outcome"] = "finished"
    measured = [{**r, "rescues": int(r["track"] == "3" and r["model"] == "parent")} for r in rows]
    result = study.score_pair(rows, groups, measured)
    assert result["standard"]["parent"]["primary"] == 1
    assert result["metrics"]["parent"]["primary"] == 0
    assert result["metrics"]["parent"]["pooled"] == 0.8
    assert result["metrics"]["gained"] == ["3"]
    assert result["metrics"]["lost"] == []


def test_count_actors_per_direction_not_independent_starts(study):
    ledgers = [
        [{"track": "a", "rescues": 0}, {"track": "b", "rescues": 1}],
        [{"track": "a", "rescues": 0}, {"track": "b", "rescues": 0}],
        [{"track": "c", "rescues": 2}],
    ]
    counts = study.coverage(["a", "b", "c", "d"], ledgers)
    assert counts["directions_by_actor_count"] == [2, 1, 1, 0, 0, 0, 0]
    assert counts["none"] == ["c", "d"]
    assert counts["only_one"] == ["b"]


def test_swapped_counts_change_ledger_even_if_both_assisted(study, tmp_path):
    p = tmp_path / "ledger.json"
    digest = study.freeze(p, [{"track": "a", "rescues": 2}, {"track": "b", "rescues": 1}])
    p.write_text('[{"track":"a","rescues":1},{"track":"b","rescues":2}]')
    with pytest.raises(ValueError, match="archive mismatch"):
        study.verified(p, digest)
