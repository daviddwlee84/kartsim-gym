from itertools import product
from pathlib import Path

import pytest


@pytest.fixture
def board(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import research_queue

    monkeypatch.setattr(research_queue, "CLAIMS", tmp_path / "claims")
    return research_queue


def idea(**fields):
    return {
        "title": "compare",
        "gate": "beats control",
        "impact": 3,
        "learning": 2,
        "feasibility": 4,
        "cost": 2,
        "lane": "offline",
        **fields,
    }


def test_positive_gate_is_not_completion(board):
    data = {"ideas": {"a": idea(), "b": idea(after=["a"]), "c": idea(requires=["a"]), "d": idea()}}
    assert [r["id"] for r in board.rank(data) if r["state"] == "ready"] == ["a", "d"]
    assert board.rank(data, ["a"])[-1]["waiting"] == ["a:pass"]
    data["evidence"] = [
        {
            "id": "a",
            "page": "first-visits",
            "finding": "mixed",
            "result": "mixed",
            "adjust": {"b": -1},
        }
    ]
    assert [r["id"] for r in board.rank(data)] == ["d", "b", "c"]
    data["evidence"][0]["result"] = "pass"
    assert all(r["state"] == "ready" for r in board.rank(data))


@pytest.mark.parametrize(
    "item",
    [
        idea(after=["a"]),
        idea(requires=["unknown"]),
        idea(cost=0),
        idea(score=50),
        idea(impact=True),
    ],
)
def test_invalid_plans_fail_closed(board, item):
    with pytest.raises(ValueError):
        board.rank({"ideas": {"a": item}})


def test_offline_dispatch_does_not_approve_or_spend(board, tmp_path, monkeypatch):
    import road_portfolio

    monkeypatch.setattr(road_portfolio, "analyze", lambda study, folds: {"folds": folds})
    data = {
        "ideas": {
            "portfolio": idea(),
            "leaveout": idea(after=["portfolio"]),
            "paid": idea(lane="colab"),
        }
    }
    assert board.run_ready(data, tmp_path, tmp_path / "out") == ["portfolio", "leaveout"]
    with pytest.raises(FileExistsError):
        board.run_ready(data, tmp_path, tmp_path / "out")
    data["ideas"]["leaveout"] = idea(requires=["portfolio"])
    assert board.run_ready(data, tmp_path, tmp_path / "again") == ["portfolio"]


def test_omission_cannot_break_ties(board):
    from road_portfolio import leave_one_out, portfolios

    rows = [
        {"model": m, "track": t, "outcome": "finished" if t == "all" or m == "a" else "stuck"}
        for m, t in product("abc", ["all", "omitted"])
    ]
    folds = leave_one_out(portfolios(rows))
    row = next(r for r in folds if r["size"] == 1 and r["road"] == "omitted")
    assert (row["hits"], row["ties"]) == (1, 3)


def test_published_snapshot(board):
    data = board.tomllib.loads(board.LEDGER.read_text())
    for path, text in board.render(data).items():
        assert path.read_text() == text


def test_claim_does_not_unlock_or_change_public_ranking(board):
    rows = board.rank({"ideas": {"a": idea(), "b": idea(after=["a"])}})
    board.claim(rows, "a", "owner")
    assert [r["state"] for r in board.live(rows)] == ["claimed", "blocked"]
    with pytest.raises(FileExistsError):
        board.claim(rows, "a", "other")
    with pytest.raises(ValueError, match="owner"):
        board.claim(rows, "a", "other", release=True)
    with pytest.raises(ValueError, match="ready"):
        board.claim(rows, "b", "owner")
    board.claim(rows, "a", "owner", release=True)
    assert board.live(rows) == rows


def test_whole_theme_omitted(board):
    from road_portfolio import theme_proxy

    rows = [
        {"track": road, "model": model, "outcome": "finished" if model == winner else "stuck"}
        for road, winner in [("a_R01", "first"), ("a_R02", "first"), ("b_R01", "second")]
        for model in ("first", "second", "parent")
    ]
    fold = next(r for r in theme_proxy(rows) if r["rule"] == "count" and r["theme"] == "a")
    assert fold["hits"] == 0 and fold["selected"] == ["second"] and fold["roads"] == 2


def test_unknown_adjustment_cannot_pass_silently(board):
    event = {
        "id": "a",
        "page": "first-visits",
        "finding": "ok",
        "result": "pass",
        "adjustments": {},
    }
    with pytest.raises(ValueError, match="unknown evidence"):
        board.rank({"ideas": {"a": idea()}, "evidence": [event]})


def test_replay_with_downstream_evidence(board, tmp_path, monkeypatch):
    import road_portfolio

    monkeypatch.setattr(board, "RUNNERS", ("portfolio", "leaveout"))
    monkeypatch.setattr(road_portfolio, "analyze", lambda study, folds: {"folds": folds})
    data = {
        "ideas": {
            "portfolio": idea(),
            "leaveout": idea(after=["portfolio"]),
            "child": idea(requires=["portfolio"], after=["leaveout"]),
        },
        "evidence": [
            {"id": k, "page": "first-visits", "finding": "ok", "result": "pass"}
            for k in ("portfolio", "leaveout", "child")
        ],
    }
    assert board.run_ready(data, tmp_path, tmp_path / "out", replay=True) == [
        "portfolio",
        "leaveout",
    ]
    assert board.rank(data) == []
