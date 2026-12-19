"""Keep browser eligibility distinct from local input checks."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def board(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import board_candidate

    return board_candidate


def test_reject_unsafe_or_different_race(board):
    rules = SimpleNamespace(describe=lambda _: {"ranked": True, "caveats": ["auto boost"]})
    with pytest.raises(ValueError, match="standard"):
        board.compact({}, rules, 0)
    rules.describe = lambda _: {
        "ranked": True,
        "caveats": [],
        "track": board.TRACK,
        "kart": 0,
    }
    with pytest.raises(ValueError, match="matching kart"):
        board.compact({"conversion": {"sourceConfiguration": {}}}, rules, 1398)


def test_never_change_order_or_duration(board):
    edges = [{"action": 5, "down": True}, {"action": 5, "down": False}]
    source = {
        "conversion": {"sourceConfiguration": {"speed": 7, "personalNitro": True, "startSlot": 0}},
        "ticks": [{"timeMs": 0, "tick": 0, "edges": edges}],
        "timing": {"tickMs": 16},
    }
    report = {
        "ranked": True,
        "caveats": [],
        "track": board.TRACK,
        "kart": 1398,
        "laps": 2,
        "tickMs": 16,
    }
    rules = SimpleNamespace(describe=lambda _: report, core=lambda x: x, encode=lambda _: b"ok")
    assert board.compact(source, rules, 1398) == b"ok"
    rules.core = lambda x: {**x, "ticks": [{**x["ticks"][0], "edges": edges[::-1]}]}
    with pytest.raises(ValueError, match="timeline"):
        board.compact(source, rules, 1398)
    rules.core = lambda x: {**x, "timing": {"tickMs": 8}}
    with pytest.raises(ValueError, match="timeline"):
        board.compact(source, rules, 1398)


@pytest.mark.kartsim
def test_offline_core(board, workspace, tmp_path):
    from kartsim_gym import fingering

    rules = fingering.standard(workspace.upstream)
    src = {
        "track": board.TRACK,
        "kart": 1398,
        "region": "国服",
        "resourceVersion": "p3553",
        "speed": 7,
        "personalNitro": True,
        "startSlot": 0,
    }
    data = {
        "format": "kart-ai-live-trajectory-v1",
        "timing": {"tickMs": 16},
        "conversion": {"sourceConfiguration": src},
        "race": {"trackId": board.TRACK, "laps": 2, "kart": {"itemId": 1398}},
        "ticks": [{"timeMs": 0, "tick": 0, "edges": [{"action": 2, "down": True}]}],
    }
    candidate = board.compact({**data, "model": {"extra": "omit"}}, rules, 1398)
    assert json.loads(candidate) == data
    with pytest.raises(FileExistsError):
        board.prepare(tmp_path, tmp_path, tmp_path)
