"""Checks for the offline shared-world comparison."""

from pathlib import Path

import pytest


@pytest.fixture
def duel(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import race_duel

    return race_duel


@pytest.mark.parametrize(
    "first,second,result",
    [(100, 100, "tie"), (None, None, "no_finish"), (None, 222, "b"), (210, 220, "a")],
)
def test_winner(duel, first, second, result):
    assert duel.winner({"a": first, "b": second}) == result


def test_sorted_standings_are_not_start_slots(duel):
    data = {
        "metadata": {
            "rules": {"collisions": True, "slipstream": {"enabled": False}, "catchup": False},
            "track": {"id": duel.TRACK},
            "kart": {"id": 0},
            "laps": 2,
            "tickMs": 16,
        },
        "participants": [{"id": "a"}, {"id": "b"}],
        "standings": [
            {"slot": 1, "raceMs": 32, "outcome": "finished"},
            {"slot": 0, "raceMs": None, "outcome": "timeout"},
        ],
        "frames": [{"tick": 2, "cars": [[0, 1, 2], [1, 2, 3]]}],
        "events": [
            {"type": "collision", "slot": 1, "kind": "kart"},
            {"type": "collision", "slot": 0, "kind": "wall"},
        ],
    }
    result = duel.extract(data, ["a", "b"], True, False)
    assert result["winner"] == "b"
    assert result["cars"]["b"]["kart_events"] == 1
    assert result["cars"]["a"]["wall_events"] == 1
    with pytest.raises(ValueError, match="grid"):
        duel.extract(data, ["b", "a"], True, False)
    data["metadata"]["rules"]["collisions"] = False
    with pytest.raises(ValueError, match="disabled"):
        duel.extract(data, ["a", "b"], False, False)
