"""Research team scoring must not exploit the snapshot tie-break."""

from pathlib import Path

import pytest


@pytest.fixture
def score(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    from team_probe import score

    return score


def test_score_tie_both_colours(score):
    for slots in [(0, 3), (1, 2)]:
        result = score([1, 2, 3, 4], slots)
        assert result["points"] == [14, 14]
        assert result["snapshot_winner"] == 1 and result["winner"] is None


def test_stable_order_and_dnf(score):
    times = [10, 10, None, 12]
    assert score(times, (0, 3))["points"] == [16, 8]
    assert score(times, (1, 2))["winner"] == 2
    assert score([None] * 4, (0, 1))["winner"] is None
    with pytest.raises(ValueError, match="distinct"):
        score(times, (1, 1))
