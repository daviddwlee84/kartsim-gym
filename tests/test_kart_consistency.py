"""A strict finish belongs to a particular actor, kart and direction."""

from itertools import product
from pathlib import Path

import pytest


@pytest.fixture
def study(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import kart_consistency

    return kart_consistency


@pytest.fixture
def grid(study):
    a, b, c, d = study.PANEL[:4]
    rows = []
    for arm, kart, track in product(study.ARMS, study.KARTS, study.PANEL):
        success = track == a or (track == b and kart in study.HELD) or (track == c and kart == 0)
        if arm == "mixed":
            success = track in (b, d) or (track == a and kart in study.HELD)
        rows.append(
            {
                "track": track,
                "kart": kart,
                "arm": arm,
                "outcome": "finished" if success else "stuck",
                "rescues": int(track == d),
            }
        )
    return rows


def test_not_a_union_or_an_assisted_finish(study, grid):
    a, b, c, d = study.PANEL[:4]
    result = study.compare(grid)
    assert result["arms"]["practice"] == {
        "all": [a],
        "any": sorted([a, b, c]),
        "both_held": sorted([a, b]),
    }
    assert result["arms"]["mixed"] == {
        "all": [b],
        "any": sorted([a, b]),
        "both_held": sorted([a, b]),
    }
    assert result["changes"]["all"] == {"gained": [b], "lost": [a], "retained": []}
    assert result["changes"]["any"]["lost"] == [c]
    assert d not in result["arms"]["mixed"]["any"]


def test_reject_duplicate_missing_and_wrong_kart(study, grid):
    for bad in (grid[:-1], [*grid, grid[0]], [*grid[:-1], {**grid[-1], "kart": 354}]):
        with pytest.raises(ValueError, match="actor grid"):
            study.compare(bad)


@pytest.mark.parametrize("n", [None, True, -1, 0.5])
def test_no_inferred_zero_rescues(study, grid, n):
    grid[0]["rescues"] = n
    with pytest.raises(ValueError, match="rescue count"):
        study.compare(grid)
