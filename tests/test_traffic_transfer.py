"""Frozen opponent comparisons keep every slot and distinguish rival DNFs."""

from itertools import product
from pathlib import Path

import pytest


@pytest.fixture
def study(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import traffic_transfer

    return traffic_transfer


def trials():
    return [
        {
            "rival": 0,
            "slot": slot,
            "draft": draft,
            "mode": mode,
            "winner": "driver",
            "ms": {"driver": 100, "rival": 120 if slot else None},
            "contacts": 3,
            "draft_bursts": int(draft),
            "order_changes": {"gained": 1, "lost": 0},
        }
        for slot, draft, mode in product((0, 1), (False, True), ("masked", "visible"))
    ]


def test_exclude_unfinished_opponents(study):
    row = study.summarize(trials(), 1)["draft"]["visible"]
    assert (row["wins"], row["wins_both_finish"], row["rival_finished"]) == (2, 1, 1)
    assert row["bursts"] == 2 and row["contacts"] == 6


def test_validate_full_grid_and_drafting(study):
    rows = trials()
    with pytest.raises(ValueError, match="incomplete"):
        study.summarize(rows[:-1], 1)
    with pytest.raises(ValueError, match="duplicate"):
        study.summarize([*rows, rows[0]], 1)
    rows[0]["draft_bursts"] = 1
    with pytest.raises(ValueError, match="draft"):
        study.summarize(rows, 1)
