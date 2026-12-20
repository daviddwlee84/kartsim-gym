"""The demonstration bank contains only complete, replayed zero-rescue sources."""

from itertools import product
from pathlib import Path

import pytest


@pytest.fixture
def study(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import verified_teachers

    return verified_teachers


@pytest.fixture
def rows(study):
    return [
        {"model": name, "track": track, "status": "evaluated", "rescues": 0, "outcome": "stuck"}
        for name, track in product(study.TEACHERS, study.BASE)
    ]


def test_only_strict_finishes_are_labeled(study, rows):
    rows[0].update(outcome="finished", tape_sha256="a", demo_sha256="x")
    rows[1].update(outcome="finished", tape_sha256="b", rescues=1)
    eligible = study.inventory(rows)
    assert eligible[study.BASE[0]] == [study.TEACHERS[0]]
    assert sum(map(len, eligible.values())) == 1
    rows[1]["demo_sha256"] = "y"
    with pytest.raises(ValueError, match="membership"):
        study.inventory(rows)


def test_no_duplicate_or_replaced_direction(study, rows):
    for invalid in (rows[:-1], [*rows[:-1], rows[0]], [*rows, rows[0]]):
        with pytest.raises(ValueError, match="grid"):
            study.inventory(invalid)
    rows[-1]["track"] = "outside-training"
    with pytest.raises(ValueError, match="grid"):
        study.inventory(rows)


@pytest.mark.parametrize(
    "change",
    [
        {"rescues": False},
        {"rescues": -1},
        {"status": "error"},
        {"outcome": "finished"},
        {"demo_sha256": "unverified"},
    ],
)
def test_reject_unverified_member(study, rows, change):
    rows[0].update(change)
    with pytest.raises(ValueError):
        study.inventory(rows)
