"""Pair all arms on a common eligibility mask."""

from itertools import product
from pathlib import Path

import pytest


@pytest.fixture
def study(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import matched_duels

    return matched_duels


def test_common_rival_dnf(study):
    rows = [
        {
            "arm": a,
            "rival": r,
            "slot": s,
            "ms": {"driver": 1, "rival": 2},
            "winner": "driver",
            "contacts": 5,
            "behavior": {"following": 2, "behind": 3, "pass": [], "retain": []},
        }
        for a, r, s in product(study.ARMS, study.RIVALS, (0, 1))
    ]
    rows[0]["ms"]["rival"] = None
    got = study.summarize(rows)
    assert got["blind"]["wins"] == 7 and got["visible"]["wins"] == 8
    assert all(
        c["common"] == 7 and c["following"] == 14 and c["contacts"] == 40 for c in got.values()
    )
    with pytest.raises(ValueError, match="incomplete"):
        study.summarize(rows[:-1])
    with pytest.raises(ValueError, match="duplicate"):
        study.summarize([*rows, rows[0]])


def test_match_actor_parameters(study):
    a, b = study.ppo.Policy(hidden=8), study.ppo.Policy(hidden=8)
    assert not study.actor_equal(a, b)
    b.actor.load_state_dict(a.actor.state_dict())
    assert study.actor_equal(a, b)
