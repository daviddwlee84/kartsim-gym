"""Require an isolated live head change and complete paired controls."""

from itertools import product
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def study(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import button_swap

    return button_swap


@pytest.mark.parametrize("arm,index", [("booster", 3), ("exceed", 4)])
def test_isolated_head_and_live_observation(study, arm, index):
    base = np.zeros((1, 5), dtype=int)
    agent = study.Swap(lambda _: base, lambda x: x, arm)
    assert not agent(base).any()
    choice = agent(np.ones_like(base))
    assert choice.sum() == 1 and choice[0, index] == 1 and not base.any()
    assert agent.first == 1 and agent.changed == 1 and agent.steps == 2
    row = {"steps": 2, "decisions": 2, "model": arm, "first": 1, "changed": 1}
    study.verify(row, [0, int(study.actions.encode(choice)[0])], {}, [0, 0])
    with pytest.raises(ValueError, match="prefix"):
        study.verify(row, [1, 18], {}, [0, 0])
    with pytest.raises(ValueError, match="wrong first"):
        study.verify(row, [0, 19], {}, [0, 0])


def test_unchanged_must_match_entire_control(study):
    row = {
        "steps": 2,
        "decisions": 2,
        "first": None,
        "changed": 0,
        "model": "booster",
        "outcome": "finished",
        "seconds": 1.0,
        "progress_m": 10,
        "rescues": 0,
    }
    study.verify(row, [0, 0], row.copy(), [0, 0])
    with pytest.raises(ValueError, match="control"):
        study.verify(row, [0, 1], row.copy(), [0, 0])
    with pytest.raises(ValueError, match="control"):
        study.verify(row, [0, 0], {**row, "rescues": 1}, [0, 0])


def test_noop_and_assisted_finish_are_not_preservation(study):
    rows = [
        {
            "track": t,
            "model": arm,
            "outcome": "finished",
            "tape_sha256": "ok",
            "steps": 2,
            "rescues": 0,
            "changed": int(arm != "original"),
        }
        for t, arm in product(study.SOURCES, study.ARMS)
    ]
    assert study.summarize(rows)["booster"]["preserved"]
    rows[1]["rescues"] = 1
    rows[2]["changed"] = 0
    result = study.summarize(rows)
    assert not result["booster"]["preserved"] and not result["exceed"]["preserved"]
    assert len(result["exceed"]["strict"]) == 6 and result["exceed"]["effective"] == 5
    with pytest.raises(ValueError, match="grid"):
        study.summarize(rows[:-1])
    rows[0]["tape_sha256"] = None
    with pytest.raises(ValueError, match="unverified"):
        study.summarize(rows)
