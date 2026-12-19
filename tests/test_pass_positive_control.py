"""Keep the reference driver blind and retain the full opportunity grid."""

from itertools import product
from pathlib import Path

import pytest


@pytest.fixture
def study(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import pass_positive_control

    return pass_positive_control


@pytest.fixture
def grid(study):
    setups = [
        {"rival": r, "slot": slot, "included": [160] if slot == 0 else []}
        for r, slot in product(study.RIVALS, (0, 1))
    ]
    cases = [
        {
            "rival": r,
            "slot": 0,
            "start": 160,
            "original": {"status": "interrupted", "steps": 96, "contacts": 0, "clean_pass": False},
            "expert": {"status": "scored", "steps": 96, "contacts": 0, "clean_pass": True},
        }
        for r in study.RIVALS
    ]
    return setups, cases


def test_requires_success_against_each_rival(study, grid):
    setups, cases = grid
    assert study.summarize(setups, cases)["pass"]
    cases[1]["expert"]["clean_pass"] = False
    assert not study.summarize(setups, cases)["pass"]


def test_incomplete_and_duplicate(study, grid):
    setups, cases = grid
    for bad in (cases[:-1], [*cases, cases[0]]):
        with pytest.raises(ValueError, match="opportunity"):
            study.summarize(setups, bad)
    with pytest.raises(ValueError, match="opportunity"):
        study.summarize(setups[:-1], cases)


@pytest.mark.parametrize(
    ("field", "value"), [("status", "interrupted"), ("steps", 95), ("contacts", 1)]
)
def test_reject_invalid_clean_pass(study, grid, field, value):
    setups, cases = grid
    cases[0]["expert"][field] = value
    with pytest.raises(ValueError, match="clean conversion"):
        study.summarize(setups, cases)


def test_solo_only_receives_state(study):
    state = object()
    assert study.Solo(lambda x: x).greedy({"state": state, "peers": object()}) is state
