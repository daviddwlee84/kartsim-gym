"""A pooled win must never mask a failed rival or slot."""

from pathlib import Path

import pytest


@pytest.fixture
def study(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import same_base_transfer

    return same_base_transfer


@pytest.fixture
def reports(study):
    return {
        name: {
            "slots": [
                {
                    "slot": slot,
                    "n": 3,
                    "visible": {"clean": 2, "contacts": 1},
                    "masked": {"clean": 1, "contacts": 1},
                }
                for slot in study.SLOTS
            ]
        }
        for name in study.RIVALS
    }


@pytest.mark.parametrize("slot", [0, 1])
@pytest.mark.parametrize("failure", ["tie", "contact", "no_setup"])
def test_transfer_requires_each_slot(study, reports, slot, failure):
    assert study.transfer_pass(reports)
    row = reports[study.RIVALS[-1]]["slots"][slot]
    if failure == "tie":
        row["visible"]["clean"] = 1
    elif failure == "contact":
        row["visible"]["contacts"] = 2
    else:
        row["n"] = 0
    assert not study.transfer_pass(reports)


def test_reject_incomplete_grid(study, reports):
    reports[study.RIVALS[0]]["slots"].pop()
    with pytest.raises(ValueError, match="slot"):
        study.transfer_pass(reports)
    del reports[study.RIVALS[0]]
    with pytest.raises(ValueError, match="rival"):
        study.transfer_pass(reports)


def test_paired_counts(study):
    rows = [
        {"visible": {"clean_pass": v}, "masked": {"clean_pass": m}}
        for v, m in [(True, False), (True, False), (False, True), (True, True), (False, False)]
    ]
    assert study.paired_counts(rows) == {
        "visible_only": 2,
        "masked_only": 1,
        "both": 1,
        "neither": 1,
    }
    assert sum(study.paired_counts([]).values()) == 0
