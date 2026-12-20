"""Distinguish repeated gains from shared wins and opposed seed changes."""

from pathlib import Path

import pytest


@pytest.fixture
def study(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import strict_retention

    return strict_retention


@pytest.mark.parametrize(
    ("changes", "label"),
    [
        ((0, 0, 0), "unchanged"),
        ((1, 1, 1), "unanimous_gain"),
        ((-1, -1, -1), "unanimous_loss"),
        ((-1, 0, -1), "twice_loss"),
        ((1, 0, 1), "twice_gain"),
        ((0, 0, 1), "single_gain"),
        ((0, -1, 0), "single_loss"),
        ((1, -1, 0), "mixed"),
        ((-1, -1, 1), "mixed"),
    ],
)
def test_classification(study, changes, label):
    assert study.classify(dict(zip(study.SEEDS, changes, strict=True))) == label


@pytest.mark.parametrize("changes", [(0, 1, True), (1, 1, 2), (0, -1)])
def test_reject_invalid_signs_or_incomplete_pair(study, changes):
    with pytest.raises(ValueError, match="signed change"):
        study.classify(dict(zip(study.SEEDS, changes, strict=False)))


def test_common_finish_is_not_a_unanimous_gain(study):
    wins = {seed: {"parent": {"a", "b"}, "candidate": {"a", "c"}} for seed in study.SEEDS}
    wins[221]["parent"].remove("a")
    result = study.summarize(["a", "b", "c", "d"], wins)
    assert result["categories"] == {
        "single_gain": 1,
        "unanimous_loss": 1,
        "unanimous_gain": 1,
        "unchanged": 1,
    }
    assert result["arms"]["parent"] == {"all": 1, "any": 2, "finishes": 5}
    assert result["arms"]["candidate"] == {"all": 2, "any": 2, "finishes": 6}
    with pytest.raises(ValueError, match="unexpected"):
        study.summarize(["a", "c", "d"], wins)
    del wins[221]
    with pytest.raises(ValueError, match="incomplete"):
        study.summarize(["a", "b", "c", "d"], wins)
