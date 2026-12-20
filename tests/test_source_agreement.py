"""Check matched exposure, not just matching sample totals."""

from itertools import product
from pathlib import Path

import pytest


@pytest.fixture
def study(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import source_agreement

    return source_agreement


def test_one_joint_miss_per_decision(study):
    expected = study.torch.zeros((3, 5), dtype=study.torch.int64)
    predicted = expected.clone()
    predicted[0, :2] = 1
    predicted[1, 4] = 1
    assert study.compare(predicted, expected) == {"steps": 3, "steering": 1, "joint": 2}
    for a, b in [
        (predicted, expected[:2]),
        (expected[:0], expected[:0]),
        (expected[:, :4], expected[:, :4]),
    ]:
        with pytest.raises(ValueError, match="aligned"):
            study.compare(a, b)


@pytest.fixture
def rows(study):
    result = []
    for seed, arm, track in product(study.SEEDS, study.ARMS, ("a", "b")):
        common = {"steps": 4, "steering": 1, "joint": 2}
        other = {"steps": 3, "steering": 0, "joint": 1}
        result.append(
            {
                "seed": seed,
                "arm": arm,
                "track": track,
                "strict": track == "a",
                "by_teacher": {study.SINGLE: common, study.TEACHERS[1]: other},
                "common": common.copy(),
                "all": {"steps": 7, "steering": 1, "joint": 3},
            }
        )
    return result


def test_match_each_road_even_when_totals_agree(study, rows):
    result = study.summarize(rows, ["a", "b"])
    assert len(result) == 3 and result[0]["multi"]["strict"] == 1
    assert result[0]["single"]["all"] == {"steps": 14, "steering": 2, "joint": 6}
    for row, shift in zip(rows[:2], (1, -1), strict=True):
        row["by_teacher"][study.SINGLE]["steps"] += shift
        row["common"]["steps"] += shift
        row["all"]["steps"] += shift
    with pytest.raises(ValueError, match="different observation"):
        study.summarize(rows, ["a", "b"])


def test_missing_duplicate_or_inconsistent(study, rows):
    for bad in (rows[:-1], [*rows, rows[0]]):
        with pytest.raises(ValueError, match="grid"):
            study.summarize(bad, ["a", "b"])
    rows[0]["all"]["joint"] = 0
    with pytest.raises(ValueError, match="inconsistent"):
        study.summarize(rows, ["a", "b"])


def test_steering_misses_are_joint_misses(study, rows):
    rows[0]["by_teacher"][study.SINGLE]["steering"] = 3
    with pytest.raises(ValueError, match="disagreement"):
        study.summarize(rows, ["a", "b"])
