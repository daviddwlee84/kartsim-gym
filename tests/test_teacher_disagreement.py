"""Check common-input teacher comparisons and road-balanced rates."""

from pathlib import Path

import pytest


@pytest.fixture
def study(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import teacher_disagreement

    return teacher_disagreement


def test_multiple_heads_count_as_one_command(study):
    y = study.torch.zeros(3, 13)
    z = y.clone()
    z[0, [1, 5, 8, 10, 12]] = 1
    z[1, 12] = 2
    assert study.measure(y, y, z) == {
        "steps": 3,
        "joint": 2,
        "steer": 1,
        "accel": 1,
        "drift": 1,
        "booster": 1,
        "exceed": 2,
    }
    with pytest.raises(ValueError, match="unverified"):
        study.measure(y, z, z)
    z[0, 0] = float("nan")
    with pytest.raises(ValueError, match="unverified"):
        study.measure(y, y, z)


def test_unequal_length_histories(study):
    hits = dict.fromkeys(study.METRICS, 1)
    misses = dict.fromkeys(study.METRICS, 0)
    rates = study.rates([{"steps": 1, **hits}, {"steps": 3, **misses}])
    assert rates["decision"]["joint"] == 0.25
    assert rates["equal_road"]["joint"] == 0.5
    with pytest.raises(ValueError, match="impossible"):
        study.rates([{"steps": 1, **misses, "joint": 1}])
    with pytest.raises(ValueError, match="missing"):
        study.rates([{"steps": 0, **misses}])


def test_exact_road_and_donor_membership(study):
    rows = [
        {
            "track": track,
            "donor": study.DONOR if track == study.TARGET else study.SINGLE,
            "steps": 1,
            **dict.fromkeys(study.METRICS, 0),
        }
        for track in study.SOURCES
    ]
    assert study.summarize(rows)[study.SINGLE]["roads"] == 5
    for bad in (rows[:-1], [*rows, rows[0]], [*rows[:-1], rows[0]]):
        with pytest.raises(ValueError, match="donor"):
            study.summarize(bad)
    rows[-1]["donor"] = study.SINGLE
    with pytest.raises(ValueError, match="donor"):
        study.summarize(rows)
