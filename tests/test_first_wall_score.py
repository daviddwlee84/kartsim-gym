"""Reproduce only the 16 invented runs in center-ray-timing.md."""

from pathlib import Path

import pytest


@pytest.fixture
def study(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import first_wall_score

    return first_wall_score


@pytest.mark.parametrize(
    "baseline, hits, alarms, rates",
    [(0, (2, 1, 2, 4), (2, 0, 1, 0), (4 / 9, 1.0)), (None, (0, 3, 0, 6), (0, 2, 0, 1), (0.0, 0.0))],
)
def test_public_pairs(study, baseline, hits, alarms, rates):
    flags = [5, 6, 20, 21, 37, 38, 45, 24, 16]
    signals = [5, 5, 5, 5, 5, 5, 5, 25, 0]
    rows = [study.Run("flag", f, t, baseline) for f, t in zip(flags, signals, strict=True)]
    rows.extend(study.Run("clear", 64, t, baseline) for t in (8, None, 60))
    rows.extend(study.Run("unknown", None, "missing", baseline) for _ in range(4))
    result = study.score(rows)
    assert result.unknown == 4
    assert result.hits.candidate == {"absent": 2, "late": 2, "hit": 3, "early": 2}
    cells = [(True, True), (True, False), (False, True), (False, False)]
    for group, expected in [(result.hits, hits), (result.false_alarms, alarms)]:
        assert tuple(group.cells[k] for k in cells) == expected
        assert group.denominator == sum(expected)
    assert result.hits.rates == (3 / 9, rates[0])
    assert result.false_alarms.rates == (2 / 3, rates[1])


@pytest.mark.parametrize(
    "lead, label",
    [
        (-1, "absent"),
        (0, "absent"),
        (1, "late"),
        (15, "late"),
        (16, "hit"),
        (32, "hit"),
        (33, "early"),
    ],
)
def test_first_signal(study, lead, label):
    assert study.score([study.Run("flag", 40, 40 - lead, None)]).hits.candidate == {label: 1}


def test_missing_is_not_silence(study):
    result = study.score(
        [
            study.Run("flag", 16, "missing", 0),
            study.Run("flag", 16, None, 0),
            study.Run("clear", 64, 64, "missing"),
        ]
    )
    assert result.hits.denominator == 2
    assert result.hits.incomplete == 1
    assert result.hits.cells == {(False, True): 1}
    assert result.hits.rates == (None, 1.0)
    assert result.false_alarms.denominator == result.false_alarms.incomplete == 1
    assert result.false_alarms.rates == (1.0, None)


def test_no_endpoints(study):
    result = study.score([study.Run("unknown", None, 0, None)])
    assert result.unknown == 1
    assert result.hits.rates == result.false_alarms.rates == (None, None)


@pytest.mark.parametrize("bad", [True, False, -1, 1.0, "1"])
def test_invalid_steps(study, bad):
    for row in [("flag", bad, 0, 0), ("clear", 2, bad, None), ("unknown", None, None, bad)]:
        with pytest.raises(ValueError):
            study.score([study.Run(*row)])


@pytest.mark.parametrize(
    "row", [("flag", 0), ("clear", None), ("unknown", 2), ("other", 2), ("clear", 1)]
)
def test_invalid_endpoint_or_signal_beyond_end(study, row):
    with pytest.raises(ValueError):
        study.score([study.Run(*row, 2, None)])
