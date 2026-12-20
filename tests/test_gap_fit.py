"""Test the distinction between a better fit and exact command agreement."""

from pathlib import Path

import pytest


@pytest.fixture
def study(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import gap_fit

    return gap_fit


def test_first_mismatch_is_zero_based_and_multi_head_counts_once(study):
    y = study.torch.zeros(4, 13)
    assert study.measure(y, y)["first"] is None
    pred = y.clone()
    pred[2, 1] = pred[2, 5] = 3
    result = study.measure(pred, y)
    assert result["first"] == 2 and result["joint"] == result["steering"] == 1
    assert result["kl"] > 0
    pred[0, 12] = 1
    assert study.measure(pred, y)["first"] == 0
    pred[0, 0] = float("nan")
    with pytest.raises(ValueError, match="KL"):
        study.measure(pred, y)


def test_both_metrics_must_beat_control_on_full_trajectory(study):
    rows = {k: {"steps": 3839, "kl": 0.2, "joint": 3000} for k in ("parent", *study.ARMS)}
    candidate = rows["extended"]
    candidate["kl"] = 0.1
    assert not study.improved(rows)
    candidate["joint"] -= 1
    assert study.improved(rows)
    candidate["kl"] = 0.2
    assert not study.improved(rows)
    candidate["steps"] -= 1
    with pytest.raises(ValueError, match="incomplete"):
        study.improved(rows)
    del rows["parent"]
    with pytest.raises(ValueError, match="incomplete"):
        study.improved(rows)
