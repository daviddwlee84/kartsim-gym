"""Validate grouped exclusion and paired policy denominators."""

import json
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def study(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import wall_advantage

    return wall_advantage


def test_proxy_excludes_all_seeds_and_directions(study):
    x = np.arange(12, dtype=float).reshape(6, 2)
    groups = ["shared", "shared", "other", "other", "last", "last"]
    y = [10, 20, 2, 2, 2, None]
    pred = study.predict(x, y, groups)
    assert pred[:2] == pytest.approx([2, 2])
    x[1] = 10000
    y[:2] = [-900, 400]
    assert study.predict(x, y, groups)[0] == pytest.approx(pred[0])
    with pytest.raises(ValueError, match="insufficient"):
        study.predict(x, y, ["one"] * 6)


def test_ridge_scale_and_held_out_features(study):
    # Training z = (-1, 1), mean gain = 2, slope = 4 / (2 + 2) = 1.
    # Duplicating both rows doubles the data terms and the ridge penalty.
    for copies in (1, 2):
        x = np.array([[1.0], [0.0]] + [[-1.0], [1.0]] * copies)
        y = [10, 20] + [0, 4] * copies
        groups = ["held", "held"] + ["train", "train"] * copies
        assert study.predict(x, y, groups)[:2] == pytest.approx([3, 2])
        x[1, 0] = 10_000
        assert study.predict(x, y, groups)[0] == pytest.approx(3)


def test_zero_threshold_and_incomplete_windows(study):
    rows = [
        {"model": m, "gain_m": gain, "live": {"outcome": "stuck"}, "back": {"outcome": "fell"}}
        for m in study.study.wall.MODELS
        for gain in (2, -4, None)
    ]
    pred = [1, 0, 2] * 3
    score = study.score(rows, pred)
    assert score["pass"] and score["all"]["censored_chosen"] == 3
    assert score["all"]["policy_m"] == 1 and score["all"]["always_m"] == -1
    assert score["all"]["outcomes"] == {"stuck": 3, "fell": 6}
    pred[0] = 0
    assert not study.score(rows, pred)["pass"]


def test_sources(study):
    if not (study.R85 / "summary.json").is_file():
        pytest.skip("requires R85")
    _, rows, x, groups = study.inputs()
    assert x.shape == (54, 58) and len(set(groups)) == 16
    assert sum(r["gain_m"] is not None for r in rows) == 44


def test_archive(study):
    root = study.RUNS / "wall-advantage-r86"
    if not (root / "summary.json").is_file():
        pytest.skip("requires R86")
    result = json.loads((root / "summary.json").read_bytes())
    plan = study.read(root / "plan.json", result["plan_sha256"])
    old, rows, x, groups = study.inputs()
    assert (
        plan["r85"] == study.REPORT and plan["proxies"] == groups and plan["pairs"] == old["pairs"]
    )
    assert result["cpu_s"] < plan["cpu_limit"]
    for group in set(groups):
        held = np.array(groups) == group
        idx = [i for i, r in enumerate(rows) if not held[i] and r["gain_m"] is not None]
        y = np.array([rows[i]["gain_m"] for i in idx])
        z = np.clip((x - x[idx].mean(0)) / np.maximum(1e-5, x[idx].std(0)), -8, 8)
        design = z[idx] - z[idx].mean(0)
        alpha = np.linalg.solve(design @ design.T + len(y) * np.eye(len(y)), y - y.mean())
        expected = y.mean() + (z[held] - z[idx].mean(0)) @ design.T @ alpha
        np.testing.assert_allclose(np.asarray(result["predictions"])[held], expected, atol=1e-9)
    gains = [
        r["gain_m"] if p > 0 else 0
        for r, p in zip(rows, result["predictions"], strict=True)
        if r["gain_m"] is not None
    ]
    assert result["all"]["policy_m"] == pytest.approx(sum(gains) / 44)
    assert all(result[k] == v for k, v in study.score(rows, result["predictions"]).items())
