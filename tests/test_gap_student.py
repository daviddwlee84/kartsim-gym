"""Test equal-budget continuation and per-road retention."""

from pathlib import Path

import pytest


@pytest.fixture
def study(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import gap_student

    return gap_student


def test_replace_only_last_forty_with_aligned_targets(study):
    torch = study.torch
    original = {}
    for i in range(5):
        x = torch.arange(100) + i * 100
        original[str(i)] = (x, x + 1)
    x = torch.arange(37) + 500
    extra = (x, x + 1)
    generators = [torch.Generator().manual_seed(26251) for _ in study.ARMS]
    for _ in range(3):
        (a, ya), (b, yb) = [
            study.batches(original, extra, arm, gen)
            for arm, gen in zip(study.ARMS, generators, strict=True)
        ]
        assert torch.equal(a[:200], b[:200])
        assert torch.bincount(a // 100).tolist() == [48] * 5
        assert torch.bincount(b // 100).tolist() == [40] * 6
        assert (b[200:] >= 500).all()
        assert torch.equal(ya, a + 1) and torch.equal(yb, b + 1)
    with pytest.raises(ValueError, match="paired"):
        study.batches(original, extra, "unknown", generators[0])
    original[study.TARGET] = original.pop("0")
    with pytest.raises(ValueError, match="paired"):
        study.batches(original, extra, "rehearsal", generators[0])


def test_target_cannot_compensate_for_lost_road(study):
    old = list("abcde")
    after = [*old[1:], study.TARGET]
    result = study.compare(old, after, old, old)
    assert result["gain"] and result["lost"] == ["a"] and not result["pass"]
    assert not study.compare(after, after, old, old)["pass"]
    assert not study.compare(old, old, old, old)["pass"]


def test_parent_retention_is_a_separate_diagnostic(study):
    old = list("abcde")
    result = study.compare(old[:3], [*old[:4], study.TARGET], old, old)
    assert result == {
        "gain": True,
        "old_gains": ["d"],
        "lost": [],
        "lost_from_parent": ["e"],
        "pass": True,
    }
    with pytest.raises(ValueError, match="original"):
        study.compare([], [], [*old[:4], study.TARGET], old)
