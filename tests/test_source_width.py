"""Protect matched training draws and the strict-superset gate."""

from pathlib import Path

import pytest


@pytest.fixture
def study(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import source_width

    return source_width


def test_equal_road_draws_and_seed_reproduction(study):
    sizes = [2, 3, 4, 5, 6, 7]
    a = study.draws(sizes, 281)
    assert a.shape == (1024, 240)
    assert study.torch.equal(a, study.draws(sizes, 281))
    assert not study.torch.equal(a, study.draws(sizes, 282))
    offset = 0
    for size, block in zip(sizes, a.split(40, dim=1), strict=True):
        assert int(block.min()) >= offset and int(block.max()) < offset + size
        offset += size
    with pytest.raises(ValueError, match="empty"):
        study.draws([1, 0], 281)


def test_better_fit_does_not_buy_a_lost_finish(study):
    def record(name, kl, roads):
        return {
            "sha256": name,
            "draws": "same",
            "strict": roads,
            "fit": {t: {"kl": kl} for t in study.SOURCES},
        }

    base = record("a", 0.3, study.SOURCES[:2])
    wide = record("b", 0.2, study.SOURCES[1:4])
    assert not study.paired(base, wide)["pass"]
    wide["strict"] = study.SOURCES[:3]
    assert study.paired(base, wide)["pass"]
    wide["fit"] = base["fit"]
    assert not study.paired(base, wide)["pass"]
    wide["draws"] = "different"
    with pytest.raises(ValueError, match="matched"):
        study.paired(base, wide)


def test_missing_fit_road_is_not_zero_loss(study):
    base = {"sha256": "a", "draws": "same", "strict": [], "fit": {}}
    with pytest.raises(ValueError, match="panel"):
        study.paired(base, {**base, "sha256": "b"})
