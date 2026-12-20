"""Check the paired imitation budget, fold separation and strict scoring."""

from pathlib import Path

import pytest


@pytest.fixture
def study(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import source_distill

    return source_distill


def test_balanced_road_and_teacher_allocation(study):
    torch = study.torch
    bank = {}
    for road, n in enumerate((2, 3)):
        bank[road] = {}
        for i, name in enumerate(study.TEACHERS[:n]):
            x = torch.arange(100).reshape(-1, 1)
            y = torch.full_like(x, 10 * road + i)
            bank[road][name] = (x, y)

    def draw(arm):
        return study.sample(bank, arm, torch.Generator().manual_seed(251))

    a, single = draw("single")
    b, multi = draw("multi")
    assert torch.equal(a, b)
    assert single.numel() == multi.numel() == 2 * study.PER_ROAD
    assert single.unique(return_counts=True)[1].tolist() == [48, 48]
    assert multi.unique(return_counts=True)[1].tolist() == [24, 24, 16, 16, 16]


def test_unbalanced_teachers_rejected(study, monkeypatch):
    monkeypatch.setattr(study, "PER_ROAD", 5)
    with pytest.raises(ValueError, match="unbalanced"):
        study.sample({"road": {"a": None, "b": None}}, "multi", None)


def test_fold_inventory_excludes_previous_and_repeated_proxies(study, monkeypatch):
    monkeypatch.setattr(study, "PANEL", ("previous",))
    groups = {"previous": {"fold": 1, "proxy": "used"}, "alias": {"fold": 1, "proxy": "used"}}
    for fold in range(1, 6):
        for i in range(3):
            groups[f"road-{fold}-{i}"] = {"fold": fold, "proxy": f"group-{fold}-{i % 2}"}
    picked = study.development(groups)
    assert len({groups[t]["proxy"] for t in picked}) == 10
    assert "alias" not in picked and "previous" not in picked
    assert [groups[t]["fold"] for t in picked] == [1, 1, 2, 2, 3, 3, 4, 4, 5, 5]
    assert study.development(dict(reversed(list(groups.items())))) == picked
    del groups["road-5-1"]
    with pytest.raises(ValueError, match="incomplete"):
        study.development(groups)


def test_strict_and_standard_share_a_complete_grid(study):
    rows = [
        {"model": "m", "track": t, "outcome": "finished", "tape_sha256": "ok", "rescues": n}
        for t, n in [("a", 0), ("b", 1)]
    ]
    rows.append({"model": "m", "track": "c", "outcome": "stuck", "rescues": 0})

    def count(rs):
        return study.counts(rs, ["m"], ["a", "b", "c"])

    assert count(rows) == {"m": {"standard": 2, "strict": ["a"]}}
    for bad in (rows[:-1], [*rows, rows[0]], [*rows[:-1], rows[0]]):
        with pytest.raises(ValueError, match="race"):
            count(bad)
    for key, value in [("tape_sha256", None), ("rescues", False), ("rescues", -1)]:
        with pytest.raises(ValueError, match="unverified"):
            count([{**rows[0], key: value}, *rows[1:]])
