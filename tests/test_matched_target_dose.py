"""Keep target sample weights fixed when disabling auxiliary gradients."""

import hashlib
from itertools import product
from pathlib import Path

import pytest


@pytest.fixture
def study(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import matched_target_dose

    return matched_target_dose


def test_target_gradients_are_unchanged(study):
    torch = study.torch
    g = torch.Generator().manual_seed(123)
    pred = torch.randn(study.BATCH, 13, generator=g, dtype=torch.float64, requires_grad=True)
    labels = torch.randn(study.BATCH, 13, generator=g, dtype=torch.float64)
    mixed, isolated = [
        torch.autograd.grad(study.objective(pred, labels, arm), pred)[0] for arm in study.ARMS
    ]
    n = study.PER_ROAD
    assert (study.BATCH, n) == (240, 40)
    assert torch.count_nonzero(mixed[:-n]) > 0
    assert torch.count_nonzero(isolated[:-n]) == 0
    assert torch.count_nonzero(isolated[-n:]) > 0
    torch.testing.assert_close(mixed[-n:], isolated[-n:], rtol=1e-12, atol=1e-15)
    with pytest.raises(ValueError, match="batch"):
        study.objective(pred[-n:], labels[-n:], "target40")


def test_exact_target_block_and_digest(study):
    sizes = [2, 3, 4, 5, 6, 7]
    seed = study.SEEDS[0]
    original = study.draws(sizes, seed)
    digest = hashlib.sha256(original.numpy().tobytes()).hexdigest()
    selected = study.matched_indices(sizes, seed, digest)
    assert study.torch.equal(selected, original)
    assert selected[:, -40:].numel() == 40960
    assert int(selected[:, -40:].min()) >= sum(sizes[:-1])
    with pytest.raises(ValueError, match="draws"):
        study.matched_indices(sizes, seed + 1, digest)
    with pytest.raises(ValueError, match="trajectory"):
        study.matched_indices(sizes[:-1], seed, digest)


def test_assisted_target_and_other_road_losses(study):
    rows = []
    for seed, arm, track in product(study.SEEDS, study.ARMS, study.SOURCES):
        target = track == study.TARGET
        finish = (arm == "target40") == target
        row = {"model": f"{arm}-{seed}", "track": track, "rescues": 0, "outcome": "stuck"}
        if finish:
            row.update(outcome="finished", tape_sha256="checked")
        rows.append(row)
    result = study.summarize(rows)
    assert result["all_target_gains"]
    for pair in result["pairs"].values():
        assert pair["other_strict"] == [5, 0]
        assert pair["lost"] == sorted(set(study.SOURCES) - {study.TARGET})
    rows[-1]["rescues"] = 1
    result = study.summarize(rows)
    assert not result["all_target_gains"]
    assert result["pairs"][study.SEEDS[-1]]["target"] == [False, False]
    with pytest.raises(ValueError, match="race"):
        study.summarize(rows[:-1])
