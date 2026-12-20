"""Verify lagged weights, unchanged batches and the full road panel."""

import json
from pathlib import Path

import pytest


@pytest.fixture
def study(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import adaptive_road_loss

    return adaptive_road_loss


def test_first_update_and_lagged_weights(study):
    torch = study.torch
    x = torch.zeros(240, 13, requires_grad=True)
    y = torch.zeros_like(x)
    y[:40, 0] = 8
    objective = study.RoadLoss()
    initial = objective(x, y)
    reference = study.distillation_loss(x, y)
    assert torch.equal(initial, reference)
    assert torch.equal(torch.autograd.grad(initial, x)[0], torch.autograd.grad(reference, x)[0])
    assert objective.history[0]["weights"] == pytest.approx([1 / 6] * 6)
    assert not objective.ema.requires_grad
    expected = torch.softmax(0.05 * torch.tensor(objective.history[0]["kl"]), 0)
    assert expected[0] > expected[1]
    second = objective(x, y.roll(40, 0))
    assert objective.history[1]["weights"] == pytest.approx(expected.tolist())
    assert torch.allclose(second, expected[1] * reference * 6)
    second.backward()
    assert torch.isfinite(x.grad).all()


def test_block_check_rejects_swapped_draws(study):
    idx = study.torch.arange(240).repeat(1024, 1)
    study.check_blocks(idx, [40] * 6)
    idx[5, 39:41] = idx[5, 39:41].flip(0)
    with pytest.raises(ValueError, match="mixed road"):
        study.check_blocks(idx, [40] * 6)
    with pytest.raises(ValueError, match="grid"):
        study.check_blocks(idx[:-1], [40] * 6)


def test_fit_uses_objective_without_changing_draws(study, tmp_path):
    torch = study.torch
    rng = torch.Generator().manual_seed(60)
    x = torch.randn(240, 82, generator=rng)
    y = torch.randn(240, 13, generator=rng)
    idx = torch.arange(240).repeat(3, 1)
    control = study.fit(x, y, idx, 281, 32, tmp_path / "baseline.pt")
    loss = study.RoadLoss()
    treatment = study.fit(x, y, idx, 281, 32, tmp_path / "adaptive.pt", objective=loss)
    assert len(loss.history) == 3
    assert treatment["draws"] == control["draws"] == study.digest(idx)
    a, b = (
        torch.load(tmp_path / name, weights_only=True, map_location="cpu")
        for name in ("baseline.pt", "adaptive.pt")
    )
    assert any(not torch.equal(a[k], b[k]) for k in a if k.startswith("actor."))
    assert all(torch.equal(a[k], b[k]) for k in a if not k.startswith("actor."))


def test_local_panel(study):
    from adapt_transfer import verify_rows
    from pass_forks import checked
    from student_state_rehearsal import read

    root = study.RUNS / "adaptive-road-loss-r60"
    if not (root / "summary.json").exists():
        pytest.skip("requires R60 training and evaluation archive")
    report = json.loads((root / "summary.json").read_bytes())
    plan = read(root / "plan.json", report["plan_sha256"])
    exports = read(root / "exports.json", report["exports_sha256"])
    bank, sources, tracks, groups, teachers, parents, indices, prior = study.registration()
    x, y = (study.torch.cat(parts) for parts in zip(*bank.values(), strict=True))
    assert plan["states"] == study.digest(x) and plan["logits"] == study.digest(y)
    assert plan["teachers"] == teachers and plan["groups"] == groups
    assert plan["draws"] == {str(seed): study.digest(idx) for seed, idx in indices.items()}
    assert plan["pin"] == study.KARTSIM_COMMIT and report["cpu_s"] < plan["cpu_limit"]
    assert (plan["temperature"], plan["decay"], plan["initial_ema"]) == (1, 0.95, 0)
    assert (
        plan["sources"] == sources and plan["development"] == tracks and plan["controls"] == parents
    )
    assert len(prior) == 48 and report["rows"][:48] == prior and len(report["rows"]) == 96
    torch = study.torch
    for seed in study.SEEDS:
        base = f"w256-{seed}"
        student = f"adaptive-{seed}"
        control = study.load(root / f"{base}.pt", exports[base]["sha256"])
        original = study.load(study.transfer.R28 / f"{base}.pt", parents[base]).state_dict()
        assert all(torch.equal(v, original[k]) for k, v in control.state_dict().items())
        study.check_pair(control, study.load(root / f"{student}.pt", exports[student]["sha256"]))
        assert exports[base]["draws"] == exports[student]["draws"] == study.digest(indices[seed])
        history = read(root / f"loss-{seed}.json", exports[student]["history_sha256"])
        assert len(history) == 1024
        ema = torch.zeros(6)
        for step in history:
            assert step["weights"] == pytest.approx(ema.softmax(0).tolist(), abs=1e-6)
            ema = ema * 0.95 + torch.tensor(step["kl"]) * 0.05
            assert torch.isfinite(ema).all()
    logs = checked(root / study.transfer.LOG, report["counters_sha256"]).read_bytes().splitlines()
    verify_rows(root, report["rows"][48:], logs, study.STUDENTS, {**sources, **tracks}, {})
    result = study.decision(report["rows"], sources, tracks, groups, study.ARM)
    assert json.loads(json.dumps(result)) == {k: report[k] for k in result}
