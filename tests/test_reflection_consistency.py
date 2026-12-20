"""Check the detached reflection objective and source preservation."""

import json
from pathlib import Path

import pytest


@pytest.fixture
def study(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import mirror_imitation

    return mirror_imitation


def test_original_receives_only_imitation_gradient(study):
    torch = study.torch
    original = torch.randn(5, 13, requires_grad=True)
    reflected = torch.randn(5, 13, requires_grad=True)
    labels = torch.randn(5, 13)
    states = torch.randn(5, 82)
    before = states.clone()
    outputs = iter((original, reflected))

    class Net:
        def actor(self, x):
            return next(outputs)

        def norm(self, x):
            return x

    loss = study.consistency_loss(Net(), states, labels)
    loss.backward()
    expected = study.distillation_loss(original, labels)
    torch.testing.assert_close(original.grad, torch.autograd.grad(expected, original)[0])
    assert torch.equal(before, states) and reflected.grad.abs().sum() > 0
    target = study.distillation_loss(reflected[:, study.PERM], original.detach())
    torch.testing.assert_close(loss, expected + 0.1 * target)


def test_consistency_archive_if_present(study):
    root = study.RUNS / "reflection-consistency-r44"
    if not (root / "summary.json").is_file():
        pytest.skip("needs R44 student archive")
    result = json.loads((root / "summary.json").read_bytes())
    plan = json.loads(study.checked(root / "plan.json", result["plan_sha256"]))
    assert (
        plan["detach"] == "original"
        and plan["consistency_weight"] == 0.1
        and "reflect_first" not in plan
    )
    _, sources, tracks, groups, _, parents, indices, prior = study.registration()
    assert plan["controls"] == parents and result["rows"][:48] == prior
    assert {str(s): study.digest(idx) for s, idx in indices.items()} == plan["draws"]
    students = tuple(f"consistent-{s}" for s in study.SEEDS)
    exports = json.loads(study.checked(root / "exports.json", result["exports_sha256"]))
    for name in students:
        study.checked(root / f"{name}.pt", exports[name])
    logs = study.checked(root / study.transfer.LOG, result["counters_sha256"]).splitlines()
    study.verify_rows(root, result["rows"][48:], logs, students, {**sources, **tracks}, {})
    gate = study.decision(result["rows"], sources, tracks, groups, "consistent")
    assert json.loads(json.dumps(gate)) == {k: result[k] for k in gate}
