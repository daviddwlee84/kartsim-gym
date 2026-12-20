"""Check global actor projection and the paired strict gate without a simulator."""

import json
from itertools import product
from pathlib import Path

import pytest


@pytest.fixture
def study(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import conflict_projection

    return conflict_projection


def test_projection_uses_all_parameters_and_only_removes_opposition(study):
    torch = study.torch
    target = (torch.tensor([[1.0, 0.0]]), torch.tensor([2.0]))
    mixed = (torch.tensor([[-3.0, 7.0]]), torch.tensor([3.0]))
    # Auxiliary (-4, 7, 1) opposes the target globally despite the aligned bias.
    grads, conflict = study.project(mixed, target)
    assert conflict
    torch.testing.assert_close(grads[0], torch.tensor([[-2.6, 7.0]]))
    torch.testing.assert_close(grads[1], torch.tensor([3.8]))
    dot = sum(((g - t) * t).sum().item() for g, t in zip(grads, target, strict=True))
    assert dot == pytest.approx(0, abs=1e-6)


@pytest.mark.parametrize(("scale", "bias"), [(1.0, 3.0), (1.0, 2.0), (0.0, 3.0)])
def test_nonconflicts_return_exact_mixed_even_with_cancellation(study, scale, bias):
    torch = study.torch
    # Reconstructing mixed from (mixed - target) + target would lose the tiny value.
    mixed = (torch.tensor([1e-12]), torch.tensor([bias]))
    target = (torch.tensor([scale]), torch.tensor([scale]))
    grads, conflict = study.project(mixed, target)
    assert not conflict and grads is mixed


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_gradients_are_not_silent_noops(study, bad):
    valid = (study.torch.zeros(1),)
    invalid = (study.torch.tensor([bad]),)
    for mixed, target in ((invalid, valid), (valid, invalid)):
        with pytest.raises(ValueError, match="nonfinite"):
            study.project(mixed, target)


@pytest.mark.parametrize("opposed", [False, True])
def test_backward_matches_weighted_target_on_one_forward_pass(study, opposed):
    torch = study.torch
    assert (study.BATCH, study.PER_ROAD) == (240, 40)
    # The binary heads have exactly zero target gradient at uniform logits.
    params = (torch.zeros(7, requires_grad=True), torch.zeros(6, requires_grad=True))
    predicted = torch.cat(params).expand(240, -1)
    labels = torch.zeros_like(predicted)
    labels[-40:, 0] = 1
    labels[:200, 0] = -1 if opposed else 1
    labels[:200, 8] = 1
    mixed = torch.autograd.grad(
        study.objective(predicted, labels, "w256"), params, retain_graph=True
    )
    target = torch.autograd.grad(
        study.objective(predicted, labels, "target40"), params, retain_graph=True
    )
    assert study.backward(predicted, labels, params, projected=True) is opposed
    if opposed:
        torch.testing.assert_close(params[0].grad, target[0], atol=1e-7, rtol=1e-6)
    else:
        assert torch.equal(params[0].grad, mixed[0])
    assert torch.equal(params[1].grad, mixed[1])


def test_gate_rejects_rescued_target_and_paired_loss_even_with_replacement(study):
    from matched_target_dose import summarize

    assert study.SEEDS == (281, 282, 283) and len(study.SOURCES) == 6
    rows = []
    for seed, arm, track in product(study.SEEDS, study.ARMS, study.SOURCES):
        candidate = arm == "projected"
        finish = candidate or track != study.TARGET
        if seed == 283 and track in study.SOURCES[:2]:
            finish = candidate == (track == study.SOURCES[1])
        row = {"model": f"{arm}-{seed}", "track": track, "rescues": 0, "outcome": "stuck"}
        if finish:
            row.update(outcome="finished", tape_sha256="checked")
            if seed == 282 and track == study.TARGET:
                row["rescues"] = 1
        rows.append(row)
    pairs = summarize(rows, study.ARMS)["pairs"]
    assert pairs[283]["other_strict"] == [4, 4]
    assert study.decision(pairs) == {"passed_seeds": [281], "pass": False}


def test_private_comparison_if_present(study):
    from matched_target_dose import summarize

    folder = study.RUNS / "conflict-projection-r39"
    if not (folder / "summary.json").is_file():
        pytest.skip("requires local R39 panel")
    result = json.loads((folder / "summary.json").read_bytes())
    for name in ("plan", "exports"):
        assert study.file_sha256(folder / f"{name}.json") == result[f"{name}_sha256"]
    plan = json.loads((folder / "plan.json").read_bytes())
    exports = json.loads((folder / "exports.json").read_bytes())
    assert plan["pin"] == study.KARTSIM_COMMIT and plan["report"] == study.REFERENCE
    assert (
        plan["updates"] == 1024
        and plan["target_per_update"] == 40
        and plan["auxiliary_per_update"] == 200
    )
    assert set(plan["tracks"]) == set(study.SOURCES)
    assert 0 < result["cpu_s"] < plan["cpu_limit"] == 420
    models = [f"{arm}-{seed}" for seed, arm in product(study.SEEDS, study.ARMS)]
    assert set(exports) == set(models)
    for seed in study.SEEDS:
        assert 0 <= result["conflict_steps"][str(seed)] <= plan["updates"]
    for name, digest in exports.items():
        root = folder if name.startswith("projected-") else study.RUNS / "source-width-r28"
        assert study.file_sha256(root / f"{name}.pt") == digest
    rows = result["rows"]
    assert [(r["model"], r["track"]) for r in rows] == list(product(models, study.SOURCES))
    for row in rows:
        if row["outcome"] == "finished":
            tape = folder / "{model}-{track}.json".format(**row)
            assert study.file_sha256(tape) == row["tape_sha256"]
    pairs = summarize(rows, study.ARMS)["pairs"]
    assert {str(s): p for s, p in pairs.items()} == result["pairs"]
    assert study.decision(pairs) == {k: result[k] for k in ("pass", "passed_seeds")}


def test_budget_stops_before_another_step(study, monkeypatch):
    assert study.LIMIT == 420
    monkeypatch.setattr(study, "cpu_seconds", lambda: 420)
    with pytest.raises(RuntimeError, match="budget"):
        study.budget()
