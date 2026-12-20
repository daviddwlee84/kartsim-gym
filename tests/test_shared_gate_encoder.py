"""Check gate routing, paired initialization and the frozen R54 panel."""

import json
from pathlib import Path

import pytest


@pytest.fixture
def study(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import shared_gate_encoder

    return shared_gate_encoder


def test_same_initial_logits_and_parameter_budget(study):
    torch = study.torch
    raw = torch.randn(32, 82)
    models, initial = study.pair(raw, 281)
    torch.manual_seed(281)
    original = study.Policy(hidden=study.WIDTH)
    original.update_norm(raw)
    for model in models.values():
        assert sum(p.numel() for p in model.actor[0].parameters()) == 220
        assert torch.equal(original.norm(raw), model.norm(raw))
        logits = model.actor(model.norm(raw))
        assert torch.equal(logits, original.actor(original.norm(raw)))
        assert study.digest(logits.detach()) == initial
        logits.square().mean().backward()
        assert model.actor[0].output.weight.grad.abs().sum() > 0
    a, b = (models[k].state_dict() for k in study.ARMS)
    assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


def test_one_unit_is_shared_or_routed_to_just_one_gate(study):
    torch = study.torch
    raw = torch.arange(82, dtype=torch.float32).repeat(2, 1)
    raw[:, study.START : study.END] = 0
    for arm in study.ARMS:
        layer = study.GateResidual(arm)
        with torch.no_grad():
            layer.hidden.weight.zero_()
            layer.hidden.bias.zero_()
            layer.hidden.bias[8] = 1.0
            layer.output.weight[3, 8] = 1.0
        expected = raw.clone()
        for gate in range(5) if arm == "shared" else [2]:
            expected[:, study.START + 5 * gate + 3] = torch.tanh(torch.tensor(1.0))
        torch.testing.assert_close(layer(raw), expected)
        torch.testing.assert_close(layer(raw[0]), expected[0])
        with pytest.raises(ValueError, match="82"):
            layer(raw[:, :81])


def test_no_gate_reads_another_gate(study):
    torch = study.torch
    x = torch.zeros(3, 82)
    x[1, study.START : study.START + 5] = 1
    x[2, study.END - 5 : study.END] = 1
    for arm in study.ARMS:
        layer = study.GateResidual(arm)
        with torch.no_grad():
            layer.output.weight.fill_(0.1)
        y = layer(x)
        torch.testing.assert_close(y[0, study.START + 5 :], y[1, study.START + 5 :])
        torch.testing.assert_close(y[0, : study.END - 5], y[2, : study.END - 5])
        if arm == "shared":
            torch.testing.assert_close(
                y[1, study.START : study.START + 5], y[2, study.END - 5 : study.END]
            )


def test_wrong_route_checkpoint_rejected(study, tmp_path):
    path = tmp_path / "separate-281.pt"
    study.torch.save({"arm": "shared", "columns": study.observation.GATES}, path)
    with pytest.raises(ValueError, match="routing"):
        study.load_student(path, study.file_sha256(path))


def test_archive_if_present(study):
    from adapt_transfer import verify_rows

    root = study.RUNS / "shared-gate-encoder-r54"
    if not (root / "summary.json").is_file():
        pytest.skip("requires the local R54 panel")
    result = json.loads((root / "summary.json").read_bytes())
    plan = json.loads(study.checked(root / "plan.json", result["plan_sha256"]))
    exports = json.loads(study.checked(root / "exports.json", result["exports_sha256"]))
    bank, sources, tracks, groups, _, parents, indices, prior = study.registration()
    assert plan["pin"] == study.KARTSIM_COMMIT and plan["controls"] == parents
    assert plan["columns"] == list(study.observation.GATES) and result["cpu_s"] < plan["cpu_limit"]
    raw, labels = (study.torch.cat(parts) for parts in zip(*bank.values(), strict=True))
    assert plan["raw"] == study.digest(raw) and plan["labels"] == study.digest(labels)
    for seed in study.SEEDS:
        originals, initial = study.pair(raw, seed)
        for arm in study.ARMS:
            name = f"{arm}-{seed}"
            log = exports[name]
            assert log["initial_logits"] == initial
            assert log["draws"] == plan["draws"][str(seed)] == study.digest(indices[seed])
            net = study.load_student(root / f"{name}.pt", log["sha256"])
            assert log["actor_parameters"] == sum(
                p.numel() for p in originals[arm].actor.parameters()
            )
            assert net.actor[0].output.weight.abs().sum() > 0
            frozen = originals[arm].state_dict()
            assert all(
                study.torch.equal(v, frozen[k])
                for k, v in net.state_dict().items()
                if not k.startswith("actor.")
            )
    rows = result["rows"]
    logs = study.checked(root / study.transfer.LOG, result["counters_sha256"]).splitlines()
    assert len(rows) == 96
    verify_rows(root, rows, logs, study.NAMES, {**sources, **tracks}, {})
    scores = study.results(rows, prior, sources, tracks, groups)
    assert json.loads(json.dumps(scores)) == {k: result[k] for k in scores}

    # Check both reference choices from terminal outcomes, without the scorer.
    strict = {}
    for row in prior + rows:
        if row["outcome"] == "finished" and row["rescues"] == 0:
            strict.setdefault(row["model"], set()).add(row["track"])
    for control, candidate, report in (
        ("separate", "shared", result),
        ("w256", "separate", result["vs_original"]["separate"]),
        ("w256", "shared", result["vs_original"]["shared"]),
    ):
        passed = []
        for seed in study.SEEDS:
            a = strict.get(f"{control}-{seed}", set())
            b = strict.get(f"{candidate}-{seed}", set())
            for key, panel in (("source", sources), ("development", tracks)):
                cell = report["pairs"][str(seed)][key]
                assert set(cell["gain"]) == (b - a) & panel.keys()
                assert set(cell["loss"]) == (a - b) & panel.keys()
            if not (a - b) & sources.keys() and len(b & tracks.keys()) > len(a & tracks.keys()):
                passed.append(seed)
        assert report["passed_seeds"] == passed
        assert report["pass"] == (len(passed) == len(study.SEEDS))
