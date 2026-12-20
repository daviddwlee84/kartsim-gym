"""Check feature identity, matched initial logits and paired gate evidence."""

import json
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def study(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import gate_appendix

    return gate_appendix


def test_appendix_preserves_raw_and_batch_semantics(study):
    raw = np.random.default_rng(53).normal(size=(32, 82)).astype(np.float32)
    before = raw.copy()
    for arm in study.ARMS:
        augmented = study.augment(raw, arm)
        assert augmented.shape == (32, 90)
        np.testing.assert_array_equal(augmented[:, :82], before)
        expected = before if arm == "duplicate" else study.relative_normals(before)
        np.testing.assert_array_equal(augmented[:, 82:], expected[:, study.CHANGED])
        np.testing.assert_array_equal(augmented, np.stack([study.augment(x, arm) for x in raw]))
        with pytest.raises(ValueError, match="width"):
            study.augment(augmented, arm)
    np.testing.assert_array_equal(raw, before)
    with pytest.raises(ValueError, match="invalid"):
        study.augment(raw, "unknown")
    with pytest.raises(ValueError, match="finite"):
        study.augment(np.full((2, 82), np.nan), "duplicate")


def test_initial_outputs_and_input_weights(study):
    torch = study.torch
    torch.manual_seed(281)
    raw = torch.randn(128, 82)
    base = study.Policy(hidden=study.WIDTH)
    base.update_norm(raw)
    outputs = []
    for arm in study.ARMS:
        data = torch.from_numpy(study.augment(raw.numpy(), arm))
        net = study.initialize(base, data)
        for layer, old in ((net.actor, base.actor), (net.critic, base.critic)):
            assert torch.equal(layer[0].weight[:, :82], old[0].weight)
            assert not layer[0].weight[:, 82:].any()
        assert torch.equal(net.obs_mean[:82], base.obs_mean)
        assert torch.equal(net.obs_var[:82], base.obs_var)
        logits = net.actor(net.norm(data))
        torch.testing.assert_close(logits, base.actor(base.norm(raw)))
        outputs.append(logits.detach())
        logits.square().mean().backward()
        assert net.actor[0].weight.grad[:, 82:].abs().sum() > 0
    assert torch.equal(*outputs)


def test_loader_rejects_wrong_preprocessing(study, tmp_path):
    torch = study.torch
    path = tmp_path / "student.pt"
    model = study.Policy(obs_dim=study.DIM, hidden=study.WIDTH)
    state = {
        "arm": "duplicate",
        "columns": study.CHANGED,
        "epsilon": study.EPS,
        "model": model.state_dict(),
    }
    torch.save(state, path)
    sha = study.file_sha256(path)
    study.load_student(path, sha, "duplicate")
    with pytest.raises(ValueError, match="preprocessing"):
        study.load_student(path, sha, "adjacent")
    torch.save({**state, "columns": list(reversed(study.CHANGED))}, path)
    with pytest.raises(ValueError, match="preprocessing"):
        study.load_student(path, study.file_sha256(path), "duplicate")


def test_equal_size_gate_is_separate_from_original_reference(study):
    from teacher_disagreement import SOURCES

    sources = dict.fromkeys(SOURCES)
    tracks = {f"dev{i}": str(i) for i in range(10)}
    groups = {t: {"fold": i // 2 + 1, "proxy": t} for i, t in enumerate(tracks)}
    rows, prior = [], []
    for seed in study.SEEDS:
        for arm, wins in [("duplicate", 1), ("adjacent", 2), ("w256", 3)]:
            for track in [*sources, *tracks]:
                finish = track in sources or int(tracks[track]) < wins
                target = prior if arm == "w256" else rows
                target.append(
                    {
                        "model": f"{arm}-{seed}",
                        "track": track,
                        "rescues": 0,
                        "outcome": "finished" if finish else "noProgress",
                        "tape_sha256": "verified" if finish else None,
                    }
                )
    report = study.results(rows, prior, sources, tracks, groups)
    assert report["pass"] and not report["vs_original"]["pass"]
    for seed in study.SEEDS:
        assert report["pairs"][seed]["development"]["gain"] == ["dev1"]
        assert report["vs_original"]["pairs"][seed]["development"]["loss"] == ["dev2"]


def test_local_archive_if_present(study):
    root = study.RUNS / "gate-appendix-r53"
    if not (root / "summary.json").is_file():
        pytest.skip("needs local R53 paired archive")
    result = json.loads((root / "summary.json").read_bytes())
    plan = json.loads(study.checked(root / "plan.json", result["plan_sha256"]))
    exports = json.loads(study.checked(root / "exports.json", result["exports_sha256"]))
    bank, sources, tracks, groups, _, parents, indices, prior = study.registration()
    assert plan["controls"] == parents and plan["pin"] == study.KARTSIM_COMMIT
    assert plan["dim"] == 90 and result["cpu_s"] < plan["cpu_limit"]
    raw, labels = (study.torch.cat(parts) for parts in zip(*bank.values(), strict=True))
    assert plan["labels"] == study.digest(labels)
    for seed in study.SEEDS:
        pair = [exports[f"{a}-{seed}"] for a in study.ARMS]
        assert pair[0]["initial_logits"] == pair[1]["initial_logits"]
        assert pair[0]["actor_parameters"] == pair[1]["actor_parameters"]
        for arm, log in zip(study.ARMS, pair, strict=True):
            assert log["draws"] == study.digest(indices[seed]) == plan["draws"][str(seed)]
            x = study.torch.from_numpy(study.augment(raw.numpy(), arm))
            assert study.digest(x) == plan["inputs"][arm]
            model = study.load_student(root / f"{arm}-{seed}.pt", log["sha256"], arm)
            assert model.actor[0].weight[:, 82:].abs().sum() > 0
    rows = result["rows"]
    assert len(rows) == 96
    logs = study.checked(root / study.transfer.LOG, result["counters_sha256"]).splitlines()
    study.verify_rows(root, rows, logs, study.NAMES, {**sources, **tracks}, {})
    scores = study.results(rows, prior, sources, tracks, groups)
    assert json.loads(json.dumps(scores)) == {k: result[k] for k in scores}

    # Recount directly from the terminal rows, independently of the shared scorer.
    strict = {}
    for row in prior + rows:
        if row["outcome"] == "finished" and row["rescues"] == 0:
            strict.setdefault(row["model"], set()).add(row["track"])
    for arm, report in (("duplicate", result), ("w256", result["vs_original"])):
        passed = []
        for seed in study.SEEDS:
            baseline = strict.get(f"{arm}-{seed}", set())
            adjacent = strict.get(f"adjacent-{seed}", set())
            for key, panel in (("source", sources), ("development", tracks)):
                cell = report["pairs"][str(seed)][key]
                assert set(cell["gain"]) == (adjacent - baseline) & panel.keys()
                assert set(cell["loss"]) == (baseline - adjacent) & panel.keys()
            retained = not (baseline - adjacent) & sources.keys()
            if retained and len(adjacent & tracks.keys()) > len(baseline & tracks.keys()):
                passed.append(seed)
        assert report["passed_seeds"] == passed
        assert report["pass"] == (len(passed) == len(study.SEEDS))
