"""Test adjacent gate frames and verify paired driving records when available."""

import json
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def study(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import gate_turns

    return gate_turns


def test_adjacent_turns_use_the_original_predecessor(study):
    x = np.arange(82, dtype=np.float32)
    x[study.FORWARD] = [2, 0, -1, 0, 0]
    x[study.RIGHT] = [0, 0.5, 0, 1, 0.25]
    before = x.copy()
    y = study.relative_normals(x)
    np.testing.assert_array_equal(y[study.FORWARD], [2, 0, 0, 0, 0.25])
    np.testing.assert_array_equal(y[study.RIGHT], [0, 0.5, 1, -1, 0])
    keep = sorted(set(range(82)) - set(study.CHANGED))
    assert len(keep) == 74
    np.testing.assert_array_equal(y[keep], before[keep])
    np.testing.assert_array_equal(x, before)
    assert not np.shares_memory(x, y) and x.dtype == y.dtype


def test_batch_rotation_and_mirror(study):
    from mirror_probe import reflect

    raw = np.random.default_rng(52).normal(size=(16, 82)).astype(np.float32)
    batch = study.relative_normals(raw)
    np.testing.assert_array_equal(batch, np.stack([study.relative_normals(r) for r in raw]))
    rotated = raw.copy()
    rotated[:, study.FORWARD] = -raw[:, study.RIGHT]
    rotated[:, study.RIGHT] = raw[:, study.FORWARD]
    np.testing.assert_allclose(
        study.relative_normals(rotated)[:, study.CHANGED], batch[:, study.CHANGED], atol=1e-6
    )
    np.testing.assert_allclose(study.relative_normals(reflect(raw)), reflect(batch), atol=1e-6)
    for x in (raw, rotated):
        y = study.relative_normals(x)
        np.testing.assert_allclose(
            np.hypot(x[:, study.FORWARD], x[:, study.RIGHT]),
            np.hypot(y[:, study.FORWARD], y[:, study.RIGHT]),
            rtol=1e-5,
            atol=1e-6,
        )


def test_degenerate_reference_preserves_current_direction(study):
    raw = np.zeros((2, 82), dtype=np.float32)
    raw[1, study.RIGHT[0]] = study.EPS / 2
    raw[:, study.FORWARD[1]] = 0.5
    raw[:, study.RIGHT[1]] = -0.25
    with np.errstate(all="raise"):
        np.testing.assert_array_equal(raw, study.relative_normals(raw))
    for bad in (raw[:, :81], raw.astype(np.int32), np.full(82, np.inf)):
        with pytest.raises(ValueError):
            study.relative_normals(bad)


@pytest.mark.parametrize("use_turns", [True, False])
def test_live_scoring_applies_preprocessing_once(study, monkeypatch, tmp_path, use_turns):
    from types import SimpleNamespace

    import mirror_imitation as scoring

    raw = np.zeros((1, 82), dtype=np.float32)
    raw[:, study.FORWARD] = [1, 0, -1, 0, 1]
    raw[:, study.RIGHT] = [0, 1, 0, -1, 0]
    before = raw.copy()
    observed = []

    def policy(x):
        observed.append(x.copy())
        return np.zeros((1, 5), dtype=np.int64)

    def drive(out, ws, stock, name, act, track, index):
        act(raw)
        return {"model": name, "track": track}, {}

    monkeypatch.setattr(
        scoring.runtime, "workspace", lambda **kw: SimpleNamespace(upstream=None, node_bin=None)
    )
    monkeypatch.setattr(scoring, "Workspace", lambda *_: None)
    monkeypatch.setattr(scoring, "build", lambda *args, **kw: None)
    monkeypatch.setattr(scoring, "load", lambda *_: SimpleNamespace(as_policy=lambda _: policy))
    monkeypatch.setattr(scoring, "budget", lambda: None)
    monkeypatch.setattr(scoring.transfer, "drive", drive)
    monkeypatch.setattr(scoring.transfer, "LOG", "test.jsonl")
    monkeypatch.setattr(scoring, "verify_rows", lambda *_: None)
    (tmp_path / "test.jsonl").write_bytes(b"{}\n")
    transform = study.relative_normals if use_turns else None
    scoring.score(
        tmp_path, {"test": "hash"}, {"student": "digest"}, ("student",), transform=transform
    )
    assert len(observed) == 1
    np.testing.assert_array_equal(
        observed[0], study.relative_normals(before) if use_turns else before
    )
    np.testing.assert_array_equal(raw, before)


def test_local_gate_turns(study):
    from adapt_transfer import verify_rows
    from pace_grid import checked

    root = study.RUNS / "gate-turns-r52"
    if not (root / "summary.json").exists():
        pytest.skip("requires local R52 gate runs")
    result = json.loads((root / "summary.json").read_bytes())
    plan = json.loads(checked(root / "plan.json", result["plan_sha256"]))
    exports = json.loads(checked(root / "exports.json", result["exports_sha256"]))
    bank, sources, tracks, groups, _, parents, indices, prior = study.registration()
    raw, labels = (study.torch.cat(parts) for parts in zip(*bank.values(), strict=True))
    assert plan["pin"] == study.KARTSIM_COMMIT and result["cpu_s"] < plan["cpu_limit"]
    assert plan["changed_columns"] == study.CHANGED and plan["epsilon"] == study.EPS
    assert plan["raw"] == study.digest(raw) and plan["labels"] == study.digest(labels)
    assert plan["turns"] == study.digest(
        study.torch.from_numpy(study.relative_normals(raw.numpy()))
    )
    assert result["rows"][:48] == prior and len(result["rows"]) == 96
    for seed in study.SEEDS:
        name = f"w256-{seed}"
        original = study.load(study.transfer.R28 / f"{name}.pt", parents[name])
        for key in (name, f"turns-{seed}"):
            model = study.load(root / f"{key}.pt", exports[key]["sha256"])
            assert plan["draws"][str(seed)] == study.digest(indices[seed]) == exports[key]["draws"]
            if key == name:
                assert all(
                    study.torch.equal(t, original.state_dict()[k])
                    for k, t in model.state_dict().items()
                )
    logs = checked(root / study.transfer.LOG, result["counters_sha256"]).splitlines()
    verify_rows(root, result["rows"][48:], logs, study.STUDENTS, {**sources, **tracks}, {})
    scores = study.decision(result["rows"], sources, tracks, groups, study.ARM)
    assert json.loads(json.dumps(scores)) == {k: result[k] for k in scores}
