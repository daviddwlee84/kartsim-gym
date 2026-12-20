"""Verify per-road reflection, matched training and the two-part R43 gate."""

import json
from itertools import product
from pathlib import Path

import pytest


@pytest.fixture
def study(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import mirror_imitation

    return mirror_imitation


def test_first_twenty_of_each_forty_reflect_together(study):
    torch = study.torch
    x = torch.arange(240 * 82, dtype=torch.float32).reshape(240, 82) + 1
    y = torch.arange(240 * 13, dtype=torch.float32).reshape(240, 13)
    a, b = study.mirrored_batch(x.clone(), y.clone())
    mask = torch.arange(240) % 40 < 20
    assert (a != x).any(1).equal(mask) and (b != y).any(1).equal(mask)
    assert torch.equal(a[mask], torch.from_numpy(study.reflect(x[mask].numpy())))
    assert torch.equal(b[mask, 1], y[mask, 2]) and torch.equal(b[mask, 2], y[mask, 1])
    assert torch.equal(b[:, 0], y[:, 0]) and torch.equal(b[:, 3:], y[:, 3:])
    restored = study.mirrored_batch(a, b)
    assert torch.equal(restored[0], x) and torch.equal(restored[1], y)
    with pytest.raises(ValueError, match="six blocks"):
        study.mirrored_batch(x[:-1], y[:-1])


def test_reproduction_checks_actor_and_preserves_bank(study, monkeypatch):
    torch = study.torch
    monkeypatch.setattr(study, "WIDTH", 8)
    gen = torch.Generator().manual_seed(71)
    x = torch.randn(240, 82, generator=gen)
    y = torch.randn(240, 13, generator=gen)
    before = x.clone(), y.clone()
    torch.manual_seed(281)
    baseline = study.Policy(hidden=8)
    baseline.update_norm(x)
    optimizer = torch.optim.Adam(baseline.actor.parameters(), lr=study.LR)
    study.distillation_loss(baseline.actor(baseline.norm(x)), y).backward()
    optimizer.step()
    indices = torch.arange(240).reshape(1, -1)
    student = study.fit_pair(x, y, indices, 281, baseline)
    study.check_pair(baseline, student)
    assert torch.equal(x, before[0]) and torch.equal(y, before[1])
    assert not torch.equal(student.actor[0].weight, baseline.actor[0].weight)
    with torch.no_grad():
        baseline.actor[0].weight.add_(1)
    with pytest.raises(ValueError, match="tensor mismatch"):
        study.fit_pair(x, y, indices, 281, baseline)


def test_gate_accepts_net_transfer_gain_not_a_source_swap(study):
    tracks = {f"t{i}": str(i) for i in range(10)}
    groups = {t: {"fold": i // 2 + 1, "proxy": t} for i, t in enumerate(tracks)}
    rows = []
    a, b = study.SOURCES[:2]
    for seed, arm, t in product(study.SEEDS, ("w256", "mirror"), [*study.SOURCES, *tracks]):
        strict = {a, "t0"} if arm == "w256" else {a, "t1", "t2"}
        row = {"model": f"{arm}-{seed}", "track": t, "rescues": 0, "outcome": "stuck"}
        if t in strict:
            row.update(outcome="finished", tape_sha256="checked")
        rows.append(row)
    assert study.decision(rows, study.SOURCES, tracks, groups)["pass"]
    for row in rows:
        if row["model"] == "mirror-282" and row["track"] == a:
            row["rescues"] = 1
        if row["model"] == "mirror-282" and row["track"] == b:
            row.update(outcome="finished", tape_sha256="checked")
        if row["model"] == "mirror-283" and row["track"] == "t2":
            row["rescues"] = 1
    result = study.decision(rows, study.SOURCES, tracks, groups)
    assert result["passed_seeds"] == [281] and not result["pass"]
    assert result["pairs"][282]["source"] == {"strict": [1, 1], "gain": [b], "loss": [a]}
    assert result["pairs"][283]["development"]["strict"] == [1, 1]
    with pytest.raises(ValueError, match="duplicated"):
        study.decision(rows[:-1], study.SOURCES, tracks, groups)


def test_budget(study, monkeypatch):
    assert study.LIMIT == 450
    monkeypatch.setattr(study, "cpu_seconds", lambda: 430)
    with pytest.raises(RuntimeError, match="budget"):
        study.budget()


def test_archives_and_local_run_if_present(study):
    if not (study.transfer.R29 / "summary.json").exists():
        pytest.skip("requires local R28 and R29 archives")
    bank, sources, tracks, groups, teachers, parents, indices, prior = study.registration()
    assert len(prior) == 48 and len(bank) == 6 and len(tracks) == 10
    assert all(idx.shape == (1024, 240) for idx in indices.values())
    for name, sha in parents.items():
        study.checked(study.transfer.R28 / f"{name}.pt", sha)
    folder = study.RUNS / "mirror-imitation-r43"
    if not (folder / "summary.json").exists():
        return
    result = json.loads((folder / "summary.json").read_bytes())
    plan = json.loads(study.checked(folder / "plan.json", result["plan_sha256"]))
    assert plan["controls"] == parents and plan["teachers"] == teachers
    assert plan["reflect_first"] == 20 and plan["perm"] == study.PERM
    assert plan["draws"] == {str(s): study.digest(idx) for s, idx in indices.items()}
    assert plan["sources"] == sources and plan["development"] == tracks and plan["groups"] == groups
    x, y = (study.torch.cat(parts) for parts in zip(*bank.values(), strict=True))
    assert plan["states"] == study.digest(x) and plan["logits"] == study.digest(y)
    assert 0 < result["cpu_s"] < plan["cpu_limit"] == 450
    assert result["reproduced"] == list(parents)
    exports = json.loads(study.checked(folder / "exports.json", result["exports_sha256"]))
    assert tuple(exports) == study.STUDENTS
    for name, sha in exports.items():
        study.checked(folder / f"{name}.pt", sha)
    logs = study.checked(folder / study.transfer.LOG, result["counters_sha256"]).splitlines()
    rows = result["rows"]
    assert len(logs) == 48 and len(rows) == 96 and rows[:48] == prior
    study.verify_rows(folder, rows[48:], logs, study.STUDENTS, {**sources, **tracks}, {})
    for key, value in study.decision(rows, sources, tracks, groups).items():
        assert json.loads(json.dumps(value)) == result[key]
