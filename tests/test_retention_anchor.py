"""Check R40 pairing, loss scaling, strict road identities and optional local evidence."""

import json
from itertools import product
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest


@pytest.fixture
def study(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import retention_anchor

    return retention_anchor


def test_draws_are_balanced_repeatable_and_target_last(study):
    assert study.SEEDS == (281, 282, 283)
    assert study.SOURCES[-1] == study.TARGET == "village_R03"
    lengths = [1, 3, 5, 7, 9, 11]
    idx = study.draws(lengths, 281)
    assert idx.shape == (256, 240)
    assert study.torch.equal(idx, study.draws(lengths, 281))
    assert not study.torch.equal(idx, study.draws(lengths, 282))
    offset = 0
    for block, size in zip(idx.split(40, dim=1), lengths, strict=True):
        assert offset <= block.min() <= block.max() < offset + size
        offset += size
    with pytest.raises(ValueError):
        study.draws(lengths[:-1], 281)


def test_only_anchor_gets_parent_kl_and_both_divide_by_240(study):
    torch = study.torch
    pred = torch.zeros(240, 13, requires_grad=True)
    labels = torch.zeros_like(pred)
    labels[:200, 0] = 3
    labels[200:, 1] = 1
    labels.requires_grad_()
    parent, teacher = labels.split([200, 40])
    alone = study.objective(pred, teacher, parent, "adapt")
    anchor = study.objective(pred, teacher, parent, "anchor")
    torch.testing.assert_close(alone, study.distillation_loss(pred[-40:], teacher) / 6)
    torch.testing.assert_close(anchor, study.distillation_loss(pred, labels))
    a = torch.autograd.grad(alone, pred)[0]
    anchor.backward()
    assert labels.grad is None
    assert not a[:200].any() and pred.grad[:200].abs().sum() > 0
    assert torch.equal(a[200:], pred.grad[200:]) and a[200:].abs().sum() > 0
    with pytest.raises(ValueError):
        study.objective(pred, teacher[:-1], parent, "anchor")


def test_adaptation_clones_parent_and_preserves_normalization(study, monkeypatch):
    from kartsim_gym.baselines.ppo import Policy

    torch = study.torch
    monkeypatch.setattr(study, "UPDATES", 2)
    parent = Policy(hidden=8).eval()
    x = torch.randn(60, 82)
    parent.update_norm(x)
    original = {k: v.clone() for k, v in parent.state_dict().items()}
    idx = study.draws([10] * 6, 281)
    teacher = torch.randn(10, 13)
    for arm in study.ARMS:
        net = study.adapt(parent, x, teacher, idx, arm)
        assert not parent.training and all(p.grad is None for p in parent.parameters())
        assert all(torch.equal(v, original[k]) for k, v in parent.state_dict().items())
        study.check_pair(parent, net)
        assert any(
            not torch.equal(p, q)
            for p, q in zip(parent.actor.parameters(), net.actor.parameters(), strict=True)
        )
    with pytest.raises(ValueError, match="target block"):
        study.adapt(parent, x, teacher, idx.flip(1), "anchor")


def races(study):
    rows = []
    for seed, arm, track in product(study.SEEDS, study.MODELS, study.SOURCES):
        finish = arm == "anchor" or track != study.TARGET
        row = {"model": f"{arm}-{seed}", "track": track, "rescues": 0, "outcome": "noProgress"}
        if finish:
            row.update(outcome="finished", tape_sha256="checked")
        rows.append(row)
    return rows


@pytest.mark.parametrize("source", ["w256", "adapt"])
def test_gate_checks_each_baseline_by_road_not_count(study, source):
    rows = races(study)
    assert study.decision(rows)["pass"]
    for row in rows:
        model, track = row["model"], row["track"]
        if model == "anchor-282" and track == study.TARGET:
            row["rescues"] = 1
        if model.endswith("-283"):
            if track == study.SOURCES[0] and model != f"{source}-283":
                row["rescues"] = 1
            if track == study.SOURCES[1] and model != "anchor-283":
                row["rescues"] = 1
    result = study.decision(rows)
    assert not result["pass"] and result["passed_seeds"] == [281]
    assert not result["pairs"][282]["target_gain"]
    pair = result["pairs"][283]
    assert pair["lost_parent"] == ([study.SOURCES[0]] if source == "w256" else [])
    assert pair["lost_adapt"] == ([study.SOURCES[0]] if source == "adapt" else [])


def test_prior_target_is_not_a_gain_and_incomplete_panels_fail(study):
    rows = races(study)
    rows[5].update(outcome="finished", tape_sha256="checked")
    assert study.decision(rows)["passed_seeds"] == [282, 283]
    for bad in (rows[:-1], [*rows, rows[0]]):
        with pytest.raises(ValueError, match="duplicated"):
            study.decision(bad)
    del rows[5]["tape_sha256"]
    with pytest.raises(ValueError, match="unverified"):
        study.decision(rows)


def test_budget_stops_before_limit(study, monkeypatch):
    assert study.LIMIT == 450
    monkeypatch.setattr(study, "cpu_seconds", lambda: 440)
    with pytest.raises(RuntimeError, match="budget"):
        study.budget()


@pytest.mark.parametrize("mismatch", ["stock replay", "R28 control"])
def test_score_aborts_on_mismatch(study, monkeypatch, mismatch):
    name = "w256-281"
    previous = {"models": {name: {"fit": {study.TARGET: {}}}}, "rows": []}
    race = SimpleNamespace(
        finished=True, outcome="finished", actions=[1], seconds=0.032, progress=1.0, decisions=1
    )
    stock = SimpleNamespace(**vars(race))
    if mismatch == "stock replay":
        stock.progress = 0.0
    ws = Mock()
    ws.client = MagicMock(spec=Path)
    ws.client.__truediv__.return_value.read_text.return_value = json.dumps(
        {"kart": 0, "start": 0, "end": 0, "steps": 1, "ticks": 2, "events": []}
    )
    monkeypatch.setattr(study.runtime, "workspace", Mock(return_value=ws))
    monkeypatch.setattr(study, "Workspace", Mock())
    monkeypatch.setattr(study, "build", Mock(return_value=ws))
    monkeypatch.setattr(study, "load", Mock())
    monkeypatch.setattr(study, "measure", Mock(return_value={}))
    monkeypatch.setattr(study.evaluate, "race", Mock(return_value=race))
    monkeypatch.setattr(study.evaluate, "save_actions", Mock())
    monkeypatch.setattr(study.evaluate, "replay", Mock(return_value=stock))
    monkeypatch.setattr(study, "file_sha256", Mock(return_value="checked"))
    with pytest.raises(ValueError, match=mismatch):
        study.score(Path("unused"), {}, (None, None), {name: "checked"}, previous)
    study.evaluate.replay.assert_called_once()


def test_local_inputs_and_results_if_present(study):
    if not (study.ROOT / "summary.json").is_file():
        pytest.skip("requires the local training archives")
    bank, tracks, teachers, previous = study.inputs()
    parents = {f"w256-{s}": previous["models"][f"w256-{s}"]["sha256"] for s in study.SEEDS}
    for name, sha in parents.items():
        assert study.file_sha256(study.ROOT / f"{name}.pt") == sha
    folder = study.RUNS / "retention-anchor-r40"
    if not (folder / "summary.json").is_file():
        return
    result = json.loads((folder / "summary.json").read_bytes())
    for stem in ("plan", "exports"):
        assert study.file_sha256(folder / f"{stem}.json") == result[f"{stem}_sha256"]
    plan = json.loads((folder / "plan.json").read_bytes())
    assert plan["report"] == study.REFERENCE and plan["pin"] == study.KARTSIM_COMMIT
    assert plan["parents"] == parents and plan["tracks"] == tracks and plan["teachers"] == teachers
    assert plan["lr"] == 0.0001 and plan["updates"] == 256 and plan["per_road"] == 40
    assert 0 < result["cpu_s"] < plan["cpu_limit"] == 450
    assert plan["target_logits"] == study.digest(bank[study.TARGET][1])
    for track, (x, _) in bank.items():
        assert plan["training"][track] == {"n": len(x), "states": study.digest(x)}
    for seed in study.SEEDS:
        idx = study.draws([len(x) for x, _ in bank.values()], seed)
        assert plan["draws"][str(seed)] == study.digest(idx)
    exports = json.loads((folder / "exports.json").read_bytes())
    assert set(exports) == {f"{a}-{s}" for a, s in product(study.MODELS, study.SEEDS)}
    for name, sha in exports.items():
        root = study.ROOT if name in parents else folder
        assert study.file_sha256(root / f"{name}.pt") == sha
    rows = result["rows"]
    assert len(rows) == 54
    assert [r for r in rows if r["model"] in parents] == [
        r for r in previous["rows"] if r["model"] in parents
    ]
    counters = list((folder / "workspace").rglob("counts.jsonl"))
    assert len(counters) == 1
    logs = counters[0].read_text().splitlines()
    for row, line in zip(rows, logs, strict=True):
        assert len(study.check_counter(json.loads(line), 0, row["steps"])) == row["rescues"]
        if row["outcome"] == "finished":
            tape = folder / "{model}-{track}.json".format(**row)
            assert study.file_sha256(tape) == row["tape_sha256"]
            payload = json.loads(tape.read_bytes())
            assert len(payload["actions"]) == row["steps"]
            assert all(payload[k] == row[k] for k in ("track", "outcome", "seconds"))
    for key, value in study.decision(rows).items():
        assert json.loads(json.dumps(value)) == result[key]
