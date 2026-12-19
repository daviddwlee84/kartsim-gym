"""Steering KL ablation: exact equal-weight control and per-round configuration."""

import json
from contextlib import nullcontext
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def followup(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    return import_module("dagger_followup")


def test_equal_weight_matches_original_distillation_and_gradient(followup):
    torch = followup.torch
    pred = torch.linspace(-1, 2, 26).reshape(2, 13).requires_grad_()
    target = pred.detach().flip(1)
    control = followup.distillation_loss(pred, target)
    actual = followup.steering_loss(pred, target, 1)
    assert torch.equal(actual, control)
    assert torch.equal(torch.autograd.grad(actual, pred)[0], torch.autograd.grad(control, pred)[0])
    legacy = followup.steering_loss(pred, target)
    assert torch.equal(legacy, followup.steering_loss(pred, target, 3))
    assert not torch.equal(legacy, control)


@pytest.mark.parametrize("weight", [-1, 0, 2, 4, True, 1.5])
def test_invalid_weight_rejected_before_loading(followup, tmp_path, weight):
    with pytest.raises(ValueError, match="steer_weight"):
        followup.pilot(tmp_path, tmp_path, tmp_path, tmp_path, steer_weight=weight)
    with pytest.raises(ValueError, match="steer_weight"):
        followup.steering_loss(None, None, weight)


@pytest.mark.parametrize(("flags", "weight"), [([], 3), (["--steer-weight", "1"], 1)])
def test_cli_passes_reported_weight_to_all_rounds(followup, monkeypatch, tmp_path, flags, weight):
    f = followup
    pin = f.KARTSIM_COMMIT
    races = [
        {
            "seed": s,
            "split": "train" if s < 74 else "validation",
            "decisions": 112,
            "sha256": str(s),
        }
        for s in range(71, 75)
    ]
    meta = {
        "schema": "aligned-teacher-v1",
        "track": f.TRACK,
        "pin": pin,
        "checkout": pin,
        "teacher_sha256": "teacher",
        "races": races,
    }
    parent = {
        "seed": 101,
        "track": f.TRACK,
        "base": meta,
        "rounds": [{}, {}, {"dagger": {"fit": {"sha256": "dagger-3.pt"}}}],
    }
    (tmp_path / "dataset.json").write_text(json.dumps(meta))
    (tmp_path / "summary.json").write_text(json.dumps(parent))
    saved = {"mode": f.MODE, "history": f.HISTORY, "shape": (27, 48, 3), "stats": None}
    monkeypatch.setattr(f, "file_sha256", lambda path: path.name)
    monkeypatch.setattr(f.torch, "load", lambda *a, **kw: saved)
    monkeypatch.setattr(f.torch, "set_num_threads", lambda n: None)
    monkeypatch.setattr(f.ppo, "load", lambda path: [SimpleNamespace(eval=lambda: None)])
    split = (f.torch.arange(336),) * 3
    monkeypatch.setattr(f, "load_split", lambda *a: split)
    env = SimpleNamespace(workspace=SimpleNamespace(upstream=SimpleNamespace(commit=pin)))
    monkeypatch.setattr(f, "TeacherCameraEnv", lambda *a, **kw: nullcontext(env))
    monkeypatch.setattr(f, "collect", lambda *a: (split, []))
    monkeypatch.setattr(f, "evaluate", lambda *a: {})
    seen = []

    def fit(*args, steer_weight=3):
        seen.append(steer_weight)

    monkeypatch.setattr(f, "fit", fit)
    root = str(tmp_path)
    out = tmp_path / "out"
    inputs = ["--data", root, "--teacher", "teacher", "--study", root, "--out", str(out)]
    f.tyro.cli(f.pilot, args=inputs + flags)
    report = json.loads((out / "summary.json").read_text())
    assert seen == [report["steer_weight"]] * 3 == [weight] * 3
