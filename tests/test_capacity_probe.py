"""Offline fitting controls, without any simulator or real demonstrations."""

import json
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def probe(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import capacity_probe

    return capacity_probe


def test_kl_and_exact(probe):
    torch = probe.torch
    teacher = torch.zeros(2, 13)
    student = teacher.clone()
    student[0, 2] = 2
    result = probe.metrics(student, teacher)
    assert result["kl"] == pytest.approx(probe.distillation_loss(student, teacher).item())
    assert result["kl_by_head"]["steer"] > 0
    assert result["by_head"]["accel"] == 1
    assert result["exact"] == 0.5


def test_normalize_from_training_races_only(probe, tmp_path):
    races = []
    for seed, value in enumerate([0, 1, 2, 100], 71):
        path = tmp_path / f"{seed}.npz"
        np.savez(
            path, state=np.full((2, 82), value, np.float32), logits=np.zeros((2, 13), np.float32)
        )
        races.append(
            {
                "seed": seed,
                "file": path.name,
                "decisions": 2,
                "split": "validation" if seed == 74 else "train",
                "sha256": probe.file_sha256(path),
            }
        )
    manifest = {
        "schema": "aligned-teacher-v1",
        "track": "village_R01",
        "pin": probe.KARTSIM_COMMIT,
        "checkout": probe.KARTSIM_COMMIT,
        "races": races,
    }
    meta = tmp_path / "dataset.json"
    meta.write_text(json.dumps(manifest))
    (x, _), (vx, _), _ = probe.dataset(tmp_path)
    assert x.mean().item() == pytest.approx(0, abs=1e-6)
    assert vx.eq(8).all()
    races[-1]["sha256"] = races[0]["sha256"]
    meta.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="disjoint"):
        probe.dataset(tmp_path)


def test_updates_and_reproducibility(probe, monkeypatch):
    torch = probe.torch
    monkeypatch.setattr(probe, "BATCH", 3)
    monkeypatch.setattr(probe, "EPOCHS", (1, 2))
    split = torch.ones(5, 82), torch.ones(5, 13)
    row = probe.fit(split, split, 16, 1e-3, "adamw", 11)
    assert row == probe.fit(split, split, 16, 1e-3, "adamw", 11)
    assert row["parameters"] == 83 * 16 + 17 * 16 + 17 * 13
    assert row["weight_decay"] == 0.01
    assert [r["updates"] for r in row["curve"]] == [2, 4]
