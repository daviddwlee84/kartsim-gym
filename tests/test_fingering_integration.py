"""Fingering export through KartSim's own exporter, checker and replay. Needs a workspace and torch.

A freshly initialised policy does not finish, so the always-on test exports a short
unfinished race. Set ``KARTSIM_GYM_FINGERING_CHECKPOINT`` to a finishing ``best.pt`` (or an
``hf://`` path) to also replay a full race and compare it with the checkpoint's timed race.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from kartsim_gym import fingering

pytestmark = pytest.mark.kartsim
TRACK = "village_R01"


@pytest.fixture(scope="module")
def random_checkpoint(tmp_path_factory: pytest.TempPathFactory) -> Path:
    torch = pytest.importorskip("torch")
    from kartsim_gym.baselines.ppo import HEADS, Policy

    torch.manual_seed(0)
    path = tmp_path_factory.mktemp("ckpt") / "best.pt"
    torch.save({"policy": Policy().state_dict(), "heads": HEADS, "args": {}, "state": {}}, path)
    return path


def test_export_is_standard_and_deterministic(workspace, random_checkpoint, tmp_path) -> None:
    runs = [
        fingering.export(
            random_checkpoint,
            tmp_path / f"{i}.json",
            workspace,
            TRACK,
            seconds=4,
            allow_unfinished=True,
        )
        for i in range(2)
    ]
    data = runs[0].data
    assert data["format"] == fingering.FORMAT
    assert data["race"]["dualBoostAuto"] is False
    assert len(data["ticks"]) == 4000 // fingering.TICK_MS
    assert fingering.same_ticks(runs[0].data, runs[1].data)
    assert data["ticks"] == runs[1].data["ticks"]
    code, text, report = fingering.check(runs[0].path, workspace.upstream)
    assert code == 0, text
    assert report["standard"] and report["ranked"]
    assert not list(workspace.upstream.rl.glob("__pycache__/_kartsim*"))


def test_unfinished_race_is_refused_by_default(workspace, random_checkpoint, tmp_path) -> None:
    with pytest.raises(fingering.FingeringError, match="did not finish"):
        fingering.export(random_checkpoint, tmp_path / "f.json", workspace, TRACK, seconds=2)


def test_trained_checkpoint_replays_its_race(workspace, tmp_path) -> None:
    spec = os.environ.get("KARTSIM_GYM_FINGERING_CHECKPOINT")
    if not spec:
        pytest.skip("set KARTSIM_GYM_FINGERING_CHECKPOINT to a finishing best.pt")
    pytest.importorskip("torch")
    from kartsim_gym.cli.commands import _resolve_checkpoint

    result = fingering.export(_resolve_checkpoint(spec), tmp_path / "f.json", workspace, TRACK)
    summary = result.summary()
    assert summary["state"] == "finished"
    # Same race as the trainer's timed race (trainer clock); the file is on the page clock.
    if summary["training_s"] is not None:
        assert summary["race_s"] == pytest.approx(summary["training_s"], abs=1e-9)
    replayed = fingering.replay(result.path, workspace)
    assert replayed["reproduced"], replayed
    core = tmp_path / "core.json"
    core.write_bytes(
        fingering.standard(workspace.upstream).encode(
            fingering.standard(workspace.upstream).core(json.loads(result.path.read_text("utf-8")))
        )
    )
    assert fingering.replay(core, workspace)["time_ms"] == replayed["time_ms"]
