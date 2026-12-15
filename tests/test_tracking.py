"""Optional MLflow tracking: free when off, a local sqlite store when on (no server)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from kartsim_gym import tracking


def test_flatten_and_numeric() -> None:
    flat = tracking.flatten({"args": {"lr": 3e-4, "out": Path("runs/x"), "init": None}, "k": [1]})
    assert flat == {"args.lr": "0.0003", "args.out": "runs/x", "k": "[1]"}
    assert tracking.numeric({"a": 1, "b": "2.5", "c": "", "d": float("nan"), "e": None}) == {
        "a": 1.0,
        "b": 2.5,
    }


def test_off_is_a_noop_and_never_imports_mlflow() -> None:
    code = (
        "import sys\n"
        "from kartsim_gym import tracking\n"
        "import kartsim_gym.baselines.args, kartsim_gym.cli\n"
        "t = tracking.start(False)\n"
        "t.log_params({'a': 1}); t.log_metrics({'m': 1}, step=1); t.finish()\n"
        "assert not t.enabled\n"
        "assert 'mlflow' not in sys.modules, 'mlflow imported while tracking is off'\n"
    )
    env = {"KARTSIM_GYM_MLFLOW": "false", "PATH": "/usr/bin:/bin"}
    subprocess.run([sys.executable, "-c", code], check=True, env=env)


def test_mlflow_local_store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    mlflow = pytest.importorskip("mlflow")
    monkeypatch.chdir(tmp_path)  # the default artifact root is ./mlruns
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    monkeypatch.setenv("KARTSIM_GYM_MLFLOW_EXPERIMENT", "kartsim-gym-test")
    monkeypatch.setenv("MLFLOW_DISABLE_AGENT_HINT", "1")
    artifact = tmp_path / "manifest.json"
    artifact.write_text("{}")
    with tracking.start(True, run_name="unit", tags={"kind": "test"}) as tracker:
        assert tracker.enabled
        tracker.log_params({"args": {"lr": 0.1, "seed": 3}})
        tracker.log_metrics({"sps": 10, "race_s": ""}, step=1)
        tracker.log_metrics({"sps": 20}, step=2)
        tracker.log_artifact(artifact)
        tracker.log_artifact(tmp_path / "missing.pt", "checkpoints")  # skipped, no error
        run_id = tracker.run_id  # type: ignore[attr-defined]
    client = mlflow.MlflowClient(tracking_uri=uri)
    run = client.get_run(run_id)
    assert run.info.status == "FINISHED"
    assert run.data.params == {"args.lr": "0.1", "args.seed": "3"}
    assert [m.value for m in client.get_metric_history(run_id, "sps")] == [10, 20]
    assert "race_s" not in run.data.metrics
    assert [a.path for a in client.list_artifacts(run_id)] == ["manifest.json"]


def test_failed_run_is_marked(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    mlflow = pytest.importorskip("mlflow")
    monkeypatch.chdir(tmp_path)  # the default artifact root is ./mlruns
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    monkeypatch.setenv("MLFLOW_DISABLE_AGENT_HINT", "1")
    with pytest.raises(RuntimeError), tracking.start(True) as tracker:
        run_id = tracker.run_id  # type: ignore[attr-defined]
        raise RuntimeError("boom")
    assert mlflow.MlflowClient(tracking_uri=uri).get_run(run_id).info.status == "FAILED"
