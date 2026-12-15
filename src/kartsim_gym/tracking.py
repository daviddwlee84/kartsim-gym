"""Optional experiment tracking: MLflow when enabled, a no-op otherwise (needs the ``mlflow`` extra).

Turn it on per run (``train-ppo --mlflow``) or for every run (``KARTSIM_GYM_MLFLOW=1``).
The tracking server is MLflow's usual ``MLFLOW_TRACKING_URI`` (also read from ``.env``);
unset, MLflow writes ``./mlflow.db``. ``mlflow`` is imported only when tracking is on,
so a run without it pays nothing.

    with tracking.start(args.mlflow, run_name="ppo-village_R01") as tracker:
        tracker.log_params(tracking.flatten({"args": args_dict}))
        tracker.log_metrics({"sps": 1234.0}, step=4096)
        tracker.log_artifact(out / "manifest.json")
"""

from __future__ import annotations

import logging
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

PARAM_LIMIT = 500
"""Longest param value kept (MLflow servers before 2.x reject longer ones)."""


def flatten(values: Mapping[str, Any], prefix: str = "") -> dict[str, str]:
    """``{"a": {"b": 1}, "c": None}`` -> ``{"a.b": "1"}``; lists become their ``str``, None is dropped."""
    flat: dict[str, str] = {}
    for key, value in values.items():
        name = f"{prefix}{key}"
        if isinstance(value, Mapping):
            flat.update(flatten(value, f"{name}."))
        elif value is not None:
            flat[name] = str(value)[:PARAM_LIMIT]
    return flat


def numeric(metrics: Mapping[str, Any]) -> dict[str, float]:
    """The finite numbers in ``metrics`` (blanks, strings and NaN are dropped)."""
    out = {}
    for key, value in metrics.items():
        try:
            number = float(value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(number):
            out[key] = number
    return out


class Tracker:
    """No-op tracker: what every run gets when tracking is off."""

    enabled = False

    def log_params(self, params: Mapping[str, Any]) -> None:
        pass

    def log_metrics(self, metrics: Mapping[str, Any], step: int) -> None:
        pass

    def log_artifact(self, path: Path, folder: str | None = None) -> None:
        pass

    def finish(self, status: str = "FINISHED") -> None:
        pass

    def __enter__(self) -> Tracker:
        return self

    def __exit__(self, exc_type: object, *_: object) -> None:
        self.finish("FAILED" if exc_type else "FINISHED")


class MlflowTracker(Tracker):
    enabled = True

    def __init__(
        self,
        experiment: str,
        run_name: str | None = None,
        tags: Mapping[str, str] | None = None,
        tracking_uri: str | None = None,
    ):
        try:
            import mlflow
        except ImportError as error:
            raise RuntimeError(
                "MLflow tracking needs the mlflow extra: "
                "`uv sync --extra mlflow` or `pip install 'kartsim-gym[mlflow]'`"
            ) from error
        self._mlflow = mlflow
        if tracking_uri:
            mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment(experiment)
        self.run = mlflow.start_run(
            run_name=run_name, tags=dict(tags or {}), nested=mlflow.active_run() is not None
        )
        self.run_id: str = self.run.info.run_id
        self._done = False
        log.info("MLflow run %s at %s", self.run_id, mlflow.get_tracking_uri())

    def log_params(self, params: Mapping[str, Any]) -> None:
        items = list(flatten(params).items())
        for i in range(0, len(items), 100):  # MLflow's batch limit
            self._mlflow.log_params(dict(items[i : i + 100]))

    def log_metrics(self, metrics: Mapping[str, Any], step: int) -> None:
        values = numeric(metrics)
        if values:
            self._mlflow.log_metrics(values, step=int(step))

    def log_artifact(self, path: Path, folder: str | None = None) -> None:
        path = Path(path)
        if path.is_file():
            self._mlflow.log_artifact(str(path), artifact_path=folder)

    def finish(self, status: str = "FINISHED") -> None:
        if not self._done:
            self._done = True
            self._mlflow.end_run(status=status)


def start(
    enabled: bool = False,
    *,
    run_name: str | None = None,
    tags: Mapping[str, str] | None = None,
) -> Tracker:
    """An MLflow tracker when ``enabled`` or ``KARTSIM_GYM_MLFLOW`` is set, else a no-op one."""
    from kartsim_gym.settings import Settings

    settings = Settings()
    if not (enabled or settings.mlflow):
        return Tracker()
    return MlflowTracker(
        settings.mlflow_experiment,
        run_name=run_name,
        tags=tags,
        tracking_uri=settings.mlflow_tracking_uri,
    )
