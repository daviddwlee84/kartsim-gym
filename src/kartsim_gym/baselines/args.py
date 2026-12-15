"""Settings of the two PPO baselines, kept free of torch / SB3 imports so the CLI loads fast."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class PpoArgs:
    """PPO on KartSim (defaults follow KartSim's train.py at repeat 2)."""

    track: str = "village_R01"
    out: Path = Path("runs/ppo")
    minutes: float = 60.0
    """Wall-clock training budget for the whole chain."""
    chain: str = "kartsim"
    """kartsim (base -> pace -> polish), base, race (pace -> polish) or polish."""
    init: Path | None = None
    """Start from this KartSim-format checkpoint (fine-tuning)."""
    num_workers: int = 0
    """Env processes; 0 = one per CPU core (at most 16)."""
    envs_per_worker: int = 32
    rollout: int = 256
    epochs: int = 4
    minibatch: int = 4096
    lr: float = 3e-4
    gamma: float = 0.997
    lam: float = 0.95
    clip: float = 0.2
    entropy: float = 0.01
    max_kl: float = 0.03
    eval_every: int = 10
    """Rounds between timed races (deterministic, official start)."""
    seed: int = 1
    engine: str = "js"
    threads: int = 0
    """Torch threads; 0 = leave one core per env process free when possible."""
    hidden: int = 256
    target_seconds: float | None = None
    """Stop early once the deterministic race is this fast."""
    config_overrides: dict[str, float] = field(default_factory=dict)
    mlflow: bool = False
    """Log params, per-update metrics and artifacts to MLflow (mlflow extra; or KARTSIM_GYM_MLFLOW=1)."""


@dataclass
class Sb3Args:
    """SB3 PPO on KartSim."""

    track: str = "village_R01"
    out: Path = Path("runs/sb3")
    minutes: float = 60.0
    preset: str = "base"
    """Reward preset for the whole run: base, pace, polish or default."""
    init: Path | None = None
    """Continue from an SB3 ``model.zip`` (its ``vecnormalize.pkl`` must sit next to it)."""
    num_workers: int = 0
    envs_per_worker: int = 32
    n_steps: int = 256
    batch_size: int = 4096
    n_epochs: int = 4
    lr: float = 3e-4
    gamma: float = 0.997
    gae_lambda: float = 0.95
    ent_coef: float = 0.01
    target_kl: float = 0.03
    eval_minutes: float = 2.0
    """Wall-clock minutes between timed races."""
    seed: int = 1
    device: str = "cpu"
    mlflow: bool = False
    """Log params, per-update metrics and artifacts to MLflow (mlflow extra; or KARTSIM_GYM_MLFLOW=1)."""
