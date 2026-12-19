"""Settings of the two PPO baselines, kept free of torch / SB3 imports so the CLI loads fast."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal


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
    """Env processes; 0 = auto (up to 16). Must be a multiple of the weighted track count."""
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
    engine: Literal["js", "native"] = "js"
    threads: int = 0
    """Torch threads; 0 = leave one core per env process free when possible."""
    hidden: int = 256
    target_seconds: float | None = None
    """Stop early once the deterministic race is this fast."""
    config_overrides: dict[str, float] = field(default_factory=dict)
    mlflow: bool = False
    """Log params, per-update metrics and artifacts to MLflow (mlflow extra; or KARTSIM_GYM_MLFLOW=1)."""
    extra_tracks: tuple[str, ...] = ()
    """Train on --track and these additional tracks. Timed races still use --track."""
    home_weight: int = 1
    """Workers on --track per worker on each additional track (positive integer)."""
    rounds: int | None = None
    """Run exactly this many PPO updates instead of using --minutes. Stage shares apply to rounds."""

    kart: int | None = None
    """Stock kart catalog ID for training and evaluation (default: practice kart)."""
    reverse_start: bool = False
    """Face backwards in mid-track practice and favour reverse on a fresh policy. Timed starts stay official."""

    extra_karts: tuple[int, ...] = ()
    """Additional stock kart IDs for balanced training on each track. Timed races use --kart."""

    def workers(self, cores: int) -> int:
        if self.extra_karts:
            karts = (self.kart or 0, *self.extra_karts)
            if "kart" in self.config_overrides or min(karts) < 0 or len(set(karts)) != len(karts):
                raise ValueError("use distinct non-negative kart IDs without a kart override")
        if self.kart is not None and (self.kart < 0 or "kart" in self.config_overrides):
            raise ValueError("use one non-negative kart ID, not both --kart and a kart override")
        if "reverse_start" in self.config_overrides:
            raise ValueError("use --reverse-start instead of a reverse_start config override")
        if self.rounds is not None and self.rounds < 1:
            raise ValueError("rounds must be positive")
        if self.rounds is not None and self.target_seconds is not None:
            raise ValueError("rounds and target_seconds are mutually exclusive")
        if self.home_weight < 1:
            raise ValueError("home_weight must be positive")
        count = (self.home_weight + len(self.extra_tracks)) * (1 + len(self.extra_karts))
        if self.num_workers:
            if self.extra_karts and self.num_workers % count:
                raise ValueError(
                    f"num_workers must be a multiple of the track-kart count ({count})"
                )
            return self.num_workers
        if count > 16:
            raise ValueError("more than 16 weighted slots require an explicit num_workers")
        return max(1, min(16, cores) // count) * count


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
