"""Stable-Baselines3 PPO on KartSim (needs the ``sb3`` extra).

Hyper-parameters follow KartSim's trainer where SB3 allows it: separate 2x256 tanh actor and
critic, observation normalisation (``VecNormalize``, clip 8), reward scaling by return std,
gamma 0.997, GAE 0.95, lr 3e-4, clip 0.2, entropy 0.01, target KL 0.03, and initial logits
biased towards the accelerator. Races are scored with :func:`kartsim_gym.evaluate.race`.

    python -m kartsim_gym.baselines.sb3_ppo --track village_R01 --minutes 60
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import VecNormalize

from kartsim_gym import KartSimVectorEnv, runtime, tracking
from kartsim_gym import manifest as run_manifest
from kartsim_gym.baselines.args import Sb3Args as Args
from kartsim_gym.config import preset
from kartsim_gym.evaluate import EVAL_SEED, cpu_count, race
from kartsim_gym.integrations.sb3 import KartSimSB3VecEnv

INITIAL_BIAS = [0.0, 0.0, 0.0, -4.6, 0, 1.5, -0.5, 0.75, -0.75, 0.5, -0.5, 0.75, -0.75]


def sb3_policy(model: PPO, norm: VecNormalize, deterministic: bool = True):
    """A numpy callable for :mod:`kartsim_gym.evaluate`."""

    def run(obs: np.ndarray) -> np.ndarray:
        action, _ = model.predict(
            norm.normalize_obs(np.asarray(obs, dtype=np.float32)), deterministic=deterministic
        )
        return np.asarray(action)

    return run


class TimedRaces(BaseCallback):
    """Score the policy every few minutes and keep the fastest model."""

    def __init__(
        self,
        args: Args,
        workspace: Any,
        out: Path,
        deadline: float,
        tracker: tracking.Tracker | None = None,
        on_start: Any = None,
    ):
        super().__init__()
        self.args, self.workspace, self.out, self.deadline = args, workspace, out, deadline
        self.next_race = time.time() + args.eval_minutes * 60
        self.best: float | None = None
        self.history: list[dict[str, Any]] = []
        self.tracker = tracker or tracking.Tracker()
        self.on_start = on_start
        self.eval_decisions = 0
        self._rollout_started = (time.time(), 0)

    def _on_training_start(self) -> None:
        if self.on_start is not None:  # the env servers run now: SB3 has reset the env
            self.on_start()

    def _on_rollout_start(self) -> None:
        self._rollout_started = (time.time(), self.num_timesteps)

    def _on_rollout_end(self) -> None:
        # train/* still holds the previous update's values (SB3 dumps them after this hook).
        started, steps = self._rollout_started
        metrics = {
            k: v for k, v in self.logger.name_to_value.items() if k.startswith(("train/", "race/"))
        }
        metrics["sps"] = (self.num_timesteps - steps) / max(1e-9, time.time() - started)
        self.tracker.log_metrics(metrics, step=self.num_timesteps)

    def _race(self) -> None:
        norm = self.model.get_vec_normalize_env()
        result = race(sb3_policy(self.model, norm), self.workspace, self.args.track)  # type: ignore[arg-type]
        row = {
            "timesteps": self.num_timesteps,
            "outcome": result.outcome,
            "seconds": result.seconds,
            "progress": result.progress,
        }
        self.history.append(row)
        self.eval_decisions += result.decisions
        self.tracker.log_metrics(
            {"race_m": result.progress, "race_s": result.seconds}, step=self.num_timesteps
        )
        self.logger.record("race/progress_m", result.progress)
        if result.seconds is not None:
            self.logger.record("race/seconds", result.seconds)
            if self.best is None or result.seconds < self.best:
                self.best = result.seconds
                self.model.save(self.out / "best" / "model.zip")
                norm.save(str(self.out / "best" / "vecnormalize.pkl"))  # type: ignore[union-attr]
        print(
            f"race at {self.num_timesteps:,}: {result.outcome} {result.seconds or '-'} s "
            f"({result.progress:.0f} m) best {self.best or '-'}",
            flush=True,
        )

    def _on_step(self) -> bool:
        now = time.time()
        if now >= self.next_race:
            self._race()
            self.next_race = now + self.args.eval_minutes * 60
        return now < self.deadline

    def _on_training_end(self) -> None:
        self._race()


def train(args: Args) -> dict[str, Any]:
    """Train; writes ``best/``, ``last/``, ``summary.json`` and ``manifest.json``."""
    with tracking.start(
        args.mlflow, run_name=f"sb3-{args.track}", tags={"kind": "train-sb3"}
    ) as tracker:
        return _train(args, tracker)


def _train(args: Args, tracker: tracking.Tracker) -> dict[str, Any]:
    run_started = time.time()
    out = Path(args.out)
    (out / "best").mkdir(parents=True, exist_ok=True)
    workers = args.num_workers or max(1, min(16, cpu_count()))
    ws = runtime.workspace((args.track,))
    config = preset(args.preset)
    kart_env = KartSimVectorEnv(
        args.track,
        num_workers=workers,
        envs_per_worker=args.envs_per_worker,
        config=config,
        workspace=ws,
        seed=args.seed,
    )
    venv = KartSimSB3VecEnv(kart_env)
    seeds = {"sb3": args.seed, "env_reset": args.seed, "eval": EVAL_SEED}
    record = run_manifest.collect(
        "train-sb3", workspace=ws, track=args.track, args=args, seeds=seeds
    )
    manifest_path = run_manifest.write(out / run_manifest.FILENAME, record)
    tracker.log_params({"args": record["command"]["args"]})

    def describe_env() -> None:
        record["envs"] = [
            run_manifest.describe_vector_env(kart_env, args.preset),
            run_manifest.eval_env_record(ws, args.track, label="eval"),
        ]
        run_manifest.write(manifest_path, record)
        static = run_manifest.provenance(record)
        tracker.log_params({"run": {k: v for k, v in static.items() if k != "presets"}})

    if args.init:
        norm = VecNormalize.load(str(Path(args.init).with_name("vecnormalize.pkl")), venv)
        model = PPO.load(args.init, env=norm, device=args.device)
    else:
        norm = VecNormalize(
            venv, norm_obs=True, norm_reward=True, clip_obs=8.0, clip_reward=1e6, gamma=args.gamma
        )
        model = PPO(
            "MlpPolicy",
            norm,
            n_steps=args.n_steps,
            batch_size=args.batch_size,
            n_epochs=args.n_epochs,
            learning_rate=args.lr,
            gamma=args.gamma,
            gae_lambda=args.gae_lambda,
            clip_range=0.2,
            ent_coef=args.ent_coef,
            vf_coef=0.5,
            max_grad_norm=0.5,
            target_kl=args.target_kl,
            policy_kwargs={
                "net_arch": {"pi": [256, 256], "vf": [256, 256]},
                "activation_fn": torch.nn.Tanh,
                "ortho_init": True,
            },
            seed=args.seed,
            device=args.device,
            verbose=0,
        )
        with torch.no_grad():  # mostly hold the accelerator at first, like KartSim's policy
            model.policy.action_net.bias.copy_(torch.tensor(INITIAL_BIAS))
    started = time.time()
    deadline = started + args.minutes * 60
    callback = TimedRaces(args, ws, out, deadline, tracker, describe_env)
    initial_timesteps = 0 if args.init is None else int(model.num_timesteps)
    model.learn(
        total_timesteps=10**12,
        callback=callback,
        reset_num_timesteps=args.init is None,
        progress_bar=False,
    )
    model.save(out / "last" / "model.zip")
    norm.save(str(out / "last" / "vecnormalize.pkl"))
    throughput = run_manifest.Throughput()
    throughput.add(
        (int(model.num_timesteps) - initial_timesteps) // venv.num_envs,
        venv.num_envs,
        config.repeat,
    )
    summary = {
        "track": args.track,
        "timesteps": int(model.num_timesteps),
        "minutes": (time.time() - started) / 60,
        "best_s": callback.best,
        "races": callback.history,
        "envs": venv.num_envs,
        "totals": throughput.totals(time.time() - run_started)
        | {"eval_races": len(callback.history), "eval_decisions": callback.eval_decisions},
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2), "utf-8")
    norm.close()
    record["totals"], record["results"] = summary["totals"], summary
    run_manifest.write(manifest_path, record)
    tracker.log_metrics(
        {f"totals/{k}": v for k, v in summary["totals"].items()}, step=model.num_timesteps
    )
    for name in ("manifest.json", "summary.json"):
        tracker.log_artifact(out / name)
    for folder in ("best", "last"):
        for name in ("model.zip", "vecnormalize.pkl"):
            tracker.log_artifact(out / folder / name, f"checkpoints/{folder}")
    return summary


def load(path: str | Path, device: str = "cpu"):
    """``(model, vecnormalize)`` from a ``model.zip`` saved by :func:`train`."""
    path = Path(path)
    model = PPO.load(path, device=device)
    import pickle

    with (path.with_name("vecnormalize.pkl")).open("rb") as handle:
        norm: VecNormalize = pickle.load(handle)
    norm.training = False
    return model, norm


if __name__ == "__main__":
    import tyro

    print(json.dumps(train(tyro.cli(Args)), indent=2))
