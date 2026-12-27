"""Single-file PPO for KartSim, in the CleanRL style (needs the ``torch`` extra).

It reproduces KartSim's own trainer (``kart-train/webclone/rl/train.py``) on top of
:class:`~kartsim_gym.KartSimVectorEnv`:

* the same network: separate 2x256 tanh actor and critic, one categorical head per action
  head ``[4, 3, 2, 2, 2]``, a running observation normaliser clamped to +-8, and initial
  logits biased towards holding the accelerator;
* the same update: GAE, rewards scaled by the running std of discounted returns, time-limit
  bootstrapping, minibatch advantage normalisation, grad-clip 0.5, KL early stop;
* the same three-stage chain: ``base`` (gauge bonus) -> ``pace`` -> ``polish``.

Checkpoints use KartSim's layout (``{"policy", "heads", "state", "args"}``), so a ``best.pt``
from here loads in KartSim's ``train.py --race`` and training panel, and vice versa.

    python -m kartsim_gym.baselines.ppo --track village_R01 --minutes 60
"""

from __future__ import annotations

import csv
import dataclasses
import json
import math
import time
from collections.abc import Callable
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from kartsim_gym import KartSimVectorEnv, actions, runtime, tracking
from kartsim_gym import manifest as run_manifest
from kartsim_gym.baselines.args import PpoArgs as Args
from kartsim_gym.baselines.sparse_diag import Diagnostics, Sparse, supported
from kartsim_gym.baselines.start_stats import Counts, StartStats
from kartsim_gym.config import preset
from kartsim_gym.evaluate import EVAL_SEED, Race, cpu_count, race, save_actions
from kartsim_gym.vector_env import assign_tracks

HEADS = list(actions.HEADS)


def _mlp(inp: int, hidden: int, out: int, out_gain: float) -> nn.Sequential:
    layers: list[nn.Module] = []
    last = inp
    for _ in range(2):
        linear = nn.Linear(last, hidden)
        nn.init.orthogonal_(linear.weight, 2**0.5)
        nn.init.zeros_(linear.bias)
        layers += [linear, nn.Tanh()]
        last = hidden
    head = nn.Linear(last, out)
    nn.init.orthogonal_(head.weight, out_gain)
    nn.init.zeros_(head.bias)
    return nn.Sequential(*layers, head)


class Policy(nn.Module):
    """Same parameter names and shapes as KartSim's ``train.Policy``."""

    def __init__(
        self,
        obs_dim: int = 82,
        hidden: int = 256,
        heads: list[int] | None = None,
        reverse_start: bool = False,
    ):
        super().__init__()
        self.heads = list(heads or HEADS)
        self.actor = _mlp(obs_dim, hidden, sum(self.heads), 0.01)
        self.critic = _mlp(obs_dim, hidden, 1, 1.0)
        with torch.no_grad():
            steer_bias = [0.0, 0.0, 0.0, *([-4.6] if self.heads[0] == 4 else [])]
            accel_bias = [-0.5, -1.0, 1.5] if reverse_start else [0.0, 1.5, -0.5]
            bias = [*steer_bias, *accel_bias, 0.75, -0.75, 0.5, -0.5, 0.75, -0.75]
            self.actor[-1].bias.copy_(torch.tensor(bias))
        self.register_buffer("obs_mean", torch.zeros(obs_dim))
        self.register_buffer("obs_var", torch.ones(obs_dim))
        self.register_buffer("obs_count", torch.tensor(1e-4))

    def update_norm(self, obs: torch.Tensor) -> None:
        mean, var, count = obs.mean(0), obs.var(0), obs.shape[0]
        delta, total = mean - self.obs_mean, self.obs_count + count
        self.obs_var.copy_(
            (
                self.obs_var * self.obs_count
                + var * count
                + delta**2 * self.obs_count * count / total
            )
            / total
        )
        self.obs_mean.add_(delta * count / total)
        self.obs_count.copy_(total)

    def norm(self, obs: torch.Tensor) -> torch.Tensor:
        return ((obs - self.obs_mean) / (self.obs_var.sqrt() + 1e-6)).clamp(-8, 8)

    def dists(self, x: torch.Tensor) -> list[torch.distributions.Categorical]:
        return [
            torch.distributions.Categorical(logits=part, validate_args=False)
            for part in self.actor(x).split(self.heads, dim=-1)
        ]

    @torch.no_grad()
    def act(self, obs: torch.Tensor, deterministic: bool = False):
        x = self.norm(obs)
        chosen, logp = [], torch.zeros(obs.shape[0], device=obs.device)
        for part in self.actor(x).split(self.heads, dim=-1):
            log_probs = part.log_softmax(-1)
            if deterministic:
                choice = part.argmax(-1)
            else:
                choice = (log_probs - torch.empty_like(log_probs).exponential_().log()).argmax(-1)
            chosen.append(choice)
            logp = logp + log_probs.gather(-1, choice.unsqueeze(-1)).squeeze(-1)
        return torch.stack(chosen, -1), logp, self.critic(x).squeeze(-1)

    @torch.no_grad()
    def value(self, obs: torch.Tensor) -> torch.Tensor:
        return self.critic(self.norm(obs)).squeeze(-1)

    def evaluate(self, obs: torch.Tensor, action: torch.Tensor):
        x = self.norm(obs)
        dists = self.dists(x)
        logp = sum(d.log_prob(action[:, i]) for i, d in enumerate(dists))
        entropy = sum(d.entropy() for d in dists)
        return logp, entropy, self.critic(x).squeeze(-1)

    def as_policy(self, deterministic: bool = True):
        """A numpy callable for :mod:`kartsim_gym.evaluate`."""

        def run(obs: np.ndarray) -> np.ndarray:
            tensor = torch.as_tensor(np.asarray(obs, dtype=np.float32)).reshape(
                -1, self.obs_mean.shape[0]
            )
            return self.act(tensor, deterministic)[0].numpy()

        return run


def load(path: str | Path, map_location: str = "cpu") -> tuple[Policy, dict[str, Any]]:
    """A KartSim-format checkpoint (ours or KartSim's own ``best.pt``)."""
    checkpoint = torch.load(path, map_location=map_location, weights_only=False)
    heads = list(checkpoint.get("heads") or HEADS)
    width = int(checkpoint["policy"]["actor.0.weight"].shape[0])
    policy = Policy(heads=heads, hidden=width)
    policy.load_state_dict(checkpoint["policy"])
    return policy, checkpoint


@dataclass
class Stage:
    preset: str
    share: float
    """Share of the total time budget."""
    entropy_scale: float = 1.0
    lr_scale: float = 1.0


CHAINS = {
    "kartsim": [Stage("base", 0.3), Stage("pace", 0.4), Stage("polish", 0.3, 0.5, 0.5)],
    "base": [Stage("base", 1.0)],
    "race": [Stage("pace", 0.6), Stage("polish", 0.4, 0.5, 0.5)],
    "polish": [Stage("polish", 1.0, 0.5, 0.5)],
}


RewardTransform = Callable[
    [np.ndarray, np.ndarray, np.ndarray, dict[str, Any], np.ndarray], np.ndarray
]


def _training_rewards(transform: RewardTransform, reward, terminated, truncated, info, next_obs):
    result = np.asarray(
        transform(reward.copy(), terminated, truncated, info, next_obs), dtype=reward.dtype
    )
    if result.shape != reward.shape or not np.isfinite(result).all():
        raise ValueError("reward_transform must return one finite value per environment")
    return result


def _rollout_reward(
    policy, args, state, returns_acc, reward, terminated, truncated, info, *, diag=None
):
    B = len(reward)
    done = terminated | truncated
    returns_acc = returns_acc * args.gamma + reward
    total = state["ret_count"] + B
    state["ret_var"] = (state["ret_var"] * state["ret_count"] + returns_acc.var() * B) / total
    state["ret_count"] = total
    scaled = torch.from_numpy(reward / (state["ret_var"] ** 0.5 + 1e-8)).float()
    if diag is not None:
        diag.capture(scaled)
    if truncated.any():  # the race would have gone on: bootstrap from its last state
        cut = np.nonzero(truncated)[0]
        final = torch.from_numpy(info["final_obs"][cut])
        scaled[cut] += args.gamma * policy.value(final)
    return scaled, done, returns_acc


def _rollout_targets(policy, args, obs, rew_buf, done_buf, val_buf, *, diag=None):
    T, B = rew_buf.shape
    with torch.no_grad():
        last_value = policy.value(obs)
    adv = torch.zeros(T, B)
    gae = torch.zeros(B)
    for t in reversed(range(T)):
        next_value = last_value if t == T - 1 else val_buf[t + 1]
        alive = 1 - done_buf[t]
        delta = rew_buf[t] + args.gamma * next_value * alive - val_buf[t]
        gae = delta + args.gamma * args.lam * alive * gae
        adv[t] = gae
    ret = adv + val_buf
    if diag is not None:
        diag.finish(args, rew_buf, done_buf, val_buf, last_value, adv, ret)
    return adv, ret


class _DelayedRollout:
    """Per-slot monotonic command cursors; no commands cross episode boundaries."""

    def __init__(self, seed: int):
        self.rng = np.random.default_rng(seed)
        self.decisions = self.changed = self.switches = 0
        self.ages = np.zeros(6, dtype=np.int64)
        self.proposals, self.applied = sha256(), sha256()

    def reset(self, slots):
        self.t = np.zeros(slots, dtype=np.int64)
        self.cursor = self.t.copy()
        self.lag = self.t.copy()
        self.history = np.zeros((slots, 6, len(HEADS)), dtype=np.int64)
        self.ids = np.arange(slots)

    def step(self, env, proposed):
        draw = self.t % 256 == 0
        if draw.any():
            fresh = self.rng.integers(0, 6, size=int(draw.sum()))
            self.switches += int(((self.t[draw] > 0) & (self.lag[draw] != fresh)).sum())
            self.lag[draw] = fresh
        self.history[self.ids, self.t % 6] = proposed
        self.cursor = np.maximum(self.cursor, self.t - self.lag)
        actual = self.history[self.ids, self.cursor % 6]
        self.ages += np.bincount(self.t - self.cursor, minlength=6)
        self.changed += int(np.any(actual != proposed, axis=1).sum())
        self.decisions += len(proposed)
        self.proposals.update(proposed.astype(np.uint8).tobytes())
        self.applied.update(actual.astype(np.uint8).tobytes())
        transition = env.step(actual)
        done = transition[2] | transition[3]
        self.t += 1
        self.t[done] = 0
        self.cursor[done] = 0
        return transition

    def report(self):
        return {
            "decisions": self.decisions,
            "changed": self.changed,
            "switches": self.switches,
            "ages": self.ages.tolist(),
            "proposal_sha256": self.proposals.hexdigest(),
            "applied_sha256": self.applied.hexdigest(),
        }


class _StickyRollout:
    """Training actuator: repeat the last *applied* action per live slot."""

    def __init__(self, p: float, seed: int):
        self.p = p
        self.rng = np.random.default_rng(seed)
        self.previous: np.ndarray | None = None
        self.decisions = self.repeated = self.changed = 0
        self.proposals, self.applied = sha256(), sha256()

    def step(self, env, proposed):
        draw = self.rng.random(len(proposed))
        actual = proposed.copy()
        if self.previous is not None:
            repeat = (draw < self.p) & self.live
            actual[repeat] = self.previous[repeat]
            self.repeated += int(repeat.sum())
            self.changed += int(np.any(actual != proposed, axis=1).sum())
        self.decisions += len(proposed)
        self.proposals.update(proposed.astype(np.uint8).tobytes())
        self.applied.update(actual.astype(np.uint8).tobytes())
        transition = env.step(actual)
        self.live = ~(transition[2] | transition[3])
        self.previous = actual
        return transition

    def report(self):
        return {
            "decisions": self.decisions,
            "repeated": self.repeated,
            "changed": self.changed,
            "proposal_sha256": self.proposals.hexdigest(),
            "applied_sha256": self.applied.hexdigest(),
        }


def train(
    args: Args,
    *,
    reward_transform: RewardTransform | None = None,
    transfer_controls: bool = False,
    sticky_p: float | None = None,
    delay_rollout: bool = False,
    adamw_decay: float | None = None,
    actor_penalty: Callable[[Policy], torch.Tensor] | None = None,
    start_stats: list[dict[str, Counts]] | None = None,
) -> dict[str, Any]:
    """Train; returns a summary. Writes ``best.pt``, ``last.pt``, ``progress.csv``, ``summary.json``
    and ``manifest.json`` (see :mod:`kartsim_gym.manifest`); logs to MLflow with ``args.mlflow``.

    Transfer controls require a fixed budget. Warm up even a loaded policy without
    changing its normaliser, isolate evaluation RNG and snapshot every eight rounds.

    With delay_rollout, draw lag 0..5 at reset and every 256 proposals per slot.
    Evaluation and the transfer warm-up remain undelayed.

    With sticky_p, model a sticky actuator during policy rollouts only. PPO still
    scores the proposed actions. Set 0 to audit an undisturbed control.

    An optional actor penalty adds one differentiable scalar per optimizer step.
    It must not change normalization or consume the global RNG.

    Optional training-only transform receives raw rewards, terminated, truncated, info
    and next_obs before return scaling. Read terminal observations from info['final_obs']
    for ended slots. Stateful transforms must reset those slots and provide a reset()
    method when using multiple stages. Evaluation and simulator metrics remain unshaped.

    Pass a list as start_stats to collect one in-memory snapshot per completed stage.
    Only learning transitions count. Observer errors abort the stage without retry.
    """
    if adamw_decay is not None and (not math.isfinite(adamw_decay) or adamw_decay < 0):
        raise ValueError("adamw_decay must be finite and nonnegative")
    if delay_rollout and sticky_p is not None:
        raise ValueError("select only one training actuator")
    if sticky_p is not None and not 0 <= sticky_p <= 1:
        raise ValueError("sticky_p must be in [0, 1]")
    if transfer_controls and args.rounds is None:
        raise ValueError("transfer controls require fixed rounds")
    with tracking.start(
        args.mlflow, run_name=f"ppo-{args.track}", tags={"kind": "train-ppo"}
    ) as tracker:
        return _train(
            args,
            tracker,
            reward_transform,
            transfer_controls=transfer_controls,
            sticky_p=sticky_p,
            delay_rollout=delay_rollout,
            adamw_decay=adamw_decay,
            actor_penalty=actor_penalty,
            start_stats=start_stats,
        )


def _train(
    args: Args,
    tracker: tracking.Tracker,
    reward_transform: RewardTransform | None = None,
    *,
    transfer_controls: bool = False,
    sticky_p: float | None = None,
    delay_rollout: bool = False,
    adamw_decay: float | None = None,
    actor_penalty: Callable[[Policy], torch.Tensor] | None = None,
    start_stats: list[dict[str, Counts]] | None = None,
    sparse_stats: Diagnostics | None = None,
) -> dict[str, Any]:
    if sparse_stats is not None and not supported(torch.empty(0)):
        raise ValueError("sparse diagnostics require CPU float32")
    run_started = time.time()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    cores = cpu_count()
    tracks = (args.track, *args.extra_tracks)
    workers = args.workers(cores)
    worker_tracks = assign_tracks(args.track, args.extra_tracks, workers, args.home_weight)
    torch.set_num_threads(args.threads or (max(1, cores - workers) if cores > workers else 1))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    ws = runtime.workspace(tracks)
    overrides = dict(args.config_overrides)
    if args.kart is not None:
        overrides["kart"] = args.kart
    if args.extra_karts or args.kart is not None:
        ws.kart_profiles(tuple(dict.fromkeys((0, args.kart or 0, *args.extra_karts))))
    seeds: dict[str, Any] = {
        "torch": args.seed,
        "numpy": args.seed,
        "stage_resets": [],
        "eval": EVAL_SEED,
    }
    record = run_manifest.collect(
        "train-ppo", workspace=ws, track=args.track, args=args, seeds=seeds
    )
    if adamw_decay is not None:
        record["optimizer"] = {"name": "AdamW", "weight_decay": adamw_decay}
    record["training_tracks"] = [run_manifest.collect_track(ws, track) for track in tracks]
    delayed = _DelayedRollout(args.seed) if delay_rollout else None
    if delayed is not None:
        record["delayed_training"] = {"maximum": 5, "period": 256, "seed": args.seed}
    sticky = _StickyRollout(sticky_p, args.seed) if sticky_p is not None else None
    if sticky is not None:
        record["sticky_training"] = {"p": sticky.p, "seed": args.seed}
    if actor_penalty is not None:
        record["actor_penalty"] = type(actor_penalty).__qualname__
    if reward_transform is not None:
        record["reward_transform"] = getattr(
            reward_transform, "__qualname__", type(reward_transform).__qualname__
        )
    if args.init:
        record["init_sha256"] = run_manifest.file_sha256(args.init)
    if transfer_controls:
        record["transfer_controls"] = {
            "warmup_per_env": 150,
            "snapshot_interval": 8,
            "seed": args.seed,
        }
    manifest_path = run_manifest.write(out / run_manifest.FILENAME, record)
    tracker.log_params({"args": record["command"]["args"]})
    throughput = run_manifest.Throughput()  # training env servers, warm-up included
    eval_throughput, eval_races = run_manifest.Throughput(), 0

    if args.init:
        policy, checkpoint = load(args.init)
        ret_var = float(checkpoint.get("state", {}).get("ret_var", 1.0))
        ret_count = float(checkpoint.get("state", {}).get("ret_count", 1e-4))
        warmed = not transfer_controls
    else:
        policy = Policy(hidden=args.hidden, reverse_start=args.reverse_start)
        ret_var, ret_count, warmed = 1.0, 1e-4, False
    if adamw_decay is None:
        optim = torch.optim.Adam(policy.parameters(), lr=args.lr, eps=1e-5)
    else:
        optim = torch.optim.AdamW(
            policy.parameters(), lr=args.lr, eps=1e-5, weight_decay=adamw_decay
        )
    state: dict[str, Any] = {
        "steps": 0,
        "rounds": 0,
        "best": None,
        "ret_var": ret_var,
        "ret_count": ret_count,
    }

    def save(path: Path, extra: dict[str, Any] | None = None) -> None:
        payload = {
            "policy": policy.state_dict(),
            "optim": optim.state_dict(),
            "state": dict(state),
            "args": {
                k: str(v) if isinstance(v, Path) else v for k, v in dataclasses.asdict(args).items()
            },
            "heads": HEADS,
            "kartsim_gym": {"track": args.track, "training_tracks": tracks, **(extra or {})},
        }
        payload["args"]["hidden"] = int(policy.actor[0].weight.shape[0])
        payload["args"]["kart"] = int(overrides.get("kart", 0))
        payload["args"]["repeat"] = int(overrides.get("repeat", 2))
        tmp = path.with_suffix(".tmp")
        torch.save(payload, tmp)
        tmp.replace(path)

    csv_path = out / "progress.csv"
    with csv_path.open("w", newline="") as handle:
        csv.writer(handle).writerow(
            [
                "round",
                "decisions",
                "minutes",
                "sps",
                "stage",
                "episodes",
                "mean_progress_m",
                "finished",
                "entropy",
                "kl",
                "value_loss",
                "race_outcome",
                "race_s",
                "race_m",
                "best_s",
            ]
        )
    started = time.time()
    stages = CHAINS[args.chain]

    # A fixed update budget keeps the curriculum independent of host speed and evaluation time.
    def budget_used() -> float:
        return state["rounds"] if args.rounds is not None else time.time() - started

    budget = args.rounds if args.rounds is not None else args.minutes * 60
    share = 0.0
    last_race: Race | None = None
    for index, stage in enumerate(stages):
        share += stage.share
        stage_end = budget if index == len(stages) - 1 else budget * share
        if args.rounds is not None:
            stage_end = round(stage_end)
            if budget_used() >= stage_end:
                continue
        reset_transform = getattr(reward_transform, "reset", None)
        if index and callable(reset_transform):
            reset_transform()
        config = preset(stage.preset, reverse_start=args.reverse_start, **overrides)  # type: ignore[arg-type]
        eval_config = config.replace(laps=0, reverse_start=False)
        for group in optim.param_groups:
            group["lr"] = args.lr * stage.lr_scale
        entropy_coef = args.entropy * stage.entropy_scale
        env = KartSimVectorEnv(
            args.track,
            extra_tracks=args.extra_tracks,
            extra_karts=args.extra_karts,
            home_weight=args.home_weight,
            num_workers=workers,
            envs_per_worker=args.envs_per_worker,
            config=config,
            engine=args.engine,
            workspace=ws,  # type: ignore[arg-type]
        )
        try:
            obs_np, _ = env.reset(seed=args.seed * 1000 + index)
            B, T, D = env.num_envs, args.rollout, obs_np.shape[1]
            seeds["stage_resets"].append(args.seed * 1000 + index)
            record["envs"] += [
                run_manifest.describe_vector_env(env, stage.preset),
                run_manifest.eval_env_record(
                    ws,
                    args.track,
                    eval_config,
                    f"eval:{stage.preset}",
                    engine_requested=args.engine,
                    engine=args.engine,
                ),
            ]
            record["seeds"] = seeds
            run_manifest.write(manifest_path, record)
            if len(seeds["stage_resets"]) == 1:
                static = run_manifest.provenance(record)
                tracker.log_params({"run": {k: v for k, v in static.items() if k != "presets"}})
            print(
                f"stage {stage.preset}: tracks={tracks} envs={B} ({workers}x{args.envs_per_worker}) "
                f"engines={env.engines} lapLength={env.lap_length:.0f} m laps={env.laps}",
                flush=True,
            )
            obs = torch.from_numpy(obs_np)
            if not warmed:  # standing starts alone make a useless normaliser: drive a little first
                if transfer_controls:
                    # Policy loading and random initialisation can consume different draws.
                    torch.manual_seed(args.seed)
                warm = [obs]
                warm_accel = 2 if config.reverse_start else 1
                for _ in range(150):
                    a = torch.stack([torch.randint(0, h, (B,)) for h in HEADS], -1)
                    a[:, 1] = torch.where(torch.rand(B) < 0.8, warm_accel, a[:, 1])
                    obs = torch.from_numpy(env.step(a.numpy())[0])
                    warm.append(obs)
                if args.init is None:
                    policy.update_norm(torch.cat(warm))
                throughput.add(len(warm) - 1, B, config.repeat)
                obs_np = env.reset()[0]
                obs = torch.from_numpy(obs_np)
                warmed = True
            starts = None
            if start_stats is not None or (
                sparse_stats is not None and sparse_stats.overflow_at is None
            ):
                starts = StartStats(B, obs_np)
            if sticky is not None:
                sticky.previous = None  # Brand new workers, even when the PPO weights carry over.
            if delayed is not None:
                delayed.reset(B)
            actuator = delayed if delayed is not None else sticky
            returns_acc = np.zeros(B, dtype=np.float64)
            while budget_used() < stage_end:
                diag = None
                if sparse_stats is not None and sparse_stats.overflow_at is None:
                    diag = Sparse(sparse_stats, state["rounds"] + 1)
                elif start_stats is None:
                    starts = None
                round_start = time.time()
                obs_buf = torch.empty(T, B, D)
                act_buf = torch.empty(T, B, len(HEADS), dtype=torch.long)
                logp_buf, rew_buf, done_buf, val_buf = (torch.empty(T, B) for _ in range(4))
                ep_progress, finished = [], 0
                for t in range(T):
                    action, logp, value = policy.act(obs)
                    obs_buf[t], act_buf[t], logp_buf[t], val_buf[t] = obs, action, logp, value
                    proposed = action.numpy()
                    result = (
                        env.step(proposed) if actuator is None else actuator.step(env, proposed)
                    )
                    next_obs, reward, terminated, truncated, info = result
                    if starts is not None:
                        if diag is not None:
                            diag.select(t, starts._labels, truncated)
                        starts.step(terminated, truncated, next_obs)
                    if reward_transform is not None:
                        reward = _training_rewards(
                            reward_transform, reward, terminated, truncated, info, next_obs
                        )
                    if diag is None:
                        scaled, done, returns_acc = _rollout_reward(
                            policy, args, state, returns_acc, reward, terminated, truncated, info
                        )
                    else:
                        scaled, done, returns_acc = _rollout_reward(
                            policy,
                            args,
                            state,
                            returns_acc,
                            reward,
                            terminated,
                            truncated,
                            info,
                            diag=diag,
                        )
                    if done.any():
                        returns_acc[done] = 0
                        episode = info["episode"]
                        ep_progress += list(episode["progress"][done])
                        finished += int(episode["finished"].sum())
                    rew_buf[t] = scaled
                    done_buf[t] = torch.from_numpy(done.astype(np.float32))
                    obs = torch.from_numpy(next_obs)
                sim_time = time.time() - round_start
                if diag is None:
                    adv, ret = _rollout_targets(policy, args, obs, rew_buf, done_buf, val_buf)
                else:
                    # Only a successful target call commits a record, even if publish
                    # raises after appending or invalidating a full series.
                    sink = diag.sink
                    size = len(sink.records)
                    full = sink.records.copy() if size >= sink.round_limit else None
                    try:
                        adv, ret = _rollout_targets(
                            policy, args, obs, rew_buf, done_buf, val_buf, diag=diag
                        )
                    except BaseException:
                        if full is not None:
                            sink.records[:] = full
                            sink.overflow_at = None
                        else:
                            del sink.records[size:]
                        raise
                    finally:
                        full = None
                flat_obs, flat_act = obs_buf.reshape(T * B, D), act_buf.reshape(T * B, len(HEADS))
                flat_logp, flat_adv, flat_ret = (
                    logp_buf.reshape(-1),
                    adv.reshape(-1),
                    ret.reshape(-1),
                )
                kls, v_losses, entropies = [], [], []
                stop = False
                for _ in range(args.epochs):
                    for idx in torch.randperm(T * B).split(args.minibatch):
                        new_logp, ent, value = policy.evaluate(flat_obs[idx], flat_act[idx])
                        a = flat_adv[idx]
                        a = (a - a.mean()) / (a.std() + 1e-8)
                        ratio = (new_logp - flat_logp[idx]).exp()
                        pi_loss = -torch.min(
                            ratio * a, ratio.clamp(1 - args.clip, 1 + args.clip) * a
                        ).mean()
                        v_loss = 0.5 * (value - flat_ret[idx]).pow(2).mean()
                        loss = pi_loss + 0.5 * v_loss - entropy_coef * ent.mean()
                        if actor_penalty is not None:
                            penalty = actor_penalty(policy)
                            if penalty.ndim or not torch.isfinite(penalty):
                                raise ValueError("actor penalty must be a finite scalar")
                            loss = loss + penalty
                        optim.zero_grad()
                        loss.backward()
                        nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
                        optim.step()
                        with torch.no_grad():
                            log_ratio = (
                                policy.evaluate(flat_obs[idx], flat_act[idx])[0] - flat_logp[idx]
                            )
                            kl = (log_ratio.exp() - 1 - log_ratio).mean().item()
                        kls.append(kl)
                        v_losses.append(v_loss.item())
                        entropies.append(ent.mean().item())
                        if args.max_kl and kl > args.max_kl:
                            stop = True
                            break
                    if stop:
                        break
                policy.update_norm(flat_obs)
                state["steps"] += T * B
                throughput.add(T, B, config.repeat)
                state["rounds"] += 1
                race_row: list[Any] = ["", "", ""]
                snapshot = transfer_controls and state["rounds"] % 8 == 0
                if snapshot:
                    save(out / f"round-{state['rounds']:04d}.pt")
                if snapshot or state["rounds"] % args.eval_every == 0 or budget_used() >= stage_end:
                    numpy_state = np.random.get_state() if transfer_controls else None
                    try:
                        with torch.random.fork_rng(devices=[], enabled=transfer_controls):
                            last_race = race(
                                policy.as_policy(True),
                                ws,
                                args.track,
                                eval_config,
                                engine=args.engine,
                            )
                    finally:
                        if numpy_state is not None:
                            np.random.set_state(numpy_state)
                    eval_throughput.add(last_race.decisions, 1, config.repeat)
                    eval_races += 1
                    race_row = [
                        last_race.outcome,
                        f"{last_race.seconds:.3f}" if last_race.seconds else "",
                        f"{last_race.progress:.0f}",
                    ]
                    if last_race.seconds is not None and (
                        state["best"] is None or last_race.seconds < state["best"]
                    ):
                        state["best"] = last_race.seconds
                        save(out / "best.pt", {"race_s": last_race.seconds, "stage": stage.preset})
                        save_actions(
                            last_race,
                            out / "best_actions.json",
                            track=args.track,
                            config=eval_config,
                        )
                    save(out / "last.pt")
                minutes = (time.time() - started) / 60
                sps = T * B / max(1e-9, time.time() - round_start)
                mean_progress = float(np.mean(ep_progress)) if ep_progress else math.nan
                with csv_path.open("a", newline="") as handle:
                    csv.writer(handle).writerow(
                        [
                            state["rounds"],
                            state["steps"],
                            f"{minutes:.2f}",
                            f"{sps:.0f}",
                            stage.preset,
                            len(ep_progress),
                            f"{mean_progress:.1f}",
                            finished,
                            f"{np.mean(entropies):.3f}",
                            f"{np.mean(kls):.4f}",
                            f"{np.mean(v_losses):.4f}",
                            *race_row,
                            f"{state['best']:.3f}" if state["best"] else "",
                        ]
                    )
                tracker.log_metrics(
                    {
                        "round": state["rounds"],
                        "stage": index,
                        "minutes": minutes,
                        "sps": sps,
                        "episodes": len(ep_progress),
                        "mean_progress_m": mean_progress,
                        "finished": finished,
                        "entropy": np.mean(entropies),
                        "kl": np.mean(kls),
                        "value_loss": np.mean(v_losses),
                        "race_s": race_row[1],
                        "race_m": race_row[2],
                        "best_s": state["best"],
                    },
                    step=state["steps"],
                )
                if race_row[0]:
                    print(
                        f"round {state['rounds']} {minutes:6.1f} min {state['steps']:>11,} decisions "
                        f"{sps:6.0f}/s (sim {T * B / sim_time:.0f}/s) progress {mean_progress:6.0f} m "
                        f"finished {finished:3d} race {race_row[0]} {race_row[1] or '-'} s "
                        f"best {state['best'] or '-'}",
                        flush=True,
                    )
                if args.target_seconds and state["best"] and state["best"] <= args.target_seconds:
                    break
        except BaseException as primary:
            try:
                env.close()
            except BaseException as cleanup:
                primary.add_note(f"Stage close also failed: {type(cleanup).__name__}")
            raise
        else:
            env.close()
        if start_stats is not None and starts is not None:
            start_stats.append(starts.snapshot())
        if args.target_seconds and state["best"] and state["best"] <= args.target_seconds:
            break
    save(out / "last.pt")
    summary = {
        "track": args.track,
        "decisions": state["steps"],
        "worker_tracks": worker_tracks,
        "decisions_by_track": {
            track: state["steps"] // workers * worker_tracks.count(track) for track in tracks
        },
        "rounds": state["rounds"],
        "minutes": (time.time() - started) / 60,
        "best_s": state["best"],
        "last_race": dataclasses.asdict(last_race) | {"actions": None} if last_race else None,
        "workers": workers,
        "envs": workers * args.envs_per_worker,
        "totals": throughput.totals(time.time() - run_started)
        | {"eval_races": eval_races, "eval_decisions": eval_throughput.decisions},
    }
    if delayed is not None:
        summary["delayed_training"] = {**record["delayed_training"], **delayed.report()}
    if sticky is not None:
        summary["sticky_training"] = {**record["sticky_training"], **sticky.report()}
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), "utf-8")
    record["totals"], record["results"] = summary["totals"], summary
    run_manifest.write(manifest_path, record)
    tracker.log_metrics(
        {f"totals/{k}": v for k, v in summary["totals"].items()}, step=state["steps"]
    )
    for name in ("manifest.json", "summary.json", "progress.csv", "best_actions.json"):
        tracker.log_artifact(out / name)
    for name in ("best.pt", "last.pt"):
        tracker.log_artifact(out / name, "checkpoints")
    return summary


if __name__ == "__main__":
    import tyro

    print(json.dumps(train(tyro.cli(Args)), indent=2, ensure_ascii=False))
