"""Matched single-stage PPO pilot: extra terminal stall cost and verified recovery."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from contextlib import closing
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import tyro

from kartsim_gym import KARTSIM_COMMIT, EnvConfig, KartSimVectorEnv, runtime
from kartsim_gym.baselines.args import PpoArgs
from kartsim_gym.evaluate import EVAL_SEED
from kartsim_gym.manifest import file_sha256
from kartsim_gym.settings import Settings

OUT = Path("runs/stall-penalty-mini")
INIT = Path("runs/pack-dagger/init.pt")
TRACK = "village_R01"
SLOTS = 16
WINDOW, MIN_PROGRESS, MAX_SPAN = 32, 10, 3
HORIZON, GAIN = 250, 100
SEEDS = (8131, 8132)
STANDING = EnvConfig(official=0, laps=1, episode_steps=375)
ARMS = {"identity": (0, 0), "penalty": (-3, 0), "penalty_bonus": (-3, 1)}


class StallReward:
    """One instance per arm. Only the first sustained stall can open a window per episode."""

    def __init__(self, slots: int, penalty: float, bonus: float):
        self.penalty, self.bonus = penalty, bonus
        self.history = np.full((WINDOW + 1, slots), np.nan)
        self.tick = 0
        self.start = np.full(slots, -1)
        self.anchor = np.zeros(slots)
        self.counts = Counter(
            decisions=0, stalls=0, windows=0, recoveries=0, penalties=0, bonuses=0
        )
        self.outcomes = Counter()

    def __call__(self, reward, terminated, truncated, info, next_obs):
        # SAME_STEP next_obs may be a different race; progress and outcome are pre-reset.
        done = terminated | truncated
        shaped = reward.copy()
        self.counts["decisions"] += reward.size
        if done.any():
            outcome = info["episode"]["outcome"]
            self.outcomes.update(outcome[done].tolist())
            stall = terminated & ~truncated & np.isin(outcome, ("stuck", "noProgress"))
            self.counts["stalls"] += int(stall.sum())
            if self.penalty:
                shaped[stall] += self.penalty
                self.counts["penalties"] += int(stall.sum())

        progress = info["progress"]
        self.history[self.tick % len(self.history)] = progress
        # NaNs prevent arming until there are WINDOW + 1 samples from this episode.
        stalled = (self.history.min(axis=0) >= MIN_PROGRESS) & (
            np.ptp(self.history, axis=0) <= MAX_SPAN
        )
        arm = ~done & (self.start == -1) & stalled
        self.start[arm] = self.tick
        self.anchor[arm] = progress[arm]
        self.counts["windows"] += int(arm.sum())
        age = self.tick - self.start
        recovered = (
            ~done
            & (self.start >= 0)
            & (age > 0)
            & (age <= HORIZON)
            & (progress >= self.anchor + GAIN)
        )
        self.counts["recoveries"] += int(recovered.sum())
        if self.bonus:
            shaped[recovered] += self.bonus
            self.counts["bonuses"] += int(recovered.sum())
        self.start[recovered] = -2  # spent; expired windows also cannot re-arm
        self.history[:, done] = np.nan
        self.start[done] = -1
        self.anchor[done] = 0
        self.tick += 1
        return shaped


def standing(env, policy, seed):
    """Score only the first episode per slot, including the ending step's progress."""
    obs, _ = env.reset(seed=seed)
    digest = hashlib.sha256(obs.tobytes()).hexdigest()
    active = np.ones(len(obs), dtype=bool)
    peak = np.zeros(len(obs))
    outcomes = [""] * len(obs)
    for _ in range(STANDING.resolved_episode_steps()):
        obs, _, term, trunc, info = env.step(policy(obs))
        peak[active] = np.maximum(peak[active], info["progress"][active])
        ended = active & (term | trunc)
        for i in np.flatnonzero(ended):
            outcomes[i] = str(info["episode"]["outcome"][i])
        active[ended] = False
        if not active.any():
            break
    return {"seed": seed, "initial_sha256": digest, "peak_m": peak.tolist(), "outcomes": outcomes}


def main(init: Path = INIT, out: Path = OUT):
    """Compare raw terminal penalties on three paired short runs."""
    from kartsim_gym.baselines import ppo

    ws = runtime.workspace((TRACK,), auto_setup=False)
    if ws.upstream.commit != KARTSIM_COMMIT or Settings().mlflow:
        raise RuntimeError("requires pinned simulator and disabled tracking")
    if not ws.native_binary.is_file():
        raise RuntimeError("An existing native build is required")
    args = PpoArgs(
        track=TRACK,
        init=init,
        out=out,
        seed=37,
        chain="base",
        engine="native",
        threads=1,
        num_workers=1,
        envs_per_worker=SLOTS,
        rounds=32,
        rollout=128,
        eval_every=32,
        lr=5e-5,
        epochs=2,
        minibatch=1024,
        max_kl=0,
        config_overrides={"official": 0, "laps": 1, "episode_steps": 500, "gauge_reward": 0},
    )
    report = {
        "command": "just stall-penalty",
        "scope": "Single seed, familiar track specialist. Descriptive pilot, not evidence of transfer or reliable effects.",
        "init_sha256": file_sha256(init),
        "script_sha256": file_sha256(Path(__file__)),
        "ppo_sha256": file_sha256(Path(ppo.__file__)),
        "simulator_commit": ws.upstream.commit,
        "ppo": asdict(args),
        "penalty": "Additional raw reward on terminated stuck/noProgress only, before scaling.",
        "window": f"First {WINDOW} decision span entirely >= {MIN_PROGRESS} m with range <= {MAX_SPAN} m. Once per episode.",
        "recovery": f"Gain >= {GAIN} m from window end within next {HORIZON} decisions, excluding done steps.",
        "standing": asdict(STANDING),
        "clear": f"Deterministic last.pt, first episode per slot only, peak >= {GAIN} m including ending step. Not a recovery metric.",
        "official": f"PPO final deterministic race, default track laps, seed {EVAL_SEED}.",
        "arms": {},
    }
    out.mkdir(exist_ok=False, parents=True)
    paired = None
    for name, (penalty, bonus) in ARMS.items():
        transform = StallReward(SLOTS, penalty, bonus)
        run = replace(args, out=out / name)
        summary = ppo.train(run, reward_transform=transform)
        if (
            transform.counts["decisions"] != summary["decisions"]
            or summary["rounds"] != args.rounds
        ):
            raise RuntimeError("Incomplete training or reward hook coverage")
        checkpoint = run.out / "last.pt"
        model, _ = ppo.load(checkpoint)
        env = KartSimVectorEnv(
            TRACK, config=STANDING, engine="native", workspace=ws, envs_per_worker=SLOTS
        )
        with closing(env):
            trials = [standing(env, model.as_policy(True), seed) for seed in SEEDS]
        hashes = [trial["initial_sha256"] for trial in trials]
        if paired is not None and hashes != paired:
            raise RuntimeError("Unpaired standing starts")
        paired = hashes
        arm = {
            "penalty": penalty,
            "bonus": bonus,
            "last_sha256": file_sha256(checkpoint),
            "counts": transform.counts,
            "train_outcomes": transform.outcomes,
            "official": summary["last_race"],
            "clear": sum(p >= GAIN for trial in trials for p in trial["peak_m"]),
            "n": SLOTS * len(SEEDS),
            "standing": trials,
        }
        report["arms"][name] = arm
        print(name, dict(transform.counts), "clear", arm["clear"], "/", arm["n"], flush=True)
        (out / "summary.json").write_text(
            json.dumps(report, indent=2, default=str, allow_nan=False) + "\n"
        )


if __name__ == "__main__":
    tyro.cli(main)
