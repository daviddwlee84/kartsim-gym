"""One official JS race per kart/controller on a prepared, offline workspace.

Use a trusted local 82-state PPO checkpoint. The only tape comes from its practice
kart run. Never pad a short tape or hand control back to the policy. The paired
comparisons cover only the common prefix, not a distribution of starts. Negative
body-forward speed alone does not imply intentional reverse driving. Raw traces
stay in memory; the report contains no inputs, observations or model weights.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import tyro

from kartsim_gym import KartSimEnv, actions, observation, runtime
from kartsim_gym.build import Workspace
from kartsim_gym.config import EnvConfig
from kartsim_gym.evaluate import EVAL_SEED, Policy
from kartsim_gym.manifest import file_sha256

TRACK = "village_R01"
KARTS = (0, 1398, 83)
DT = EnvConfig().decision_seconds()
FORWARD = observation.NAMES.index("forward_speed")


@dataclass(frozen=True)
class Step:
    action: int
    progress_m: float
    forward_kmh: float


@dataclass
class Trace:
    steps: list[Step]
    outcome: str
    finish_s: float | None
    obs_digest: bytes

    def summary(self) -> dict:
        speeds = [step.forward_kmh for step in self.steps]
        return {
            "outcome": self.outcome,
            "finish_s": self.finish_s,
            "decisions": len(self.steps),
            "elapsed_s": round(len(self.steps) * DT, 3),
            "finish_progress_m": self.steps[-1].progress_m if self.outcome == "finished" else None,
            "min_forward_kmh": round(min(speeds), 3),
            "max_forward_kmh": round(max(speeds), 3),
            "end_forward_kmh": round(speeds[-1], 3),
            "negative_forward_steps": sum(speed < 0 for speed in speeds),
        }


def race(workspace: Workspace, kart: int, controller: Policy | list[Step]) -> Trace:
    steps: list[Step] = []
    with KartSimEnv(
        TRACK,
        config=EnvConfig(kart=kart),
        mode="eval",
        engine="js",
        action_mode="discrete",
        workspace=workspace,
        auto_setup=False,
    ) as env:
        obs, _ = env.reset(seed=EVAL_SEED)
        digest = hashlib.sha256(obs.tobytes())
        while True:
            if callable(controller):
                action = int(actions.encode(controller(obs[None, :]))[0])
            elif len(steps) == len(controller):
                return Trace(steps, "tape_exhausted", None, digest.digest())
            else:
                action = controller[len(steps)].action
            obs, _, terminated, truncated, info = env.step(action)
            digest.update(obs.tobytes())
            steps.append(Step(action, info["progress"], float(obs[FORWARD]) * 60 * 3.6))
            if terminated or truncated:
                finish_s = info["race_time"] if info["finished"] else None
                return Trace(steps, info["outcome"], finish_s, digest.digest())


def compare(reference: Trace, trial: Trace) -> dict:
    """One-based decisions: inputs at the start, progress at the end of each step."""
    first_action = first_gap = None
    for i, (a, b) in enumerate(zip(reference.steps, trial.steps, strict=False), 1):
        if first_action is None and a.action != b.action:
            first_action = {"decision": i, "start_s": round((i - 1) * DT, 3)}
        gap = b.progress_m - a.progress_m
        if first_gap is None and abs(gap) > 1:
            first_gap = {
                "decision": i,
                "end_s": round(i * DT, 3),
                "trial_minus_reference_m": gap,
                "reference_forward_kmh": round(a.forward_kmh, 3),
                "trial_forward_kmh": round(b.forward_kmh, 3),
            }
    return {
        "common_decisions": min(len(reference.steps), len(trial.steps)),
        "first_action_difference": first_action,
        "first_progress_gap_gt_1m": first_gap,
    }


def probe(checkpoint: Path, out: Path = Path("runs/cross-kart")) -> None:
    """Compare closed-loop PPO against its fixed practice-kart actions, without training."""
    if out.exists():
        raise FileExistsError(out)
    import torch

    from kartsim_gym.baselines import ppo

    torch.set_num_threads(1)
    workspace = runtime.workspace((TRACK,), auto_setup=False, allow_node_download=False)
    profiles = json.loads((workspace.client / "kart-profiles.json").read_text())["profiles"]
    if missing := [kart for kart in KARTS if str(kart) not in profiles]:
        raise ValueError(f"Missing prepared kart profiles: {missing}")
    model, _ = ppo.load(checkpoint)
    policy = model.eval().as_policy(deterministic=True)
    parent = race(workspace, 0, policy)
    if parent.outcome != "finished":
        raise ValueError(f"Practice policy did not finish: {parent.outcome}")
    pairs = []
    for kart in KARTS:
        live = parent if kart == 0 else race(workspace, kart, policy)
        replay = race(workspace, kart, parent.steps)
        if kart == 0 and replay != parent:
            raise RuntimeError("Practice replay differed in observations, steps or result")
        pairs.append(
            {
                "kart": kart,
                "policy": live.summary(),
                "replay": replay.summary(),
                "policy_vs_parent": compare(parent, live),
                "replay_vs_parent": compare(parent, replay),
                "policy_vs_replay": compare(replay, live),
            }
        )
    report = {
        "track": TRACK,
        "checkpoint_sha256": file_sha256(checkpoint),
        "upstream_commit": workspace.upstream.commit,
        "engine": "js",
        "mode": "eval",
        "seed": EVAL_SEED,
        "decision_s": DT,
        "controller": "deterministic state PPO (82 inputs)",
        "practice_replay_exact": True,
        "pairs": pairs,
    }
    out.mkdir(parents=True, exist_ok=False)
    path = out / "summary.json"
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(path)


if __name__ == "__main__":
    tyro.cli(probe)
