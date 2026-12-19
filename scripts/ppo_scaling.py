"""Paired, fixed-decision PPO continuation on development layouts only."""

from __future__ import annotations

import json
from pathlib import Path

import torch
import tyro
from compare_tracks import EXPANDED

from kartsim_gym import KARTSIM_COMMIT, benchmark, evaluate, runtime
from kartsim_gym.baselines import ppo
from kartsim_gym.manifest import file_sha256

ARMS = {
    "baseline": (256, 1e-4, None),
    "wide": (512, 1e-4, None),
    "widest": (1024, 1e-4, None),
    "low_lr": (256, 3e-5, None),
    "high_lr": (256, 3e-4, None),
    "adamw": (256, 1e-4, 0.01),
}


@torch.no_grad()
def widen(base, width):
    """Embed the parent exactly in real arithmetic. New hidden units get random inputs."""
    old = base.actor[0].out_features
    if width < old:
        raise ValueError("cannot shrink a policy")
    child = ppo.Policy(hidden=width, heads=base.heads)
    for name, buf in base.named_buffers():
        child.get_buffer(name).copy_(buf)
    for src, dest in ((base.actor, child.actor), (base.critic, child.critic)):
        dest[0].weight[:old].copy_(src[0].weight)
        dest[0].bias[:old].copy_(src[0].bias)
        dest[2].weight[:old].zero_()
        dest[2].weight[:old, :old].copy_(src[2].weight)
        dest[2].bias[:old].copy_(src[2].bias)
        dest[4].weight.zero_()
        dest[4].weight[:, :old].copy_(src[4].weight)
        dest[4].bias.copy_(src[4].bias)
    return child


def score(ws, path):
    policy = ppo.load(path)[0].eval().as_policy(True)
    results = {}
    for track in (benchmark.HOME_TRACK, *benchmark.ZERO_SHOT_TRACKS):
        r = evaluate.race(policy, ws, track, engine="native")
        if r.engine != "native":
            raise RuntimeError("native evaluation required")
        results[track] = {"outcome": r.outcome, "progress_m": r.progress, "seconds": r.seconds}
    return results


def study(init: Path, out: Path, seed: int = 41, rounds: int = 16, threads: int = 2):
    if rounds < 2 or threads < 1 or not 0 <= seed < 2**32:
        raise ValueError("need at least two updates, positive threads and a valid seed")
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(threads)
    ws = runtime.workspace(
        (benchmark.HOME_TRACK, *EXPANDED, *benchmark.ZERO_SHOT_TRACKS), auto_setup=False
    )
    if ws.upstream.commit != KARTSIM_COMMIT:
        raise ValueError("unexpected simulator")
    base, saved = ppo.load(init)
    if base.actor[0].out_features != 256:
        raise ValueError("expected the 256-wide parent")
    stats = {k: float(saved["state"][k]) for k in ("ret_var", "ret_count")}
    results = {
        "pin": KARTSIM_COMMIT,
        "seed": seed,
        "parent_sha256": file_sha256(init),
        "rounds": rounds,
        "initial": score(ws, init),
        "arms": {},
    }
    for name, (width, lr, decay) in ARMS.items():
        torch.manual_seed(seed)
        policy = widen(base, width)
        path = out / f"initial-{width}.pt"
        if not path.exists():
            torch.save({"policy": policy.state_dict(), "state": stats}, path)
        args = ppo.Args(
            track=benchmark.HOME_TRACK,
            extra_tracks=EXPANDED,
            init=path,
            out=out / name,
            engine="native",
            chain="race",
            num_workers=8,
            envs_per_worker=8,
            rollout=128,
            hidden=width,
            threads=threads,
            lr=lr,
            seed=seed,
            rounds=rounds,
            eval_every=8,
            max_kl=0.0,
        )
        summary = ppo.train(args, transfer_controls=True, adamw_decay=decay)
        final = args.out / "last.pt"
        if summary["decisions"] != 8192 * rounds or set(summary["decisions_by_track"].values()) != {
            1024 * rounds
        }:
            raise RuntimeError("budget mismatch")
        results["arms"][name] = {
            "width": width,
            "lr": lr,
            "adamw_decay": decay,
            "parameters": sum(p.numel() for p in policy.parameters()),
            "decisions": summary["decisions"],
            "initial_sha256": file_sha256(path),
            "final_sha256": file_sha256(final),
            "evaluation": score(ws, final),
        }
        (out / "summary.json").write_text(json.dumps(results, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    tyro.cli(study)
