"""Counterfactual peer masking and matched grid swaps for a frozen pack adapter."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import tyro
from pack_ppo import PackPolicy
from race_duel import winner

from kartsim_gym import KARTSIM_COMMIT
from kartsim_gym.baselines import ppo
from kartsim_gym.manifest import file_sha256


def load_adapter(path, base, parent_hash, shape):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if (
        saved["schema"] != "pack-ppo-v1"
        or saved["pin"] != KARTSIM_COMMIT
        or saved["parent_sha256"] != parent_hash
        or tuple(saved["peer_shape"]) != tuple(shape)
    ):
        raise ValueError("incompatible pack checkpoint")
    model = PackPolicy(base, shape, blind=saved["blind"])
    for name, value in base.state_dict().items():
        if not torch.equal(value, saved["model"][f"base.{name}"]):
            raise ValueError("base weights differ from parent")
    model.load_state_dict(saved["model"], strict=True)
    return model.eval()


def lead_changes(gaps):
    """Count sustained reversals of route order, not intent or physical proximity."""
    lead = previous = held = gained = lost = 0
    for gap in gaps:
        side = 1 if gap >= 5 else -1 if gap <= -5 else 0
        held = held + 1 if side == previous else 1
        previous = side
        if not side or held < 16:
            continue
        if lead and side != lead:
            gained += int(side > 0)
            lost += int(side < 0)
        lead = side
    return {"gained": gained, "lost": lost}


@torch.no_grad()
def play(env, model, opponent, slot, mode):
    obs, info = env.reset(seed=999)
    other = 1 - slot
    changed = exposed = 0
    gaps = []
    while obs["active"].any():
        if obs["active"].all():
            gaps.append(float(info["route_m"][slot] - info["route_m"][other]))
        rival = opponent(obs["state"])
        commands = rival.copy()
        if obs["active"][slot]:
            ego = {k: v[slot : slot + 1] for k, v in obs.items()}
            if mode == "parent":
                commands[slot] = model.base.as_policy(True)(ego["state"])[0]
            else:
                masked = model.greedy({**ego, "mask": np.zeros_like(ego["mask"])})[0]
                full = model.greedy(ego)[0]
                if ego["mask"].any():
                    exposed += 1
                    changed += int(not np.array_equal(masked, full))
                commands[slot] = full if mode == "visible" else masked
        commands[~obs["active"]] = 0
        obs, _, _, _, info = env.step(commands)
    times = {
        name: int(info["race_ms"][i]) if info["finished"][i] else None
        for name, i in (("driver", slot), ("rival", other))
    }
    return {
        "mode": mode,
        "slot": slot,
        "ms": times,
        "winner": winner(times),
        "contacts": int(info["contacts"]),
        "driver_m": float(info["progress"][slot]),
        "visible_decisions": exposed,
        "mask_changes": changed,
        "order_changes": lead_changes(gaps),
        "draft_bursts": int(info["slipstream_bursts"][slot]),
    }


def evaluate(init: Path, checkpoint: Path, rival: Path, out: Path, track: str = "village_R01"):
    """Trusted local weights. Cross the same frozen rival with both starting slots."""
    from kartsim_gym.pack_env import PackEnv

    torch.set_num_threads(1)
    out.mkdir(parents=True, exist_ok=False)
    hashes = {
        key: file_sha256(p)
        for key, p in (("init", init), ("checkpoint", checkpoint), ("rival", rival))
    }
    base = ppo.load(init)[0].eval()
    opponent = ppo.load(rival)[0].eval().as_policy(True)
    rows = []
    with PackEnv(track=track, racers=2, collisions=True, slipstream=True) as env:
        obs, _ = env.reset(seed=999)
        model = load_adapter(checkpoint, base, hashes["init"], obs["peers"].shape[1:])
        for mode in ("parent", "masked", "visible"):
            for slot in (0, 1):
                row = play(env, model, opponent, slot, mode)
                rows.append(row)
                print(row, flush=True)
    report = {
        "schema": "pack-eval-v1",
        "pin": KARTSIM_COMMIT,
        "track": track,
        "sha256": hashes,
        "trained_blind": model.blind,
        "rows": rows,
    }
    (out / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    tyro.cli(evaluate)
