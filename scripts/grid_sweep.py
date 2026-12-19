"""Frozen driver, different grid sizes; pack clocks and official solo clocks stay separate."""

from __future__ import annotations

import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
import tyro
from pack_eval import load_adapter

from kartsim_gym import KARTSIM_COMMIT, evaluate, runtime
from kartsim_gym.baselines import ppo
from kartsim_gym.manifest import file_sha256
from kartsim_gym.pack_env import MAX_PEERS, PEER_DIM, PackEnv
from kartsim_gym.protocol import OBS_DIM

TRACK = "village_R01"


def solo_input(state):
    """Supply a real KRL1 state and no synthetic opponents to the frozen adapter."""
    n = len(state)
    return {
        "state": state,
        "peers": np.zeros((n, MAX_PEERS, PEER_DIM), dtype=np.float32),
        "mask": np.zeros((n, MAX_PEERS), dtype=bool),
        "active": np.ones(n, dtype=bool),
    }


def audit(obs, terminated, truncated):
    """A timeout retains the final observation; a retired opponent must disappear."""
    n = len(terminated)
    active = obs["active"]
    if not np.array_equal(active, ~(terminated | truncated)):
        raise ValueError("inconsistent slot retirement")
    mask, peers = obs["mask"], obs["peers"]
    count = max(0, int((~terminated).sum()) - 1)
    expected = (~terminated[:, None]) & (np.arange(MAX_PEERS) < count)
    if mask.dtype != np.bool_ or not np.array_equal(mask, expected):
        raise ValueError("incorrect peer mask")
    if peers.shape != (n, MAX_PEERS, PEER_DIM) or obs["state"].shape != (n, OBS_DIM):
        raise ValueError("inconsistent feature width")
    if not (np.isfinite(peers).all() and np.isfinite(obs["state"]).all()):
        raise ValueError("non-finite observation")
    if peers[~mask].any():
        raise ValueError("missing peer not zero padded")
    return int(mask.sum()), int((~mask).sum())


def controller(model, mode):
    parent = model.base.as_policy(True)

    def act(obs):
        if mode == "parent" or (mode == "fallback" and not obs["mask"].any()):
            commands = parent(obs["state"]).copy()
            commands[~obs["active"]] = 0
            return commands
        return model.greedy(obs)

    return act


def grid(env, act):
    obs, info = env.reset(seed=evaluate.EVAL_SEED)
    n = len(obs["active"])
    retired = np.zeros(n, dtype=bool)
    valid, padding = audit(obs, retired, retired)
    history = sha256()
    steps = np.zeros(n, dtype=int)
    while obs["active"].any():
        live = obs["active"]
        commands = act(obs)
        if commands[~live].any():
            raise ValueError("action after retirement")
        steps += live
        history.update(commands.astype(np.uint8).tobytes())
        obs, rewards, term, trunc, info = env.step(commands)
        if (retired & ~term).any() or rewards[retired].any():
            raise ValueError("retired slot reappeared or earned reward")
        retired = term.copy()
        seen, padded = audit(obs, term, trunc)
        valid += seen
        padding += padded
    return {
        "decisions": info["decision_id"],
        "active_steps_by_slot": steps.tolist(),
        "actions_sha256": history.hexdigest(),
        "valid_rows": valid,
        "padded_rows": padding,
        "outcomes": info["outcome"].tolist(),
        "finish_ms": [
            int(ms) if ok else None
            for ok, ms in zip(info["finished"], info["race_ms"], strict=True)
        ],
        "contacts": int(info["contacts"]),
        "rescues": info["rescues"].tolist(),
    }


def official(ws, act):
    trial = evaluate.race(lambda state: act(solo_input(state)), ws, TRACK, engine="js")
    return {
        "seconds": trial.seconds,
        "outcome": trial.outcome,
        "decisions": trial.decisions,
        "flat_actions_sha256": sha256(bytes(trial.actions)).hexdigest(),
    }


def sweep(init: Path, checkpoint: Path, out: Path):
    """Audit all 1-8 grids on the home layout with local trusted PPO checkpoints."""
    torch.set_num_threads(1)
    ws = runtime.workspace((TRACK,), auto_setup=False, allow_node_download=False)
    if ws.upstream.commit != KARTSIM_COMMIT:
        raise ValueError("checkout differs from pin")
    base = ppo.load(init)[0].eval()
    digest = file_sha256(init)
    model = load_adapter(checkpoint, base, digest, (MAX_PEERS, PEER_DIM))
    if model.blind:
        raise ValueError("expected a peer-aware adapter")
    out.mkdir(parents=True, exist_ok=False)
    modes = ("adapter", "parent", "fallback")
    drivers = {mode: controller(model, mode) for mode in modes}
    rows = []
    for racers in range(1, MAX_PEERS + 2):
        with PackEnv(track=TRACK, racers=racers, workspace=ws) as env:
            for mode in modes if racers == 1 else modes[:2]:
                result = grid(env, drivers[mode])
                if mode == "fallback" and result != rows[-1]["result"]:
                    raise RuntimeError("fallback did not reproduce the solo pack parent")
                rows.append({"racers": racers, "mode": mode, "result": result})
                print(racers, mode, result["finish_ms"], flush=True)
    solo = {mode: official(ws, act) for mode, act in drivers.items()}
    if solo["parent"] != solo["fallback"]:
        raise RuntimeError("official fallback did not reproduce the parent")
    report = {
        "schema": "grid-sweep-v1",
        "pin": KARTSIM_COMMIT,
        "parent_sha256": digest,
        "checkpoint_sha256": file_sha256(checkpoint),
        "track": TRACK,
        "track_sha256": file_sha256(ws.track_file(TRACK)),
        "js_pack": rows,
        "js_krl1": solo,
    }
    (out / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(solo, flush=True)


if __name__ == "__main__":
    tyro.cli(sweep)
