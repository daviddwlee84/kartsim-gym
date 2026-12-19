"""Fixed, offline 2v2 transfer panel: intervene on one driver's teammate flags only."""

from __future__ import annotations

import json
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import tyro
from pack_ppo import PackPolicy
from team_learning import GRIDS, context, standings

from kartsim_gym import KARTSIM_COMMIT
from kartsim_gym.baselines import ppo
from kartsim_gym.manifest import file_sha256
from kartsim_gym.pack_env import MAX_PEERS, PEER_DIM, TeamRaceEnv

SEEDS = (11, 21, 31)
RIVALS = ("single", "eight")
PARTNERS = ("shared", "expert")
TRACK = "village_R01"


def load_adapter(base, parent_sha, directory, seed):
    meta = json.loads((directory / "summary.json").read_text())
    path = directory / "radio.pt"
    digest = file_sha256(path)
    if (
        meta["schema"] != "team-gauge-learning-v1"
        or not meta["shared_gauge"]
        or meta["pin"] != KARTSIM_COMMIT
        or meta["track"] != TRACK
        or meta["seed"] != seed
        or meta["rounds"] != 32
        or meta["parent_sha256"] != parent_sha
        or meta["training"]["radio"]["adapter_sha256"] != digest
    ):
        raise ValueError(f"incompatible shared-gauge adapter: {directory}")
    model = PackPolicy(base, (MAX_PEERS + 3, PEER_DIM))
    model.adapter.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.requires_grad_(False).eval(), digest


def mask_focal(own):
    """Edit the private context, not the environment. Leave presence and partner intact."""
    own["teammates"][0] = False
    own["peers"][0, MAX_PEERS + 1, :MAX_PEERS] = 0


@torch.inference_mode()
def race(env, model, rival, partner, team, masked):
    focal, mate = team
    obs, info = env.reset(seed=999)
    changes = exposures = 0
    while obs["active"].any():
        commands = rival(obs["state"]).copy()
        if obs["active"][focal] or (partner is None and obs["active"][mate]):
            own = context(obs, info, team, True)
            if masked:
                mask_focal(own)
            picks = model.greedy(own)
            commands[list(team)] = picks
            if not masked and own["active"][0] and own["teammates"][0].any():
                # Same state, same batch shape, before stepping. Do not count logits,
                # inactive commands, the partner or divergence between trajectories.
                mask_focal(own)
                exposures += 1
                changes += int(np.any(picks[0] != model.greedy(own)[0]))
        if partner is not None and obs["active"][mate]:
            commands[mate] = partner(obs["state"][mate : mate + 1])[0]
        commands[~obs["active"]] = 0
        obs, _, _, _, info = env.step(commands)

    result = standings(info, team)
    sides = (team, tuple(i for i in range(4) if i not in team))
    result["outcome"] = info["outcome"].tolist()
    result["dnf"] = [sum(result["finish_ms"][i] is None for i in side) for side in sides]
    if not masked:
        result.update(changes=changes, exposures=exposures)
    return result


def paired(rows):
    """Normal minus masked. No changes of opponent, partner, seed or grid within a pair."""
    deltas = [r["normal"]["points"][0] - r["masked"]["points"][0] for r in rows]
    return {
        "pairs": len(rows),
        "better_equal_worse": [
            sum(d > 0 for d in deltas),
            deltas.count(0),
            sum(d < 0 for d in deltas),
        ],
        "delta_points": sum(deltas),
        "delta_contacts": sum(r["normal"]["contacts"] - r["masked"]["contacts"] for r in rows),
        "changes": sum(r["normal"]["changes"] for r in rows),
        "exposures": sum(r["normal"]["exposures"] for r in rows),
    }


def summarize(rows):
    clean = [r for r in rows if not any(r["normal"]["dnf"] + r["masked"]["dnf"])]
    summary = {"all": paired(rows), "all_finished": paired(clean)}
    for arm in ("normal", "masked"):
        races = [r[arm] for r in rows]
        summary[arm] = {
            "points": [sum(r["points"][i] for r in races) for i in range(2)],
            "dnf": [sum(r["dnf"][i] for r in races) for i in range(2)],
            "contacts": sum(r["contacts"] for r in races),
            "clean_mean_ms": [
                sum(
                    ms
                    for r in clean
                    for i, ms in enumerate(r[arm]["finish_ms"])
                    if (i in r["team"]) == candidate
                )
                / (2 * len(clean))
                if clean
                else None
                for candidate in (True, False)
            ],
        }
    return summary


def run(
    init: Path,
    out: Path = Path("runs/team-transfer"),
):
    """Evaluate the three final R4 radio adapters with trusted local checkpoints only."""
    start = perf_counter()
    torch.set_num_threads(1)
    parent_sha = file_sha256(init)
    base = ppo.load(init)[0].requires_grad_(False).eval()
    adapters = {}
    hashes = {"expert": parent_sha}
    for seed in SEEDS:
        directory = Path(f"runs/team-gauge-r4-{seed}")
        adapters[seed], hashes[f"radio-{seed}"] = load_adapter(base, parent_sha, directory, seed)
    rivals = {}
    for name in RIVALS:
        path = Path(f"runs/r2-clean/{name}.pt")
        hashes[name] = file_sha256(path)
        rivals[name] = ppo.load(path)[0].requires_grad_(False).eval()
    a, b = rivals.values()
    if all(
        torch.equal(x, y) for x, y in zip(a.actor.parameters(), b.actor.parameters(), strict=True)
    ):
        raise ValueError("identical rival actors")
    if len(set(hashes.values())) != len(hashes):
        raise ValueError("duplicate checkpoint")

    out.mkdir(parents=True, exist_ok=False)
    rows = []
    with TeamRaceEnv(track=TRACK) as env:
        for partner, seed, name, team in product(PARTNERS, SEEDS, RIVALS, GRIDS):
            rival = rivals[name].as_policy(True)
            mate = base.as_policy(True) if partner == "expert" else None
            row = {"partner": partner, "seed": seed, "rival": name, "team": team}
            for arm in ("normal", "masked"):
                row[arm] = race(env, adapters[seed], rival, mate, team, arm == "masked")
            rows.append(row)
            print(
                partner,
                seed,
                name,
                team,
                row["normal"]["points"],
                row["masked"]["points"],
                flush=True,
            )
    summary = {p: summarize([r for r in rows if r["partner"] == p]) for p in PARTNERS}
    report = {
        "schema": "team-transfer-v1",
        "pin": KARTSIM_COMMIT,
        "track": TRACK,
        "sha256": hashes,
        "seconds": perf_counter() - start,
        "summary": summary,
        "rows": rows,
    }
    (out / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    tyro.cli(run)
