"""Transfer both frozen R46 arms to the original shared-partner rival panel."""

from __future__ import annotations

import json
from itertools import product
from pathlib import Path

import torch
import tyro
from ground_loss import RUNS
from independent_duels import PARENT
from novel_roads import freeze
from pack_ppo import PackPolicy
from pass_feasibility import prepared_workspace
from pass_forks import checked
from road_vote import cpu_seconds
from team_gap_control import race
from team_learning import GRIDS
from team_reward_pilot import ARMS, REFERENCE, decision, matched
from team_transfer import RIVALS, SEEDS, TRACK

from kartsim_gym import KARTSIM_COMMIT
from kartsim_gym.baselines import ppo
from kartsim_gym.manifest import file_sha256
from kartsim_gym.pack_env import MAX_PEERS, PEER_DIM, TeamRaceEnv

PILOT = "c8fd70a5f45cc2895a4542d82ea22bb27f2ddd9f2ea9448919f19af6551b39a2"
TRANSFER = "d55bba540670b6f00cd0776eec20fdaafd0ca8fbe10cadcc585e33504d9cb157"
LIMIT = 320


def read(path, sha):
    return json.loads(checked(path, sha).read_bytes())


def inputs(ws):
    root = RUNS / "team-reward-pilot-r46"
    pilot = read(root / "summary.json", PILOT)
    training = read(root / "training.json", pilot["training_sha256"])
    plan = read(root / "plan.json", pilot["plan_sha256"])
    historical = read(RUNS / "team-transfer/summary.json", TRANSFER)
    radio = RUNS / "team-gap-control-r43"
    prior = read(radio / "plan.json", read(radio / "summary.json", REFERENCE)["plan_sha256"])
    hashes = historical["sha256"]
    if (
        plan["reference"] != REFERENCE
        or plan["pin"] != KARTSIM_COMMIT
        or historical["pin"] != KARTSIM_COMMIT
        or historical["track"] != TRACK
        or historical["schema"] != "team-transfer-v1"
        or hashes["expert"] != PARENT
        or prior["track_hash"] != file_sha256(ws.track_file(TRACK))
        or len({hashes[k] for k in RIVALS} | {PARENT}) != 3
    ):
        raise ValueError("different opponent panel")
    base = (
        ppo.load(checked(RUNS / "r2-state-a-send/init.pt", PARENT))[0].requires_grad_(False).eval()
    )
    rivals = {
        r: ppo.load(checked(RUNS / f"r2-clean/{r}.pt", hashes[r]))[0]
        .requires_grad_(False)
        .eval()
        .as_policy(True)
        for r in RIVALS
    }
    models = {}
    for seed in SEEDS:
        pair = training[str(seed)]
        if (
            not pair["matched"]
            or not matched(pair["progress"], pair["points"])
            or hashes[f"radio-{seed}"] != prior["weights"][str(seed)]
        ):
            raise ValueError("unmatched training controls")
        for arm in ARMS:
            key = f"{arm}-{seed}"
            path = checked(root / f"{key}.pt", pair[arm]["sha256"])
            model = PackPolicy(base, (MAX_PEERS + 3, PEER_DIM))
            model.adapter.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
            if arm == "points":
                ref = checked(RUNS / f"team-gauge-r4-{seed}/radio.pt", hashes[f"radio-{seed}"])
                state = torch.load(ref, map_location="cpu", weights_only=True)
                if any(not torch.equal(v, state[k]) for k, v in model.adapter.state_dict().items()):
                    raise ValueError("historical actor mismatch")
            models[key] = model.requires_grad_(False).eval()
    controls = {
        (r["rival"], r["seed"], tuple(r["team"])): r["normal"]
        for r in historical["rows"]
        if r["partner"] == "shared"
    }
    if set(controls) != set(product(RIVALS, SEEDS, GRIDS)):
        raise ValueError("incomplete historical grid")
    return models, rivals, controls


def check_control(scores, reference):
    for k in ("points", "finish_ms", "contacts", "outcome", "winner", "first_team_slots"):
        if scores[k] != reference[k]:
            raise ValueError(f"Points control mismatch: {k}")


def summarize(rows):
    if [r["rival"] for r in rows] != [r for r, _, _, _ in product(RIVALS, SEEDS, GRIDS, ARMS)]:
        raise ValueError("wrong rival inventory")
    scores = {r: decision([x for x in rows if x["rival"] == r]) for r in RIVALS}
    return {"opponents": scores, "pass": all(x["pass"] for x in scores.values())}


@torch.inference_mode()
def evaluate_panel(out, ws, models, rivals, *, limit, controls=None):
    """Score the frozen panel and verify the tapes on a separate worker."""
    rows = []

    def world():
        return TeamRaceEnv(track=TRACK, shared_gauge=True, workspace=ws)

    with world() as env:
        for rival, seed, team, arm in product(RIVALS, SEEDS, GRIDS, ARMS):
            if cpu_seconds() >= limit - 20:
                raise RuntimeError("CPU limit")
            data = race(env, team, models[f"{arm}-{seed}"], rivals[rival], "truth")
            if controls is not None and arm == "points":
                check_control(data["scores"], controls[rival, seed, team])
            name = f"{rival}-{seed}-{team[0]}-{arm}.json"
            rows.append(
                {
                    "rival": rival,
                    "seed": seed,
                    "team": team,
                    "arm": arm,
                    "file": name,
                    "sha256": freeze(out / name, data),
                    "scores": data["scores"],
                }
            )
    with world() as env:
        for row in rows:
            if cpu_seconds() >= limit - 12:
                raise RuntimeError("CPU limit")
            data = read(out / row["file"], row["sha256"])
            if race(env, row["team"], tape=data["commands"]) != data:
                raise ValueError("replay mismatch")
    return rows


@torch.inference_mode()
def run(out: Path):
    torch.set_num_threads(1)
    out = out.resolve()
    if out.parent != RUNS or not out.name.startswith("team-reward-transfer"):
        raise ValueError("use a fresh team-reward-transfer directory")
    ws = prepared_workspace()
    models, rivals, controls = inputs(ws)
    out.mkdir(exist_ok=False)
    plan = freeze(
        out / "plan.json",
        {
            "pin": KARTSIM_COMMIT,
            "pilot": PILOT,
            "reference": TRANSFER,
            "seeds": SEEDS,
            "grids": GRIDS,
            "arms": ARMS,
            "rivals": RIVALS,
            "track": TRACK,
            "track_sha256": file_sha256(ws.track_file(TRACK)),
            "reset": 999,
            "shared_gauge": True,
            "cpu_limit": LIMIT,
            "gate": "Every rival and grid needs higher learner points without more contacts or DNFs or lower strict coverage on either team.",
        },
    )
    rows = evaluate_panel(out, ws, models, rivals, controls=controls, limit=LIMIT)
    result = summarize(rows)
    if cpu_seconds() >= LIMIT:
        raise RuntimeError("CPU limit")
    print(
        freeze(
            out / "summary.json",
            {"plan_sha256": plan, "rows": rows, **result, "cpu_s": cpu_seconds()},
        ),
        result,
    )


if __name__ == "__main__":
    tyro.cli(run)
