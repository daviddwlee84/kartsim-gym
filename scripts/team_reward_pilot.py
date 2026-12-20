"""Isolate team point deltas in short, matched shared-gauge PPO runs."""

from __future__ import annotations

import hashlib
import json
import math
from itertools import product
from pathlib import Path

import torch
import tyro
from ground_loss import RUNS
from independent_duels import PARENT
from novel_roads import freeze
from pass_feasibility import prepared_workspace
from pass_forks import checked, packet
from road_vote import cpu_seconds
from team_gap_control import check_history, race
from team_learning import EPOCHS, GRIDS, LR, ROLLOUT, train
from team_transfer import SEEDS, TRACK

from kartsim_gym import KARTSIM_COMMIT, actions
from kartsim_gym.baselines import ppo
from kartsim_gym.manifest import file_sha256
from kartsim_gym.pack_env import TeamRaceEnv

ROUNDS = 32
LIMIT = 360
ARMS = ("progress", "points")
REFERENCE = "100330bc6ff71dc1ca786bc84ce157fd9b8f5bec42e592f4268f25d92a8be6dd"


class Events:
    def __init__(self):
        self.steps = 0
        self.prefix = hashlib.sha256()
        self.events = []
        self.grids = []

    def __call__(self, team, cmd, obs, info, old, new, active):
        self.steps += 1
        if not self.grids or self.grids[-1] != team:
            self.grids.append(team)
        if not self.events:
            self.prefix.update(actions.encode(cmd).tobytes())
            self.prefix.update(packet(obs, info))
        if new != old:
            self.events.append(
                {"step": self.steps, "delta": new - old, "active": int(active.sum())}
            )

    def result(self):
        if self.steps != ROUNDS * ROLLOUT:
            raise ValueError("wrong decision budget")
        return {
            "steps": self.steps,
            "events": self.events,
            "prefix": self.prefix.hexdigest(),
            "grids": self.grids,
        }


def matched(a, b):
    for log in (a, b):
        if not log["events"]:
            return False
        if any(e["delta"] <= 0 or e["active"] not in (1, 2) for e in log["events"]):
            raise ValueError("invalid team rank credit")
    if a["events"][0] != b["events"][0] or a["prefix"] != b["prefix"] or a["grids"] != b["grids"]:
        raise ValueError("rank prefix or grid mismatch")
    return True


def decision(rows):
    if [(r["seed"], tuple(r["team"]), r["arm"]) for r in rows] != list(product(SEEDS, GRIDS, ARMS)):
        raise ValueError("missing team start")
    result = []
    for team in GRIDS:
        arms = {}
        for arm in ARMS:
            races = [r["scores"] for r in rows if r["arm"] == arm and tuple(r["team"]) == team]
            arms[arm] = {
                "points": sum(x["points"][0] for x in races),
                "contacts": sum(x["contacts"] for x in races),
                "strict": [
                    sum(
                        x["outcome"][i] == "finished" and x["rescues"][i] == 0
                        for x in races
                        for i in range(4)
                        if (i in team) == own
                    )
                    for own in (True, False)
                ],
                "dnf": sum(t != "finished" for x in races for t in x["outcome"]),
            }
        a, b = (arms[m] for m in ARMS)
        passed = (
            b["points"] > a["points"]
            and b["contacts"] <= a["contacts"]
            and b["dnf"] <= a["dnf"]
            and all(y >= x for x, y in zip(a["strict"], b["strict"], strict=True))
        )
        result.append({"team": team, **arms, "pass": passed})
    return {"grids": result, "pass": all(g["pass"] for g in result)}


def run(out: Path):
    torch.set_num_threads(1)
    out = out.resolve()
    if out.parent != RUNS or not out.name.startswith("team-reward-pilot"):
        raise ValueError("use a fresh team-reward-pilot directory")
    ws = prepared_workspace()
    base, saved = ppo.load(checked(RUNS / "r2-state-a-send/init.pt", PARENT))
    scale = math.sqrt(float(saved.get("state", {}).get("ret_var", 1)))
    base.requires_grad_(False).eval()
    rival = base.as_policy(True)
    root = RUNS / "team-gap-control-r43"
    original = json.loads(checked(root / "summary.json", REFERENCE).read_bytes())
    source = json.loads(checked(root / "plan.json", original["plan_sha256"]).read_bytes())
    if (
        source["pin"] != KARTSIM_COMMIT
        or source["track_hash"] != file_sha256(ws.track_file(TRACK))
        or source["parent_and_rivals"] != PARENT
    ):
        raise ValueError("different controls")
    controls = {
        (r["seed"], tuple(r["team"])): r["scores"] for r in original["rows"] if r["mode"] == "truth"
    }
    out.mkdir(exist_ok=False)
    plan = freeze(
        out / "plan.json",
        {
            "pin": KARTSIM_COMMIT,
            "reference": REFERENCE,
            "arms": ARMS,
            "seeds": SEEDS,
            "scale": scale,
            "rounds": ROUNDS,
            "rollout": ROLLOUT,
            "epochs": EPOCHS,
            "lr": LR,
            "grids": GRIDS,
            "cpu_limit": LIMIT,
            "gate": "Require paired exposure to rank credit and more points on both grids without losing strict coverage on either side, increasing DNFs or adding contacts.",
        },
    )
    models = {}
    training = {}

    def world():
        return TeamRaceEnv(track=TRACK, shared_gauge=True, workspace=ws)

    with world() as env:
        for seed in SEEDS:
            pair = {}
            for arm in ARMS:
                name = f"{arm}-{seed}"
                observer = Events()
                model, log = train(
                    env,
                    base,
                    rival,
                    True,
                    ROUNDS,
                    scale,
                    seed,
                    out / f"{name}.pt",
                    rank_credit=arm == "points",
                    observer=observer,
                )
                models[name] = model
                pair[arm] = {
                    **observer.result(),
                    "active_samples": log["active_samples"],
                    "updates": log["updates"],
                    "sha256": log["adapter_sha256"],
                }
                if arm == "points":
                    path = checked(
                        RUNS / f"team-gauge-r4-{seed}/radio.pt", source["weights"][str(seed)]
                    )
                    state = torch.load(path, map_location="cpu", weights_only=True)
                    if any(
                        not torch.equal(value, state[key])
                        for key, value in model.adapter.state_dict().items()
                    ):
                        raise ValueError("R4 rank actor mismatch")
            training[seed] = {"matched": matched(pair["progress"], pair["points"]), **pair}
    train_hash = freeze(out / "training.json", training)
    if not all(x["matched"] for x in training.values()):
        raise ValueError("training did not reach rank credit")
    rows = []
    with torch.inference_mode(), world() as env:
        for seed, team, arm in product(SEEDS, GRIDS, ARMS):
            if cpu_seconds() >= LIMIT - 20:
                raise RuntimeError("CPU limit")
            data = race(env, team, models[f"{arm}-{seed}"], rival, "truth")
            if arm == "points":
                check_history(data["scores"], controls[seed, team])
            name = f"{seed}-{team[0]}-{arm}.json"
            sha = freeze(out / name, data)
            rows.append(
                {
                    "seed": seed,
                    "team": team,
                    "arm": arm,
                    "file": name,
                    "sha256": sha,
                    "scores": data["scores"],
                }
            )
    with world() as env:
        for row in rows:
            if cpu_seconds() >= LIMIT - 12:
                raise RuntimeError("CPU limit")
            data = json.loads(checked(out / row["file"], row["sha256"]).read_bytes())
            if race(env, row["team"], tape=data["commands"]) != data:
                raise ValueError("replay drift")
    scores = decision(rows)
    if cpu_seconds() >= LIMIT:
        raise RuntimeError("CPU limit")
    print(
        freeze(
            out / "summary.json",
            {
                "plan_sha256": plan,
                "training_sha256": train_hash,
                "rows": rows,
                **scores,
                "cpu_s": cpu_seconds(),
            },
        ),
        scores,
    )


if __name__ == "__main__":
    tyro.cli(run)
