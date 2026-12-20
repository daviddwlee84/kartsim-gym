"""Isolate the explicit teammate route gap in shared-gauge 2v2 racing."""

from __future__ import annotations

import hashlib
import json
from itertools import product
from pathlib import Path

import torch
import tyro
from ground_loss import RUNS
from independent_duels import PARENT
from novel_roads import freeze
from pass_feasibility import prepared_workspace
from pass_forks import checked, packet, solo
from road_vote import cpu_seconds
from team_learning import GRIDS, context, standings
from team_transfer import SEEDS, TRACK, load_adapter

from kartsim_gym import KARTSIM_COMMIT, actions
from kartsim_gym.manifest import file_sha256
from kartsim_gym.pack_env import MAX_PEERS, TeamRaceEnv

MODES = ("truth", "zero")
LIMIT = 300


def radio(obs, info, team, mode):
    own = context(obs, info, team, True)
    if mode == "zero":
        own["peers"][:, MAX_PEERS, 0] = 0
    elif mode != "truth":
        raise ValueError("unknown radio control")
    return own


def race(env, team, model=None, rival=None, mode=None, tape=None):
    obs, info = env.reset(seed=999)
    digest = hashlib.sha256(packet(obs, info))
    commands = []
    while obs["active"].any():
        if tape is not None:
            if len(commands) >= len(tape):
                raise ValueError("short tape")
            cmd = actions.decode_many(tape[len(commands)])
        else:
            if rival is None or model is None:
                raise ValueError("missing live controllers")
            cmd = rival(obs["state"]).copy()
            if obs["active"][list(team)].any():
                cmd[list(team)] = model.greedy(radio(obs, info, team, mode))
            cmd[~obs["active"]] = 0
        if cmd[~obs["active"]].any():
            raise ValueError("retired command")
        commands.append(actions.encode(cmd).tolist())
        obs, _, _, _, info = env.step(cmd)
        digest.update(packet(obs, info))
    if tape is not None and tape != commands:
        raise ValueError("unused commands")
    scores = standings(info, team)
    scores.update(
        {
            k: info[k].tolist()
            for k in ("kart_impacts", "blue_uses", "team_fills", "outcome", "rescues")
        }
    )
    return {"scores": scores, "packet_sha256": digest.hexdigest(), "commands": commands}


def check_history(scores, reference):
    for k in ("points", "finish_ms", "contacts", "kart_impacts", "team_fills", "blue_uses"):
        if scores[k] != reference[k]:
            raise ValueError(f"truthful R4 control mismatch: {k}")


def totals(rows):
    if [(r["seed"], tuple(r["team"]), r["mode"]) for r in rows] != list(
        product(SEEDS, GRIDS, MODES)
    ):
        raise ValueError("incomplete team grid")
    result = []
    for grid in GRIDS:
        stats = {}
        for mode in MODES:
            races = [r["scores"] for r in rows if tuple(r["team"]) == grid and r["mode"] == mode]
            sides = [grid, tuple(i for i in range(4) if i not in grid)]
            strict = [
                sum(
                    x["outcome"][i] == "finished" and x["rescues"][i] == 0
                    for x in races
                    for i in side
                )
                for side in sides
            ]
            stats[mode] = {
                "points": sum(x["points"][0] for x in races),
                "strict": strict,
                "contacts": sum(x["contacts"] for x in races),
                "blue": sum(x["blue_uses"][i] for x in races for i in grid),
                "dnf": sum(t != "finished" for x in races for t in x["outcome"]),
            }
        a, b = (stats[m] for m in MODES)
        passed = (
            a["points"] > b["points"]
            and a["contacts"] <= b["contacts"]
            and all(v >= z for v, z in zip(a["strict"], b["strict"], strict=True))
            and a["dnf"] <= b["dnf"]
        )
        result.append({"grid": grid, **stats, "pass": passed})
    return {"grids": result, "pass": all(r["pass"] for r in result)}


@torch.inference_mode()
def run(out: Path):
    torch.set_num_threads(1)
    out = out.resolve()
    if out.parent != RUNS or not out.name.startswith("team-gap-control"):
        raise ValueError("use a fresh team-gap-control folder")
    ws = prepared_workspace()
    base = solo(checked(RUNS / "r2-state-a-send/init.pt", PARENT))
    rival = base.as_policy(True)
    models, weights, original, archives = {}, {}, {}, {}
    for seed in SEEDS:
        root = RUNS / f"team-gauge-r4-{seed}"
        models[seed], weights[seed] = load_adapter(base, PARENT, root, seed)
        archives[seed] = file_sha256(root / "summary.json")
        original[seed] = json.loads((root / "summary.json").read_bytes())["evaluation"]["radio"]
    out.mkdir(exist_ok=False)
    plan = freeze(
        out / "plan.json",
        {
            "pin": KARTSIM_COMMIT,
            "track": TRACK,
            "track_hash": file_sha256(ws.track_file(TRACK)),
            "parent_and_rivals": PARENT,
            "weights": weights,
            "controls": archives,
            "seeds": SEEDS,
            "grids": GRIDS,
            "modes": MODES,
            "reset": 999,
            "shared_gauge": True,
            "cpu_limit": LIMIT,
            "gate": "Both teammates see either true route gap or numeric zero with mask intact. Require more team points in each grid, no more contact ticks, no fewer strict finishes on either side and no extra DNFs.",
        },
    )
    rows = []

    def world():
        return TeamRaceEnv(track=TRACK, shared_gauge=True, workspace=ws)

    with world() as env:
        for seed, grid, mode in product(SEEDS, GRIDS, MODES):
            data = race(env, grid, models[seed], rival, mode)
            if mode == "truth":
                check_history(data["scores"], original[seed][GRIDS.index(grid)])
            name = f"{seed}-{grid[0]}-{mode}.json"
            sha = freeze(out / name, data)
            rows.append(
                {
                    "seed": seed,
                    "team": grid,
                    "mode": mode,
                    "file": name,
                    "sha256": sha,
                    "scores": data["scores"],
                }
            )
    recorded = cpu_seconds()
    with world() as env:
        for row in rows:
            if cpu_seconds() > LIMIT - 10:
                raise RuntimeError("CPU allowance exhausted")
            data = json.loads(checked(out / row["file"], row["sha256"]).read_bytes())
            if race(env, row["team"], tape=data["commands"]) != data:
                raise ValueError("team replay drift")
    results = totals(rows)
    if cpu_seconds() >= LIMIT:
        raise RuntimeError("CPU allowance exhausted")
    print(
        freeze(
            out / "summary.json",
            {
                "plan_sha256": plan,
                "rows": rows,
                **results,
                "recording_cpu_s": recorded,
                "cpu_s": cpu_seconds(),
            },
        ),
        results,
    )


if __name__ == "__main__":
    tyro.cli(run)
