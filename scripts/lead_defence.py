"""Compare clean lead retention against a closing opponent at a shared cut."""

from __future__ import annotations

import hashlib
from itertools import product
from pathlib import Path

import torch
import tyro
from calibrate_passes import delayed, exported
from challenge_train import BASE, SEEDS, TRAINER
from ground_loss import RUNS
from independent_duels import PARENT
from novel_roads import freeze
from pass_feasibility import SLOTS, prepared_workspace
from pass_forks import HORIZON, RESET, TRACK, RecordedRace, checked, commands_for, solo
from peer_substitution import INPUTS, WEIGHTS, adapters
from road_vote import cpu_seconds

from kartsim_gym import KARTSIM_COMMIT, actions
from kartsim_gym.manifest import file_sha256
from kartsim_gym.pack_env import PackEnv

DELAYS = tuple(range(-31, 32, 4))
MODES = ("visible", "masked")
LAST = 512
LOOKBACK = 16
LIMIT = 240


def closing(frames):
    if len(frames) < LOOKBACK + 1:
        return False
    window = frames[-LOOKBACK - 1 :]
    return (
        5 <= window[-1].gap <= 20
        and window[-1].distance <= 22
        and window[0].gap - window[-1].gap >= 2
        and window[-1].contacts == window[0].contacts
        and all(f.moving and f.gap > 0 for f in window[1:])
    )


def scout(env, base, rival, slot, delay):
    race = RecordedRace(env, slot)
    obs, _ = race.reset(seed=RESET)
    for i in range(LAST):
        obs, *_ = race.step(delayed(obs, base, rival, slot, delay, i))
        if not obs["active"].all():
            return race, "retired"
        if i + 1 >= abs(delay) + LOOKBACK and closing(race.frames):
            return race, "trigger"
    return race, "miss"


def score(cut, frames):
    if len(frames) != HORIZON:
        raise ValueError("short lead window")
    contacts = frames[-1].contacts - cut.contacts
    moving = all(f.moving for f in frames)
    held = all(f.gap > 0 for f in frames) and all(f.gap >= 5 for f in frames[-LOOKBACK:])
    return {
        "held": held,
        "interrupted": not moving,
        "contacts": contacts,
        "clean": held and moving and contacts == 0,
        "end_gap": frames[-1].gap,
    }


def branch(source, model, rival, mode):
    race = RecordedRace(source.env, source.slot)
    obs, _ = race.reset(seed=RESET)
    for cmd in source.commands:
        obs, *_ = race.step(cmd.copy())
    if race.packets != source.packets:
        raise ValueError("different lead history")
    cut = len(source.commands)
    for _ in range(HORIZON):
        obs, *_ = race.step(commands_for(obs, model, rival, source.slot, mode))
        if not obs["active"].all():
            raise ValueError("unexpected early retirement during defence")
    result = score(race.frames[cut], race.frames[cut + 1 :])
    result["packet_sha256"] = hashlib.sha256(b"".join(race.packets)).hexdigest()
    result["commands"] = actions.encode(race.commands[cut:]).tolist()
    return result


def summarize(histories, rows):
    if [(h["slot"], h["delay"]) for h in histories] != list(product(SLOTS, DELAYS)):
        raise ValueError("incomplete start grid")
    expected = [
        (h["slot"], h["delay"], s) for h in histories if h["status"] == "trigger" for s in SEEDS
    ]
    if [(r["slot"], r["delay"], r["seed"]) for r in rows] != expected:
        raise ValueError("missing lead pair")
    totals = []
    for slot in SLOTS:
        cases = [r for r in rows if r["slot"] == slot]
        result: dict = {"slot": slot, "pairs": len(cases)}
        for mode in MODES:
            result[mode] = {
                k: sum(r[mode][k] for r in cases)
                for k in ("held", "clean", "interrupted", "contacts")
            }
        v, m = (result[k] for k in MODES)
        result["pass"] = v["clean"] > m["clean"] and v["contacts"] <= m["contacts"]
        totals.append(result)
    return {"slots": totals, "pass": all(r["pass"] for r in totals)}


def closest_faster(actors):
    if actors["eight-142"]["sha256"] != BASE or actors["single-141"]["sha256"] != TRAINER:
        raise ValueError("unexpected Home controls")
    target = actors["eight-142"]["home_ms"]
    candidates = [
        (target - x["home_ms"], name)
        for name, x in actors.items()
        if x["sha256"] not in (BASE, TRAINER) and 0 < x["home_ms"] < target
    ]
    if not candidates:
        raise ValueError("no eligible faster rival")
    return min(candidates)[1]


@torch.inference_mode()
def run(out: Path, expert: bool = False, pace_matched: bool = False):
    torch.set_num_threads(1)
    out = out.resolve()
    if out.parent != RUNS or not out.name.startswith("lead-defence"):
        raise ValueError("use a fresh lead-defence directory")
    ws = prepared_workspace()
    base = exported(INPUTS / "focal.pt", BASE)
    if expert and pace_matched:
        raise ValueError("choose one rival")
    selection = {}
    if pace_matched:
        from pace_grid import inputs

        actors, paths = inputs(RUNS, file_sha256(ws.track_file(TRACK)))
        name = closest_faster(actors)
        selection = {"solo": actors, "selected": name}
        rival_hash = actors[name]["sha256"]
        rival = exported(paths[name], rival_hash)
    elif expert:
        rival_hash = PARENT
        rival = solo(checked(RUNS / "r2-state-a-send/init.pt", PARENT)).as_policy(True)
    else:
        rival_hash = TRAINER
        rival = exported(INPUTS / "trainer.pt", TRAINER)
    out.mkdir(exist_ok=False)
    plan = freeze(
        out / "plan.json",
        {
            "pin": KARTSIM_COMMIT,
            "track": TRACK,
            "hash": file_sha256(ws.track_file(TRACK)),
            "base": BASE,
            "rival": rival_hash,
            **selection,
            "weights": WEIGHTS,
            "reset": RESET,
            "slots": SLOTS,
            "delays": DELAYS,
            "seeds": SEEDS,
            "search": LAST,
            "horizon": HORIZON,
            "cpu_limit": LIMIT,
            "script": file_sha256(Path(__file__)),
            "rule": "First 5-20 m lead within 22 m after 16 moving contact-free decisions ahead, closing by >=2 m. Stay ahead for 96, lead by >=5 m on last 16, no interruption or contact. More clean holds without extra total contact ticks in each slot.",
        },
    )
    histories = []
    rows = []
    with PackEnv(track=TRACK, racers=2, workspace=ws) as env:
        obs, _ = env.reset(seed=RESET)
        models = adapters(obs["peers"].shape[1:])
        for slot, delay in product(SLOTS, DELAYS):
            if cpu_seconds() > LIMIT - 15:
                raise RuntimeError("CPU limit")
            source, status = scout(env, base, rival, slot, delay)
            histories.append(
                {
                    "slot": slot,
                    "delay": delay,
                    "status": status,
                    "steps": len(source.commands),
                    "commands": actions.encode(source.commands).tolist(),
                    "prefix": hashlib.sha256(b"".join(source.packets)).hexdigest(),
                }
            )
            if status != "trigger":
                continue
            for seed in SEEDS:
                row: dict = {"slot": slot, "delay": delay, "seed": seed}
                for mode in MODES:
                    row[mode] = branch(source, models[seed], rival, mode)
                    if branch(source, models[seed], rival, mode) != row[mode]:
                        raise ValueError("different defence replay")
                rows.append(row)
    scores = summarize(histories, rows)
    if cpu_seconds() >= LIMIT:
        raise RuntimeError("CPU limit")
    digest = freeze(
        out / "summary.json",
        {
            "plan_sha256": plan,
            "histories": histories,
            "rows": rows,
            **scores,
            "cpu_s": cpu_seconds(),
        },
    )
    print(digest, scores)


if __name__ == "__main__":
    tyro.cli(run)
