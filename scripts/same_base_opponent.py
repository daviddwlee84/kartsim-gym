"""Calibrate the first natural Home Expert approach against training-only Single 141."""

from __future__ import annotations

import json
import resource
import tempfile
import time
from hashlib import sha256
from itertools import product
from pathlib import Path

import torch
from calibrate_passes import delayed, exported
from challenge_train import TRAINER
from independent_duels import PARENT, TRACK
from novel_roads import freeze
from pass_demonstrations import DELAYS as DEMOS
from pass_feasibility import SLOTS, child_cpu, prepared_workspace
from pass_forks import HOLD, HORIZON, RESET, RecordedRace, branch, checked, score, solo
from pass_geometry import DELAYS as GEOMETRY
from pass_positive_control import Solo
from racecraft_probe import encounters
from same_base_passes import DELAYS as SAME_BASE

from kartsim_gym import KARTSIM_COMMIT, actions
from kartsim_gym.manifest import file_sha256
from kartsim_gym.pack_env import PackEnv

PROTOCOL = Path(__file__).resolve().parents[1] / "docs/research/same-base-opponent.md"
OUT = Path("runs/same-base-opponent")
BUDGET = 180


def registration():
    # Preserve the pre-run bytes, excluding later results and generated backlinks.
    text, marker, _ = PROTOCOL.read_bytes().partition(b"<!-- end of registered protocol -->")
    if (
        not marker
        or sha256(text).hexdigest()
        != "73b6e8ff9d6a98b0b80f0f33277fe91a5dff94d9812b39a285b01d08149f3003"
    ):
        raise ValueError("registered protocol changed")
    spec = json.loads(text.split(b"```json\n", 1)[1].split(b"```", 1)[0])
    delays = spec["delays"]
    if (
        delays != list(range(56, 71, 2))
        or set(delays).intersection(DEMOS + GEOMETRY + SAME_BASE)
        or spec["max_steps"] != 6000
    ):
        raise ValueError("changed or reused start grid")
    return {**spec, "protocol_sha256": sha256(text).hexdigest()}


def drive(env, expert, rival, slot, delay):
    race = RecordedRace(env, slot)
    obs, info = race.reset(seed=RESET)
    cut = None
    contacts = None
    while obs["active"].any():
        step = len(race.commands)
        if (
            cut is None
            and obs["active"].all()
            and step >= delay + HOLD - 1
            and next(encounters(race.frames[-HOLD:], -1), None) is not None
        ):
            cut = step
        obs, _, _, _, info = race.step(delayed(obs, expert, rival, slot, delay, step))
        # Match branch's endpoint, including the terminal packet on a short window.
        if (
            cut is not None
            and contacts is None
            and (not obs["active"].all() or step + 1 == cut + HORIZON)
        ):
            contacts = info["contacts"]
    history = {
        "slot": slot,
        "delay": delay,
        "steps": len(race.commands),
        "outcome": info["outcome"].tolist(),
        "cut": cut,
    }
    if cut is not None:
        history["prefix_sha256"] = sha256(b"".join(race.packets[: cut + 1])).hexdigest()
    return history, race, contacts


def validate(histories, delays):
    if [(h["slot"], h["delay"]) for h in histories] != list(product(SLOTS, delays)):
        raise ValueError("incomplete start grid")
    cases = [h for h in histories if h["cut"] is not None]
    if len({h["prefix_sha256"] for h in cases}) != len(cases) or any(
        not h["delay"] + HOLD - 1 <= h["cut"] < h["steps"] for h in cases
    ):
        raise ValueError("invalid or duplicated prefix")
    return cases


def verify(case, race, contacts, expert, rival):
    start = case["cut"] - HOLD + 1
    natural = score(race.frames, start, contacts)
    replay = branch(race, start, Solo(expert), rival, "visible")
    if replay != natural:
        raise RuntimeError("natural replay mismatch")
    return {"case": case, "natural": natural, "replay": replay}


def summarize(histories, delays, rows):
    cases = validate(histories, delays)
    if [r["case"] for r in rows] != cases:
        raise ValueError("unmatched replay panel")
    for row in rows:
        result = row["natural"]
        status, steps = result["status"], result["steps"]
        if (
            row["replay"] != result
            or status not in ("short", "interrupted", "scored")
            or not 0 <= steps <= HORIZON
            or (status == "short") != (steps < HORIZON)
            or result["contacts"] < 0
            or not isinstance(result["clean_pass"], bool)
            or (result["clean_pass"] and (status != "scored" or result["contacts"]))
        ):
            raise ValueError("invalid replay or score")
    coverage = []
    for slot in SLOTS:
        group = [r["natural"] for r in rows if r["case"]["slot"] == slot]
        coverage.append(
            {
                "slot": slot,
                "starts": len(delays),
                "no_setup": len(delays) - len(group),
                "replayed": len(group),
                "short": sum(r["status"] == "short" for r in group),
                "interrupted": sum(r["status"] == "interrupted" for r in group),
                "contact_ticks": sum(r["contacts"] for r in group),
                "clean": sum(r["clean_pass"] for r in group),
            }
        )
    return {"coverage": coverage, "pass": all(c["clean"] > 0 for c in coverage)}


@torch.inference_mode()
def run():
    # The JS worker inherits the per-process ceiling. Leave 20 s for launch and setup.
    soft, hard = resource.getrlimit(resource.RLIMIT_CPU)
    cap = min(x for x in (80, soft, hard) if x != resource.RLIM_INFINITY)
    resource.setrlimit(resource.RLIMIT_CPU, (cap, cap))
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    spec = registration()
    delays = spec["delays"]
    expert = solo(checked(Path("runs/r2-state-a-send/init.pt"), PARENT)).as_policy(True)
    rival = exported(Path("runs/r17-challenge-a-send/trainer.pt"), TRAINER)
    ws = prepared_workspace()
    OUT.mkdir(parents=True, exist_ok=False)
    tempfile.tempdir = str(OUT.resolve())
    plan = freeze(
        OUT / "plan.json",
        {
            **spec,
            "pin": KARTSIM_COMMIT,
            "track": TRACK,
            "track_sha256": file_sha256(ws.track_file(TRACK)),
            "expert": PARENT,
            "single_141": TRAINER,
            "reset": RESET,
            "slots": SLOTS,
            "collisions": True,
            "slipstream": True,
            "selection": "first post-Expert-delay encounters(-1) setup; no handoff",
            "hold": HOLD,
            "horizon": HORIZON,
            "score": "pass_forks.score; short and interrupted are negatives",
            "gate": "exact replay of all setups; distinct clean prefix in each slot",
            "cpu_cap_each": cap,
            "budget_seconds": BUDGET,
        },
    )
    histories, sources = [], []
    with PackEnv(track=TRACK, racers=2, max_steps=spec["max_steps"], workspace=ws) as env:
        env.reset(seed=RESET)
        if child_cpu() > 8:
            raise RuntimeError("setup exceeded CPU allowance")
        for slot, delay in product(SLOTS, delays):
            history, race, contacts = drive(env, expert, rival, slot, delay)
            history["tape_sha256"] = freeze(
                OUT / f"tape-{slot}-{delay}.json", actions.encode(race.commands).tolist()
            )
            histories.append(history)
            if history["cut"] is not None:
                sources.append((history, race, contacts))
        validate(histories, delays)
        panel = freeze(OUT / "panel.json", {"plan_sha256": plan, "histories": histories})
        rows = [verify(h, race, cost, expert, rival) for h, race, cost in sources]
    result = summarize(histories, delays, rows)
    cpu = time.process_time() + child_cpu()
    if cpu > BUDGET:
        raise RuntimeError("CPU budget exceeded")
    freeze(
        OUT / "summary.json",
        {"panel_sha256": panel, "cpu_seconds": cpu, "rows": rows, **result},
    )
    print(result, f"CPU seconds {cpu:.2f}")


if __name__ == "__main__":
    run()
