"""Isolate the unadapted Eight handoff on all frozen Expert approaches."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import torch
import tyro
from calibrate_passes import exported
from challenge_train import BASE, TRAINER
from independent_duels import PARENT, TRACK
from novel_roads import freeze
from pass_feasibility import prepared_workspace
from pass_forks import HOLD, HORIZON, RESET, checked, packet, score, solo
from peer_substitution import GEOMETRY, INPUTS, PANEL, REFERENCE, panel, read, restore
from racecraft_probe import ObservedRace
from road_vote import cpu_seconds

from kartsim_gym import KARTSIM_COMMIT
from kartsim_gym.manifest import file_sha256
from kartsim_gym.pack_env import PackEnv


def diagnose(frames, result):
    if len(frames) != HORIZON or result["steps"] != HORIZON:
        raise ValueError("incomplete handoff")
    moving = all(f.moving for f in frames)
    close = any(abs(f.gap) <= 2 and f.distance <= 8 for f in frames)
    lead = all(f.gap >= 5 for f in frames[-HOLD:])
    if result["status"] != ("scored" if moving else "interrupted") or result["clean_pass"] != (
        moving and close and lead and result["contacts"] == 0
    ):
        raise ValueError("inconsistent handoff score")
    reason = (
        "interrupted"
        if not moving
        else "no_crossing"
        if not close
        else "no_lead"
        if not lead
        else "contact"
        if result["contacts"]
        else "clean"
    )
    return {**result, "reason": reason, "close": close, "lead": lead, "end_gap": frames[-1].gap}


def interruption_flags(before, after, slot):
    flags = []
    for name, index in [("ego", slot), ("rival", 1 - slot)]:
        if not (after["route_m"] - before["route_m"] >= 0.32)[index]:
            flags.append(name + "_progress")
        if after["rescues"][index] != before["rescues"][index]:
            flags.append(name + "_rescue")
    return flags


def handoff(prefix, base, rival):
    race = ObservedRace(prefix.env, prefix.slot, False)
    obs, info = race.reset(seed=RESET)
    if packet(obs, info) != prefix.packets[0]:
        raise ValueError("reset mismatch")
    for i, command in enumerate(prefix.commands, 1):
        obs, _, _, _, info = race.step(command.copy())
        if packet(obs, info) != prefix.packets[i]:
            raise ValueError("prefix mismatch")
    cut = len(race.frames)
    flags = Counter()
    first = None
    for step in range(1, HORIZON + 1):
        if not obs["active"].all():
            raise ValueError("early retirement")
        cmd = rival(obs["state"]).copy()
        cmd[prefix.slot] = base(obs["state"][prefix.slot : prefix.slot + 1])[0]
        before = info
        obs, _, _, _, info = race.step(cmd)
        issues = interruption_flags(before, info, prefix.slot)
        if bool(issues) == race.frames[-1].moving:
            raise ValueError("inconsistent motion flags")
        if issues and first is None:
            first = {"step": step, "flags": issues}
        flags.update(issues)
    result = diagnose(race.frames[cut:], score(race.frames, cut - HOLD, info["contacts"]))
    return {**result, "first_interruption": first, "flag_counts": dict(flags)}


def summarize(cases, rows):
    keys = [(r["slot"], r["prefix_sha256"]) for r in cases]
    if len({k[1] for k in keys}) != len(keys) or keys != [
        (r["slot"], r["prefix_sha256"]) for r in rows
    ]:
        raise ValueError("incomplete handoff grid")
    slots = []
    for slot in (0, 1):
        group = [r for r in rows if r["slot"] == slot]
        slots.append(
            {
                "slot": slot,
                "n": len(group),
                "expert": sum(r["natural"]["clean_pass"] for r in group),
                "base": sum(r["base"]["clean_pass"] for r in group),
                "reasons": dict(Counter(r["base"]["reason"] for r in group)),
                "contact_ticks": sum(r["base"]["contacts"] for r in group),
                "on_expert_passes": dict(
                    Counter(r["base"]["reason"] for r in group if r["natural"]["clean_pass"])
                ),
            }
        )
    return slots


@torch.inference_mode()
def run(out: Path):
    torch.set_num_threads(1)
    ws = prepared_workspace()
    cases, refs = panel(file_sha256(ws.track_file(TRACK)))
    expert = solo(checked(Path("runs/r2-state-a-send/init.pt"), PARENT)).as_policy(True)
    base = exported(INPUTS / "focal.pt", BASE)
    rival = exported(INPUTS / "trainer.pt", TRAINER)
    out.mkdir(parents=True, exist_ok=False)
    digest = freeze(
        out / "plan.json",
        {
            "pin": KARTSIM_COMMIT,
            "panel": PANEL,
            "reference": REFERENCE,
            "base": BASE,
            "expert": PARENT,
            "rival": TRAINER,
            "horizon": HORIZON,
            "gate": "verify all prefixes and score every unadapted handoff",
            "cpu_limit": 100,
        },
    )
    rows = []
    with PackEnv(track=TRACK, racers=2, collisions=True, slipstream=True, workspace=ws) as env:
        for case in cases:
            index, ref = refs[case["prefix_sha256"]]
            tape = read(GEOMETRY / f"tape-{index:02}.json", ref["tape_sha256"])
            prefix, control = restore(env, case, ref, tape, expert, rival)
            rows.append({**control, "slot": prefix.slot, "base": handoff(prefix, base, rival)})
    slots = summarize(cases, rows)
    if cpu_seconds() >= 100:
        raise RuntimeError("CPU allowance exhausted")
    freeze(
        out / "summary.json",
        {"plan_sha256": digest, "rows": rows, "slots": slots, "cpu_s": cpu_seconds()},
    )
    print(slots, cpu_seconds())


if __name__ == "__main__":
    tyro.cli(run)
