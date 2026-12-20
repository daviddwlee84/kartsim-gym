"""Attribute interruptions without changing any R22 training-panel score."""

from __future__ import annotations

import resource
from collections import Counter
from pathlib import Path

import torch
import tyro
from calibrate_passes import exported
from challenge_train import BASE, SEEDS, TRAINER
from handoff_control import diagnose, interruption_flags
from independent_duels import TRACK
from novel_roads import freeze
from pass_feasibility import SLOTS, child_cpu, prepared_workspace
from pass_forks import HOLD, HORIZON, RESET, commands_for, packet, score
from pass_positive_control import Solo
from peer_substitution import INPUTS, MODES, WEIGHTS, adapters, read, summarize
from racecraft_probe import ObservedRace
from road_vote import cpu_seconds
from same_base_passes import LIMIT, restore, validate

from kartsim_gym import KARTSIM_COMMIT
from kartsim_gym.manifest import file_sha256
from kartsim_gym.pack_env import PackEnv

R22 = Path("runs/r22-same-base")
REFERENCE = "c0db50d1057d466ace64a4786c899d2817f1f813f96ab3952346db1b0f6601d3"
SEATS = ("ego", "rival")


def training_panel(track_hash):
    reference = read(R22 / "summary.json", REFERENCE)
    panel = read(R22 / "panel.json", reference["panel_sha256"])
    plan = read(R22 / "plan.json", panel["plan_sha256"])
    cases = validate(panel["histories"])
    if (
        plan["pin"] != KARTSIM_COMMIT
        or plan["track"] != TRACK
        or plan["track_hash"] != track_hash
        or plan["base"] != BASE
        or plan["rival"] != TRAINER
        or plan["adapters"] != {str(s): WEIGHTS[s] for s in SEEDS}
        or (plan["seed"], plan["hold"], plan["horizon"]) != (RESET, HOLD, HORIZON)
        or len(cases) != 23
        or len(reference["rows"]) != 69
    ):
        raise ValueError("wrong R22 training panel")
    summarize(cases, reference["rows"])
    return cases, reference


def motion(infos, frames, slot):
    """Include the cut as baseline only; count later rescues even after a slow step."""
    if len(infos) != HORIZON + 1 or len(frames) != HORIZON:
        raise ValueError("incomplete continuation")
    first = None
    counts = Counter()
    rescues = dict.fromkeys(SEATS, 0)
    for step, frame in enumerate(frames, 1):
        before, after = infos[step - 1], infos[step]
        flags = interruption_flags(before, after, slot)
        if bool(flags) == frame.moving:
            raise ValueError("inconsistent motion flags")
        delta = after["route_m"] - before["route_m"]
        for seat, index in zip(SEATS, (slot, 1 - slot), strict=True):
            change = int(after["rescues"][index]) - int(before["rescues"][index])
            if change < 0:
                raise ValueError("rescue counter decreased")
            rescues[seat] += change
        if flags and first is None:
            first = {
                "step": step,
                "flags": flags,
                "ego_m": float(delta[slot]),
                "rival_m": float(delta[1 - slot]),
            }
        counts.update(flags)
    return {"first_interruption": first, "flag_counts": dict(counts), "rescues": rescues}


def replay(prefix, model, rival, mode, expected):
    race = ObservedRace(prefix.env, prefix.slot, False)
    obs, info = race.reset(seed=RESET)
    if packet(obs, info) != prefix.packets[0]:
        raise ValueError("reset mismatch")
    for step, command in enumerate(prefix.commands, 1):
        obs, _, _, _, info = race.step(command.copy())
        if packet(obs, info) != prefix.packets[step]:
            raise ValueError("prefix mismatch")
    cut = len(race.frames)
    infos = [info]
    for _ in range(HORIZON):
        if not obs["active"].all():
            raise ValueError("early retirement")
        command = commands_for(obs, model, rival, prefix.slot, mode)
        obs, _, _, _, info = race.step(command)
        infos.append(info)
    result = score(race.frames, cut - HOLD, info["contacts"])
    if result != expected:
        raise ValueError("R22 score mismatch")
    future = race.frames[cut:]
    return {**diagnose(future, result), **motion(infos, future, prefix.slot)}


def breakdown(arms):
    first = Counter()
    for arm in arms:
        event = arm["first_interruption"]
        first["+".join(event["flags"]) if event else "uninterrupted"] += 1
    return {
        "n": len(arms),
        "first": dict(first),
        "outcomes": dict(Counter(a["reason"] for a in arms)),
        "contacts": sum(a["contacts"] for a in arms),
        "rescues": {seat: sum(a["rescues"][seat] for a in arms) for seat in SEATS},
    }


def comparisons(controls, rows):
    groups = {"base": breakdown(controls)}
    for mode in MODES:
        groups[mode] = breakdown([r[mode] for r in rows])
    for visible in ("scored", "interrupted"):
        for masked in ("scored", "interrupted"):
            pairs = [
                r
                for r in rows
                if r["visible"]["status"] == visible and r["masked"]["status"] == masked
            ]
            groups[f"{visible}/{masked}"] = {
                mode: breakdown([r[mode] for r in pairs]) for mode in MODES
            }
    return groups


@torch.inference_mode()
def run(out: Path = Path("runs/pass-interruptions")):
    # The single JS worker inherits the same cap. Reserve setup time separately.
    soft, hard = resource.getrlimit(resource.RLIMIT_CPU)
    cap = min(x for x in (110, soft, hard) if x != resource.RLIM_INFINITY)
    resource.setrlimit(resource.RLIMIT_CPU, (cap, cap))
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    ws = prepared_workspace()
    cases, reference = training_panel(file_sha256(ws.track_file(TRACK)))
    base = exported(INPUTS / "focal.pt", BASE)
    rival = exported(INPUTS / "trainer.pt", TRAINER)
    out.mkdir(parents=True, exist_ok=False)
    plan = freeze(
        out / "plan.json",
        {
            "pin": KARTSIM_COMMIT,
            "reference_sha256": REFERENCE,
            "panel_sha256": reference["panel_sha256"],
            "base": BASE,
            "rival": TRAINER,
            "adapters": WEIGHTS,
            "seed": RESET,
            "horizon": HORIZON,
            "budget": LIMIT,
            "gate": "Match all R22 controls and pairs; attribute first flags and all rescues.",
        },
    )
    controls, rows = [], []
    with PackEnv(track=TRACK, racers=2, collisions=True, slipstream=True, workspace=ws) as env:
        obs, _ = env.reset(seed=RESET)
        if child_cpu() > 10:
            raise RuntimeError("setup exceeded CPU allowance")
        models = adapters(obs["peers"].shape[1:])
        for case, control in zip(cases, reference["controls"], strict=True):
            prefix, natural = restore(env, case, base, rival)
            key = {"prefix_sha256": case["prefix_sha256"], "slot": case["slot"]}
            if {**key, **natural} != control:
                raise ValueError("R22 base mismatch")
            controls.append({**key, **replay(prefix, Solo(base), rival, "visible", natural)})
            for seed in SEEDS:
                expected = reference["rows"][len(rows)]
                arms = {
                    mode: replay(prefix, models[seed], rival, mode, expected[mode])
                    for mode in MODES
                }
                rows.append({**key, "seed": seed, **arms})
    totals = summarize(cases, rows)
    overall = comparisons(controls, rows)
    slots = {
        slot: comparisons(
            [r for r in controls if r["slot"] == slot], [r for r in rows if r["slot"] == slot]
        )
        for slot in SLOTS
    }
    cpu = cpu_seconds()
    if cpu > LIMIT:
        raise RuntimeError("CPU allowance exhausted")
    freeze(
        out / "summary.json",
        {
            "plan_sha256": plan,
            "controls": controls,
            "rows": rows,
            "r22": totals,
            "overall": overall,
            "by_slot": slots,
            "cpu_s": cpu,
        },
    )
    print(overall, "CPU seconds", cpu)


if __name__ == "__main__":
    tyro.cli(run)
