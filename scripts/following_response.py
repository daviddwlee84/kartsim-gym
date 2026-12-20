"""R35: paired rival acceleration pulses on frozen R22 training prefixes."""

from __future__ import annotations

import json
import resource
from itertools import product
from pathlib import Path
from statistics import mean

import pass_interruptions as r23
import torch
import transfer_following as r34
import tyro
from calibrate_passes import exported
from challenge_train import BASE, SEEDS, TRAINER
from handoff_control import diagnose
from independent_duels import TRACK
from novel_roads import freeze
from pass_feasibility import SLOTS, child_cpu, prepared_workspace
from pass_forks import HOLD, HORIZON, RESET, commands_for, packet, score
from peer_substitution import INPUTS, MODES, WEIGHTS, adapters, read
from racecraft_probe import ObservedRace
from road_vote import cpu_seconds
from same_base_passes import restore, validate

from kartsim_gym import KARTSIM_COMMIT
from kartsim_gym.manifest import file_sha256
from kartsim_gym.pack_env import PackEnv

PROTOCOL = Path(__file__).resolve().parents[1] / "docs/research/following-response.md"
OUT = Path("runs/following-response")
PULSE = 16
LIMIT = 230
METRES = ("rival16", "ego16", "gap16", "distance16", "rival96", "ego96")
COUNTS = ("streak", "following", "contacts", "interrupted", "clean")


def registration():
    spec = json.loads(PROTOCOL.read_text().split("```json\n", 1)[1].split("```", 1)[0])
    if (
        spec["per_slot"] != 3
        or tuple(spec["seeds"]) != SEEDS
        or tuple(spec["modes"]) != MODES
        or (spec["reset"], spec["horizon"], spec["budget_cpu_s"]) != (RESET, HORIZON, LIMIT)
        or spec["pulse"]
        != {"first": 1, "last": PULSE, "seat": "rival", "head": "accel", "value": 2}
        or spec["following"]
        != {
            "behind_m": [r34.MIN_GAP, r34.MAX_GAP],
            "distance_m": r34.MAX_DISTANCE,
            "consecutive": r34.STREAK,
        }
    ):
        raise ValueError("registration mismatch")
    return spec


def select(histories, n):
    grid = []
    for slot in SLOTS:
        starts = [h for h in histories if h["slot"] == slot]
        cases = sorted(
            (h for h in starts if h["cut"] is not None), key=lambda h: h["prefix_sha256"]
        )
        if len(cases) < n:
            raise ValueError("insufficient R22 cuts")
        grid.append(
            {
                "slot": slot,
                "nontriggers": [h["delay"] for h in starts if h["cut"] is None],
                "unselected": len(cases) - n,
                "cases": cases[:n],
            }
        )
    return grid


def intervene(command, slot, step):
    """Change only the live rival's accel head; return whether the edit had any effect."""
    if not 1 <= step <= PULSE or command[1 - slot, 1] == 2:
        return False
    command[1 - slot, 1] = 2
    return True


def measure(infos, frames, slot, result):
    samples = [
        {"route_m": info["route_m"].tolist(), "distance": frame.distance}
        for info, frame in zip(infos, frames, strict=True)
    ]
    values = r34.score({"result": result, "samples": samples}, slot)
    for step in (PULSE, HORIZON):
        for seat, index in (("ego", slot), ("rival", 1 - slot)):
            values[f"{seat}{step}"] = samples[step]["route_m"][index] - samples[0]["route_m"][index]
    values.update(gap16=-frames[PULSE].gap, distance16=frames[PULSE].distance)
    return values


def drive(prefix, model, rival, mode, *, pulse):
    slot = prefix.slot
    race = ObservedRace(prefix.env, slot, False)
    obs, info = race.reset(seed=RESET)
    if packet(obs, info) != prefix.packets[0]:
        raise ValueError("reset mismatch")
    for t, command in enumerate(prefix.commands, 1):
        obs, _, _, _, info = race.step(command.copy())
        if packet(obs, info) != prefix.packets[t]:
            raise ValueError("prefix mismatch")
    cut = len(prefix.commands)
    infos = [info]
    edits = []
    for step in range(1, HORIZON + 1):
        command = commands_for(obs, model, rival, slot, mode)
        if pulse and intervene(command, slot, step):
            edits.append(step)
        obs, _, _, _, info = race.step(command)
        if not obs["active"].all() or not obs["mask"][slot, 0]:
            return {"missing_at": step, "edits": edits, "values": None}
        infos.append(info)
    original = score(race.frames, cut + 1 - HOLD, info["contacts"])
    future = race.frames[cut + 1 :]
    result = {**diagnose(future, original), **r23.motion(infos, future, slot)}
    return {
        "edits": edits,
        "original": original,
        "result": result,
        "values": measure(infos, race.frames[cut:], slot, result),
    }


def controls(env, selected, base, rival, models, reference, archive):
    prefixes, rows = {}, []
    for case in selected:
        digest = case["prefix_sha256"]
        key = {"slot": case["slot"], "prefix_sha256": digest}
        prefix, natural = restore(env, case, base, rival)
        if {**key, **natural} not in reference["controls"]:
            raise ValueError("R22 base mismatch")
        prefixes[digest] = prefix
        for seed in SEEDS:
            row = {**key, "seed": seed}
            arms = {mode: drive(prefix, models[seed], rival, mode, pulse=False) for mode in MODES}
            for source, field in ((reference, "original"), (archive, "result")):
                if {**row, **{m: arms[m].get(field) for m in MODES}} not in source["rows"]:
                    raise ValueError("unreproduced adapter control")
            rows.append({**row, "control": arms})
    return prefixes, rows


def delta(row, mode):
    control = row["control"][mode]["values"]
    pulse = row["pulse"][mode]["values"]
    if pulse is None:
        return None
    return {k: pulse[k] - control[k] for k in METRES + COUNTS}


def signs(values):
    return [sum(x < 0 for x in values), values.count(0), sum(x > 0 for x in values)]


def aggregate(values):
    return {
        **{k: mean(v[k] for v in values) if values else None for k in METRES},
        **{k: sum(v[k] for v in values) if values else None for k in COUNTS},
    }


def compare(rows):
    complete = [r for r in rows if all(r["pulse"][m]["values"] is not None for m in MODES)]
    report = {"planned": len(rows), "complete": len(complete)}
    for mode in MODES:
        changes = [delta(r, mode) for r in complete]
        report[mode] = {
            "missing": sum(r["pulse"][mode]["values"] is None for r in rows),
            "no_edits": sum(not r["pulse"][mode]["edits"] for r in complete),
            "edits": sum(len(r["pulse"][mode]["edits"]) for r in complete),
            "control": aggregate([r["control"][mode]["values"] for r in complete]),
            "pulse": aggregate([r["pulse"][mode]["values"] for r in complete]),
            "delta": aggregate(changes),
            "signs": {k: signs([d[k] for d in changes]) for k in METRES + COUNTS},
        }
    contrasts = []
    for row in complete:
        v, m = (delta(row, mode) for mode in MODES)
        contrasts.append({k: v[k] - m[k] for k in METRES + COUNTS})
    report["contrast"] = aggregate(contrasts)
    report["signs"] = {k: signs([d[k] for d in contrasts]) for k in METRES + COUNTS}
    v, m = (report[mode]["delta"] for mode in MODES)
    report["pass"] = (
        len(complete) == len(rows) > 0
        and max(v["rival16"], m["rival16"]) < 0
        and v["following"] > m["following"]
        and v["contacts"] <= m["contacts"]
        and v["interrupted"] <= m["interrupted"]
    )
    return report


def summarize(selected, rows):
    expected = [(c["slot"], c["prefix_sha256"], s) for c, s in product(selected, SEEDS)]
    if expected != [(r["slot"], r["prefix_sha256"], r["seed"]) for r in rows]:
        raise ValueError("incomplete response grid")
    slots = [compare([r for r in rows if r["slot"] == s]) for s in SLOTS]
    return {"slots": slots, "pass": all(s["pass"] for s in slots)}


def verify_archive(out):
    """Recount the registered run without loading checkpoints or starting a worker."""
    expected = json.loads(PROTOCOL.read_text().split("```json\n")[2].split("```", 1)[0])
    saved = read(out / "summary.json", expected["summary_sha256"])
    plan = read(out / "plan.json", saved["plan_sha256"])
    spec = registration()
    histories = read(r23.R22 / "panel.json", spec["panel_sha256"])["histories"]
    grid = select(histories, spec["per_slot"])
    if plan["grid"] != grid or any(plan[k] != v for k, v in spec.items()):
        raise ValueError("response plan mismatch")
    result = summarize([c for g in grid for c in g["cases"]], saved["rows"])
    if result != {k: saved[k] for k in result} or saved["cpu_s"] > LIMIT:
        raise ValueError("response recount mismatch")
    contrasts = [
        {k: stats["contrast"][k] for k in ("following", "contacts", "interrupted")}
        for stats in result["slots"]
    ]
    if contrasts != expected["contrasts"] or result["pass"] != expected["pass"]:
        raise ValueError("registered contrast mismatch")
    print("Recount verified. Gate:", result["pass"], "CPU seconds:", saved["cpu_s"])


@torch.inference_mode()
def run(out: Path = OUT, verify: bool = False):
    if verify:
        return verify_archive(out)
    # The one JS worker inherits the per-process limit. Reserve 20 s for setup/exit.
    soft, hard = resource.getrlimit(resource.RLIMIT_CPU)
    cap = min(x for x in (105, soft, hard) if x != resource.RLIM_INFINITY)
    resource.setrlimit(resource.RLIMIT_CPU, (cap, cap))
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    spec = registration()
    panel = read(r23.R22 / "panel.json", spec["panel_sha256"])
    validate(panel["histories"])
    grid = select(panel["histories"], spec["per_slot"])
    selected = [c for g in grid for c in g["cases"]]
    ws = prepared_workspace()
    track_hash = file_sha256(ws.track_file(TRACK))
    out.mkdir(parents=True, exist_ok=False)
    plan = freeze(
        out / "plan.json",
        {
            **spec,
            "grid": grid,
            "r22_sha256": r23.REFERENCE,
            "pin": KARTSIM_COMMIT,
            "track": TRACK,
            "track_hash": track_hash,
            "base": BASE,
            "rival": TRAINER,
            "weights": WEIGHTS,
        },
    )
    _, reference = r23.training_panel(track_hash)
    archive = read(Path("runs/pass-interruptions/summary.json"), spec["r23_sha256"])
    if reference["panel_sha256"] != spec["panel_sha256"]:
        raise ValueError("wrong training panel")
    base = exported(INPUTS / "focal.pt", BASE)
    rival = exported(INPUTS / "trainer.pt", TRAINER)
    with PackEnv(track=TRACK, racers=2, collisions=True, slipstream=True, workspace=ws) as env:
        obs, _ = env.reset(seed=RESET)
        if child_cpu() > 10:
            raise RuntimeError("setup exceeded CPU allowance")
        models = adapters(obs["peers"].shape[1:])
        prefixes, rows = controls(env, selected, base, rival, models, reference, archive)
        for row in rows:
            prefix = prefixes[row["prefix_sha256"]]
            model = models[row["seed"]]
            row["pulse"] = {m: drive(prefix, model, rival, m, pulse=True) for m in MODES}
    result = summarize(selected, rows)
    cpu = cpu_seconds()
    if cpu > LIMIT:
        raise RuntimeError("CPU allowance exhausted")
    freeze(out / "summary.json", {"plan_sha256": plan, "cpu_s": cpu, "rows": rows, **result})
    print("Gate:", result["pass"], "CPU seconds:", cpu)
    for slot, stats in enumerate(result["slots"]):
        print(slot, stats["complete"], stats["contrast"])


if __name__ == "__main__":
    tyro.cli(run)
