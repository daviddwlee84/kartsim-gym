"""Substitute frozen R17 visible adapters at every qualifying R22 training cut."""

from __future__ import annotations

import json
import resource
import tempfile
import time
from dataclasses import dataclass
from hashlib import sha256
from itertools import product
from pathlib import Path

import torch
import tyro
from calibrate_passes import delayed, exported, neutral
from challenge_train import BASE, SEEDS, TRAINER, validate_starts, validate_updates
from head_start import fork
from independent_duels import PARENT, TRACK, policy
from novel_roads import freeze
from pack_eval import load_adapter
from pass_feasibility import SLOTS, child_cpu, prepared_workspace
from pass_forks import HOLD, HORIZON, RESET, RecordedRace, checked, score, solo
from pass_positive_control import Solo

from kartsim_gym import KARTSIM_COMMIT, actions
from kartsim_gym.manifest import file_sha256
from kartsim_gym.pack_env import PackEnv

GEOMETRY = Path("runs/pass-geometry")
R17 = Path("runs/r17-challenge-a/out/study")
INPUTS = Path("runs/r17-challenge-a-send")
PANEL = "88055c7d95500bb951025524e1ed4fce2568a4fc5fcfe3cd3486bd9c121058d5"
REFERENCE = "deda8186da0230bd930d4e6b078198d36ea7a718205709b4f60576baee9e024e"
TRAINING = "bcc35d64ab8727fb5382461f9e51ae2fabdbd596e8e10f25c7cd866fa36c453b"
WEIGHTS = {
    161: "71362cc18f1c29d83c4aface0a3fc6c19b30f03dbcf18d8d0e7113ce7c8b72bf",
    162: "1b7fdd695262cd846371406f30c708d804e21943d40ce6aea8984ad4dde9257e",
    163: "dc315ebe4c032dff6ace4ca3566776af9d7217546424e0ad2edeaa8660688517",
}
MODES = ("visible", "masked")
GATE = (
    "All 22 Expert and yield controls must reproduce. Within each slot, over all seeds, "
    "visible must convert strictly more clean passes than masked with no more contact ticks."
)


def read(path, digest):
    return json.loads(checked(path, digest).read_text())


def panel(track_hash):
    frozen = read(GEOMETRY / "panel.json", PANEL)
    plan = read(GEOMETRY / "plan.json", frozen["plan_sha256"])
    reference = read(GEOMETRY / "summary.json", REFERENCE)
    if (
        plan["track_sha256"] != track_hash
        or plan["pin"] != KARTSIM_COMMIT
        or plan["sources"] != {"expert": PARENT, "single-141": TRAINER}
        or reference["panel_sha256"] != PANEL
        or not reference["pass"]
    ):
        raise ValueError("wrong geometry lineage")
    setups = [h for h in frozen["histories"] if h["case"]]
    cases = [h for h in setups if h["case"]["eligible"]]
    if [r["history"] for r in reference["rows"]] != setups or [
        sum(h["slot"] == s for h in cases) for s in SLOTS
    ] != [12, 10]:
        raise ValueError("incomplete geometry panel")
    return cases, {r["history"]["prefix_sha256"]: (i, r) for i, r in enumerate(reference["rows"])}


def adapters(shape):
    plan = read(R17 / "plan.json", TRAINING)
    validate_starts(plan)
    if (
        plan["pin"] != KARTSIM_COMMIT
        or plan["base"] != BASE
        or plan["trainer"] != TRAINER
        or tuple(plan["seeds"]) != SEEDS
        or tuple(WEIGHTS) != SEEDS
    ):
        raise ValueError("wrong challenge training lineage")
    base = policy(
        torch.load(checked(INPUTS / "focal.pt", BASE), map_location="cpu", weights_only=True)
    )
    models = {}
    for seed, digest in WEIGHTS.items():
        folder = R17 / f"{seed}-visible"
        meta = json.loads((folder / "summary.json").read_text())
        validate_updates(meta, plan)
        if (
            meta["seed"] != seed
            or meta["last_sha256"] != digest
            or meta["parent_sha256"] != plan["wrapped"][0]
            or meta["opponents_sha256"] != plan["wrapped"][1:]
        ):
            raise ValueError("wrong adapter lineage")
        model = load_adapter(checked(folder / "last.pt", digest), base, plan["wrapped"][0], shape)
        if model.blind:
            raise ValueError("expected a visible adapter")
        models[seed] = model
    return models


@dataclass(frozen=True)
class Prefix:
    env: PackEnv
    slot: int
    commands: tuple
    packets: tuple


def restore(env, history, reference, tape, expert, rival):
    slot, delay = history["slot"], history["delay"]
    cut = history["case"]["cut"]
    race = RecordedRace(env, slot)
    obs, _ = race.reset(seed=RESET)
    for step in range(cut + HORIZON):
        obs, *_ = race.step(delayed(obs, expert, rival, slot, delay, step))
    prefix = Prefix(env, slot, tuple(race.commands[:cut]), tuple(race.packets[: cut + 1]))
    if (
        actions.encode(race.commands).tolist() != tape
        or sha256(b"".join(prefix.packets)).hexdigest() != history["prefix_sha256"]
        or sha256(b"".join(race.packets[cut + 1 :])).hexdigest() != reference["continuation_sha256"]
    ):
        raise RuntimeError("Expert history mismatch")
    natural = score(race.frames, cut - HOLD + 1, race.frames[-1].contacts)
    control = fork(prefix, Solo(neutral), rival, "visible")
    if natural != reference["natural"] or control != reference["yield"]:
        raise RuntimeError("Expert or yield score mismatch")
    return prefix, {"prefix_sha256": history["prefix_sha256"], "natural": natural, "yield": control}


def paired(prefix, model, rival):
    return {mode: fork(prefix, model, rival, mode) for mode in MODES}


def totals(rows):
    result = {"n": len(rows)}
    for mode in MODES:
        arm = [r[mode] for r in rows]
        if any(
            a["steps"] != HORIZON
            or a["status"] not in ("scored", "interrupted")
            or a["contacts"] < 0
            or not isinstance(a["clean_pass"], bool)
            or (a["clean_pass"] and (a["contacts"] or a["status"] != "scored"))
            for a in arm
        ):
            raise ValueError("invalid or incomplete branch")
        result[mode] = {
            "clean": sum(a["clean_pass"] for a in arm),
            "contacts": sum(a["contacts"] for a in arm),
            "interrupted": sum(a["status"] == "interrupted" for a in arm),
        }
    visible, masked = result["visible"], result["masked"]
    result["better"] = (
        visible["clean"] > masked["clean"] and visible["contacts"] <= masked["contacts"]
    )
    return result


def summarize(cases, rows):
    expected = [(h["prefix_sha256"], h["slot"], s) for h, s in product(cases, SEEDS)]
    actual = [(r["prefix_sha256"], r["slot"], r["seed"]) for r in rows]
    if actual != expected or len({h["prefix_sha256"] for h in cases}) != len(cases):
        raise ValueError("incomplete or repeated prefix grid")
    slots = []
    for slot in SLOTS:
        group = [r for r in rows if r["slot"] == slot]
        seeds = {s: totals([r for r in group if r["seed"] == s]) for s in SEEDS}
        slots.append({"slot": slot, **totals(group), "seeds": seeds})
    return {"slots": slots, "pass": all(g["better"] for g in slots)}


@torch.inference_mode()
def run(out: Path = Path("runs/peer-substitution")):
    """Replay all R22 controls before testing either observation mode."""
    soft, hard = resource.getrlimit(resource.RLIMIT_CPU)
    cap = min(x for x in (75, soft, hard) if x != resource.RLIM_INFINITY)
    resource.setrlimit(resource.RLIMIT_CPU, (cap, cap))
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    ws = prepared_workspace()
    track_hash = file_sha256(ws.track_file(TRACK))
    cases, references = panel(track_hash)
    expert = solo(checked(Path("runs/r2-state-a-send/init.pt"), PARENT)).as_policy(True)
    rival = exported(INPUTS / "trainer.pt", TRAINER)
    out.mkdir(parents=True, exist_ok=False)
    tempfile.tempdir = str(out.resolve())
    plan = {
        "schema": "peer-substitution-v1",
        "pin": KARTSIM_COMMIT,
        "track": TRACK,
        "track_sha256": track_hash,
        "sources": {"expert": PARENT, "single-141": TRAINER, "eight-142": BASE},
        "panel_sha256": PANEL,
        "reference_sha256": REFERENCE,
        "training_sha256": TRAINING,
        "visible_weights": WEIGHTS,
        "reset": RESET,
        "collisions": True,
        "slipstream": True,
        "cases": cases,
        "modes": MODES,
        "score": "pass_forks.score",
        "horizon": HORIZON,
        "gate": GATE,
        "cpu_cap_each": cap,
        "budget_seconds": 170,
    }
    plan_hash = freeze(out / "plan.json", plan)
    prefixes, controls, rows = [], [], []
    with PackEnv(track=TRACK, racers=2, collisions=True, slipstream=True, workspace=ws) as env:
        obs, _ = env.reset(seed=RESET)
        if child_cpu() > 6:
            raise RuntimeError("setup exceeded CPU allowance")
        models = adapters(obs["peers"].shape[1:])
        for history in cases:
            index, reference = references[history["prefix_sha256"]]
            tape = read(GEOMETRY / f"tape-{index:02}.json", reference["tape_sha256"])
            prefix, control = restore(env, history, reference, tape, expert, rival)
            prefixes.append(prefix)
            controls.append(control)
        control_hash = freeze(out / "controls.json", {"plan_sha256": plan_hash, "rows": controls})
        for prefix, case in zip(prefixes, cases, strict=True):
            for seed in SEEDS:
                rows.append(
                    {
                        "prefix_sha256": case["prefix_sha256"],
                        "slot": prefix.slot,
                        "seed": seed,
                        **paired(prefix, models[seed], rival),
                    }
                )
    result = summarize(cases, rows)
    cpu = time.process_time() + child_cpu()
    freeze(
        out / "summary.json",
        {"controls_sha256": control_hash, "cpu_seconds": cpu, "rows": rows, **result},
    )
    print(result, f"CPU seconds {cpu:.2f}")


if __name__ == "__main__":
    tyro.cli(run)
