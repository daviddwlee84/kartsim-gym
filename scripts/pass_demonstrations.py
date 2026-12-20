"""Find and replay natural Home Expert passes against the training rival only."""

from __future__ import annotations

import resource
import tempfile
import time
from copy import copy
from hashlib import sha256
from itertools import product
from pathlib import Path

import torch
import tyro
from calibrate_passes import delayed, exported, neutral
from challenge_train import TRAINER
from head_start import fork
from independent_duels import PARENT, TRACK
from novel_roads import freeze
from pass_feasibility import SLOTS, child_cpu, prepared_workspace
from pass_forks import HOLD, HORIZON, RESET, RecordedRace, branch, checked, score, solo
from pass_positive_control import Solo
from racecraft_probe import encounters

from kartsim_gym import KARTSIM_COMMIT, actions
from kartsim_gym.manifest import file_sha256
from kartsim_gym.pack_env import PackEnv

DELAYS = (-32, -24, -16, -12, -8, -4, -2, 0, 2, 4, 6, 8, 10, 12, 16, 20, 24, 32, 48)
LIMIT = 3000
PER_SLOT = 2
SELECTION = (
    "Scan every post-delay 16-frame setup, including overlaps, in time order. "
    "First clean cut per history; first two positive histories per slot in delay order. "
    "Never replace a case based on yield. No tail beyond the step limit."
)
GATE = "Exact natural positives in both slots and every matched 96-step yield negative"


def windows(frames, delay):
    # A single setup per call avoids skipping nearby cuts. Charge contacts only
    # through that cut's horizon, not through the end of the scouting race.
    for cut in range(abs(delay) + HOLD - 1, len(frames)):
        start = cut - HOLD + 1
        if next(encounters(frames[start : cut + 1], -1), None) is None:
            continue
        end = min(cut + HORIZON, len(frames) - 1)
        yield {"cut": cut, **score(frames, start, frames[end].contacts)}


def scout(env, expert, rival, delay, slot):
    source = RecordedRace(env, slot)
    obs, _ = source.reset(seed=RESET)
    for step in range(LIMIT):
        if not obs["active"].all():
            break
        obs, *_ = source.step(delayed(obs, expert, rival, slot, delay, step))
    return {
        "delay": delay,
        "slot": slot,
        "steps": len(source.commands),
        "windows": list(windows(source.frames, delay)),
    }, source


def first_clean(history):
    return next((w for w in history["windows"] if w["clean_pass"]), None)


def select(histories):
    selected = []
    counts = dict.fromkeys(SLOTS, 0)
    for history in histories:
        slot = history["slot"]
        winner = first_clean(history)
        if winner and counts[slot] < PER_SLOT:
            selected.append({"slot": slot, "delay": history["delay"], **winner})
            counts[slot] += 1
    return selected


def replay(case, source, expert, rival):
    cut = case["cut"]
    # branch validates reset, every prefix packet and all live continuation
    # commands and packets. fork independently checks the prefix for yield.
    natural = branch(source, cut - HOLD + 1, Solo(expert), rival, "visible")
    if natural != {k: case[k] for k in natural} or not natural["clean_pass"]:
        raise RuntimeError("natural score mismatch")
    prefix = copy(source)
    prefix.commands = source.commands[:cut]
    control = fork(prefix, Solo(neutral), rival, "visible")
    return {
        "case": case,
        "prefix_sha256": sha256(b"".join(source.packets[: cut + 1])).hexdigest(),
        "continuation_sha256": sha256(
            b"".join(source.packets[cut + 1 : cut + HORIZON + 1])
        ).hexdigest(),
        "natural": natural,
        "yield": control,
    }


def summarize(histories, rows):
    grid = [(h["delay"], h["slot"]) for h in histories]
    if grid != list(product(DELAYS, SLOTS)):
        raise ValueError("incomplete or reordered training grid")
    if [r["case"] for r in rows] != select(histories):
        raise ValueError("unmatched demonstrations")
    for row in rows:
        case = row["case"]
        if row["natural"] != {
            "status": "scored",
            "steps": HORIZON,
            "contacts": 0,
            "clean_pass": True,
        } or any(case[k] != v for k, v in row["natural"].items()):
            raise ValueError("invalid natural positive")
        control = row["yield"]
        if (
            control["steps"] != HORIZON
            or control["status"] not in ("scored", "interrupted")
            or control["contacts"] < 0
            or not isinstance(control["clean_pass"], bool)
        ):
            raise ValueError("incomplete yield")
    coverage = []
    for slot in SLOTS:
        group = [h for h in histories if h["slot"] == slot]
        pairs = [r for r in rows if r["case"]["slot"] == slot]
        cuts = [w for h in group for w in h["windows"]]
        coverage.append(
            {
                "slot": slot,
                "histories": len(group),
                "with_setup": sum(bool(h["windows"]) for h in group),
                "with_positive": sum(first_clean(h) is not None for h in group),
                "cuts": len(cuts),
                "short": sum(w["status"] == "short" for w in cuts),
                "interrupted": sum(w["status"] == "interrupted" for w in cuts),
                "clean_cuts": sum(w["clean_pass"] for w in cuts),
                "reproduced": len(pairs),
                "yield_clean": sum(r["yield"]["clean_pass"] for r in pairs),
            }
        )
    return {
        "coverage": coverage,
        "pass": all(c["reproduced"] > 0 and c["yield_clean"] == 0 for c in coverage),
    }


@torch.inference_mode()
def run(out: Path = Path("runs/pass-demonstrations")):
    """Run the fixed training grid in a prepared, offline Home workspace."""
    soft, hard = resource.getrlimit(resource.RLIMIT_CPU)
    cap = min(x for x in (72, soft, hard) if x != resource.RLIM_INFINITY)
    resource.setrlimit(resource.RLIMIT_CPU, (cap, cap))
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    expert = solo(checked(Path("runs/r2-state-a-send/init.pt"), PARENT)).as_policy(True)
    rival = exported(Path("runs/r17-challenge-a-send/trainer.pt"), TRAINER)
    ws = prepared_workspace()
    out.mkdir(parents=True, exist_ok=False)
    tempfile.tempdir = str(out.resolve())
    plan = {
        "schema": "pass-demonstrations-v1",
        "pin": KARTSIM_COMMIT,
        "track": TRACK,
        "track_sha256": file_sha256(ws.track_file(TRACK)),
        "sources": {"expert": PARENT, "single-141": TRAINER},
        "reset": RESET,
        "collisions": True,
        "slipstream": True,
        "delays": DELAYS,
        "neutral_start": "positive delays Expert, negative delays Single 141",
        "slots": SLOTS,
        "limit": LIMIT,
        "hold": HOLD,
        "horizon": HORIZON,
        "score": "pass_forks.score",
        "selection": SELECTION,
        "per_slot": PER_SLOT,
        "yield": "all focal heads neutral from cut; rival live",
        "gate": GATE,
        "cpu_cap_each": cap,
        "budget_seconds": 160,
    }
    plan_hash = freeze(out / "plan.json", plan)
    histories, sources, rows = [], {}, []
    with PackEnv(track=TRACK, racers=2, collisions=True, slipstream=True, workspace=ws) as env:
        env.reset(seed=RESET)
        if child_cpu() > 6:
            raise RuntimeError("setup exceeded CPU allowance")
        for delay, slot in product(DELAYS, SLOTS):
            if time.process_time() >= cap - 3:
                raise RuntimeError("partial grid; no gate")
            history, source = scout(env, expert, rival, delay, slot)
            histories.append(history)
            freeze(out / f"history-{len(histories):02}.json", history)
            if any(c["delay"] == delay and c["slot"] == slot for c in select(histories)):
                sources[delay, slot] = source
        cases = select(histories)
        panel_hash = freeze(
            out / "panel.json", {"plan_sha256": plan_hash, "histories": histories, "cases": cases}
        )
        for case in cases:
            source = sources[case["delay"], case["slot"]]
            row = replay(case, source, expert, rival)
            tape = actions.encode(source.commands[: case["cut"] + HORIZON]).tolist()
            row["tape_sha256"] = freeze(out / f"tape-{len(rows):02}.json", tape)
            rows.append(row)
    result = summarize(histories, rows)
    cpu = time.process_time() + child_cpu()
    freeze(
        out / "summary.json",
        {"panel_sha256": panel_hash, "cpu_seconds": cpu, "pairs": rows, **result},
    )
    print(result, f"CPU seconds {cpu:.2f}")


if __name__ == "__main__":
    tyro.cli(run)
