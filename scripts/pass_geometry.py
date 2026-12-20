"""Freeze training-only relative-motion opportunities before scoring Expert vs Single 141."""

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
from pass_demonstrations import DELAYS as PREVIOUS
from pass_feasibility import SLOTS, child_cpu, prepared_workspace
from pass_forks import HOLD, HORIZON, RESET, RecordedRace, branch, checked, score, solo
from pass_positive_control import Solo
from racecraft_probe import encounters

from kartsim_gym import KARTSIM_COMMIT, actions
from kartsim_gym.manifest import file_sha256
from kartsim_gym.pack_env import PackEnv

DELAYS = tuple(d for d in range(1, 56) if d not in PREVIOUS)
LAST_CUT = 1200
LEAD_AT = HORIZON - HOLD + 1
RULE = (
    "First post-delay challenge setup whose signed route gap extrapolated at the last "
    "15 intervals' mean rate to step 81 is >= 5 m and absolute peer right <= 8 m. "
    "If none qualifies, the first setup is descriptive only. One cut per race."
)
GATE = (
    "Replay every qualifying history's selected cut exactly. Require a natural clean pass "
    "in each slot and complete negative yields on every selected cut."
)


def geometry(setup):
    """Use only the 16 observations available before acting at the cut."""
    if len(setup) != HOLD:
        raise ValueError("expected one setup")
    if next(encounters(setup, -1), None) is None:
        return None
    last = setup[-1]
    closing = (last.gap - setup[0].gap) / (HOLD - 1)
    projected = last.gap + LEAD_AT * closing
    return {
        "gap_m": last.gap,
        "right_m": last.right,
        "closing_m_per_step": closing,
        "projected_gap_m": projected,
        "eligible": projected >= 5 and abs(last.right) <= 8,
    }


def select(frames, delay):
    first = None
    for cut in range(delay + HOLD - 1, min(len(frames), LAST_CUT + 1)):
        features = geometry(frames[cut - HOLD + 1 : cut + 1])
        if features is None:
            continue
        case = {"cut": cut, **features}
        if case["eligible"]:
            return case
        if first is None:
            first = case
    return first


def scout(env, expert, rival, delay, slot):
    source = RecordedRace(env, slot)
    obs, _ = source.reset(seed=RESET)
    for step in range(LAST_CUT + HORIZON):
        if not obs["active"].all():
            break
        obs, *_ = source.step(delayed(obs, expert, rival, slot, delay, step))
    case = select(source.frames, delay)
    history = {"delay": delay, "slot": slot, "steps": len(source.commands), "case": case}
    if case:
        prefix = source.packets[: case["cut"] + 1]
        history["prefix_sha256"] = sha256(b"".join(prefix)).hexdigest()
    return history, source


def evaluate(history, source, expert, rival):
    case = history["case"]
    cut = case["cut"]
    start = cut - HOLD + 1
    end = min(cut + HORIZON, len(source.frames) - 1)
    natural = score(source.frames, start, source.frames[end].contacts)
    row = {"history": history, "natural": natural}
    if not case["eligible"]:
        return row
    # branch checks both seats' commands and packets, not just the final score.
    if branch(source, start, Solo(expert), rival, "visible") != natural:
        raise RuntimeError("natural score mismatch")
    prefix = copy(source)
    prefix.commands = source.commands[:cut]
    row["yield"] = fork(prefix, Solo(neutral), rival, "visible")
    row["continuation_sha256"] = sha256(b"".join(source.packets[cut + 1 : end + 1])).hexdigest()
    return row


def summarize(histories, rows):
    if [(h["delay"], h["slot"]) for h in histories] != list(product(DELAYS, SLOTS)):
        raise ValueError("incomplete or reordered training grid")
    selected = [h for h in histories if h["case"]]
    if len({h["prefix_sha256"] for h in selected}) != len(selected):
        raise ValueError("duplicate race prefix")
    if [r["history"] for r in rows] != selected:
        raise ValueError("scores must match the frozen panel")
    for row in rows:
        eligible = row["history"]["case"]["eligible"]
        if eligible != ("yield" in row):
            raise ValueError("unmatched control")
        for arm in ("natural", "yield") if eligible else ("natural",):
            result = row[arm]
            if (
                result["steps"] != HORIZON
                or result["status"] not in ("scored", "interrupted")
                or result["contacts"] < 0
                or not isinstance(result["clean_pass"], bool)
                or (result["clean_pass"] and (result["contacts"] or result["status"] != "scored"))
            ):
                raise ValueError(f"invalid or incomplete {arm}")
    coverage = []
    for slot in SLOTS:
        setups = [r for r in rows if r["history"]["slot"] == slot]
        pairs = [r for r in setups if "yield" in r]
        coverage.append(
            {
                "slot": slot,
                "histories": len(DELAYS),
                "with_setup": len(setups),
                "opportunities": len(pairs),
                "natural_clean": sum(r["natural"]["clean_pass"] for r in pairs),
                "natural_interrupted": sum(r["natural"]["status"] == "interrupted" for r in pairs),
                "natural_contact": sum(r["natural"]["contacts"] > 0 for r in pairs),
                "yield_clean": sum(r["yield"]["clean_pass"] for r in pairs),
                "yield_interrupted": sum(r["yield"]["status"] == "interrupted" for r in pairs),
                "excluded_clean": sum(
                    r["natural"]["clean_pass"] for r in setups if "yield" not in r
                ),
            }
        )
    return {
        "coverage": coverage,
        "pass": all(c["natural_clean"] > 0 and c["yield_clean"] == 0 for c in coverage),
    }


@torch.inference_mode()
def run(out: Path = Path("runs/pass-geometry")):
    """Run one fresh, fixed panel with one offline JS race worker."""
    soft, hard = resource.getrlimit(resource.RLIMIT_CPU)
    cap = min(x for x in (70, soft, hard) if x != resource.RLIM_INFINITY)
    resource.setrlimit(resource.RLIMIT_CPU, (cap, cap))
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    expert = solo(checked(Path("runs/r2-state-a-send/init.pt"), PARENT)).as_policy(True)
    rival = exported(Path("runs/r17-challenge-a-send/trainer.pt"), TRAINER)
    ws = prepared_workspace()
    out.mkdir(parents=True, exist_ok=False)
    tempfile.tempdir = str(out.resolve())
    plan = {
        "schema": "pass-geometry-v1",
        "pin": KARTSIM_COMMIT,
        "track": TRACK,
        "track_sha256": file_sha256(ws.track_file(TRACK)),
        "sources": {"expert": PARENT, "single-141": TRAINER},
        "reset": RESET,
        "collisions": True,
        "slipstream": True,
        "expert_neutral_steps": DELAYS,
        "slots": SLOTS,
        "last_cut": LAST_CUT,
        "hold": HOLD,
        "horizon": HORIZON,
        "selection": RULE,
        "score": "pass_forks.score",
        "yield": "all Expert heads neutral from cut; Single 141 live",
        "gate": GATE,
        "cpu_cap_each": cap,
        "budget_seconds": 160,
    }
    plan_hash = freeze(out / "plan.json", plan)
    histories, sources, rows = [], [], []
    with PackEnv(track=TRACK, racers=2, collisions=True, slipstream=True, workspace=ws) as env:
        env.reset(seed=RESET)
        if child_cpu() > 6:
            raise RuntimeError("setup exceeded CPU allowance")
        for delay, slot in product(DELAYS, SLOTS):
            history, source = scout(env, expert, rival, delay, slot)
            histories.append(history)
            if history["case"]:
                sources.append((history, source))
        panel_hash = freeze(out / "panel.json", {"plan_sha256": plan_hash, "histories": histories})
        for history, source in sources:
            row = evaluate(history, source, expert, rival)
            tape = actions.encode(source.commands[: history["case"]["cut"] + HORIZON]).tolist()
            row["tape_sha256"] = freeze(out / f"tape-{len(rows):02}.json", tape)
            rows.append(row)
    result = summarize(histories, rows)
    cpu = time.process_time() + child_cpu()
    freeze(
        out / "summary.json",
        {"panel_sha256": panel_hash, "cpu_seconds": cpu, "rows": rows, **result},
    )
    print(result, f"CPU seconds {cpu:.2f}")


if __name__ == "__main__":
    tyro.cli(run)
