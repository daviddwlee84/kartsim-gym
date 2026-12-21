"""R95: choose between verified R88 branches using only first-contact clearance."""

from __future__ import annotations

import hashlib
import time
from pathlib import Path

import numpy as np
import steering_abstention as prior
import steering_retention as retention
import torch
import tyro
from ground_loss import ROOT, RUNS
from novel_roads import freeze
from road_vote import cpu_seconds
from stall_trace import budget
from transfer_wall_response import MODELS, WALL, strict

from kartsim_gym import evaluate, observation
from kartsim_gym.backend import KRL1Process
from kartsim_gym.config import EnvConfig

ANGLES = (12, 25, 40)
LIMIT = 120
NOTE = ROOT / "docs/research/first-contact-abstention.md"


def registration(source):
    protocol = NOTE.read_text(encoding="utf-8").split("## Frozen protocol\n")[1].split("\n## ")[0]
    return {
        **source,
        "protocol": protocol.strip(),
        "cpu_limit": LIMIT,
        "rule": "First pre-action wall_contact only. Right iff right > left; nonzero drop counts zero. Otherwise Live, including no contact.",
        "right_degrees": list(ANGLES),
        "left_degrees": [-a for a in ANGLES],
        "gate": "48/48 strict clean finishes and all 3/3 R88 conversions.",
    }


def clearance(obs, sign):
    return sum(
        float(obs[observation.index(f"ray{sign * a:+d}_distance")])
        for a in ANGLES
        if obs[observation.index(f"ray{sign * a:+d}_drop")] == 0
    )


def prefix(proc, tape, flags, cut):
    """Stop before issuing command `cut`, including when the reset itself is flagged."""
    obs = proc.reset()[0]
    commands = bytearray()
    observed = []
    for i in range(cut + 1):
        if not np.isfinite(obs).all():
            raise ValueError("nonfinite stock observation")
        observed.append(bool(obs[WALL]))
        if observed[-1] != flags[i] or observed[-1] != (i == cut):
            raise ValueError("first contact prefix drift")
        if i == cut:
            break
        commands.append(tape[i])
        block = proc.step(np.asarray([tape[i]], dtype=np.uint8))
        if block.done[0] or block.steps[0] != i + 1:
            raise ValueError("invalid stock prefix step")
        obs = block.obs[0]
    return {
        "commands_sha256": hashlib.sha256(commands).hexdigest(),
        "flags": observed,
        "observation": obs.tolist(),
    }


def trial(stock, out, old, flags, tape):
    model, track, cut = old["model"], old["track"], old["cut"]
    left = right = digest = None
    arm = "live"
    if cut is not None:
        budget(LIMIT - 10)
        with KRL1Process(
            stock, track, 1, evaluate.EVAL_SEED, EnvConfig(), mode="eval", engine="js", log_dir=out
        ) as proc:
            record = prefix(proc, tape, flags, cut)
        digest = freeze(out / f"{model}-{track}-prefix.json", record)
        obs = record["observation"]
        left, right = clearance(obs, -1), clearance(obs, 1)
        if right > left:
            arm = "right"
    return {
        "model": model,
        "track": track,
        "cut": cut,
        "prefix_sha256": digest,
        "left": left,
        "right": right,
        "arm": arm,
        "changes": old["changes"] if arm == "right" else [],
        "selected": old[arm],
    }


def summarize(rows, panel, clean):
    retention.summarize([old for old, _, _ in panel], clean)
    for row, (old, _, _) in zip(rows, panel, strict=True):
        right = row["cut"] is not None and row["right"] > row["left"]
        if (
            any(row[k] != old[k] for k in ("model", "track", "cut"))
            or row["arm"] != ("right" if right else "live")
            or row["selected"] != old[row["arm"]]
            or row["changes"] != (old["changes"] if right else [])
        ):
            raise ValueError("unmatched R88 selection")
    targets, controls = rows[:3], rows[3:]
    conversions = [r["model"] for r in targets if r["arm"] == "right"]
    losses = [[r["model"], r["track"]] for r in controls if not strict(r["selected"])]
    return {
        "strict": len(controls) - len(losses),
        "losses": losses,
        "conversions": conversions,
        "no_contact": sum(r["cut"] is None for r in rows),
        "abstained": sum(r["arm"] == "live" and r["cut"] is not None for r in rows),
        "noop": sum(r["arm"] == "right" and not r["changes"] for r in rows),
        "changed": sum(bool(r["changes"]) for r in rows),
        "pass": not losses and conversions == list(MODELS),
    }


@torch.inference_mode()
def run(out: Path):
    start = time.monotonic()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    out = out.resolve()
    if out.parent != RUNS or not out.name.startswith("first-contact-abstention-") or out.exists():
        raise ValueError("use a fresh runs/first-contact-abstention-* directory")
    stock, source, _, panel = prior.inputs()
    plan = registration(source)
    out.mkdir(exist_ok=False)
    digest = freeze(out / "plan.json", plan)
    print("plan", digest, flush=True)
    rows = [trial(stock, out, *entry) for entry in panel]
    result = summarize(rows, panel, plan["clean"])
    if result["no_contact"] != 12:
        raise ValueError("unexpected contact panel")
    budget(LIMIT)
    summary = {
        "plan_sha256": digest,
        "rows": rows,
        **result,
        "prefixes": sum(r["prefix_sha256"] is not None for r in rows),
        "new_decisions": sum(r["cut"] or 0 for r in rows),
        "cpu_s": cpu_seconds(),
        "wall_s": time.monotonic() - start,
    }
    print(freeze(out / "summary.json", summary), result)


if __name__ == "__main__":
    tyro.cli(run)
