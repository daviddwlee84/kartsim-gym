"""Attribute factual pre-impact action margins to the solo actor and Set corrections."""

from __future__ import annotations

import time
from pathlib import Path
from statistics import mean

import numpy as np
import rival_lift_logits as probe
import torch
import tyro
from ground_loss import RUNS
from novel_roads import freeze
from road_vote import cpu_seconds
from student_state_rehearsal import read

from kartsim_gym import actions
from kartsim_gym.pack_env import PackEnv
from kartsim_gym.protocol import OBS_DIM

ROOT = RUNS / "rival-lift-logits-r96"
REPORT = "61523134f497840ad9245497470501de71aa704ddde44091e6e111be523451fc"
LIMIT = 320
COUNTS = {3: 26, 5: 56, 8: 102}
TERMS = ("solo", "presence", "measurement", "gap")


def inputs():
    ws, old, model, rival, selected = probe.inputs()
    source = read(ROOT / "summary.json", REPORT)
    if read(ROOT / "plan.json", source["plan_sha256"]) != old or any(
        source[k] != v for k, v in probe.summarize(source["rows"], old["pairs"]).items()
    ):
        raise ValueError("R96 registration drift")
    plan = {
        **old,
        "r96": REPORT,
        "cpu_limit": LIMIT,
        "gate": "At every grid size, require solo > half of the factual acceleration gap on both branches at >=90% of offsets. Ties do not count.",
    }
    return ws, plan, model, rival, selected, source["rows"]


def attribute(solo, presence, full):
    """Freeze factual ranks first. Negative contributions oppose the final choice."""
    values = np.asarray([solo, presence, full], dtype=np.float64)
    if values.shape != (3, sum(actions.HEADS)) or not np.isfinite(values).all():
        raise ValueError("invalid score vectors")
    heads = {}
    for name, part in zip(
        actions.HEAD_NAMES, np.split(values, np.cumsum(actions.HEADS)[:-1], axis=1), strict=True
    ):
        winner, runner = np.argsort(-part[2], kind="stable")[:2].tolist()
        base, masked, gap = (part[:, winner] - part[:, runner]).tolist()
        heads[name] = {
            "winner": winner,
            "runner": runner,
            "solo": base,
            "presence": masked - base,
            "measurement": gap - masked,
            "gap": gap,
            "solo_choice": int(part[0].argmax()),
        }
    return heads


def decompose(model, obs, anchor, index):
    encoded = model.encode(obs)
    blank = model.encode({**obs, "peers": np.zeros_like(obs["peers"])})
    solo = model.base.actor(encoded[:, :OBS_DIM])
    raw = model.adapter(encoded)[:, :-1]
    masked = model.adapter(blank)[:, :-1]
    for correction, expected in (
        (raw, anchor["scores"][index]),
        (masked, anchor["presence"][index]),
    ):
        if (solo + correction)[0].tolist() != expected:
            raise ValueError("R96 logits do not reconstruct")
    values = solo[0].tolist()
    heads = attribute(values, anchor["presence"][index], anchor["scores"][index])
    for name, h in heads.items():
        if (
            h["gap"] != anchor["heads"][name]["margins"][index]
            or h["winner"] != anchor["heads"][name]["choices"][index]
        ):
            raise ValueError("factual ranking drift")
    return {"base": values, "heads": heads}


def trial(env, model, rival, row, reference):
    records, seen = zip(
        *(probe.capture(env, model, rival, row, a) for a in probe.ARMS), strict=True
    )
    slot = row["slot"]
    event = row["event"]
    if (row["size"], slot, event["cut"]) != (
        reference["size"],
        reference["slot"],
        reference["cut"],
    ):
        raise ValueError("wrong approach")
    samples = []
    for k, old in zip(probe.offsets(records, slot, event), reference["samples"], strict=True):
        obs = [s[k] for s in seen]
        commands = [r["commands"][k][slot] for r in records]
        if (
            commands != [old["command"]] * 2
            or k - event["cut"] != old["offset"]
            or probe.probe(model, obs, commands) != old["anchors"]
        ):
            raise ValueError("R96 sample drift")
        parts = [decompose(model, x, old["anchors"][i], i) for i, x in enumerate(obs)]
        samples.append({"offset": old["offset"], "parts": parts})
    return {
        "size": row["size"],
        "slot": slot,
        "samples": samples,
        "steps": sum(len(r["commands"]) for r in records),
    }


def head_score(pairs):
    if not pairs or any(len(pair) != 2 for pair in pairs):
        raise ValueError("missing paired scores")
    for pair in pairs:
        for h in pair:
            if h["gap"] < 0 or not np.isclose(
                h["gap"], h["solo"] + h["presence"] + h["measurement"], rtol=0, atol=1e-10
            ):
                raise ValueError("invalid margin sum")
    dominant = sum(all(h["gap"] > 0 and 2 * h["solo"] > h["gap"] for h in pair) for pair in pairs)
    return {
        "dominant": dominant,
        "pass": 10 * dominant >= 9 * len(pairs),
        "solo_disagrees": sum(any(h["solo_choice"] != h["winner"] for h in pair) for pair in pairs),
        "means": {k: mean((a[k] + b[k]) / 2 for a, b in pairs) for k in TERMS},
    }


def summarize(rows, panel):
    if [[r["size"], r["slot"]] for r in rows] != panel or len(set(map(tuple, panel))) != 13:
        raise ValueError("incomplete R96 grid")
    scores = {}
    for n, count in COUNTS.items():
        samples = [s["parts"] for r in rows if r["size"] == n for s in r["samples"]]
        if len(samples) != count:
            raise ValueError("incomplete offsets")
        scores[str(n)] = {
            h: head_score([[p["heads"][h] for p in pair] for pair in samples])
            for h in actions.HEAD_NAMES
        }
    return {"scores": scores, "pass": all(s["accel"]["pass"] for s in scores.values())}


@torch.inference_mode()
def run(out: Path):
    torch.set_num_threads(1)
    start = time.monotonic()
    out = out.resolve()
    if out.parent != RUNS or not out.name.startswith("rival-margin-source-") or out.exists():
        raise ValueError("use a fresh runs/rival-margin-source-* directory")
    ws, plan, model, rival, selected, original = inputs()
    out.mkdir(exist_ok=False)
    digest = freeze(out / "plan.json", plan)
    rows = []
    for n in COUNTS:
        with PackEnv(track=plan["track"], racers=n, workspace=ws) as env:
            for r, old in zip(selected, original, strict=True):
                if r["size"] == n:
                    rows.append(trial(env, model, rival, r, old))
        if cpu_seconds() >= LIMIT:
            raise RuntimeError("CPU allowance exhausted")
    result = summarize(rows, plan["pairs"])
    print(
        freeze(
            out / "summary.json",
            {
                "plan_sha256": digest,
                "rows": rows,
                **result,
                "cpu_s": cpu_seconds(),
                "wall_s": time.monotonic() - start,
            },
        ),
        result["pass"],
    )


if __name__ == "__main__":
    tyro.cli(run)
