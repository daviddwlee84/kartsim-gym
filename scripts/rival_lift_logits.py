"""Probe frozen Set action scores before contact by exchanging only measured peers."""

from __future__ import annotations

import time
from pathlib import Path

import grid_rival_lift as lift
import numpy as np
import torch
import tyro
from ground_loss import RUNS
from novel_roads import freeze
from pack_mixed_grid import drive
from road_vote import cpu_seconds
from student_state_rehearsal import read

from kartsim_gym import actions
from kartsim_gym.pack_env import PackEnv

ROOT = RUNS / "grid-rival-lift-r93"
REPORT = "3388992f16f138ff487ea5eefa60ab42e477105e946b7a94204ef15df81b854d"
EPS = 1e-5
LIMIT = 320
ARMS = ("visible", "visible_lift")
SIZES = (3, 5, 8)


def inputs():
    ws, parent, model, rival, refs = lift.inputs()
    source = read(ROOT / "summary.json", REPORT)
    rows = source["rows"]
    if read(ROOT / "plan.json", source["plan_sha256"]) != parent or any(
        source[k] != v for k, v in lift.summarize(rows).items()
    ):
        raise ValueError("R93 registration drift")
    for r, ref in zip(rows, refs, strict=True):
        if (r["size"], r["slot"]) != (ref["size"], ref["slot"]) or (
            r["event"] and r["details"]["visible"]["sha256"] != ref["sha256"]
        ):
            raise ValueError("R79 reference drift")
    selected = [r for r in rows if r["event"] and r["spacing"] is not None]
    if len(selected) != 13 or any(r["modes"]["visible"]["response"] is not None for r in selected):
        raise ValueError("unexpected R93 response panel")
    plan = {
        k: parent[k] for k in ("pin", "track", "track_sha256", "parent", "adapter", "seed", "reset")
    }
    plan.update(
        r93=REPORT,
        pairs=[[r["size"], r["slot"]] for r in selected],
        eps=EPS,
        heads=list(actions.HEAD_NAMES),
        cpu_limit=LIMIT,
        gate="In each size require the same head across at least two slots with max centered change above epsilon at both anchors at the same offset. Presence must be exactly unchanged.",
    )
    return ws, plan, model, rival, selected


def offsets(records, slot, event):
    cut = event["cut"]
    for k in range(cut + 1, cut + lift.HOLD):
        for race in records:
            frame = race["frames"][k]
            for seat in (slot, event["rival"]):
                if not frame["active"][seat] or any(
                    frame[key][seat] != race["frames"][cut][key][seat]
                    for key in ("hits", "rescues")
                ):
                    return
        yield k


def capture(env, model, rival, row, arm):
    n, i = row["size"], row["slot"]
    path = (
        lift.grid.order.ROOT / f"{n}-{i}-set.json"
        if arm == "visible"
        else ROOT / f"{n}-{i}-{arm}.json"
    )
    record = read(path, row["details"][arm]["sha256"])
    agent = lift.Driver(model, rival, i, arm)
    seen = {}
    cut = row["event"]["cut"]

    def controller(obs):
        if cut <= agent.step < cut + lift.HOLD:
            seen[agent.step] = {k: v[i : i + 1].copy() for k, v in obs.items()}
        return agent(obs)

    if (
        drive(env, controller=controller, tape=record["commands"]) != record
        or agent.event != row["event"]
    ):
        raise ValueError("R93 replay drift")
    if (
        agent.proposals != row["details"][arm]["proposals"]
        or agent.speeds != row["details"][arm]["speeds"]
    ):
        raise ValueError("R93 rival drift")
    return record, seen


def contrasts(a, b):
    """Remove per-head offsets and compare top-two margins in the same units."""
    if any(np.shape(v) != (sum(actions.HEADS),) for v in (a, b)):
        raise ValueError("invalid logits shape")
    scores = np.asarray([a, b], dtype=np.float64)
    if not np.isfinite(scores).all():
        raise ValueError("invalid logits")
    result = {}
    for name, part in zip(
        actions.HEAD_NAMES, np.split(scores, np.cumsum(actions.HEADS)[:-1], axis=1), strict=True
    ):
        centered = part - part.mean(axis=1, keepdims=True)
        sorted_scores = np.sort(part, axis=1)
        result[name] = {
            "delta": float(np.abs(centered[1] - centered[0]).max()),
            "margins": (sorted_scores[:, -1] - sorted_scores[:, -2]).tolist(),
            "choices": part.argmax(axis=1).tolist(),
        }
    return result


def query(model, obs):
    logits, _ = model(model.encode(obs))
    return logits[0].detach().cpu().numpy().copy()


def probe(model, anchors, commands):
    if not np.array_equal(anchors[0]["mask"], anchors[1]["mask"]):
        raise ValueError("peer count drift")
    results = []
    for idx, ego in enumerate(anchors):
        variants = [{**ego, "peers": other["peers"]} for other in anchors]
        logits = [query(model, v) for v in variants]
        null = [query(model, {**v, "peers": np.zeros_like(v["peers"])}) for v in variants]
        if not np.array_equal(*null) or not np.isfinite(null[0]).all():
            raise ValueError("Presence null drift")
        stats = contrasts(*logits)
        choices = tuple(stats[h]["choices"][idx] for h in actions.HEAD_NAMES)
        if choices != actions.decode(commands[idx]):
            raise ValueError("factual command drift")
        results.append(
            {
                "scores": [x.tolist() for x in logits],
                "presence": [x.tolist() for x in null],
                "heads": stats,
            }
        )
    return results


def trial(env, model, rival, row):
    records, seen = zip(*(capture(env, model, rival, row, a) for a in ARMS), strict=True)
    slot = row["slot"]
    event = row["event"]
    cut = event["cut"]
    if any(not np.array_equal(v, seen[1][cut][k]) for k, v in seen[0][cut].items()):
        raise ValueError("opening observation drift")
    samples = []
    for k in offsets(records, slot, event):
        commands = [rec["commands"][k][slot] for rec in records]
        if commands[0] != commands[1]:
            raise ValueError("unexpected pre-impact response")
        anchors = probe(model, [s[k] for s in seen], commands)
        samples.append({"offset": k - cut, "command": commands[0], "anchors": anchors})
    return {
        "size": row["size"],
        "slot": slot,
        "cut": cut,
        "samples": samples,
        "steps": sum(len(r["commands"]) for r in records),
    }


def summarize(rows, pairs):
    if [[r["size"], r["slot"]] for r in rows] != pairs or len({tuple(p) for p in pairs}) != len(
        pairs
    ):
        raise ValueError("incomplete score panel")
    scores = {}
    for n in SIZES:
        group = [r for r in rows if r["size"] == n]
        counts = {}
        flips = 0
        for head in actions.HEAD_NAMES:
            hits = 0
            for r in group:
                found = False
                for sample in r["samples"]:
                    a, b = sample["anchors"]
                    metrics = [anchor["heads"][head] for anchor in (a, b)]
                    found |= min(v["delta"] for v in metrics) > EPS
                    flips += sum(v["choices"][0] != v["choices"][1] for v in metrics)
                hits += int(found)
            counts[head] = hits
        scores[str(n)] = {
            "slots": len(group),
            "samples": sum(len(r["samples"]) for r in group),
            "sensitive_slots": counts,
            "head_flips": flips,
            "pass": max(counts.values()) >= 2,
        }
    return {"scores": scores, "pass": all(v["pass"] for v in scores.values())}


@torch.inference_mode()
def run(out: Path):
    torch.set_num_threads(1)
    start = time.monotonic()
    out = out.resolve()
    if out.parent != RUNS or not out.name.startswith("rival-lift-logits-") or out.exists():
        raise ValueError("use a fresh runs/rival-lift-logits-* directory")
    ws, plan, model, rival, selected = inputs()
    out.mkdir(exist_ok=False)
    digest = freeze(out / "plan.json", plan)
    rows = []
    for n in SIZES:
        with PackEnv(track=plan["track"], racers=n, workspace=ws) as env:
            for row in selected:
                if row["size"] == n:
                    rows.append(trial(env, model, rival, row))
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
