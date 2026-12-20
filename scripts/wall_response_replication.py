"""Replicate the R64/R65 wall interventions on disjoint development proxies."""

from __future__ import annotations

import time
from itertools import product
from pathlib import Path

import torch
import transfer_wall_response as wall
import tyro
import width_transfer as r29
from ground_loss import RUNS
from novel_roads import freeze
from road_vote import cpu_seconds
from student_recovery_coverage import prefix
from student_state_rehearsal import read

from kartsim_gym import KARTSIM_COMMIT
from kartsim_gym.manifest import file_sha256

ARMS = ("held", "masked")
LIMIT = 540
R65 = "2984f47408a0ccfb2fc6c7c1dfe102d4a60d8d21aa1b6506d25bf71b442f3ec3"


def select(groups, ledger, training, previous, hashes):
    """Apply the original ordering only after excluding the first panel's families."""
    proxies = {r["id"]: r["proxy"] for r in ledger}
    if (
        len(proxies) != len(ledger)
        or not (set(training) | set(groups)) <= proxies.keys()
        or set(groups) != set(hashes)
        or not set(previous) <= groups.keys()
        or any(hashes[t] != h for t, h in previous.items())
    ):
        raise ValueError("inconsistent development inventory")
    blocked = set(training) | set(previous)
    used = {proxies[t] for t in blocked} | {groups[t]["proxy"] for t in blocked if t in groups}
    excluded_bytes = set(training.values()) | set(previous.values())
    candidates = {
        t: g
        for t, g in groups.items()
        if t not in blocked
        and hashes[t] not in excluded_bytes
        and not used.intersection((proxies[t], g["proxy"]))
    }
    selected = r29.select(candidates, ledger, training)
    if len({hashes[t] for t in selected}) != 10:
        raise ValueError("duplicate selected layout bytes")
    return {t: hashes[t] for t in selected}


def inputs():
    panels = {m: wall.transfer.inputs(m) for m in wall.MODELS}
    stock, source, _, _ = panels[wall.MODELS[0]]
    if any(spec != source for _, spec, _, _ in panels.values()):
        raise ValueError("student panel drift")
    prior = wall.r64_controls(source)
    r65 = read(RUNS / "wall-flag-ablation-r65/summary.json", R65)
    if len(r65["rows"]) != len(prior) or any(
        r["live"] != p["live"] for r, p in zip(r65["rows"], prior.values(), strict=True)
    ):
        raise ValueError("original controls differ")
    _, groups, catalog, training = r29.panel(RUNS / "fold-screen-a", RUNS / "fold-drive-a")
    ledger = read(RUNS / "fold-audit.json", r29.LEDGER)["ledger"]
    if (
        len(groups) != 59
        or len(training) != 16
        or training != source["excluded"]
        or list(source["tracks"]) != r29.select(groups, ledger, training)
    ):
        raise ValueError("unexpected first panel")
    hashes = {r["track"]: r["track_sha256"] for r in catalog}
    tracks = select(groups, ledger, training, source["tracks"], hashes)
    plan = {
        "pin": KARTSIM_COMMIT,
        "ledger": r29.LEDGER,
        "r29": wall.transfer.ARCHIVE,
        "r64": wall.REFERENCE,
        "r65": R65,
        "training": training,
        "previous": source["tracks"],
        "tracks": tracks,
        "groups": {t: groups[t] for t in tracks},
        "models": {m: source["models"][m] for m in wall.MODELS},
        "steps": wall.HOLD,
        "column": wall.WALL,
        "engine": "js",
        "reset": 999,
        "kart": 0,
        "cpu_limit": LIMIT,
        "gate": "Each contrast and seed needs at least four changed pairs, more Live-only strict finishes than losses and no additional Live rescues.",
    }
    return stock, plan, {m: p[3] for m, p in panels.items()}


def trial(ledger, model, track, policy):
    live, history, tape, _ = ledger.drive(track, model, policy, "live")
    cut, status = wall.select(history, live["events"])
    item = {"model": model, "track": track, "cut": cut, "status": status, "live": live}
    if cut is not None:
        live["prefix"] = prefix(history, cut)
    if status == "ready":
        for arm in ARMS:
            result = ledger.branch(item, tape, policy, arm)
            item[arm] = result[arm]
            item[arm + "_status"] = result["status"]
            if arm == "masked":
                item.update(flags=result["flags"], changes=result["changes"])
    return item


def summarize(rows, tracks):
    for r in rows:
        if r["status"] not in ("ready", "miss", "assisted", "short"):
            raise ValueError("invalid eligibility")
        for arm in ARMS:
            if (arm in r) != (r["status"] == "ready") or (arm + "_status" in r) != (arm in r):
                raise ValueError("unpaired intervention")
            if arm in r and r[arm + "_status"] not in ("short", "noop", "changed"):
                raise ValueError("invalid branch status")
    results = {}
    for arm in ARMS:
        pairs = [{**r, "status": r.get(arm + "_status", r["status"])} for r in rows]
        results[arm] = wall.summarize(pairs, tracks, alternative=arm)
    return {"contrasts": results, "pass": all(r["pass"] for r in results.values())}


@torch.inference_mode()
def run(out: Path):
    start = time.monotonic()
    torch.set_num_threads(1)
    out = out.resolve()
    if out.parent != RUNS or not out.name.startswith("wall-response-replication-") or out.exists():
        raise ValueError("use a fresh runs/wall-response-replication-* directory")
    stock, plan, policies = inputs()
    out.mkdir(exist_ok=False)
    digest = freeze(out / "plan.json", plan)
    print("Frozen before driving:", digest, list(plan["tracks"]), flush=True)
    ledger = wall.ReplayLedger(out, plan["tracks"], stock, LIMIT)
    rows = [trial(ledger, m, t, policies[m]) for m, t in product(wall.MODELS, plan["tracks"])]
    result = summarize(rows, plan["tracks"])
    if ledger.races != 30 + 2 * sum(r["status"] == "ready" for r in rows):
        raise ValueError("wrong race count")
    cpu = cpu_seconds()
    if cpu >= LIMIT:
        raise RuntimeError("CPU allowance exhausted")
    print(
        freeze(
            out / "summary.json",
            {
                "plan_sha256": digest,
                "counters_sha256": file_sha256(out / wall.LOG),
                "rows": rows,
                "races": ledger.races,
                **result,
                "cpu_s": cpu,
                "wall_s": time.monotonic() - start,
            },
        ),
        result,
    )


if __name__ == "__main__":
    tyro.cli(run)
