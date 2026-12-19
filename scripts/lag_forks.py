"""Evaluate autonomous delayed starts separately from diagnostic common-history forks."""

from __future__ import annotations

import json
from pathlib import Path

import contact_response as cr
import torch
import tyro
from anchor_disagreement import policy as load_policy
from lag_score import ARMS, BASE, audit
from novel_roads import freeze

from kartsim_gym import KARTSIM_COMMIT, EnvConfig, KartSimEnv, runtime
from kartsim_gym.manifest import file_sha256

REFERENCE = "81d6b10dd93f2b25ad2bb3dd174682a9fed5d4228e2f940361e7ce4d98702e3d"


def progress(trace, cut):
    return {
        "finish": trace[-1].outcome == "finished",
        "triggered": cut is not None,
        "local": None if cut is None else cr.rf.score(trace, cut, trace)["local_100m"],
    }


def totals(rows):
    result = {}
    for arm in ARMS:
        cell = {}
        for mode, n in [("autonomous", 9), ("fork", 7)]:
            part = [r[mode][arm] for r in rows if mode in r]
            if len(part) != n:
                raise ValueError("missing scheduled branch")
            cell[mode] = {
                "starts": n,
                "finishes": sum(r["finish"] for r in part),
                "contacts": sum(r["triggered"] for r in part),
                "local": sum(r["local"] is True for r in part),
                "contact_finishes": sum(r["finish"] and r["triggered"] for r in part),
            }
        result[arm] = cell
    return result


def stale(policy, width=32):
    """Hold the first post-contact observation, then resume the same live actor."""
    first = None
    remaining = width

    def act(batch):
        nonlocal first, remaining
        if remaining > 0:
            if first is None:
                first = batch.copy()
            remaining -= 1
            return policy(first)
        return policy(batch)

    return act


def verify_feedback(env, model, trace, trigger):
    if trigger is None:
        return None
    held, _ = cr.ad.drive(env, stale(model), cr.PROFILE, "baseline", prefix=trace[:trigger])
    result = cr.contrast(trace, held, trigger)
    if held[trigger].proposed != trace[trigger].proposed:
        raise ValueError("initial post-contact input differs")
    return result


def run(
    study: Path,
    out: Path,
    init: Path = Path("runs/r3-inputs/eight.pt"),
    reference: Path = Path("runs/contact-response-v2/summary.json"),
    feedback_check: bool = False,
):
    torch.set_num_threads(1)
    if file_sha256(reference) != REFERENCE:
        raise ValueError("changed reference")
    old = json.loads(reference.read_text())
    tracks = tuple(dict.fromkeys((*BASE, *cr.TRACKS)))
    ws = runtime.workspace(tracks, auto_setup=False, allow_node_download=False)
    hashes = {t: file_sha256(ws.track_file(t)) for t in tracks}
    if ws.upstream.commit != KARTSIM_COMMIT or any(
        hashes[t] != old["track_hashes"][t] for t in cr.TRACKS
    ):
        raise ValueError("changed simulator")
    _, report = audit(study, hashes)
    parent = load_policy(init, cr.ad.PARENT, parent=True)
    models = {
        arm: load_policy(study / arm / "actor.pt", report[arm]["actor_sha256"]) for arm in ARMS
    }
    out.mkdir(parents=True, exist_ok=False)
    freeze(
        out / "plan.json",
        {
            "pin": KARTSIM_COMMIT,
            "reference": REFERENCE,
            "seed": cr.SEED,
            "trained": report,
            "gate": "more autonomous and fork finishes in both pairs",
            "lag": cr.LAG,
            "stale_steps": 32 if feedback_check else 0,
            "earlier_offset": 128 if feedback_check else None,
        },
    )
    rows = []
    for record in old["rows"]:
        track, kart, cut = record["track"], record["kart"], record["cut"]
        row = {"track": track, "kart": kart, "cut": cut, "autonomous": {}}
        with KartSimEnv(
            track,
            config=EnvConfig(kart=kart),
            mode="eval",
            engine="native",
            engine_fallback=False,
            workspace=ws,
            auto_setup=False,
        ) as env:
            baseline, info = cr.ad.drive(env, parent, cr.PROFILE, "baseline")
            expected = cr.outcome(baseline) if cut is None else cr.rf.score(baseline, cut, baseline)
            if info["first_trigger"] != cut or record["live"] != expected:
                raise ValueError("changed baseline")
            for arm, model in models.items():
                trace, events = cr.ad.drive(env, model, cr.PROFILE, "baseline")
                trigger = events["first_trigger"]
                row["autonomous"][arm] = {
                    **progress(trace, trigger),
                    **cr.outcome(trace),
                    "trigger": trigger,
                }
                if feedback_check:
                    row.setdefault("stale", {})[arm] = verify_feedback(env, model, trace, trigger)
                    if trigger is not None and trigger <= 128:
                        raise ValueError("not enough pre-contact history")
                    earlier = None if trigger is None else trigger - 128
                    row.setdefault("earlier", {})[arm] = verify_feedback(env, model, trace, earlier)
                if cut is not None:
                    branch, _ = cr.ad.drive(
                        env, model, cr.PROFILE, "baseline", prefix=baseline[:cut]
                    )
                    check = cr.contrast(baseline, branch, cut)
                    if check["prefix_sha256"] != record["prefix_sha256"]:
                        raise ValueError("changed prefix")
                    row.setdefault("fork", {})[arm] = {**progress(branch, cut), **check}
        rows.append(row)
    result = totals(rows)
    freeze(out / "summary.json", {"rows": rows, "totals": result})
    print(result)


if __name__ == "__main__":
    tyro.cli(run)
