"""R110: separately preregistered eight-kart panel with no replacement starts."""

import time
from pathlib import Path

import rival_fresh_approaches as fresh
import rival_late_attribution as swap
import rival_swap_replication as replication
import torch
import tyro
from calibrate_passes import exported
from novel_roads import freeze
from rival_residual_scale import RUNS, checked
from road_vote import cpu_seconds

from kartsim_gym import actions
from kartsim_gym.pack_env import PackEnv

ROOT = RUNS / "rival-swap-replication-r109"
REPORT = "a620780a1635d590566c1aa89ce92feb76fb7afbf8caf8f7055c859eccc98d57"
SHA = "e08c0e9d2f9a6d8b1895fbbc0e2e0aba282ef94227bc4a8f94744b10ec4e70d0"
CAP = 20


def schedule():
    return [
        {"track": road, "size": 8, "opponent": "eight-141", "slot": i}
        for road in ("china_R07", "wkc_R04")
        for i in (1, 2, 3, 5, 6)
    ]


def registration(archive):
    ws, old, model, _, _ = fresh.register(archive)
    prior = checked(ROOT / "summary.json", REPORT)
    plan = checked(ROOT / "plan.json", prior["plan_sha256"])
    if (
        prior["coverage"]
        or plan["r106"] != swap.REPORT
        or SHA in (*old["rivals"].values(), *plan["rivals"].values())
        or any(
            plan[k] != old[k]
            for k in (
                "roads",
                "trigger",
                "intervention",
                "window",
                "pin",
                "parent",
                "adapter",
                "seed",
                "reset",
            )
        )
    ):
        raise ValueError("R109 registration drift")
    fixed = set(plan["fixed_excluded"]) | {r["fixed"] for r in prior["rows"]}
    openings = set(plan["excluded"]) | {r["opening"] for r in prior["rows"] if r["opening"]}
    if len(fixed) != 54 or len(openings) != 39 or fresh.CAP != 1024 or fresh.WINDOW != 96:
        raise ValueError("history or window drift")
    rival = exported(archive / "r14-counterpart-a/out/study/eight/actor.pt", SHA)
    rules = {
        **plan,
        "study": "R110",
        "starts": schedule(),
        "rivals": {"eight-141": SHA},
        "reset_cap": CAP,
        "excluded": sorted(openings),
        "fixed_excluded": sorted(fixed),
        "overlap": "Check all 54 previous fixed prefixes and 39 approach hashes, and every earlier R110 prefix or approach. Skip overlaps, no replacement.",
        "primary": "Proportion of usable approaches with any target-only Exceed winner flip at either fixed ego anchor at any common pre-contact offset. Count each event once. Report unresolved separately; no usable events means undefined.",
        "attribution": "Also report R109 first factual divergence with reciprocal target swaps and agreeing target-mask, target-zero, all-zero and solo controls, separately for each head.",
        "controls": "Restore original row and verify logits and commands, then require target masking to eliminate score differences. Centered sensitivity >1e-5 on both anchors at one common offset.",
        "exposure": "Count usable approaches including offset 46; separately report earlier contact with no post-edit offset, and all contact-censored windows.",
        "gate": "At least two usable events in R110 alone. Screen all ten even if met; no additions or pooling with R109.",
        "r109": REPORT,
    }
    return ws, rules, model, rival


def group(rows):
    result = fresh.summarize_group(rows)
    usable = [r for r in rows if r.get("usable")]
    result["at46"] = sum(46 in r["offsets"] for r in usable)
    result["early"] = sum(r.get("stop") == "contact" and not r["offsets"] for r in rows)
    result["contact_stop"] = sum(r.get("stop") == "contact" for r in rows)
    probes = [r["probe"] for r in usable]
    result["unresolved"] = sum(p["unresolved"] for p in probes)
    result["heads"] = {}
    for h in actions.HEAD_NAMES:
        flips = sum(bool(p[h]["normal_flip"] or p[h]["lift_flip"]) for p in probes)
        result["heads"][h] = {
            "events": flips,
            "rate": flips / len(usable) if usable else None,
            "reciprocal": sum(bool(p[h]["follows"]) for p in probes),
            "direct": sum(h in p["direct"] for p in probes),
            "sensitive": sum(bool(p[h]["sensitive"]) for p in probes),
        }
    return result


def summarize(rows, plan):
    if (
        plan["starts"] != schedule()
        or [{k: r[k] for k in schedule()[0]} for r in rows] != schedule()
    ):
        raise ValueError("incomplete schedule")
    fixed, seen = set(plan["fixed_excluded"]), set(plan["excluded"])
    for r in rows:
        overlap = r["fixed"] in fixed or r["opening"] in seen
        if overlap != (r["status"] == "overlap"):
            raise ValueError("history mismatch")
        if r["fixed"]:
            fixed.add(r["fixed"])
        if r["opening"]:
            seen.add(r["opening"])
    groups = {"all": group(rows)}
    for road in fresh.ROADS:
        groups[road] = group([r for r in rows if r["track"] == road])
    return {
        "groups": groups,
        "resets": len(rows) + groups["all"]["paired"],
        "coverage": groups["all"]["usable"] >= 2,
    }


@torch.inference_mode()
def run(out: Path, archive: Path = RUNS, digest: str | None = None):
    """Without --digest write only the plan. Supply the printed SHA256 to run once."""
    torch.set_num_threads(1)
    start = time.monotonic()
    out = out.resolve()
    if out.parent != RUNS or not out.name.startswith("rival-eight-coverage-"):
        raise ValueError("use a fresh runs/rival-eight-coverage-* directory")
    ws, plan, model, rival = registration(archive)
    if digest is None:
        out.mkdir(exist_ok=False)
        print(freeze(out / "plan.json", plan))
        return
    if checked(out / "plan.json", digest) != plan:
        raise ValueError("plan drift")
    (out / "started").touch(exist_ok=False)
    traced = swap.SeatTrace(ws.upstream, ws.root, ws.node_bin)
    fixed, seen = set(plan["fixed_excluded"]), set(plan["excluded"])
    budget = replication.Budget(CAP)
    rows = []
    for road in fresh.ROADS:
        traced.trace = out / f"{road}-ticks.jsonl"
        traced.seats = out / f"{road}-seats.jsonl"
        traced.trace.touch(exist_ok=False)
        traced.seats.touch(exist_ok=False)
        with (
            traced.trace.open() as stream,
            traced.seats.open() as seats,
            PackEnv(track=road, racers=8, workspace=traced) as env,
        ):
            for s in plan["starts"]:
                if s["track"] == road:
                    rows.append(
                        replication.trial(
                            budget, env, seats, stream, model, rival, s, fixed, seen, out
                        )
                    )
            if stream.read() or seats.read():
                raise ValueError("extra telemetry")
        if cpu_seconds() >= fresh.LIMIT:
            raise RuntimeError("CPU limit reached")
    result = summarize(rows, plan)
    if result["resets"] != budget.used:
        raise ValueError("reset accounting drift")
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
        result["resets"],
        result["coverage"],
        result["groups"]["all"]["heads"]["exceed"],
    )


if __name__ == "__main__":
    tyro.cli(run)
