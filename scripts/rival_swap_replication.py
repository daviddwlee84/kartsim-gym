"""R109: fresh target-only swaps under a hard cap including both branches."""

import time
from pathlib import Path

import rival_exceed_fork as fork
import rival_fresh_approaches as fresh
import rival_late_attribution as swap
import torch
import tyro
from calibrate_passes import exported
from novel_roads import freeze
from rival_residual_scale import RUNS, checked
from road_vote import cpu_seconds

from kartsim_gym import actions
from kartsim_gym.pack_env import PackEnv

ROOT = RUNS / "rival-exceed-fork-r108"
REPORT = "261c5b62c4dc2eeb8a5bab15bb202a355678348a3d881372bccd6cc76d67fbac"
SHA = "3e5e2cbb91a96725500922e658cf0287a58e5e41fa7d7c7f140147b85a357c28"
CAP = 36
GATE = "For each head require both fixed-ego swaps to follow the opposite factual winner at the first common command divergence and no divergence under any R107 null. Report later reciprocal changes separately. Keep the R106 coverage gate."


def schedule():
    return [{**s, "opponent": "eight-143"} for s in fresh.schedule() if s["opponent"] == "eight"]


def register(archive):
    ws, old, model, _, excluded = fresh.register(archive)
    prior = checked(swap.ROOT / "summary.json", swap.REPORT)
    if (
        checked(swap.ROOT / "plan.json", prior["plan_sha256"]) != old
        or SHA in old["rivals"].values()
    ):
        raise ValueError("R106 registration drift")
    last = checked(ROOT / "summary.json", REPORT)
    if (
        not fork.passes(last["rows"])
        or checked(ROOT / "plan.json", last["plan_sha256"])["r107"] != fork.REPORT
    ):
        raise ValueError("R108 drift")
    fixed = {r["fixed"] for r in prior["rows"]}
    excluded.update(r["opening"] for r in prior["rows"] if r["opening"])
    starts = schedule()
    if len(fixed) != 36 or len(excluded) != 30 or 2 * len(starts) > CAP:
        raise ValueError("history or budget mismatch")
    rival = exported(archive / "r14-paired-a/out/study/eight/actor.pt", SHA)
    plan = {
        **old,
        "starts": starts,
        "rivals": {"eight-143": SHA},
        "excluded": sorted(excluded),
        "fixed_excluded": sorted(fixed),
        "reset_cap": CAP,
        "r106": swap.REPORT,
        "r107": fork.REPORT,
        "r108": REPORT,
        "attribution": GATE,
        "eps": swap.logits.EPS,
    }
    return ws, plan, model, rival


def attribution(samples):
    stats = swap.metrics(samples)
    first = None
    direct = []
    hits = []
    for s in samples:
        if s["unresolved"]:
            continue
        a, b = (s[k]["choices"] for k in ("normal", "lift"))
        if a["factual"] != b["factual"] and first is None:
            first = s["offset"]
        for h in actions.HEAD_NAMES:
            if swap.follows(s, h) and all(a[k][h] == b[k][h] for k in swap.NULLS):
                hits.append([s["offset"], h])
                if s["offset"] == first and not stats["unresolved"]:
                    direct.append(h)
    return {**stats, "first": first, "direct": direct, "all_hits": hits}


def summarize(rows, plan):
    starts = plan["starts"]
    if [{k: r[k] for k in starts[0]} for r in rows] != starts:
        raise ValueError("schedule drift")
    paired = [r for r in rows if r["status"] == "paired"]
    for key, prior in [("fixed", "fixed_excluded"), ("opening", "excluded")]:
        ids = {r[key] for r in paired}
        if len(ids) != len(paired) or ids.intersection(plan[prior]):
            raise ValueError("history overlap")
    probes = [r["probe"] for r in paired if r["usable"]]
    groups = {"all": fresh.summarize_group(rows)}
    for key, values in [("track", fresh.ROADS), ("size", fresh.SIZES)]:
        for v in values:
            groups[str(v)] = fresh.summarize_group([r for r in rows if r[key] == v])
    counts = {
        h: {
            k: sum(bool(p[h][k]) for p in probes)
            for k in ("sensitive", "normal_flip", "lift_flip", "follows")
        }
        for h in actions.HEAD_NAMES
    }
    for h in counts:
        counts[h]["direct"] = sum(h in p["direct"] for p in probes)
    return {
        "resets": len(rows) + len(paired),
        "groups": groups,
        "heads": counts,
        "coverage": all(groups[str(n)]["usable"] >= 2 for n in fresh.SIZES),
        "direct_events": sum(bool(p["direct"]) for p in probes),
    }


class Budget:
    def __init__(self, cap=CAP):
        self.cap = cap
        self.used = 0

    def branch(self, env, seats, stream, model, rival, s, arm, ref=None):
        if self.used >= self.cap:
            raise ValueError("reset cap reached")
        self.used += 1
        # Absolute indices allow capture during the first screen, without a replay.
        observer = swap.Capture(
            env,
            seats,
            {
                **s,
                "event": {"cut": 0},
                "offsets": range(fresh.lift.grid.CUT, fresh.CAP + fresh.WINDOW),
            },
        )
        record = fresh.simulate(observer, stream, model, rival, s, arm, ref)
        return record, observer.seen


def trial(budget, env, seats, stream, model, rival, s, fixed, seen, out):
    a, left = budget.branch(env, seats, stream, model, rival, s, "normal")
    row = {**s, **{k: a[k] for k in ("opening", "fixed", "event", "steps")}}
    records = {"normal": a}
    overlap = a["fixed"] in fixed or a["opening"] in seen
    if a["fixed"]:
        fixed.add(a["fixed"])
    if a["opening"]:
        seen.add(a["opening"])
    if overlap:
        row["status"] = "overlap"
    elif not a["event"]:
        row["status"] = "retired" if not all(a["frames"][-1]["active"]) else "miss"
    else:
        b, right = budget.branch(env, seats, stream, model, rival, s, "lift", a)
        records["lift"] = b
        i = s["slot"]
        row.update(status="paired", **fresh.compare(a, b, i))
        if row["usable"]:
            cut = a["event"]["cut"]
            samples = [
                swap.sample(
                    model,
                    [left[cut + k], right[cut + k]],
                    a["event"]["rival"],
                    [a["commands"][k][i], b["commands"][k][i]],
                    k,
                )
                for k in row["offsets"]
            ]
            row["probe"] = attribution(samples)
            records["samples"] = samples
    row["sha256"] = freeze(out / f"{s['track']}-{s['size']}-{s['slot']}.json", records)
    return row


@torch.inference_mode()
def run(out: Path, archive: Path = RUNS):
    torch.set_num_threads(1)
    start = time.monotonic()
    out = out.resolve()
    if out.parent != RUNS or not out.name.startswith("rival-swap-replication-"):
        raise ValueError("use a fresh runs/rival-swap-replication-* directory")
    ws, plan, model, rival = register(archive)
    out.mkdir(exist_ok=False)
    digest = freeze(out / "plan.json", plan)
    traced = swap.SeatTrace(ws.upstream, ws.root, ws.node_bin)
    rows = []
    fixed, seen = set(plan["fixed_excluded"]), set(plan["excluded"])
    budget = Budget()
    for road in fresh.ROADS:
        for n in fresh.SIZES:
            traced.trace = out / f"{road}-{n}-ticks.jsonl"
            traced.seats = out / f"{road}-{n}-seats.jsonl"
            traced.trace.touch(exist_ok=False)
            traced.seats.touch(exist_ok=False)
            with (
                traced.trace.open() as stream,
                traced.seats.open() as seats,
                PackEnv(track=road, racers=n, workspace=traced) as env,
            ):
                for s in plan["starts"]:
                    if (s["track"], s["size"]) == (road, n):
                        rows.append(
                            trial(budget, env, seats, stream, model, rival, s, fixed, seen, out)
                        )
                if stream.read() or seats.read():
                    raise ValueError("extra telemetry")
            if cpu_seconds() >= fresh.LIMIT:
                raise RuntimeError("CPU cap reached")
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
        result["heads"],
    )


if __name__ == "__main__":
    tyro.cli(run)
