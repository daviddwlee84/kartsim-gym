"""R106: first approaches on a fixed development grid, with no focal overrides."""

import hashlib
import time
from pathlib import Path
from statistics import mean

import grid_rival_lift as lift
import rival_coast_control as coast
import rival_contact_pairs as pairs
import rival_single_coast as single
import torch
import tyro
from calibrate_passes import exported
from family_audit import DEVELOPMENT
from grid_sweep import audit
from novel_roads import freeze
from pack_replay import snapshot
from pass_forks import checked as verify
from pass_forks import packet
from rival_residual_scale import RUNS, checked
from road_vote import cpu_seconds

from kartsim_gym import actions
from kartsim_gym.pack_env import PackEnv

ROADS = {
    "china_R07": "2fd938d2ea0135fcc49b112022808555d78693dd7a586fd1bac7cefc808f2e70",
    "wkc_R04": "607acf89fd01d4fbde1d4991c8d15e4f3d5c99565d8685a2ef62b75bda4efe4f",
}
RIVALS = {
    "single": "76be72ecc5db9417afec9e0d12045b34ea7deeee149d5ec75322a4160d945f2c",
    "eight": "21dde271e45151718b3c724c92588902dd96af9e43d3aef69116246b1b4145d7",
}
SIZES = (3, 5, 8)
CAP = 1024
WINDOW = 96
LIMIT = 180


def schedule():
    return [
        {"track": road, "size": n, "opponent": name, "slot": i}
        for road in ROADS
        for n in SIZES
        for name in RIVALS
        for i in (0, n // 2, n - 1)
    ]


def register(archive):
    ws, old, model, _, _ = coast.inputs(archive)
    if (
        not ROADS.keys() <= DEVELOPMENT
        or old["track"] in ROADS
        or old["track_sha256"] in ROADS.values()
        or old["parent"] in RIVALS.values()
    ):
        raise ValueError("old track or rival")
    for road, sha in ROADS.items():
        verify(ws.track_file(road), sha)
    rivals = {
        k: exported(archive / "r13-fresh-a/out/study" / k / "actor.pt", sha)
        for k, sha in RIVALS.items()
    }
    ref = checked(pairs.ROOT / "summary.json", pairs.REPORT)
    openings = {
        checked(
            pairs.ROOT / f"{r['size']}-{r['slot']}-normal-live.json", r["normal"]["live"]["sha256"]
        )["opening"]
        for r in ref["rows"]
    }
    if len(openings) != 13 or lift.grid.CUT != 128 or lift.HOLD != 16:
        raise ValueError("registration drift")
    plan = {k: old[k] for k in ("pin", "parent", "adapter", "seed", "reset")}
    plan.update(
        roads=ROADS,
        rivals=RIVALS,
        starts=schedule(),
        r101=pairs.REPORT,
        excluded=sorted(openings),
        cpu_limit=LIMIT,
        trigger="First pre-action observation at 128..1023: forward 4..15 m, abs lateral <=2.5 m, abs height <=1.5 m, closing >=0.5 m/s. Nearest first, unique reciprocal distance within 1 mm. Stop screening on any retirement.",
        intervention="Only rival Forward to Neutral at offsets 0..15. Require edit and lower mean forward speed at 1..15. Retain ineffective pairs.",
        window="96 decisions including trigger. From after first edit through 95, exclude first decision with focal or target contact, rescue or retirement in either arm and everything later. Also report through offset 15.",
        overlap="Reject R101 and within-panel exact pre-action opening hashes, and repeated initial 128-decision histories. No replacements.",
        gate="At least two unique effective approaches with nonempty common windows at each size. No selection on responses or future contacts.",
    )
    return ws, plan, model, rivals, openings


def simulate(
    env, stream, model, rival, start, branch, reference=None, *, window=WINDOW, probe=None
):
    i = start["slot"]
    obs, info = env.reset(seed=999)
    actor = lift.Driver(model, rival, i, coast.ARMS[branch])
    history = hashlib.sha256(packet(obs, info))
    fixed = None
    opening = None
    frames = []
    commands = []
    while actor.step < CAP or actor.event is not None:
        if actor.event is None and not obs["active"].all():
            break
        if actor.step == lift.grid.CUT:
            fixed = history.hexdigest()
        cmd = actor(obs)
        if actor.event is not None and probe is not None:
            probe(len(commands), obs, info, cmd)
        encoded = actions.encode(cmd).tolist()
        if actor.event is None:
            history.update(bytes(encoded))
        else:
            if not frames:
                opening = history.hexdigest()
                if reference is not None and (
                    opening != reference["opening"] or actor.event != reference["event"]
                ):
                    raise ValueError("paired prefix drift")
                frames.append(snapshot(info, obs["active"]))
            commands.append(encoded)
        obs, _, term, trunc, info = env.step(cmd)
        audit(obs, term, trunc)
        if actor.step != info["decision_id"]:
            raise ValueError("decision clock drift")
        if actor.event is None:
            history.update(packet(obs, info))
        else:
            frames.append(snapshot(info, obs["active"]))
            if (
                len(commands) == window
                or not obs["active"][i]
                or not obs["active"][actor.event["rival"]]
            ):
                break
    if not frames:
        frames.append(snapshot(info, obs["active"]))
    ticks = pairs.read_ticks(stream, {"frames": frames}, start["size"])
    return {
        "event": actor.event,
        "opening": opening,
        "fixed": fixed,
        "steps": actor.step,
        "commands": commands,
        "frames": frames,
        "ticks": ticks,
        "speeds": actor.speeds,
        "proposals": actor.proposals,
        "outcomes": info["outcome"].tolist(),
    }


def verify_lift(a, b, j):
    if (
        not a["event"]
        or a["event"] != b["event"]
        or a["opening"] != b["opening"]
        or a["fixed"] != b["fixed"]
    ):
        raise ValueError("unmatched approaches")
    edits = []
    for rec in (a, b):
        for k, p in enumerate(rec["proposals"]):
            expected = list(actions.decode(p))
            if rec is b and expected[1] == 1:
                edits.append(k)
                expected[1] = 0
            if tuple(expected) != actions.decode(rec["commands"][k][j]):
                raise ValueError("rival proposal drift")
    if not edits:
        if a != b:
            raise ValueError("no-op drift")
    else:
        k = edits[0]
        if (
            a["commands"][:k] != b["commands"][:k]
            or a["frames"][: k + 1] != b["frames"][: k + 1]
            or a["commands"][k][j] != b["proposals"][k]
            or [
                s
                for s, (x, y) in enumerate(zip(a["commands"][k], b["commands"][k], strict=True))
                if x != y
            ]
            != [j]
        ):
            raise ValueError("first edit drift")
    speed = (
        mean(y - x for x, y in zip(a["speeds"][1:], b["speeds"][1:], strict=True))
        if len(a["speeds"]) == len(b["speeds"]) == lift.HOLD
        else None
    )
    return edits, speed


def common(a, b, i, j, edits):
    changed = {h: [] for h in actions.HEAD_NAMES}
    offsets = []
    reason = "horizon"
    for k in range(min(len(a["commands"]), len(b["commands"]))):
        if any(
            i in p[:2] or j in p[:2]
            for rec in (a, b)
            for tick in rec["ticks"][2 * k : 2 * k + 2]
            for p in tick
        ):
            reason = "contact"
            break
        if any(
            not r["frames"][k + 1]["active"][s]
            or r["frames"][k + 1]["rescues"][s] != r["frames"][0]["rescues"][s]
            for r in (a, b)
            for s in (i, j)
        ):
            reason = "retirement_or_rescue"
            break
        if not edits or k <= edits[0]:
            continue
        offsets.append(k)
        x, y = (actions.decode(r["commands"][k][i]) for r in (a, b))
        for h, u, v in zip(actions.HEAD_NAMES, x, y, strict=True):
            if u != v:
                changed[h].append(k)
    return {"offsets": offsets, "changed": changed, "stop": reason}


def compare(a, b, i):
    j = a["event"]["rival"]
    edits, speed = verify_lift(a, b, j)
    window = common(a, b, i, j, edits)
    stats = {key: single.describe(r, r["ticks"], i, j) for key, r in [("normal", a), ("lift", b)]}
    effective = bool(edits) and speed is not None and speed < 0
    complete = all(x["complete"] for x in stats.values())
    return {
        **stats,
        **window,
        "edits": edits,
        "speed_delta": speed,
        "effective": effective,
        "usable": effective and bool(window["offsets"]),
        "complete": complete,
        "delta_m": stats["lift"]["progress"] - stats["normal"]["progress"] if complete else None,
    }


def summarize_group(rows):
    matched = [r for r in rows if r["status"] == "paired"]
    effective = [r for r in matched if r["effective"]]
    usable = [r for r in effective if r["usable"]]
    result = {
        "starts": len(rows),
        "found": sum(r["event"] is not None for r in rows),
        "paired": len(matched),
        "effective": len(effective),
        "usable": len(usable),
        "truncated": sum(not r["complete"] for r in matched),
    }
    for end in (16, 96):
        result[str(end)] = {
            "events": sum(any(k < end for k in r["offsets"]) for r in usable),
            "offsets": sum(k < end for r in usable for k in r["offsets"]),
        }
        for key, heads in [
            ("any", actions.HEAD_NAMES),
            ("other", [h for h in actions.HEAD_NAMES if h != "accel"]),
            *((h, [h]) for h in actions.HEAD_NAMES),
        ]:
            result[str(end)][key] = sum(
                any(k < end for h in heads for k in r["changed"][h]) for r in usable
            )
    for branch in coast.ARMS:
        result[branch] = {
            kind: sum(r[branch][kind]["event"] for r in matched) for kind in single.KINDS
        }
        result[branch].update(
            {k: sum(r[branch][k] for r in matched) for k in ("rescues", "field_rescues")}
        )
    result["mean_m"] = (
        mean(r["delta_m"] for r in matched) if matched and not result["truncated"] else None
    )
    return result


def summarize(rows):
    if [{k: r[k] for k in schedule()[0]} for r in rows] != schedule():
        raise ValueError("missing starts")
    groups = {"all": summarize_group(rows)}
    for key, values in [("track", ROADS), ("size", SIZES), ("opponent", RIVALS)]:
        for v in values:
            groups[str(v)] = summarize_group([r for r in rows if r[key] == v])
    for i in range(0, len(rows), 3):
        r = rows[i]
        groups[f"{r['track']}-{r['size']}-{r['opponent']}"] = summarize_group(rows[i : i + 3])
    return {"groups": groups, "pass": all(groups[str(n)]["usable"] >= 2 for n in SIZES)}


@torch.inference_mode()
def run(out: Path, archive: Path = RUNS):
    torch.set_num_threads(1)
    start = time.monotonic()
    out = out.resolve()
    if out.parent != RUNS or not out.name.startswith("rival-fresh-approaches-"):
        raise ValueError("use a fresh runs/rival-fresh-approaches-* directory")
    ws, plan, model, rivals, seen = register(archive)
    traced = pairs.TraceWorkspace(ws.upstream, ws.root, ws.node_bin)
    out.mkdir(exist_ok=False)
    digest = freeze(out / "plan.json", plan)
    rows = []
    fixed = set()
    for road in ROADS:
        for n in SIZES:
            traced.trace = out / f"{road}-{n}-ticks.jsonl"
            traced.trace.touch(exist_ok=False)
            with (
                traced.trace.open() as stream,
                PackEnv(track=road, racers=n, workspace=traced) as env,
            ):
                for s in plan["starts"]:
                    if s["track"] != road or s["size"] != n:
                        continue
                    actor = rivals[s["opponent"]]
                    a = simulate(env, stream, model, actor, s, "normal")
                    row = {**s, **{k: a[k] for k in ("opening", "fixed", "event", "steps")}}
                    records = {"normal": a}
                    if not a["event"]:
                        row["status"] = "retired" if not all(a["frames"][-1]["active"]) else "miss"
                    elif a["opening"] in seen or a["fixed"] in fixed:
                        row["status"] = "overlap"
                    else:
                        seen.add(a["opening"])
                        fixed.add(a["fixed"])
                        b = simulate(env, stream, model, actor, s, "lift", a)
                        records["lift"] = b
                        row.update(status="paired", **compare(a, b, s["slot"]))
                    row["sha256"] = freeze(
                        out / f"{road}-{n}-{s['opponent']}-{s['slot']}.json", records
                    )
                    rows.append(row)
                if stream.read():
                    raise ValueError("extra ticks")
            if cpu_seconds() >= LIMIT:
                raise RuntimeError("CPU cap reached")
    result = summarize(rows)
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
        result["groups"]["all"],
        result["pass"],
    )


if __name__ == "__main__":
    tyro.cli(run)
