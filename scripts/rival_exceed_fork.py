"""R108: does the single Exceed switch propagate to acceleration at offset 49?"""

import hashlib
import time
from pathlib import Path

import rival_contact_pairs as pairs
import rival_fresh_approaches as fresh
import rival_late_attribution as attribution
import rival_lift_logits as logits
import torch
import tyro
from novel_roads import freeze
from pass_forks import packet
from rival_residual_scale import RUNS, checked
from road_vote import cpu_seconds

from kartsim_gym import actions, observation
from kartsim_gym.pack_env import PackEnv

ROOT = RUNS / "rival-late-attribution-r107"
REPORT = "edbea3bb971e085858bbfcf2f85691af3139e811d2703fa9e15081ae1211291d"
FORK = 46
END = FORK + 96
SLOT = 4
TARGET = 2
ECHO = observation.index("prev_exceed")
GATE = "On both matched backgrounds change only Exceed at offset 46; require acceleration at 49 to switch to the opposite factual choice. No truncation."


def inputs(archive):
    ws, plan, model, rivals, _ = fresh.register(archive)
    r106 = checked(attribution.ROOT / "summary.json", attribution.REPORT)
    r107 = checked(ROOT / "summary.json", REPORT)
    if (
        checked(attribution.ROOT / "plan.json", r106["plan_sha256"]) != plan
        or not r107["pass"]
        or checked(ROOT / "plan.json", r107["plan_sha256"])["r106"] != attribution.REPORT
    ):
        raise ValueError("source drift")
    case = next(
        r
        for r in r106["rows"]
        if (r["track"], r["size"], r["opponent"], r["slot"]) == ("wkc_R04", 5, "eight", SLOT)
    )
    ref = next(r for r in r107["rows"] if r["id"] == attribution.FOCUS)
    name = attribution.FOCUS + ".json"
    samples = checked(ROOT / name, ref["sha256"])
    focus = next(s for s in samples if s["offset"] == FORK)
    if (
        case["event"]["rival"] != TARGET
        or not attribution.follows(focus, "exceed")
        or not focus["same_ego"]
        or not focus["same_others"]
        or min(k for offsets in case["changed"].values() for k in offsets) != FORK
    ):
        raise ValueError("unexpected first divergence")
    baseline = checked(attribution.ROOT / name, case["sha256"])
    registration = {k: plan[k] for k in ("pin", "parent", "adapter", "seed", "reset")}
    registration.update(
        r106=attribution.REPORT,
        r107=REPORT,
        track=case["track"],
        track_sha256=plan["roads"][case["track"]],
        opponent=plan["rivals"]["eight"],
        size=5,
        slot=SLOT,
        event=case["event"],
        gate=GATE,
        windows=[[0, 96], [46, 142]],
        cpu_limit=60,
    )
    return ws, registration, model, rivals["eight"], baseline, focus


class Probe:
    def __init__(self, model, flip):
        self.model = model
        self.flip = flip
        self.history = hashlib.sha256()
        self.log = []

    def __call__(self, k, obs, info, cmd):
        if k <= FORK:
            self.history.update(packet(obs, info))
            if k < FORK:
                self.history.update(actions.encode(cmd).tobytes())
        ego = {key: v[SLOT : SLOT + 1] for key, v in obs.items()}
        scores = logits.query(self.model, ego)
        proposal = cmd[SLOT].tolist()
        if list(attribution.choices(scores).values()) != proposal:
            raise ValueError("policy command drift")
        if k and int(ego["state"][0, ECHO]) != self.log[-1]["applied"][4]:
            raise ValueError("Exceed echo drift")
        if k == FORK and self.flip:
            cmd[SLOT, 4] ^= 1
        row = {
            "proposal": proposal,
            "applied": cmd[SLOT].tolist(),
            "scores": scores.tolist(),
            "state": ego["state"][0].tolist(),
            "peers": ego["peers"][0].tolist(),
            "mask": ego["mask"][0].tolist(),
        }
        if k == FORK + 1:
            test = ego["state"].copy()
            test[0, ECHO] = 1 - test[0, ECHO]
            row["opposite_echo_scores"] = logits.query(self.model, {**ego, "state": test}).tolist()
        self.log.append(row)


def verify_baseline(rec, log, old, anchor):
    for key in ("event", "opening", "fixed", "proposals", "speeds"):
        if rec[key] != old[key]:
            raise ValueError("R106 metadata drift")
    for key, count in [("frames", 97), ("commands", 96), ("ticks", 192)]:
        if rec[key][:count] != old[key]:
            raise ValueError("R106 baseline drift")
    if log[FORK]["scores"] != anchor["scores"]["factual"]:
        raise ValueError("R107 score drift")


def verify_edit(control, edited):
    a, b = control["record"], edited["record"]
    if (
        control["prefix"] != edited["prefix"]
        or a["opening"] != b["opening"]
        or a["commands"][:FORK] != b["commands"][:FORK]
        or a["frames"][: FORK + 1] != b["frames"][: FORK + 1]
        or a["ticks"][: 2 * FORK] != b["ticks"][: 2 * FORK]
    ):
        raise ValueError("pre-edit drift")
    expected = a["commands"][FORK].copy()
    c = list(actions.decode(expected[SLOT]))
    c[4] ^= 1
    expected[SLOT] = int(actions.encode(c))
    if b["commands"][FORK] != expected:
        raise ValueError("not an isolated Exceed change")
    for k, (entry, joint) in enumerate(zip(edited["log"], b["commands"], strict=True)):
        if tuple(entry["applied"]) != actions.decode(joint[SLOT]) or (
            k != FORK and entry["proposal"] != entry["applied"]
        ):
            raise ValueError("release drift")


def window(record, start):
    end = start + 96
    frames = record["frames"][start : end + 1]
    ticks = record["ticks"][2 * start : 2 * end]
    stats = pairs.classify(ticks, SLOT)["contacts"]
    a, b = frames[0], frames[-1]
    return {
        "steps": len(frames) - 1,
        "complete": len(frames) == 97 and b["active"][SLOT] and b["active"][TARGET],
        "progress": b["route"][SLOT] - a["route"][SLOT],
        "rescues": b["rescues"][SLOT] - a["rescues"][SLOT],
        "field_rescues": sum(b["rescues"]) - sum(a["rescues"]),
        "field_contacts": b["contacts"] - a["contacts"],
        "target": any(x["peer"] == TARGET for x in stats["intervals"]),
        "other": any(x["peer"] != TARGET for x in stats["intervals"]),
        "contacts": stats,
    }


def compare(control, edited):
    verify_edit(control, edited)
    changes = []
    for k, (a, b) in enumerate(zip(control["log"], edited["log"], strict=False)):
        if k < FORK:
            continue
        state = [
            name
            for name, x, y in zip(observation.NAMES, a["state"], b["state"], strict=True)
            if x != y
        ]
        heads = [
            name
            for name, x, y in zip(actions.HEAD_NAMES, a["applied"], b["applied"], strict=True)
            if x != y
        ]
        changes.append(
            {
                "offset": k,
                "state": state,
                "heads": heads,
                "peer_change": a["peers"] != b["peers"] or a["mask"] != b["mask"],
            }
        )
    windows = {}
    for start in (0, FORK):
        live = window(control["record"], start)
        flip = window(edited["record"], start)
        windows[str(start)] = {
            "live": live,
            "flip": flip,
            "delta_m": flip["progress"] - live["progress"]
            if live["complete"] and flip["complete"]
            else None,
        }
    a, b = control["log"][47], edited["log"][47]
    return {
        "changes": changes,
        "windows": windows,
        "echo_reconstructs": a["opposite_echo_scores"] == b["scores"]
        and b["opposite_echo_scores"] == a["scores"],
        "accel49": [r["log"][49]["applied"][1] for r in (control, edited)],
    }


def passes(rows):
    a, b = (rows[k]["accel49"] for k in ("normal", "lift"))
    return (
        a[0] != b[0]
        and a == b[::-1]
        and all(w["delta_m"] is not None for r in rows.values() for w in r["windows"].values())
    )


@torch.inference_mode()
def run(out: Path, archive: Path = RUNS):
    torch.set_num_threads(1)
    start = time.monotonic()
    out = out.resolve()
    if out.parent != RUNS or not out.name.startswith("rival-exceed-fork-"):
        raise ValueError("use a fresh runs/rival-exceed-fork-* directory")
    ws, plan, model, rival, old, focus = inputs(archive)
    out.mkdir(exist_ok=False)
    digest = freeze(out / "plan.json", plan)
    traced = pairs.TraceWorkspace(ws.upstream, ws.root, ws.node_bin)
    traced.trace = out / "ticks.jsonl"
    traced.trace.touch(exist_ok=False)
    runs = {}
    hashes = {}
    with (
        traced.trace.open() as stream,
        PackEnv(track=plan["track"], racers=5, workspace=traced) as env,
    ):
        for mode in ("live", "flip"):
            for branch in ("normal", "lift"):
                probe = Probe(model, mode == "flip")
                rec = fresh.simulate(
                    env, stream, model, rival, plan, branch, old[branch], window=END, probe=probe
                )
                if mode == "live":
                    verify_baseline(rec, probe.log, old[branch], focus[branch])
                key = f"{branch}-{mode}"
                runs[key] = {"record": rec, "log": probe.log, "prefix": probe.history.hexdigest()}
                hashes[key] = freeze(out / f"{key}.json", runs[key])
            print(mode, "completed", flush=True)
        if stream.read():
            raise ValueError("extra ticks")
    if cpu_seconds() >= plan["cpu_limit"]:
        raise RuntimeError("CPU cap reached")
    rows = {b: compare(runs[b + "-live"], runs[b + "-flip"]) for b in ("normal", "lift")}
    summary = {
        "plan_sha256": digest,
        "hashes": hashes,
        "rows": rows,
        "pass": passes(rows),
        "cpu_s": cpu_seconds(),
        "wall_s": time.monotonic() - start,
    }
    print(freeze(out / "summary.json", summary), summary["pass"])


if __name__ == "__main__":
    tyro.cli(run)
