"""R100: replay both approaches, then test a brief focal coast in closed loop."""

import hashlib
import time
from pathlib import Path
from statistics import mean

import grid_rival_lift as lift
import rival_residual_scale as scale
import torch
import tyro
from grid_sweep import audit
from novel_roads import freeze
from pack_ppo import PackPolicy
from pack_replay import snapshot
from pass_feasibility import prepared_workspace
from pass_forks import checked, packet, solo
from road_vote import cpu_seconds
from set_opponents import SHAPE, SetAdapter

from kartsim_gym import KARTSIM_COMMIT, actions
from kartsim_gym.pack_env import PackEnv

WINDOW = 32
PULSE = 4
LIMIT = 180
ARMS = {"normal": "visible", "lift": "visible_lift"}


def inputs(archive):
    plan, pairs = scale.load(archive)
    ws = prepared_workspace()
    if plan["pin"] != KARTSIM_COMMIT or plan["reset"] != 999 or plan["track"] != "village_R01":
        raise ValueError("incompatible replay")
    checked(ws.track_file(plan["track"]), plan["track_sha256"])
    base = solo(checked(archive / "r2-state-a-send/init.pt", plan["parent"]))
    model = PackPolicy(base, SHAPE)
    model.adapter = SetAdapter()
    path = checked(archive / "set-opponents/seed-41/set.pt", plan["adapter"])
    model.adapter.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    report = scale.checked(archive / "grid-rival-lift-r93/summary.json", plan["r93"])
    rows = [r for r in report["rows"] if r.get("spacing") is not None]
    for r, (old, _) in zip(rows, pairs, strict=True):
        if (r["size"], r["slot"], r["event"]["cut"]) != (old["size"], old["slot"], old["cut"]):
            raise ValueError("R96 panel drift")
    registration = {k: v for k, v in plan.items() if k not in ("eps", "heads", "gate", "cpu_limit")}
    registration.update(
        sources=scale.SOURCES,
        window=WINDOW,
        offset=1,
        pulse=PULSE,
        rival_hold=lift.HOLD,
        cpu_limit=LIMIT,
        gate="Each size: fewer focal contact-positive windows under lift, no new normal contacts or rescues, nonnegative mean progress change per branch. Fail interruptions.",
    )
    return ws, registration, model.eval(), base.as_policy(True), rows


def reference(archive, row, branch):
    stem = f"{row['size']}-{row['slot']}"
    path = (
        f"set-grid-transfer-r79/{stem}-set.json"
        if branch == "normal"
        else f"grid-rival-lift-r93/{stem}-visible_lift.json"
    )
    return scale.checked(archive / path, row["details"][ARMS[branch]]["sha256"])


def intervene(command, slot, offset, pulse=PULSE):
    if 1 <= offset <= pulse:
        command[slot, 1] = 0


def rollout(
    env,
    model,
    rival,
    row,
    branch,
    tape,
    control=None,
    *,
    window=WINDOW,
    prior=None,
    pulse=PULSE,
    feedback=None,
):
    slot = row["slot"]
    cut = row["event"]["cut"]
    start = cut + 1
    actor = lift.Driver(model, rival, slot, ARMS[branch])
    obs, info = env.reset(seed=999)
    prefix = hashlib.sha256()
    frames, commands, proposals = [], [], []
    for k in range(start + window + 1):
        frame = snapshot(info, obs["active"])
        if info["decision_id"] != k:
            raise ValueError("clock drift")
        if k <= start:
            prefix.update(packet(obs, info))
        if k == cut:
            opening = prefix.hexdigest()
        if (control is None or k <= start) and frame != tape["frames"][k]:
            raise ValueError("frame drift")
        if k >= start:
            frames.append(frame)
            if prior is not None and len(commands) == WINDOW:
                check_prefix(
                    prior,
                    opening,
                    prefix.hexdigest(),
                    commands,
                    frames,
                    proposals,
                    info["outcome"].tolist(),
                )
            if (
                not all(frame["active"][i] for i in (slot, row["event"]["rival"]))
                or k == start + window
            ):
                break
        cmd = actor(obs)
        if k >= start:
            proposals.append(int(cmd[slot, 1]))
            if control is not None:
                intervene(cmd, slot, k - cut, pulse)
            if feedback is not None:
                feedback.apply(k - cut, obs, cmd)
        encoded = actions.encode(cmd).tolist()
        if k < start:
            prefix.update(bytes(encoded))
        if (control is None or k < start) and encoded != tape["commands"][k]:
            raise ValueError("policy drift")
        if k >= start:
            commands.append(encoded)
        obs, _, term, trunc, info = env.step(cmd)
        if feedback is not None and k >= start:
            feedback.check(obs, encoded)
        audit(obs, term, trunc)
    if prior is not None and len(commands) < WINDOW:
        raise ValueError("early stop before R100 verification")
    if actor.event != row["event"] or (
        control is not None and prefix.hexdigest() != control["prefix"]
    ):
        raise ValueError("history drift")
    if control is None and (
        actor.proposals != row["details"][ARMS[branch]]["proposals"]
        or actor.speeds != row["details"][ARMS[branch]]["speeds"]
    ):
        raise ValueError("rival replay drift")
    return {
        "opening": opening,
        "prefix": prefix.hexdigest(),
        "commands": commands,
        "frames": frames,
        "proposals": proposals,
        "outcomes": info["outcome"].tolist(),
    }


def check_prefix(prior, opening, prefix, commands, frames, proposals, outcomes):
    if prior != {
        "opening": opening,
        "prefix": prefix,
        "commands": commands,
        "frames": frames,
        "proposals": proposals,
        "outcomes": outcomes,
    }:
        raise ValueError("R100 prefix mismatch")


def measure(record, slot, rival, *, window=WINDOW):
    first, last = record["frames"][0], record["frames"][-1]
    steps = len(record["commands"])
    if last["tick"] - first["tick"] != steps * 2 or len(record["frames"]) != steps + 1:
        raise ValueError("window clock mismatch")
    return {
        "steps": steps,
        "complete": steps == window and last["active"][slot] and last["active"][rival],
        "hits": last["hits"][slot] - first["hits"][slot],
        "rescues": last["rescues"][slot] - first["rescues"][slot],
        "field": last["contacts"] - first["contacts"],
        "progress": last["route"][slot] - first["route"][slot],
    }


def compare(live, coast):
    complete = live["complete"] and coast["complete"]
    return {
        "live": live,
        "coast": coast,
        "complete": complete,
        "avoided": complete and live["hits"] > 0 and coast["hits"] == 0,
        "new": complete and live["hits"] == 0 and coast["hits"] > 0,
        "extra_rescue": coast["rescues"] > live["rescues"],
        "delta_m": coast["progress"] - live["progress"] if complete else None,
    }


def totals(pairs):
    result = {key: sum(p[key] for p in pairs) for key in ("avoided", "new", "extra_rescue")}
    result["interrupted"] = sum(not p["complete"] for p in pairs)
    for arm in ("live", "coast"):
        result[arm] = {key: sum(p[arm][key] for p in pairs) for key in ("hits", "rescues", "field")}
        result[arm]["events"] = sum(p[arm]["hits"] > 0 for p in pairs)
    result["mean_m"] = None if result["interrupted"] else mean(p["delta_m"] for p in pairs)
    return result


def summarize(rows, panel):
    if [[r["size"], r["slot"]] for r in rows] != panel or len(set(map(tuple, panel))) != 13:
        raise ValueError("incomplete approaches")
    scores = {}
    for n in (*scale.PANEL, "all"):
        group = [r for r in rows if n == "all" or r["size"] == n]
        effects = {b: totals([r[b] for r in group]) for b in ARMS}
        a, b = effects.values()
        effects["net_lift_specific"] = (b["avoided"] - b["new"]) - (a["avoided"] - a["new"])
        effects["lift_only_avoided"] = sum(
            r["lift"]["avoided"] and not r["normal"]["avoided"] for r in group
        )
        effects["pass"] = (
            b["avoided"] > b["new"]
            and not a["new"]
            and all(
                not s["interrupted"] and not s["extra_rescue"] and s["mean_m"] >= 0 for s in (a, b)
            )
        )
        scores[str(n)] = effects
    return {"scores": scores, "pass": all(s["pass"] for s in scores.values())}


@torch.inference_mode()
def run(out: Path, archive: Path = scale.RUNS):
    torch.set_num_threads(1)
    start = time.monotonic()
    out = out.resolve()
    if out.parent != scale.RUNS or not out.name.startswith("rival-coast-control-"):
        raise ValueError("use a fresh runs/rival-coast-control-* directory")
    ws, plan, model, rival, sources = inputs(archive)
    out.mkdir(exist_ok=False)
    digest = freeze(out / "plan.json", plan)
    rows = [{"size": r["size"], "slot": r["slot"], "event": r["event"]} for r in sources]
    controls = {}
    for phase in ("live", "coast"):
        for n in scale.PANEL:
            with PackEnv(track=plan["track"], racers=n, workspace=ws) as env:
                for r, row in zip(sources, rows, strict=True):
                    if r["size"] != n:
                        continue
                    slot = r["slot"]
                    for branch in ARMS:
                        key = n, slot, branch
                        tape = reference(archive, r, branch)
                        control = controls[key] if phase == "coast" else None
                        record = rollout(env, model, rival, r, branch, tape, control)
                        name = f"{n}-{slot}-{branch}-{phase}.json"
                        stats = measure(record, slot, r["event"]["rival"])
                        stats["sha256"] = freeze(out / name, record)
                        if phase == "live":
                            controls[key] = record
                            row[branch] = stats
                        else:
                            row[branch] = compare(row[branch], stats)
                            row[branch]["edits"] = sum(x != 0 for x in record["proposals"][:PULSE])
                    if (
                        controls[n, slot, "normal"]["opening"]
                        != controls[n, slot, "lift"]["opening"]
                    ):
                        raise ValueError("opening drift")
            if cpu_seconds() >= LIMIT:
                raise RuntimeError("CPU cap reached")
        print(phase, len(controls), "paired branches verified", flush=True)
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
