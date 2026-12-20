"""Train a residual driver after live kart impacts, then test separate traffic orders."""

from __future__ import annotations

import copy
import json
import math
from itertools import product
from pathlib import Path

import torch
import tyro
from contact_peer_control import REPORT, SOURCE, archive
from ground_loss import RUNS
from independent_duels import PARENT
from live_impact_entry import ARCHIVE, REFERENCE, select
from novel_roads import freeze
from pack_contact_feedback import GRID_PLAN, HORIZON, command, outcome, trace
from pack_mixed_grid import ADAPTER, SEATS, TRACK, controllers, schedule
from pack_ppo import distribution, update
from pack_replay import snapshot
from pass_feasibility import prepared_workspace
from pass_forks import checked
from road_vote import cpu_seconds

from kartsim_gym import KARTSIM_COMMIT, actions
from kartsim_gym.manifest import file_sha256
from kartsim_gym.pack_env import PackEnv

SEEDS = (491, 492, 493)
ARMS = ("fixed", "contact")
FIXED = 256
LR = 0.0001
EPOCHS = 4
LIMIT = 480


def read(path, sha):
    return json.loads(checked(path, sha).read_bytes())


def starts(frames, slot):
    first = next((i for i, f in enumerate(frames[1 : FIXED + 1], 1) if f["hits"][slot] > 0), None)
    if first is None or first + HORIZON > FIXED or len(frames) <= FIXED + HORIZON:
        raise ValueError("missing or overlapping training windows")
    return {"fixed": FIXED, "contact": first}


def training_sources(track, weights):
    report = read(ARCHIVE / "summary.json", REFERENCE)
    plan = read(ARCHIVE / "plan.json", GRID_PLAN)
    if (
        report["plan_sha256"] != GRID_PLAN
        or plan["pin"] != KARTSIM_COMMIT
        or plan["weights"] != weights
        or plan["track_sha256"] != track
        or plan["grids"] != [list(g) for g in schedule()]
    ):
        raise ValueError("unexpected training grid")
    runs = []
    for slot in range(SEATS):
        row = report["rows"][2 * slot]
        if (row["mode"], row["rotation"], row["verified"]) != ("visible", slot, True):
            raise ValueError("invalid training role")
        data = read(ARCHIVE / f"{slot}-visible.json", row["tape_sha256"])
        runs.append(
            {
                "slot": slot,
                "sha256": row["tape_sha256"],
                "cuts": starts(data["frames"], slot),
                "frames": data["frames"][: FIXED + 1],
                "commands": actions.decode_many(data["commands"][: FIXED + HORIZON]),
            }
        )
    return runs


def restore(env, run, cut):
    obs, info = env.reset(seed=999)
    for i in range(cut + 1):
        if snapshot(info, obs["active"]) != run["frames"][i] or not obs["active"].all():
            raise ValueError("training prefix mismatch")
        if i < cut:
            obs, _, _, _, info = env.step(run["commands"][i])
    return obs, info


@torch.no_grad()
def rollout(env, model, run, arm, scale):
    slot = run["slot"]
    cut = run["cuts"][arm]
    obs, info = restore(env, run, cut)
    hits = int(info["kart_impacts"][slot])

    def encode(obs):
        return model.encode({k: v[slot : slot + 1] for k, v in obs.items()})

    batch = []
    active = torch.ones(1, dtype=torch.bool)
    x = encode(obs)
    for step in range(HORIZON):
        logits, value = model(x)
        action, logp, _ = distribution(logits)
        cmd = run["commands"][cut + step].copy()
        cmd[slot] = action[0].numpy()
        obs, raw, _, _, info = env.step(cmd)
        if not obs["active"].all():
            raise ValueError("early training retirement")
        after = encode(obs)
        _, bootstrap = model(after)
        reward = torch.as_tensor(raw[slot : slot + 1], dtype=torch.float32) / scale
        # Bootstrap at the final state, but never propagate GAE into a new race.
        batch.append(
            (x, action, logp, value, reward, bootstrap, active, torch.tensor([step == HORIZON - 1]))
        )
        x = after
    return batch, int(info["kart_impacts"][slot]) - hits


def fit(env, parent, runs, arm, seed, scale, dest):
    torch.manual_seed(seed)
    net = copy.deepcopy(parent)
    net.adapter.requires_grad_(True).train()
    optimizer = torch.optim.Adam(net.adapter.parameters(), lr=LR, eps=1e-5)
    logs = []
    for run in runs:
        batch, hits = rollout(env, net, run, arm, scale)
        log = update(net, optimizer, batch, EPOCHS)
        if log["samples"] != HORIZON:
            raise ValueError("unmatched rollout size")
        logs.append({"slot": run["slot"], "cut": run["cuts"][arm], "hits": hits, **log})
    if any(
        not torch.equal(t, parent.base.state_dict()[k]) for k, t in net.base.state_dict().items()
    ):
        raise ValueError("base changed")
    if not all(torch.isfinite(t).all() for t in net.adapter.state_dict().values()):
        raise ValueError("nonfinite adapter")
    torch.save(net.adapter.state_dict(), dest)
    return {"sha256": file_sha256(dest), "rollouts": logs}


def delta(rows, reference):
    gains = [r["contact"]["metres"] - r[reference]["metres"] for r in rows]
    impacts = sum(r["contact"]["impacts"] - r[reference]["impacts"] for r in rows)
    up = sum(g > 0 for g in gains)
    down = sum(g < 0 for g in gains)
    return {
        "up": up,
        "down": down,
        "ties": len(gains) - up - down,
        "impacts": impacts,
        "pass": up > down and impacts <= 0,
    }


def summarize(rows):
    if [r["slot"] for r in rows] != list(range(SEATS)) or any(
        r["status"] not in ("miss", "tested", "ineligible") for r in rows
    ):
        raise ValueError("incomplete grid")
    tested = [r for r in rows if r["status"] == "tested"]
    comparisons = {k: delta(tested, k) for k in ("fixed", "parent")}
    return {
        **comparisons,
        "tested": len(tested),
        "pass": all(c["pass"] for c in comparisons.values())
        and not any(r["status"] == "ineligible" for r in rows),
    }


def branch(env, base, slot, cut, model):
    def act(obs, i):
        return base[i] if i < cut else command(obs, base[i], slot, "visible", model)

    return trace(env, cut + HORIZON, act, limit=LIMIT)


@torch.inference_mode()
def evaluate(env, out, parent, models, panels):
    results = {}
    for order in ("3", "5"):
        rows = {str(s): [] for s in SEEDS}
        for row in panels[order]:
            slot, cut = row["slot"], row["cut"]
            src = read(SOURCE / order / f"{slot}-visible.json", row["sha256"])
            first = select(src["frames"], slot)
            if first["cut"] != cut or first["status"] not in ("miss", "ready"):
                raise ValueError("event selection drift")
            if cut is None:
                for group in rows.values():
                    group.append(first)
                continue
            base = actions.decode_many(src["commands"][: cut + HORIZON])
            original = branch(env, base, slot, cut, parent)
            control = outcome(original, original, base, slot, cut)
            if control != row["live"] or control["changed"]:
                raise ValueError("R44 parent changed")
            for seed in SEEDS:
                result = {**first, "parent": control, "status": "tested"}
                for arm in ARMS:
                    record = branch(env, base, slot, cut, models[seed, arm])
                    score = outcome(record, original, base, slot, cut)
                    if score["retired"] or any(score["rescues"]) or score["steps"] != HORIZON:
                        result["status"] = "ineligible"
                    path = out / f"{order}-{slot}-{seed}-{arm}.json"
                    sha = freeze(path, record["tape"])
                    cmds = actions.decode_many(read(path, sha))
                    replay = trace(env, len(cmds), lambda _, i, t=cmds: t[i], limit=LIMIT)
                    if replay != record:
                        raise ValueError("student replay drift")
                    result[arm] = {**score, "tape_sha256": sha}
                rows[str(seed)].append(result)
        results[order] = {"rows": rows, "scores": {s: summarize(r) for s, r in rows.items()}}
    return results


def run(out: Path):
    torch.set_num_threads(1)
    out = out.resolve()
    if out.parent != RUNS or not out.name.startswith("contact-rehearsal"):
        raise ValueError("use a new contact-rehearsal directory")
    ws = prepared_workspace()
    track = file_sha256(ws.track_file(TRACK))
    _, parent, weights = controllers(track)
    saved = torch.load(
        checked(RUNS / "r2-state-a-send/init.pt", PARENT), map_location="cpu", weights_only=True
    )
    scale = math.sqrt(float(saved["state"]["ret_var"]))
    if not 0 < scale < math.inf:
        raise ValueError("invalid scale")
    runs = training_sources(track, weights)
    out.mkdir(exist_ok=False)
    plan = freeze(
        out / "plan.json",
        {
            "pin": KARTSIM_COMMIT,
            "training": REFERENCE,
            "evaluation": REPORT,
            "adapter": ADAPTER,
            "seeds": SEEDS,
            "arms": ARMS,
            "scale": scale,
            "epochs": EPOCHS,
            "lr": LR,
            "window": HORIZON,
            "cpu_limit": LIMIT,
            "cuts": [r["cuts"] for r in runs],
            "gate": "Every seed and order: more progress gains than losses against both baselines, no extra aggregate impacts and no rescue or retirement.",
        },
    )
    exports = {}
    with PackEnv(track=TRACK, racers=SEATS, workspace=ws) as env:
        for seed, arm in product(SEEDS, ARMS):
            name = f"{arm}-{seed}"
            exports[name] = fit(env, parent, runs, arm, seed, scale, out / f"{name}.pt")
    export_hash = freeze(out / "exports.json", exports)
    models = {}
    for seed, arm in product(SEEDS, ARMS):
        name = f"{arm}-{seed}"
        net = copy.deepcopy(parent)
        path = checked(out / f"{name}.pt", exports[name]["sha256"])
        net.adapter.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        models[seed, arm] = net.requires_grad_(False).eval()
    panels = archive(ws, weights)
    if {r["sha256"] for r in runs} & {r["sha256"] for group in panels.values() for r in group}:
        raise ValueError("training race reused in evaluation")
    with PackEnv(track=TRACK, racers=SEATS, workspace=ws) as env:
        results = evaluate(env, out, parent, models, panels)
    if cpu_seconds() >= LIMIT:
        raise RuntimeError("CPU limit exceeded")
    passed = all(sc["pass"] for group in results.values() for sc in group["scores"].values())
    print(
        freeze(
            out / "summary.json",
            {
                "plan_sha256": plan,
                "exports_sha256": export_hash,
                "orders": results,
                "pass": passed,
                "cpu_s": cpu_seconds(),
            },
        ),
        passed,
    )


if __name__ == "__main__":
    tyro.cli(run)
