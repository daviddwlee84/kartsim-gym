"""R111: cross Exceed execution with its one-step policy input on one known case."""

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import rival_exceed_fork as fork
import torch
import tyro
from novel_roads import freeze
from pass_forks import checked as verify
from pass_forks import packet
from rival_residual_scale import RUNS, checked
from road_vote import cpu_seconds

from kartsim_gym import actions
from kartsim_gym.pack_env import PackEnv

ROOT = RUNS / "rival-exceed-fork-r108"
REPORT = "261c5b62c4dc2eeb8a5bab15bb202a355678348a3d881372bccd6cc76d67fbac"
BRANCHES = ("normal", "lift")
CELLS = ((0, 0), (1, 1), (0, 1), (1, 0))
GATE = "Both backgrounds, both execution bits: drift at 47 and acceleration at 49 must each switch with the supplied echo (0: drift off, Neutral; 1: drift on, Forward). Require exact R108 diagonals and complete windows."


class Bodies(fork.pairs.TraceWorkspace):
    bodies: Path

    def run(self, *command, cwd=None):
        entry = Path(command[1]).resolve().with_name("race-probe.ts")
        if not entry.parent.parent.name.startswith("pack-env-") or entry.is_symlink():
            raise ValueError("temporary build required")
        text = verify(entry, fork.attribution.ENTRY).read_text()
        marker = "function send() {"
        if text.count(marker) != 1:
            raise ValueError("unexpected observer source")
        hook = """
  const bodies = race.envs.map(({v}) => {
    const b = v.body;
    return [b.position,b.linearVelocity,b.angularVelocity,b.forward,b.right,b.up]
      .flatMap(q => [q.x,q.y,q.z]);
  });
  saveBodies(PATH, JSON.stringify([race.ticks,bodies])+"\\n");
""".replace("PATH", json.dumps(str(self.bodies)))
        entry.write_text(
            'import {appendFileSync as saveBodies} from "node:fs";\n'
            + text.replace(marker, marker + hook)
        )
        return super().run(*command, cwd=cwd)


def read_bodies(stream, cut):
    result = []
    for k in range(cut + fork.END + 1):
        tick, bodies = json.loads(stream.readline())
        if tick != 2 * k or np.shape(bodies) != (5, 18) or not np.isfinite(bodies).all():
            raise ValueError("physical trace drift")
        if k >= cut:
            result.append(bodies)
    return result


def registration(archive):
    ws, plan, model, rival, old, _ = fork.inputs(archive)
    prior = checked(ROOT / "summary.json", REPORT)
    if checked(ROOT / "plan.json", prior["plan_sha256"]) != plan or not fork.passes(prior["rows"]):
        raise ValueError("R108 drift")
    rules = {
        **plan,
        "study": "R111",
        "r108": REPORT,
        "entry": fork.attribution.ENTRY,
        "core": fork.pairs.CORE,
        "schedule": [[b, e, o] for e, o in CELLS for b in BRANCHES],
        "intervention": "Only wkc_R04 cut 503. Focal seat 4: execute E at 46, supply O in a private prev_exceed policy copy only at 47, factual policy input from 48. All other heads and seats live under R108 rival conditions.",
        "integrity": "Rebuild all four R108 runs first. Compare joint commands, factual observations, scores and physical telemetry through pre-action 47 within each execution; restore native echo at 48.",
        "physical": "Per decision, all five seats: position, linear and angular velocities, forward/right/up axes. Compare exact values at fixed E and fixed O. Also record route, contacts and rescues on both R108 windows.",
        "gate": GATE,
    }
    return ws, rules, model, rival, old, prior["hashes"]


def policy_copy(obs, value):
    ego = {k: v[fork.SLOT : fork.SLOT + 1].copy() for k, v in obs.items()}
    ego["state"][0, fork.ECHO] = value
    return ego


class EchoProbe(fork.Probe):
    def __init__(self, model, flip, execute, echo):
        super().__init__(model, flip)
        self.execute, self.echo = execute, echo
        self.packets = []

    def __call__(self, k, obs, info, cmd):
        raw = packet(obs, info)
        super().__call__(k, obs, info, cmd)
        if k == 46 and cmd[fork.SLOT, 4] != self.execute:
            raise ValueError("wrong execution")
        if k == 47:
            if obs["state"][fork.SLOT, fork.ECHO] != self.execute:
                raise ValueError("wrong native echo")
            ego = policy_copy(obs, self.echo)
            scores = fork.logits.query(self.model, ego)
            chosen = self.model.greedy(ego)[0]
            row = self.log[-1]
            expected = row["scores"] if self.echo == self.execute else row["opposite_echo_scores"]
            if scores.tolist() != expected or chosen.tolist() != list(
                fork.attribution.choices(scores).values()
            ):
                raise ValueError("policy-only query drift")
            self.query = {
                "input": ego["state"][0].tolist(),
                "scores": scores.tolist(),
                "choice": chosen.tolist(),
            }
            cmd[fork.SLOT] = chosen
            row["applied"] = chosen.tolist()
        if packet(obs, info) != raw:
            raise ValueError("simulator packet mutated")
        self.packets.append(hashlib.sha256(raw).hexdigest())


def verify_run(data, e, o):
    rec, log, q = data["record"], data["log"], data["query"]
    if len(log) != fork.END or log[46]["applied"][4] != e or log[47]["state"][fork.ECHO] != e:
        raise ValueError("execution or length mismatch")
    expected = log[47]["state"].copy()
    expected[fork.ECHO] = o
    if q["input"] != expected or q["choice"] != log[47]["applied"]:
        raise ValueError("echo isolation failed")
    for k, (r, joint) in enumerate(zip(log, rec["commands"], strict=True)):
        if tuple(r["applied"]) != actions.decode(joint[fork.SLOT]):
            raise ValueError("actual input drift")
        if k and r["state"][fork.ECHO] != log[k - 1]["applied"][4]:
            raise ValueError("native echo drift")
        if k == 46:
            if r["applied"][:4] != r["proposal"][:4]:
                raise ValueError("other head edited")
        elif k != 47 and r["applied"] != r["proposal"]:
            raise ValueError("policy release drift")


def first_difference(a, b):
    return next((k for k, (x, y) in enumerate(zip(a, b, strict=True)) if x != y), None)


def contrast(a, b):
    return {
        "body": first_difference(a["bodies"], b["bodies"]),
        "focal_body": first_difference(*[[x[fork.SLOT] for x in r["bodies"]] for r in (a, b)]),
        "frame": first_difference(a["record"]["frames"], b["record"]["frames"]),
        "packet": first_difference(a["packets"], b["packets"]),
        "post47_commands_equal": a["record"]["commands"][47:] == b["record"]["commands"][47:],
        "delta_m": fork.window(b["record"], 46)["progress"]
        - fork.window(a["record"], 46)["progress"],
    }


def summarize(cells):
    rows = {}
    for (e, o), data in cells.items():
        verify_run(data, e, o)
        diag = cells[e, e]
        if (
            data["packets"][:48] != diag["packets"][:48]
            or data["bodies"][:48] != diag["bodies"][:48]
            or data["record"]["commands"][:47] != diag["record"]["commands"][:47]
            or data["record"]["commands"][47][:4] != diag["record"]["commands"][47][:4]
        ):
            raise ValueError("pre-echo history mismatch")
        log = data["log"]
        rows[f"{e}{o}"] = {
            "drift47": log[47]["applied"][2],
            "accel49": log[49]["applied"][1],
            "windows": {str(k): fork.window(data["record"], k) for k in (0, 46)},
        }
    if set(cells) != set(CELLS):
        raise ValueError("incomplete cross")
    return {
        "cells": rows,
        "fixed_execution": [contrast(cells[e, 0], cells[e, 1]) for e in (0, 1)],
        "fixed_echo": [contrast(cells[0, o], cells[1, o]) for o in (0, 1)],
        "pass": all(
            r["drift47"] == r["accel49"] == int(k[1])
            and all(x["complete"] for x in r["windows"].values())
            for k, r in rows.items()
        ),
    }


@torch.inference_mode()
def run(out: Path, archive: Path = RUNS, digest: str | None = None):
    torch.set_num_threads(1)
    start = time.monotonic()
    out = out.resolve()
    if out.parent != RUNS or not out.name.startswith("rival-exceed-echo-"):
        raise ValueError("use a fresh runs/rival-exceed-echo-* directory")
    ws, plan, model, rival, old, refs = registration(archive)
    if digest is None:
        out.mkdir(exist_ok=False)
        print(freeze(out / "plan.json", plan))
        return
    if checked(out / "plan.json", digest) != plan:
        raise ValueError("registration mismatch")
    traced = Bodies(ws.upstream, ws.root, ws.node_bin)
    traced.trace = out / "ticks.jsonl"
    traced.bodies = out / "bodies.jsonl"
    traced.trace.touch(exist_ok=False)
    traced.bodies.touch(exist_ok=False)
    runs = {b: {} for b in BRANCHES}
    hashes = {}
    with (
        traced.trace.open() as ticks,
        traced.bodies.open() as bodies,
        PackEnv(track=plan["track"], racers=5, workspace=traced) as env,
    ):
        for b, e, o in plan["schedule"]:
            flip = e != int(b == "lift")
            probe = EchoProbe(model, flip, e, o)
            rec = fork.fresh.simulate(
                env, ticks, model, rival, plan, b, old[b], window=fork.END, probe=probe
            )
            data = {"record": rec, "log": probe.log, "prefix": probe.history.hexdigest()}
            if e == o:
                key = b + ("-flip" if flip else "-live")
                if data != checked(ROOT / f"{key}.json", refs[key]):
                    raise ValueError("R108 reconstruction failed")
            data.update(
                bodies=read_bodies(bodies, plan["event"]["cut"]),
                packets=probe.packets,
                query=probe.query,
            )
            runs[b][e, o] = data
            key = f"{b}-{e}{o}"
            hashes[key] = freeze(out / f"{key}.json", data)
        if ticks.read() or bodies.read():
            raise ValueError("extra telemetry")
    if cpu_seconds() >= plan["cpu_limit"]:
        raise RuntimeError("CPU cap reached")
    rows = {b: summarize(group) for b, group in runs.items()}
    passed = all(r["pass"] for r in rows.values())
    print(
        freeze(
            out / "summary.json",
            {
                "plan_sha256": digest,
                "hashes": hashes,
                "rows": rows,
                "pass": passed,
                "cpu_s": cpu_seconds(),
                "wall_s": time.monotonic() - start,
            },
        ),
        passed,
    )


if __name__ == "__main__":
    tyro.cli(run)
