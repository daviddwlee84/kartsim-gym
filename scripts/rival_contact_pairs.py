"""R102: identify physical contact partners without feeding telemetry to policies."""

import json
import time
from itertools import pairwise
from pathlib import Path

import rival_coast_control as coast
import torch
import tyro
from novel_roads import freeze
from pass_forks import checked as verify
from rival_residual_scale import PANEL, RUNS, checked
from road_vote import cpu_seconds

from kartsim_gym.build import Workspace
from kartsim_gym.pack_env import PackEnv

ROOT = RUNS / "rival-coast-horizon-r101"
REPORT = "f22cee3e80606a4aa97daf304e4f61272b92c306452c7d6e743323d74650465b"
CORE = "09b0565e1dd8cc3d1d7cb06e4265ad131b7925264ee0d35e9778300bd3986106"
WINDOW = 96


class TraceWorkspace(Workspace):
    """Insert observers only in PackEnv's private, temporary TypeScript build."""

    trace: Path

    def run(self, *command, cwd=None):
        builder = Path(command[1]).resolve()
        core = builder.with_name("race-probe-core.ts")
        if (
            builder.name != "build-race-probe.mjs"
            or not builder.parent.parent.name.startswith("pack-env-")
            or core.is_symlink()
            or core.samefile(self.upstream.bench / core.name)
        ):
            raise ValueError("expected isolated pack build")
        source = verify(core, CORE).read_text()
        # The field counts either response; per-seat counters require positive strength.
        hooks = {
            "if (first || second) contacts++;": "if (first || second) tracePairs.push([i,j,first?.strength > 0,second?.strength > 0]);",
            "this.ticks++;": f'appendFileSync({json.dumps(str(self.trace))},JSON.stringify([this.ticks,tracePairs])+"\\n"); tracePairs.length=0;',
        }
        for marker, hook in hooks.items():
            if source.count(marker) != 1:
                raise ValueError("ambiguous trace hook")
            source = source.replace(marker, marker + "\n" + hook)
        core.write_text(
            'import {appendFileSync} from "node:fs";\nconst tracePairs:any[]=[];\n' + source
        )
        return super().run(*command, cwd=cwd)


def audit(ticks, frames, n):
    if len(ticks) != 2 * (len(frames) - 1):
        raise ValueError("missing ticks")
    for k, (before, after) in enumerate(pairwise(frames)):
        hits = [0] * n
        count = 0
        for t in (2 * k, 2 * k + 1):
            seen = set()
            for i, j, a, b in ticks[t]:
                if (
                    not 0 <= i < j < n
                    or (i, j) in seen
                    or type(a) is not bool
                    or type(b) is not bool
                ):
                    raise ValueError("invalid pair")
                seen.add((i, j))
                hits[i] += a
                hits[j] += b
                count += 1
        if (
            after["tick"] != before["tick"] + 2
            or after["contacts"] - before["contacts"] != count
            or any(after["hits"][i] - before["hits"][i] != hits[i] for i in range(n))
        ):
            raise ValueError("counter drift")


def bouts(rows):
    """Inclusive intervals per partner, broken by even one missing tick."""
    result = []
    last = {}
    for tick, peer in rows:
        if peer in last and last[peer]["end"] == tick - 1:
            last[peer]["end"] = tick
        else:
            last[peer] = {"peer": peer, "start": tick, "end": tick}
            result.append(last[peer])
    return result


def metrics(rows):
    intervals = bouts(rows)
    first = rows[0][0] if rows else None
    partners = [p for t, p in rows if t == first]
    return {
        "ticks": len({t for t, _ in rows}),
        "pair_ticks": len(rows),
        "bouts": len(intervals),
        "event": bool(rows),
        "first_tick": first,
        "first_peers": partners,
        "intervals": intervals,
    }


def classify(ticks, slot):
    contacts = []
    impacts = []
    for t, pairs in enumerate(ticks, 1):
        for i, j, a, b in pairs:
            if slot in (i, j):
                pair = (t, j if slot == i else i)
                contacts.append(pair)
                positive = a if slot == i else b
                if positive:
                    impacts.append(pair)
    return {"contacts": metrics(contacts), "impacts": metrics(impacts)}


def identity(live, pulse, target):
    original, delayed = live["first_peers"], pulse["first_peers"]
    if len(original) != 1 or len(delayed) != 1:
        return {"same": None, "target": None}
    return {"same": original[0] == delayed[0], "target": delayed[0] == target}


def summarize(rows, panel):
    if [[r["size"], r["slot"]] for r in rows] != panel or len(set(map(tuple, panel))) != 13:
        raise ValueError("incomplete panel")
    totals = {}
    for size in (*PANEL, "all"):
        group = [r for r in rows if size == "all" or r["size"] == size]
        totals[str(size)] = {
            key: {
                kind: {
                    m: sum(r[key][kind][m] for r in group)
                    for m in ("ticks", "pair_ticks", "bouts", "event")
                }
                for kind in ("contacts", "impacts")
            }
            for key in ("normal-live", "normal-coast", "lift-live", "lift-coast")
        }
    delayed = [r["identity"] for r in rows if "identity" in r]
    return {
        "totals": totals,
        "pass": len(delayed) == 3 and all(d["same"] is not None for d in delayed),
    }


def read_ticks(stream, record, n):
    frames = record["frames"]
    ticks = []
    for t in range(1, frames[-1]["tick"] + 1):
        stamp, pairs = json.loads(stream.readline())
        if stamp != t:
            raise ValueError("trace clock drift")
        if stamp > frames[0]["tick"]:
            ticks.append(pairs)
    audit(ticks, frames, n)
    return ticks


@torch.inference_mode()
def run(out: Path, archive: Path = RUNS):
    torch.set_num_threads(1)
    start = time.monotonic()
    out = out.resolve()
    if out.parent != RUNS or not out.name.startswith("rival-contact-pairs-"):
        raise ValueError("use a fresh runs/rival-contact-pairs-* directory")
    ws, plan, model, rival, sources = coast.inputs(archive)
    traced = TraceWorkspace(ws.upstream, ws.root, ws.node_bin)
    prior = checked(ROOT / "summary.json", REPORT)
    old = checked(ROOT / "plan.json", prior["plan_sha256"])
    if old["window"] != WINDOW or any(
        old[k] != v for k, v in plan.items() if k not in ("window", "gate")
    ):
        raise ValueError("plan drift")
    out.mkdir(exist_ok=False)
    digest = freeze(
        out / "plan.json",
        {
            **old,
            "r101": REPORT,
            "core": CORE,
            "gate": "Exact 52-branch replay and counter match, unambiguous first partners on all three delayed focal impacts.",
        },
    )
    rows = []
    for n in PANEL:
        traced.trace = out / f"{n}-ticks.jsonl"
        traced.trace.touch(exist_ok=False)
        with (
            traced.trace.open() as stream,
            PackEnv(track=plan["track"], racers=n, workspace=traced) as env,
        ):
            for source, anchor in zip(sources, prior["rows"], strict=True):
                if source["size"] != n:
                    continue
                row = {k: source[k] for k in ("size", "slot", "event")}
                if any(anchor[k] != v for k, v in row.items()):
                    raise ValueError("event mismatch")
                slot = row["slot"]
                for branch in coast.ARMS:
                    tape = coast.reference(archive, source, branch)
                    control = None
                    for arm in ("live", "coast"):
                        key = f"{branch}-{arm}"
                        name = f"{n}-{slot}-{key}.json"
                        expected = checked(ROOT / name, anchor[branch][arm]["sha256"])
                        rec = coast.rollout(
                            env, model, rival, source, branch, tape, control, window=WINDOW
                        )
                        if rec != expected or len(rec["commands"]) != WINDOW:
                            raise ValueError("R101 replay drift")
                        ticks = read_ticks(stream, rec, n)
                        row[key] = classify(ticks, slot)
                        row[key]["sha256"] = freeze(
                            out / name, {"ticks": ticks, "source": anchor[branch][arm]["sha256"]}
                        )
                        control = rec
                if anchor["lift"]["delayed"]:
                    row["identity"] = identity(
                        row["lift-live"]["impacts"],
                        row["lift-coast"]["impacts"],
                        row["event"]["rival"],
                    )
                rows.append(row)
            if stream.read():
                raise ValueError("extra ticks")
        if cpu_seconds() >= coast.LIMIT:
            raise RuntimeError("CPU cap reached")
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
