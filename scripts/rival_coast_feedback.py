"""R104: isolate immediate focal policy feedback after a single neutral command."""

import time
from pathlib import Path
from statistics import mean

import numpy as np
import rival_coast_control as coast
import rival_contact_pairs as pairs
import rival_single_coast as single
import torch
import tyro
from novel_roads import freeze
from rival_residual_scale import PANEL, RUNS, checked
from road_vote import cpu_seconds

from kartsim_gym import actions, observation
from kartsim_gym.pack_env import PackEnv

ROOT = RUNS / "rival-single-coast-r103"
REPORT = "177bbffc4e84766d67619d9ac34121c2abc30fbe3c0e2b695f8f6c2ac1aa136b"
TIMES = (8, 32, 96)
PREV = observation.index("prev_steer")
GATE = "At 96 improve mean progress vs One in both conditions; no new focal contact-positive approaches, extra rescues or interruptions. Also check each grid separately."


def echo(cmd, previous):
    steer, accel, *rest = cmd
    if steer == 3:
        direction = previous if abs(previous) == 2 else (-2 if previous == 1 else 2)
    else:
        direction = (0, -1, 1)[steer]
    return [direction, (0, 1, -1)[accel], *rest]


class Feedback:
    replay_heads = slice(None)

    def __init__(self, model, rival, slot, target, branch, zero):
        self.model, self.rival, self.slot, self.target, self.branch, self.zero = (
            model,
            rival,
            slot,
            target,
            branch,
            zero,
        )
        self.log = []

    def apply(self, k, obs, cmd):
        i = self.slot
        ego = {key: v[i : i + 1] for key, v in obs.items()}
        proposal = self.model.greedy(ego)[0]
        expected = proposal.copy()
        if k == 1:
            expected[1] = 0
        if not np.array_equal(expected, cmd[i]):
            raise ValueError("live focal proposal drift")
        others = obs["active"].copy()
        others[i] = False
        peers = np.zeros_like(cmd)
        if others.any():
            peers[others] = self.rival(obs["state"][others])
        j = self.target
        if self.branch == "lift" and k < coast.lift.HOLD and peers[j, 1] == 1:
            peers[j, 1] = 0
        if not np.array_equal(peers[others], cmd[others]):
            raise ValueError("rival command drift")
        if 2 <= k <= 8:
            source = actions.decode(self.zero["commands"][k - 1][i])
            cmd[i, self.replay_heads] = source[self.replay_heads]
        self.expected = [
            echo(c, int(s[PREV])) for c, s in zip(cmd.tolist(), obs["state"], strict=True)
        ]
        self.log.append(
            {
                "step": k,
                "proposal": int(actions.encode(proposal)),
                "applied": int(actions.encode(cmd[i])),
            }
        )

    def check(self, obs, encoded):
        if encoded[self.slot] != self.log[-1]["applied"]:
            raise ValueError("encoded input mismatch")
        prev = obs["state"][:, PREV : PREV + 5]
        active = obs["active"]
        if not np.array_equal(prev[active], np.asarray(self.expected)[active]):
            raise ValueError("previous command mismatch")
        self.log[-1]["echo"] = prev[self.slot].tolist()


def describe(rec, ticks, i, target):
    data = single.describe(rec, ticks, i, target)
    frames = rec["frames"]
    data["metres"] = {
        str(t): frames[t]["route"][i] - frames[0]["route"][i] if t < len(frames) else None
        for t in TIMES
    }
    return data


def compare(group, base):
    paired = [(x[base], x["feedback"]) for x in group]
    d = {
        "interrupted": sum(not (a["complete"] and b["complete"]) for a, b in paired),
        "extra_rescue": sum(b["rescues"] > a["rescues"] for a, b in paired),
    }
    for kind in single.KINDS:
        flags = [(a[kind]["event"], b[kind]["event"]) for a, b in paired]
        d[kind] = {
            "new": sum(not a and b for a, b in flags),
            "avoided": sum(a and not b for a, b in flags),
        }
    for t in map(str, TIMES):
        values = [(a["metres"][t], b["metres"][t]) for a, b in paired]
        d[t] = None if any(None in v for v in values) else mean(y - x for x, y in values)
    return d


def score(rows):
    groups = {}
    for size in (*PANEL, "all"):
        subset = [r for r in rows if size == "all" or r["size"] == size]
        grid = {}
        for branch in coast.ARMS:
            data = [r[branch] for r in subset]
            d = {base: compare(data, base) for base in ("zero", "one")}
            d["edits"] = sum(x["edits"] for x in data)
            d["noop"] = sum(not x["edits"] for x in data)
            one = d["one"]
            d["pass"] = (
                not (one["interrupted"] or one["extra_rescue"] or one["any"]["new"])
                and one["96"] > 0
            )
            grid[branch] = d
        groups[str(size)] = grid
    return {
        "groups": groups,
        "pass": all(x["pass"] for x in groups["all"].values()),
        "per_grid_pass": all(x["pass"] for grid in groups.values() for x in grid.values()),
    }


def summarize(rows, panel):
    if (
        [[r["size"], r["slot"]] for r in rows] != panel
        or len(set(map(tuple, panel))) != 13
        or [8, 1] not in panel
    ):
        raise ValueError("incomplete panel")
    return {
        "full": score(rows),
        "without_8_1": score([r for r in rows if (r["size"], r["slot"]) != (8, 1)]),
    }


def validate(rec, log, one, zero, i):
    if (
        not rec["prefix"] == one["prefix"] == zero["prefix"]
        or rec["frames"][:2] != one["frames"][:2]
        or rec["commands"][0] != one["commands"][0]
    ):
        raise ValueError("pulse drift")
    for k, (entry, cmd) in enumerate(zip(log, rec["commands"], strict=True), 1):
        expected = (
            one["commands"][0][i]
            if k == 1
            else zero["commands"][k - 1][i]
            if k <= 8
            else entry["proposal"]
        )
        if cmd[i] != expected or entry["applied"] != expected or k != entry["step"]:
            raise ValueError("override drift")
    edits = sum(x["proposal"] != x["applied"] for x in log[1:8])
    if not edits and rec != one:
        raise ValueError("no-op drift")
    return edits


@torch.inference_mode()
def run(out: Path, archive: Path = RUNS):
    torch.set_num_threads(1)
    start = time.monotonic()
    out = out.resolve()
    if out.parent != RUNS or not out.name.startswith("rival-coast-feedback-"):
        raise ValueError("use a fresh runs/rival-coast-feedback-* directory")
    ws, plan, model, rival, sources = coast.inputs(archive)
    traced = pairs.TraceWorkspace(ws.upstream, ws.root, ws.node_bin)
    prior = checked(pairs.ROOT / "summary.json", pairs.REPORT)
    trace = checked(single.ROOT / "summary.json", single.REPORT)
    one_report = checked(ROOT / "summary.json", REPORT)
    old = checked(ROOT / "plan.json", one_report["plan_sha256"])
    if (
        old["pulse"] != 1
        or old["core"] != pairs.CORE
        or old["r102"] != single.REPORT
        or old["r101"] != pairs.REPORT
        or old["window"] != pairs.WINDOW
        or any(old[k] != v for k, v in plan.items() if k not in ("window", "gate", "pulse"))
    ):
        raise ValueError("plan drift")
    out.mkdir(exist_ok=False)
    digest = freeze(
        out / "plan.json",
        {
            **old,
            "r103": REPORT,
            "override": [2, 8],
            "controls": [0, 1],
            "times": TIMES,
            "gate": GATE,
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
            for source, p, t, o in zip(
                sources, prior["rows"], trace["rows"], one_report["rows"], strict=True
            ):
                if source["size"] != n:
                    continue
                row = {k: source[k] for k in ("size", "slot", "event")}
                if any(not p[k] == t[k] == o[k] == v for k, v in row.items()):
                    raise ValueError("event drift")
                i = row["slot"]
                target = row["event"]["rival"]
                for b in coast.ARMS:
                    name = f"{n}-{i}-{b}.json"
                    zero, zt = single.baseline(p, t, b, "live")
                    saved = checked(ROOT / name, o[b]["one"]["sha256"])
                    one, ot = saved["record"], saved["ticks"]
                    pairs.audit(ot, one["frames"], n)
                    feedback = Feedback(model, rival, i, target, b, zero)
                    rec = coast.rollout(
                        env,
                        model,
                        rival,
                        source,
                        b,
                        coast.reference(archive, source, b),
                        zero,
                        window=pairs.WINDOW,
                        pulse=1,
                        feedback=feedback,
                    )
                    edits = validate(rec, feedback.log, one, zero, i)
                    ticks = pairs.read_ticks(stream, rec, n)
                    if ticks[:2] != ot[:2]:
                        raise ValueError("pulse contact drift")
                    row[b] = {
                        a: describe(record, events, i, target)
                        for a, record, events in [
                            ("zero", zero, zt),
                            ("one", one, ot),
                            ("feedback", rec, ticks),
                        ]
                    }
                    row[b]["edits"] = edits
                    row[b]["sha256"] = freeze(
                        out / name, {"record": rec, "ticks": ticks, "log": feedback.log}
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
        result["full"]["pass"],
    )


if __name__ == "__main__":
    tyro.cli(run)
