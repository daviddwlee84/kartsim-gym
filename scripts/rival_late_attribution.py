"""R107: paired target-only swaps on both factual R106 ego histories."""

import json
import time
from pathlib import Path

import numpy as np
import rival_contact_pairs as pairs
import rival_fresh_approaches as fresh
import rival_lift_logits as logits
import torch
import tyro
from novel_roads import freeze
from pass_forks import checked as verify
from rival_residual_scale import RUNS, checked
from road_vote import cpu_seconds

from kartsim_gym import actions
from kartsim_gym.pack_env import PackEnv
from kartsim_gym.protocol import OBS_DIM

ROOT = RUNS / "rival-fresh-approaches-r106"
REPORT = "1f3bc148f9a124bb009d7360e72f2daa16d79e114bc63425a8bb77aafc7fd392"
ENTRY = "7194038dd9cf69a77bc041655bd04d727afe1083b7d67d2287401f351e0942bf"
FOCUS = "wkc_R04-5-eight-4"
NULLS = ("masked", "zero_target", "zero_all", "solo")
GATE = "At offset 46 of wkc_R04-5-eight-4, Exceed must follow the target row on both anchors. Masked swaps must be invariant; target mask, zero target, zero all and solo must not reproduce the factual divergence."


class SeatTrace(pairs.TraceWorkspace):
    seats: Path

    def run(self, *command, cwd=None):
        entry = Path(command[1]).resolve().with_name("race-probe.ts")
        if not entry.parent.parent.name.startswith("pack-env-") or entry.is_symlink():
            raise ValueError("temporary build required")
        text = verify(entry, ENTRY).read_text()
        marker = "    observers[i].observe("
        if text.count(marker) != 1:
            raise ValueError("seat logging hook drift")
        hook = f'    logSeats({json.dumps(str(self.seats))},JSON.stringify([race.ticks,i,others.map(o=>o.slot)])+"\\n");\n'
        entry.write_text(
            'import {appendFileSync as logSeats} from "node:fs";\n'
            + text.replace(marker, hook + marker)
        )
        return super().run(*command, cwd=cwd)


class Capture:
    def __init__(self, env, seats, row):
        self.env, self.seats, self.row = env, seats, row
        self.seen = {}

    def save(self, obs, info):
        k = info["decision_id"] - self.row["event"]["cut"]
        for i in range(self.row["size"]):
            tick, slot, ids = json.loads(self.seats.readline())
            if (tick, slot) != (2 * info["decision_id"], i):
                raise ValueError("seat trace drift")
            if i == self.row["slot"] and obs["active"][i] and k in self.row["offsets"]:
                expected = set(np.flatnonzero(obs["active"])) - {i}
                if (
                    set(ids) != expected
                    or len(ids) != len(expected)
                    or len(ids) != obs["mask"][i].sum()
                ):
                    raise ValueError("invalid peer identities")
                self.seen[k] = ({key: v[i : i + 1].copy() for key, v in obs.items()}, ids)

    def reset(self, seed):
        obs, info = self.env.reset(seed=seed)
        self.save(obs, info)
        return obs, info

    def step(self, cmd):
        result = self.env.step(cmd)
        self.save(result[0], result[-1])
        return result


def choices(scores):
    if scores.shape != (sum(actions.HEADS),) or not np.isfinite(scores).all():
        raise ValueError("invalid logits")
    return {
        name: int(part.argmax())
        for name, part in zip(
            actions.HEAD_NAMES, np.split(scores, np.cumsum(actions.HEADS)[:-1]), strict=True
        )
    }


def replace(ego, index, values, masked=False):
    if not ego["mask"][0, index]:
        raise ValueError("invisible target")
    peers = ego["peers"].copy()
    peers[0, index] = values
    mask = ego["mask"].copy()
    if masked:
        mask[0, index] = False
    return {**ego, "peers": peers, "mask": mask}


def anchor(model, ego, index, donor, command):
    original = ego["peers"][0, index].copy()
    swapped = replace(ego, index, donor)
    factual = logits.query(model, ego)
    restored = logits.query(model, replace(swapped, index, original))
    masked = logits.query(model, replace(ego, index, original, True))
    masked_swap = logits.query(model, replace(ego, index, donor, True))
    if not np.array_equal(factual, restored) or tuple(choices(factual).values()) != actions.decode(
        command
    ):
        raise ValueError("reconstruction drift")
    if not np.array_equal(masked, masked_swap):
        raise ValueError("masked swap drift")
    scores = {
        "factual": factual,
        "swap": logits.query(model, swapped),
        "masked": masked,
        "zero_target": logits.query(model, replace(ego, index, 0)),
        "zero_all": logits.query(model, {**ego, "peers": np.zeros_like(ego["peers"])}),
        "solo": model.base.actor(model.encode(ego)[:, :OBS_DIM])[0].detach().numpy(),
    }
    return {
        "index": index,
        "measurement": original.tolist(),
        "choices": {k: choices(v) for k, v in scores.items()},
        "scores": {k: v.tolist() for k, v in scores.items()},
        "heads": logits.contrasts(factual, scores["swap"]),
    }


def sample(model, states, target, commands, k):
    (a, ids), (b, other) = states
    if set(ids) != set(other) or target not in ids or not np.array_equal(a["mask"], b["mask"]):
        return {"offset": k, "unresolved": True}
    i, j = ids.index(target), other.index(target)
    left = anchor(model, a, i, b["peers"][0, j], commands[0])
    right = anchor(model, b, j, a["peers"][0, i], commands[1])
    return {
        "offset": k,
        "unresolved": False,
        "normal": left,
        "lift": right,
        "same_ego": np.array_equal(a["state"], b["state"]),
        "same_others": all(
            np.array_equal(a["peers"][0, ids.index(x)], b["peers"][0, other.index(x)])
            for x in ids
            if x != target
        ),
    }


def follows(s, h):
    a, b = (s[key]["choices"] for key in ("normal", "lift"))
    return (
        a["factual"][h] != b["factual"][h]
        and a["swap"][h] == b["factual"][h]
        and b["swap"][h] == a["factual"][h]
    )


def metrics(samples):
    valid = [s for s in samples if not s["unresolved"]]
    out = {
        "offsets": len(samples),
        "unresolved": len(samples) - len(valid),
        "rank_changes": sum(s["normal"]["index"] != s["lift"]["index"] for s in valid),
    }
    for h in actions.HEAD_NAMES:
        head = {
            "sensitive": [],
            "normal_flip": [],
            "lift_flip": [],
            "follows": [],
            "max_delta": 0.0,
        }
        for s in valid:
            deltas = []
            for key in ("normal", "lift"):
                v = s[key]["heads"][h]
                deltas.append(v["delta"])
                if v["choices"][0] != v["choices"][1]:
                    head[key + "_flip"].append(s["offset"])
            head["max_delta"] = max(head["max_delta"], *deltas)
            if min(deltas) > logits.EPS:
                head["sensitive"].append(s["offset"])
            if follows(s, h):
                head["follows"].append(s["offset"])
        out[h] = head
    return out


def summarize(rows, focus):
    if (
        len(rows) != 16
        or len({r["id"] for r in rows}) != 16
        or sum(r["offsets"] for r in rows) != 845
    ):
        raise ValueError("incomplete R106 panel")
    heads = {
        h: {
            k: sum(bool(r[h][k]) for r in rows)
            for k in ("sensitive", "normal_flip", "lift_flip", "follows")
        }
        for h in actions.HEAD_NAMES
    }
    passed = (
        not any(r["unresolved"] for r in rows)
        and follows(focus, "exceed")
        and all(
            focus["normal"]["choices"][k]["exceed"] == focus["lift"]["choices"][k]["exceed"]
            for k in NULLS
        )
    )
    return {"heads": heads, "pass": passed}


@torch.inference_mode()
def run(out: Path, archive: Path = RUNS):
    torch.set_num_threads(1)
    start = time.monotonic()
    out = out.resolve()
    if out.parent != RUNS or not out.name.startswith("rival-late-attribution-"):
        raise ValueError("use a fresh runs/rival-late-attribution-* directory")
    ws, plan, model, rivals, _ = fresh.register(archive)
    prior = checked(ROOT / "summary.json", REPORT)
    if (
        checked(ROOT / "plan.json", prior["plan_sha256"]) != plan
        or not prior["pass"]
        or any(prior[k] != v for k, v in fresh.summarize(prior["rows"]).items())
    ):
        raise ValueError("R106 registration drift")
    selected = [r for r in prior["rows"] if r.get("usable")]
    out.mkdir(exist_ok=False)
    digest = freeze(
        out / "plan.json",
        {
            **plan,
            "r106": REPORT,
            "entry": ENTRY,
            "gate": GATE,
            "eps": logits.EPS,
            "openings": [r["opening"] for r in selected],
        },
    )
    traced = SeatTrace(ws.upstream, ws.root, ws.node_bin)
    rows = []
    focus = None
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
                for r in selected:
                    if (r["track"], r["size"]) != (road, n):
                        continue
                    i = r["slot"]
                    name = f"{road}-{n}-{r['opponent']}-{i}"
                    expected = checked(ROOT / f"{name}.json", r["sha256"])
                    captured = []
                    for b in ("normal", "lift"):
                        observer = Capture(env, seats, r)
                        rec = fresh.simulate(observer, stream, model, rivals[r["opponent"]], r, b)
                        if rec != expected[b] or list(observer.seen) != r["offsets"]:
                            raise ValueError("R106 replay mismatch")
                        captured.append(observer.seen)
                    samples = [
                        sample(
                            model,
                            [x[k] for x in captured],
                            r["event"]["rival"],
                            [expected[b]["commands"][k][i] for b in ("normal", "lift")],
                            k,
                        )
                        for k in r["offsets"]
                    ]
                    if name == FOCUS:
                        focus = next(s for s in samples if s["offset"] == 46)
                    rows.append(
                        {
                            "id": name,
                            "sha256": freeze(out / f"{name}.json", samples),
                            **metrics(samples),
                        }
                    )
                if stream.read() or seats.read():
                    raise ValueError("extra telemetry")
            if cpu_seconds() >= fresh.LIMIT:
                raise RuntimeError("CPU cap reached")
    result = summarize(rows, focus)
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
        result,
    )


if __name__ == "__main__":
    tyro.cli(run)
