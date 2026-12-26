"""R112 stage two. Keep the registered Normal directory read-only."""

import hashlib
import json
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import rival_normal_lock as base
import torch
import tyro
from rival_normal_lock import actions, cpu_seconds, file_sha256, freeze, seats, utc, verify

ROOT = base.RUNS / "rival-normal-lock-r112"
OUT = base.RUNS / "rival-locked-lift-r112"
CUSTODY = "f4370f5101644250c1d70fb462965313097773da57c40b54b967a8d83d8c6a80"
LOCK = "ee798e9e4a3e86012bc346d10595f2b4aab9700657330955258dd8e95570d9d3"
RECEIPT = "93f79593733b8846c213f29376136b2f4c61154b3beb05d5304a533b3926eed8"


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def budget():
    total = 22.75 + cpu_seconds()
    require(total < 180, "combined CPU cap")
    return total


def inputs(custody, review, archive):
    manifest = verify(custody / "SHA256SUMS", CUSTODY)
    for line in manifest.read_text().splitlines():
        sha, path = line.split()
        verify(custody / path, sha)
        if path.startswith("snapshot/"):
            verify(ROOT / Path(path).name, sha)
    receipt = base.checked(ROOT / "receipt.json", RECEIPT)
    ws, model, rival, plan = base.preflight(review, archive)
    require(
        plan == base.checked(ROOT / "starts.json", receipt["starts_sha256"]), "registration drift"
    )
    rows = base.checked(ROOT / "NORMAL.json", receipt["normal_sha256"])
    lock = base.checked(ROOT / "lock.json", LOCK)
    require(
        lock["normal_sha256"] == receipt["normal_sha256"] and receipt["lock_sha256"] == LOCK,
        "lock drift",
    )
    require([r["id"] for r in rows] == base.schedule(), "schedule")
    for r, t in zip(rows, lock["indices"], strict=True):
        require(all(r[k] == t[k] for k in ("id", "normal_sha", "status")), "index mismatch")
        verify(ROOT / (r["id"] + ".npz"), r["normal_sha"])
    trials = [t for t in lock["indices"] if t["status"] == "trigger"]
    require(
        len(trials) == 14 and receipt["resets"] == 18 and receipt["cpu_s"] == 22.75, "budget drift"
    )
    return ws, model, rival, trials


def load(path):
    with np.load(path, allow_pickle=False) as z:
        d = dict(z)
    for key in ("meta", "ticks"):
        d[key] = json.loads(str(d[key]))
    return d


def drive(env, stream, telemetry, model, rival, t):
    item = t["id"]
    a = load(verify(ROOT / (item + ".npz"), t["normal_sha"]))
    meta = a["meta"].copy()
    cut, j = meta["event"]["cut"], meta["event"]["rival"]
    _, n, i = item.split("-")
    n, i = int(n), int(i)
    actor = base.geometry.Driver(model, rival.as_policy(True), i, "visible")
    raw = defaultdict(list)
    frames = []
    h = hashlib.sha256()
    obs, info = env.reset(seed=999)
    while True:
        k = actor.step
        require(info["decision_id"] == k, "clock")
        h.update(base.packet(obs, info))
        if k in (128, cut):
            require(h.hexdigest() == meta["fixed" if k == 128 else "opening"], "prefix")
        frames.append(base.snapshot(info, obs["active"]))
        for key, v in {**obs, **info}.items():
            raw[key].append(v)
        raw["seats"].append(base.read_seats(stream, obs, k))
        if k == cut + 96 or not obs["active"][i] or not obs["active"][j]:
            break
        proposal = actor(obs)
        require(actor.event == (None if k < cut else meta["event"]), "approach drift")
        scores = np.zeros((n, 13), dtype=np.float32)
        scores[i] = seats.logits.query(model, {key: v[i : i + 1] for key, v in obs.items()})
        others = obs["active"].copy()
        others[i] = False
        if others.any():
            scores[others] = rival.actor(rival.norm(torch.as_tensor(obs["state"][others]))).numpy()
        picks = np.stack([x.argmax(1) for x in np.split(scores, [4, 7, 9, 11], axis=1)], axis=1)
        require(np.isfinite(scores).all() and np.array_equal(picks, proposal), "argmax")
        cmd = proposal.copy()
        if 0 <= k - cut < 16 and cmd[j, 1] == 1:
            cmd[j, 1] = 0
        encoded = actions.encode(cmd)
        raw["logits"].append(scores)
        raw["proposal"].append(proposal)
        raw["commands"].append(encoded)
        h.update(encoded.tobytes())
        obs, reward, term, trunc, info = env.step(cmd)
        base.audit(obs, term, trunc)
        for key, value in [("reward", reward), ("terminated", term), ("truncated", trunc)]:
            raw[key].append(value)
    ticks = base.pairs.read_ticks(telemetry, {"frames": frames}, n)
    require(actor.event == meta["event"] and k >= cut + 16, "incomplete speed window")
    meta.update(
        arm="lift",
        steps=k,
        history=h.hexdigest(),
        stop=base.stop_index(ticks[2 * cut :], frames[cut:], i, j),
    )
    path = OUT / (item + ".npz")
    with path.open("xb") as f:
        np.savez(
            f,
            **{key: np.asarray(v) for key, v in raw.items()},
            meta=json.dumps(meta),
            ticks=json.dumps(ticks),
        )
    return file_sha256(path), meta


def query(model, d, donor, k, i, j):
    ego = {key: d[key][k, i : i + 1] for key in d["meta"]["obs_keys"]}
    idx, src = [np.flatnonzero(x["seats"][k, i] == j).item() for x in (d, donor)]
    original = ego["peers"][0, idx].copy()
    other = donor["peers"][k, i, src].copy()
    anchor = seats.anchor(model, ego, idx, other, d["commands"][k, i])
    scores = anchor["scores"]
    swapped = seats.replace(ego, idx, other)
    for name, x in [
        ("restore", seats.replace(swapped, idx, original)),
        ("same", seats.replace(ego, idx, original)),
        ("masked_swap", seats.replace(ego, idx, other, True)),
    ]:
        scores[name] = seats.logits.query(model, x).tolist()
    require(
        scores["factual"] == d["logits"][k, i].tolist() == scores["restore"] == scores["same"]
        and scores["masked"] == scores["masked_swap"],
        "anchor drift",
    )
    return scores, {
        "step": k,
        "seat": j,
        "index": idx,
        "source_index": src,
        "original": original.tolist(),
        "donor": other.tolist(),
    }


def evaluate(model, t, sha):
    item = t["id"]
    a = load(verify(ROOT / (item + ".npz"), t["normal_sha"]))
    b = load(verify(OUT / (item + ".npz"), sha))
    i = int(item.split("-")[-1])
    cut, j = a["meta"]["event"]["cut"], a["meta"]["event"]["rival"]
    edits = []
    for d in (a, b):
        require(np.array_equal(d["seats"] >= 0, d["mask"]), "mask")
        cmd = np.stack([x.argmax(2) for x in np.split(d["logits"], [4, 7, 9, 11], axis=2)], axis=2)
        require(np.array_equal(cmd, d["proposal"]), "proposal")
        if d is b:
            edits = np.flatnonzero(cmd[cut : cut + 16, j, 1] == 1).tolist()
            for offset in edits:
                cmd[cut + offset, j, 1] = 0
        require(np.array_equal(actions.encode(cmd), d["commands"]), "implementation")
    first = cut + edits[0] if edits else len(a["commands"])
    for key in a["meta"]["obs_keys"] + a["meta"]["info_keys"] + ["seats", "proposal", "logits"]:
        require(a[key][: first + 1].tobytes() == b[key][: first + 1].tobytes(), "pre-edit drift")
    require(
        a["ticks"][: 2 * first] == b["ticks"][: 2 * first]
        and np.array_equal(a["commands"][:first], b["commands"][:first]),
        "prefix drift",
    )
    if edits:
        require(
            np.flatnonzero(a["commands"][first] != b["commands"][first]).tolist() == [j],
            "first edit",
        )
    else:
        require(a["meta"]["history"] == b["meta"]["history"], "no-op drift")
    speed = [
        float(b["state"][k, j, base.geometry.SPEED]) * 60
        - float(a["state"][k, j, base.geometry.SPEED]) * 60
        for k in range(cut + 1, cut + 16)
    ]
    end = min(len(d["commands"]) for d in (a, b))
    diff = next(
        (k - cut for k in range(cut, end) if a["commands"][k, i] != b["commands"][k, i]), None
    )
    stop = b["meta"]["stop"]
    row = {
        "id": item,
        "normal_sha": t["normal_sha"],
        "lift_sha": sha,
        "pair_ok": True,
        "edits": edits,
        "speed_delta": speed,
        "stop": stop,
        "first_diff": diff,
    }
    detail = {
        "id": item,
        "normal_stop": a["meta"]["stop"],
        "lift_stop": stop,
        "mean_speed_delta": sum(speed) / 15,
        "first_diff": diff,
    }
    for key in ("near", "far"):
        k = t[key]
        if k is None:
            continue
        reasons = [
            s
            for s, flag in [
                ("no prior edit", not edits or edits[0] >= k),
                ("not slower", sum(speed) >= 0),
                ("Lift censored", k >= stop),
            ]
            if flag
        ]
        detail[key] = {"offset": k, "reasons": reasons}
        if reasons:
            continue
        row[key] = {}
        for arm, x, y in [("normal", a, b), ("lift", b, a)]:
            row[key][arm], detail[key][arm] = query(model, x, y, cut + k, i, j)
    return row, detail


@torch.inference_mode()
def run(custody: Path, review: Path, archive: Path):
    torch.set_num_threads(1)
    start = time.monotonic()
    ws, model, rival, trials = inputs(custody, review, archive)
    OUT.mkdir(exist_ok=False)
    freeze(
        OUT / "started.json",
        {
            "utc": utc(),
            "custody": CUSTODY,
            "normal_receipt": RECEIPT,
            "lock": LOCK,
            "rules": base.RULES,
            "review": base.REVIEW,
            "scorer": base.LOCKER,
            "script": file_sha256(Path(__file__)),
            "trials": trials,
        },
    )
    traced = seats.SeatTrace(ws.upstream, ws.root, ws.node_bin)
    hashes = {}
    with (OUT / "attempts.jsonl").open("x") as journal:
        for road in base.ROADS:
            for n in (3, 5, 8):
                traced.trace = OUT / f"{road}-{n}-ticks.jsonl"
                traced.seats = OUT / f"{road}-{n}-seats.jsonl"
                traced.trace.touch(exist_ok=False)
                traced.seats.touch(exist_ok=False)
                with (
                    traced.trace.open() as ticks,
                    traced.seats.open() as stream,
                    base.PackEnv(
                        track=road, racers=n, collisions=True, slipstream=True, workspace=traced
                    ) as env,
                ):
                    for t in trials:
                        item = t["id"]
                        if not item.startswith(f"{road}-{n}-"):
                            continue
                        require(t == trials[len(hashes)] and budget() < 165, "schedule or budget")
                        print(
                            json.dumps({"id": item, "utc": utc(), "attempt": 19 + len(hashes)}),
                            file=journal,
                            flush=True,
                        )
                        hashes[item], meta = drive(env, stream, ticks, model, rival, t)
                        print(
                            json.dumps(dict(**meta, utc=utc(), lift_sha=hashes[item])),
                            file=journal,
                            flush=True,
                        )
                    require(not ticks.read() and not stream.read(), "extra telemetry")
                budget()
    require(len(hashes) == 14, "incomplete")
    freeze(OUT / "driven.json", {"utc": utc(), "hashes": hashes, "combined_cpu": budget()})
    rows, details = zip(*(evaluate(model, t, hashes[t["id"]]) for t in trials), strict=True)
    freeze(OUT / "LIFT.json", rows)
    freeze(OUT / "sources.json", details)
    verify(ROOT / "lock.json", LOCK)
    with (OUT / "score.json").open("xb") as f:
        subprocess.run(
            [
                sys.executable,
                "-B",
                str(verify(review / "exceed.py", base.LOCKER)),
                "score",
                str(ROOT / "NORMAL.json"),
                LOCK,
                str(OUT / "LIFT.json"),
            ],
            stdout=f,
            check=True,
        )
    files = {p.name: file_sha256(p) for p in sorted(OUT.iterdir())}
    receipt = {
        "utc": utc(),
        "normal_receipt": RECEIPT,
        "custody": CUSTODY,
        "lock": LOCK,
        "files": files,
        "resets": 32,
        "combined_cpu": budget(),
        "wall_s": time.monotonic() - start,
        "review": "Local pair checks only; independent Lift audit pending",
    }
    print(freeze(OUT / "receipt.json", receipt), receipt["combined_cpu"])


if __name__ == "__main__":
    tyro.cli(run)
