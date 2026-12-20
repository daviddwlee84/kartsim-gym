"""R22: feedback versus the same donor tape after a verified wall impact."""

from __future__ import annotations

import io
import json
import shutil
import struct
import time
from collections import Counter
from hashlib import sha256
from pathlib import Path

import recovery_rescues as audit
import recovery_transfer as rt
import torch
import tyro
from ground_loss import ROOT, RUNS
from learned_delay import cpu_seconds
from novel_roads import freeze
from rescue_free import verified

from kartsim_gym import KARTSIM_COMMIT, EnvConfig, observation, runtime
from kartsim_gym.manifest import file_sha256

SPLIT = 400
WINDOWS = ("early", "late")
WALL = observation.index("wall_contact")
LIMIT = 215  # Reserve the remainder of 240 CPU seconds for shutdown and tests.


def build(out, hashes):
    # Reuse R21's pin, profile, server and track checks and private workspace.
    ws = audit.build(out, hashes)
    source = runtime.workspace(audit.TRACKS, auto_setup=False, allow_node_download=False)
    entry = ws.client / "kartsim-gym-contact-branches.ts"
    shutil.copyfile(ROOT / "src/kartsim_gym/_js" / entry.name, entry)
    source.run("node", "esbuild-bench.mjs", str(entry), str(ws.client / "env-server.mjs"))
    return ws


def contacts(record, observed, outcome):
    walls = record["walls"]
    if (
        any(type(t) is not int or not 0 <= t < record["ticks"] for t in walls)
        or walls != sorted(set(walls))
        or {t // 2 + 1 for t in walls} != observed
        or record["terminal"] != (outcome != rt.CUTOFF)
        or (outcome == rt.CUTOFF and record["ticks"] != 2 * record["steps"])
    ):
        raise ValueError("inconsistent physical contact or terminal record")
    cuts = dict.fromkeys(WINDOWS)
    for i in sorted(observed):
        window = "early" if i <= SPLIT else "late"
        if i - 1 not in observed and cuts[window] is None:
            cuts[window] = i
    return cuts


class Races(audit.OfficialRaces):
    """Keep the applied commands and decision wall flags alongside R17's history digest."""

    def reset(self, *, seed):
        self.applied = []
        self.observed = set()
        obs, info = super().reset(seed=seed)
        self.digest = sha256(obs.tobytes())
        self.prefixes = {}
        return obs, info

    def step(self, action):
        obs, reward, term, trunc, info = super().step(action)
        self.applied.append(action)
        self.digest.update(bytes(action))
        self.digest.update(struct.pack("<d??", info["progress"], term, trunc))
        self.digest.update(obs.tobytes())
        i = len(self.applied)
        if obs[WALL]:
            self.observed.add(i)
            if i - 1 not in self.observed:
                self.prefixes[i] = self.digest.hexdigest()
        return obs, reward, term, trunc, info

    def trial(self, policy, tape, cut, reference=None):
        # RUSAGE_CHILDREN only includes the open worker after it exits.
        if cpu_seconds() + time.monotonic() - self.started_at >= LIMIT - 10:
            raise TimeoutError("insufficient headroom for another race")
        limit = len(tape) if policy is None else self.config.eval_steps()
        (self.workspace.client / "limit.txt").write_text(str(limit))
        prefix = () if reference is not None else tape
        history, race = rt.drive(self, time.monotonic(), policy, prefix, cut)
        log = self.workspace.client / "counts.jsonl"
        with log.open("rb") as stream:
            stream.seek(self.position)
            record = json.loads(stream.read())
            self.position = stream.tell()
        summary = json.loads(json.dumps(race))
        audit.check_replay(race, reference or summary, record, self.config.kart)
        cuts = contacts(record, self.observed, race["outcome"])
        if reference is not None and history != tape:
            raise ValueError("different R17 donor proposals")
        result = {**record, **summary, "cuts": cuts, "prefixes": self.prefixes}
        return result, self.applied


def match(donor, live, fixed, cut):
    release = cut + rt.WIDTH
    for arm in (live, fixed):
        if arm["prefixes"].get(cut) != donor["prefixes"][cut]:
            raise ValueError("different history through impact")
        for field in ("events", "walls"):
            if [t for t in arm[field] if t < 2 * cut] != [t for t in donor[field] if t < 2 * cut]:
                raise ValueError("different impact ticks")
    if live["snapshots"] != fixed["snapshots"] or str(cut) not in live["snapshots"]:
        raise ValueError("different history or FIFO at impact or release")
    for field in ("events", "walls"):
        if [t for t in live[field] if t < 2 * release] != [
            t for t in fixed[field] if t < 2 * release
        ]:
            raise ValueError("different ticks through release")
    if min(live["steps"], fixed["steps"]) <= release:
        if live["trace"] != fixed["trace"] or live["outcome"] != fixed["outcome"]:
            raise ValueError("different early terminals")
        return False
    if str(release) not in live["snapshots"]:
        raise ValueError("missing release snapshot")
    return True


def fork(trial, policy, tape, donor, cut, side):
    if cut is None:
        return {"status": "no_contact"}
    release = cut + rt.WIDTH
    if len(tape) <= release:
        return {"status": "short_tape"}
    forced, changed = rt.override(tape, side, cut)
    if not changed:
        return {"status": "no_op"}
    live, a = trial(policy, forced[:release], cut)
    fixed, b = trial(None, forced, cut)
    released = match(donor, live, fixed, cut)
    first = next((i for i, (x, y) in enumerate(zip(a, b, strict=False)) if x != y), None)
    if first is not None and first < release:
        raise ValueError("different commands before release")
    return {
        "status": "changed" if released else "early_terminal",
        "changed": changed,
        "first_applied_difference": first,
        "live": live,
        "fixed": fixed,
    }


def compare(rows):
    pairs = [r for r in rows if r["status"] == "changed"]
    result = {
        "slots": dict(Counter(r["status"] for r in rows)),
        "pairs": len(pairs),
        "diverged": sum(r["first_applied_difference"] is not None for r in pairs),
    }
    wins = Counter()
    for r in pairs:
        live, fixed = (
            r[a]["outcome"] == "finished" and not r[a]["events"] and r[a]["steps"] <= r["deadline"]
            for a in ("live", "fixed")
        )
        wins[
            "both"
            if live and fixed
            else "live_only"
            if live
            else "fixed_only"
            if fixed
            else "neither"
        ] += 1
    result["by_deadline"] = dict(wins)
    for arm in ("live", "fixed"):
        races = [r[arm] for r in pairs]
        result[arm] = {
            "outcomes": dict(Counter(a["outcome"] for a in races)),
            "zero_finishes": sum(a["outcome"] == "finished" and not a["events"] for a in races),
            "rescues": {
                outcome: sum(len(a["events"]) for a in races if a["outcome"] == outcome)
                for outcome in sorted({a["outcome"] for a in races})
            },
        }
    return result


def summarize(donors, rows):
    expected = {(*key, w, s) for key in donors for w in WINDOWS for s in rt.SIDES}
    keys = {(r["seed"], r["track"], r["kart"], r["window"], r["side"]) for r in rows}
    if keys != expected or len(rows) != len(expected):
        raise ValueError("incomplete or duplicate contact panel")
    groups = sorted({(d["outcome"], k) for (_, _, k), d in donors.items()})
    return {
        "all": compare(rows),
        "groups": {
            f"{o}/{k}": compare([r for r in rows if (r["donor_outcome"], r["kart"]) == (o, k)])
            for o, k in groups
        },
    }


def run(out: Path = Path("runs/contact-branches")):
    out = out.resolve()
    if out.parent != RUNS or not out.name.startswith("contact-branches"):
        raise ValueError("expected fresh runs/contact-branches* folder")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    donors, tapes, _, hashes = audit.archive()
    policies = {}
    for seed, folder in audit.STUDIES.items():
        data = verified(RUNS / folder / "out/study/eight/actor.pt", rt.ACTORS[seed])
        policies[seed] = rt.fresh_score.policy(io.BytesIO(data))
    out.mkdir(exist_ok=False)
    ws = build(out, hashes)
    plan = freeze(
        out / "plan.json",
        {
            "protocol": (ROOT / "docs/research/contact-branches.md")
            .read_text()
            .split("## Results")[0],
            "script": file_sha256(Path(__file__)),
            "pin": KARTSIM_COMMIT,
            "panels": audit.PANELS,
            "actors": rt.ACTORS,
            "tracks": hashes,
            "pairs": rt.PAIRS,
            "profiles": audit.PROFILES,
            "seed": rt.lag.dr.SEED,
            "engine": "js",
            "server": audit.SERVER,
            "probe": file_sha256(ws.client / "env-server.mjs"),
            "profile": rt.PROFILE,
            "sides": rt.SIDES,
            "width": rt.WIDTH,
            "split": SPLIT,
            "cpu_limit_s": LIMIT,
            "donors": [
                {"key": key, "outcome": d["outcome"], "trace": d["trace"]}
                for key, d in donors.items()
            ],
        },
    )
    rows, originals = [], []
    position = 0
    for track, kart in rt.PAIRS:
        with Races(
            track,
            config=EnvConfig(kart=kart),
            mode="eval",
            workspace=ws,
            engine="js",
            auto_setup=False,
        ) as env:
            env.position = position
            env.started_at = time.monotonic()
            for seed, policy in policies.items():
                key = seed, track, kart
                tape = list(map(tuple, tapes[key][0]))
                donor, _ = env.trial(policy, tape, rt.OFFSET, donors[key])
                cell = {"seed": seed, "track": track, "kart": kart}
                originals.append({**cell, **donor})
                for window, cut in donor["cuts"].items():
                    for side in rt.SIDES:
                        result = fork(env.trial, policy, tape, donor, cut, side)
                        rows.append(
                            {
                                **cell,
                                "window": window,
                                "side": side,
                                "cut": cut,
                                "donor_outcome": donor["outcome"],
                                "deadline": donor["steps"],
                                **result,
                            }
                        )
            position = env.position
        print(track, kart, len(rows), round(cpu_seconds(), 2), flush=True)
    scores = summarize(donors, rows)
    if cpu_seconds() >= LIMIT:
        raise TimeoutError("CPU reserve reached")
    freeze(
        out / "summary.json",
        {
            "plan_sha256": plan,
            "donors": originals,
            "rows": rows,
            **scores,
            "cpu_s": cpu_seconds(),
        },
    )
    print(scores)


if __name__ == "__main__":
    tyro.cli(run)
