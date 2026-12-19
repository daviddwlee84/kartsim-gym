"""Short frozen-observation interventions at and before matched slow contacts under lag."""

from __future__ import annotations

import json
from hashlib import sha256
from pathlib import Path

import torch
import tyro
from lag_forks import stale
from scratch_recovery import ACTORS, PAIRS, PROFILES, freeze, fresh_score, guarded, lag, load

from kartsim_gym import KARTSIM_COMMIT, EnvConfig, KartSimEnv, runtime
from kartsim_gym.manifest import file_sha256

REFERENCE = "5d715e264af0e9f8fe2a17577356901eb31d1b8680db1bd8a0accc5431fdf58c"


class Cut:
    def __init__(self, actor, offset, hold):
        self.actor = actor
        self.branch = stale(actor) if hold else actor
        self.i = 0
        self.offset = offset
        self.digest = sha256()
        self.changed = 0

    def __call__(self, batch):
        proposed = self.actor(batch) if self.i < self.offset else self.branch(batch)
        if self.i <= self.offset:
            self.digest.update(batch.tobytes())
            self.digest.update(proposed.tobytes())
        if self.offset < self.i < self.offset + 32:
            self.changed += int((proposed != self.actor(batch)).any())
        self.i += 1
        return proposed


def run(original: Path, counterpart: Path, paired: Path, reference: Path, out: Path):
    torch.set_num_threads(1)
    if file_sha256(reference) != REFERENCE:
        raise ValueError("unrecognized reference")
    data = json.loads(reference.read_text())
    rows = [
        r
        for r in data["rows"]
        if r["mode"] == "raw" and r["profile"] != "clean" and r["first_slow_contact"]
    ]
    ws = runtime.workspace(
        tuple(dict.fromkeys((*fresh_score.BASE, *(t for t, _ in PAIRS)))),
        auto_setup=False,
        allow_node_download=False,
    )
    if ws.upstream.commit != KARTSIM_COMMIT or len(rows) != 19:
        raise ValueError("wrong pin or incomplete set of contacts")
    paths = {"original": original, "counterpart": counterpart, "paired": paired}
    hashes = {t: file_sha256(ws.track_file(t)) for t in fresh_score.BASE}
    actors = dict(load(p, hashes, k) for k, p in paths.items())
    out.mkdir(parents=True, exist_ok=False)
    freeze(
        out / "plan.json",
        {
            "reference": REFERENCE,
            "actors": ACTORS,
            "duration": 32,
            "earlier": 128,
            "gate": "fewer losses before contact than at contact",
        },
    )
    results = []
    for row in rows:
        actor = actors[row["seed"]]
        cut = row["first_slow_contact"]["decision"]
        if cut <= 128:
            raise ValueError("short history")
        condition = PROFILES[row["profile"]]
        rec = {
            "track": row["track"],
            "kart": row["kart"],
            "profile": row["profile"],
            "seed": row["seed"],
            "live": row["outcome"],
        }
        for label, offset in [("earlier", cut - 128), ("contact", cut)]:
            reference_act = Cut(actor, offset, False)
            branch_act = Cut(actor, offset, True)
            with KartSimEnv(
                row["track"],
                config=EnvConfig(kart=row["kart"]),
                mode="eval",
                workspace=ws,
                engine="native",
                engine_fallback=False,
                auto_setup=False,
            ) as env:
                ref = lag.race(env, guarded(reference_act), condition)
                if any(row[k] != v for k, v in ref.items()):
                    raise RuntimeError("baseline failed reproduction")
                test = lag.race(env, guarded(branch_act), condition)
            if (
                reference_act.digest.digest() != branch_act.digest.digest()
                or branch_act.i <= offset
            ):
                raise RuntimeError("prefix mismatch")
            rec[label] = {
                "outcome": test["outcome"],
                "changed": branch_act.changed,
                "prefix": branch_act.digest.hexdigest(),
            }
        results.append(rec)
    freeze(out / "summary.json", {"rows": results, "cpu_s": lag.ld.cpu_seconds()})
    print("live finishes", sum(r["live"] == "finished" for r in results))
    for label in ("earlier", "contact"):
        print(
            label,
            "finished",
            sum(r[label]["outcome"] == "finished" for r in results),
            "no-op",
            sum(not r[label]["changed"] for r in results),
        )


if __name__ == "__main__":
    tyro.cli(run)
