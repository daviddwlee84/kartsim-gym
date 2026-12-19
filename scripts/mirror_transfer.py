"""Does logit reflection preserve three-kart performance under actuator latency?"""

from __future__ import annotations

import json
from itertools import product
from pathlib import Path

import tyro
from adaptive_delay import drive
from delay_recovery import SEED
from mirror_probe import PARENT, symmetric
from novel_roads import freeze

from kartsim_gym import KARTSIM_COMMIT, EnvConfig, KartSimEnv, benchmark, evaluate, runtime
from kartsim_gym.manifest import file_sha256

TRACKS = (benchmark.HOME_TRACK, *benchmark.ZERO_SHOT_TRACKS)
KARTS = (0, 1398, 83)


def report(rows, lags=(0, 2)):
    groups = {}
    for lag, kart in product(lags, KARTS):
        subset = [r for r in rows if r["lag"] == lag and r["kart"] == kart]
        counts = {}
        for name in ("parent", "mirror"):
            cases = [r for r in subset if r["name"] == name]
            if len(cases) != 5 or {r["track"] for r in cases} != set(TRACKS):
                raise ValueError("incomplete comparison")
            counts[name] = [r["track"] for r in cases if r["outcome"] == "finished"]
        groups[f"{lag}-{kart}"] = counts
    return groups


def forks(ws, policies, reference, out):
    import contact_response as cr

    if file_sha256(reference) != "81d6b10dd93f2b25ad2bb3dd174682a9fed5d4228e2f940361e7ce4d98702e3d":
        raise ValueError("unexpected contact panel")
    data = json.loads(reference.read_text())
    pairs = []
    for old in data["rows"]:
        if old["cut"] is None:
            continue
        track, kart, cut = old["track"], old["kart"], old["cut"]
        with KartSimEnv(
            track,
            config=EnvConfig(kart=kart),
            mode="eval",
            engine="native",
            engine_fallback=False,
            workspace=ws,
            auto_setup=False,
        ) as env:
            base, info = drive(env, policies["parent"], cr.PROFILE, "baseline")
            if info["first_trigger"] != cut or cr.rf.score(base, cut, base) != old["live"]:
                raise RuntimeError("changed baseline")
            branch, _ = drive(env, policies["mirror"], cr.PROFILE, "baseline", prefix=base[:cut])
            metrics = cr.contrast(base, branch, cut)
            if metrics["prefix_sha256"] != old["prefix_sha256"]:
                raise ValueError("changed prefix")
            pairs.append({"track": track, "kart": kart, "baseline": old["live"], "mirror": metrics})
            print(track, kart, old["live"]["finish_s"], metrics["finish_s"], metrics["local_100m"])
    freeze(out / "summary.json", pairs)


def run(
    init: Path,
    out: Path,
    followup: bool = False,
    reference: Path | None = None,
    variable: bool = False,
):
    import torch

    from kartsim_gym.baselines import ppo

    torch.set_num_threads(1)
    ws = runtime.workspace(TRACKS, auto_setup=False, allow_node_download=False)
    if file_sha256(init) != PARENT or ws.upstream.commit != KARTSIM_COMMIT:
        raise ValueError("unexpected parent or simulator")
    if variable and (followup or reference is not None):
        raise ValueError("use only one study")
    lags = (1, 3) if followup or variable else (0, 2)
    profiles = (
        {1: ((0, 1), (421, 3), (1493, 1)), 3: ((0, 2), (613, 4), (1709, 2))}
        if variable
        else {i: ((0, i),) for i in lags}
    )
    model = ppo.load(init)[0].eval()
    policies = {"parent": model.as_policy(True), "mirror": symmetric(model)}
    out.mkdir(parents=True, exist_ok=False)
    if reference is not None:
        if followup:
            raise ValueError("choose either the followup or the contact panel")
        freeze(
            out / "plan.json",
            {
                "reference": file_sha256(reference),
                "parent": PARENT,
                "delay": 2,
                "mode": "switch-after-contact",
            },
        )
        return forks(ws, policies, reference, out)
    freeze(
        out / "plan.json",
        {
            "pin": KARTSIM_COMMIT,
            "parent": PARENT,
            "karts": KARTS,
            "seed": SEED,
            "tracks": TRACKS,
            "profiles": profiles,
            "engine": "native",
            "gate": "more finishes with no paired losses"
            if variable
            else "more finishes at each additional lag"
            if followup
            else "more delayed finishes on at least two karts without clean home losses",
        },
    )
    rows = []
    for track, kart in product(TRACKS, KARTS):
        config = EnvConfig(kart=kart)
        with KartSimEnv(
            track,
            config=config,
            mode="eval",
            engine="native",
            engine_fallback=False,
            workspace=ws,
            auto_setup=False,
        ) as env:
            for lag, name in product(lags, policies):
                trace, _ = drive(env, policies[name], profiles[lag], "baseline")
                last = trace[-1]
                row = {
                    "name": name,
                    "track": track,
                    "kart": kart,
                    "lag": lag,
                    "outcome": last.outcome,
                    "decisions": len(trace),
                    "switches": sum(0 < i < len(trace) for i, _ in profiles[lag]),
                }
                if last.outcome == "finished":
                    commands = [r.applied for r in trace]
                    result = evaluate.Race(
                        "finished",
                        last.race_s,
                        last.progress,
                        len(trace),
                        actions=commands,
                        engine="native",
                    )
                    path = evaluate.save_actions(
                        result,
                        out / f"{name}-{track}-{kart}-{lag}.json",
                        track=track,
                        config=config,
                    )
                    replay = evaluate.replay(path, ws)
                    if (
                        not replay.finished
                        or replay.actions != commands
                        or replay.seconds != last.race_s
                    ):
                        raise ValueError("JS replay mismatch")
                    row.update(seconds=last.race_s, sha256=file_sha256(path))
                rows.append(row)
    groups = report(rows, lags)
    freeze(out / "summary.json", {"rows": rows, "groups": groups})
    print(groups)


if __name__ == "__main__":
    tyro.cli(run)
