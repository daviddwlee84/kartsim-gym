"""Compare continuous AdaptiveEcho with each frozen scratch actor's raw policy."""

from __future__ import annotations

import time
from pathlib import Path

import fresh_score
import lag_score as lag
import torch
import tyro
from fresh_driver import SCHEDULES
from novel_roads import freeze

from kartsim_gym import KARTSIM_COMMIT, EnvConfig, KartSimEnv, runtime
from kartsim_gym.manifest import file_sha256

ACTORS = {
    141: "e08c0e9d2f9a6d8b1895fbbc0e2e0aba282ef94227bc4a8f94744b10ec4e70d0",
    142: "21dde271e45151718b3c724c92588902dd96af9e43d3aef69116246b1b4145d7",
    143: "3e5e2cbb91a96725500922e658cf0287a58e5e41fa7d7c7f140147b85a357c28",
}
HOME = tuple((fresh_score.BASE[0], kart) for kart in (0, 1398, 83))
PAIRS = tuple(dict.fromkeys((*lag.ad.PAIRS, *HOME)))
PROFILES = {
    "clean": ((0, 0),),
    "surge": ((0, 0), (211, 5), (683, 2), (1471, 0)),
    "dip": ((0, 4), (307, 1), (919, 5), (1597, 2)),
}
MODES = ("raw", "adaptive")
BUDGET = 150


def load(study, hashes, schedule):
    seed = SCHEDULES[schedule]["eight"]
    record = fresh_score.audit(study, hashes, schedule)["eight"]
    if record["actor_sha256"] != ACTORS[seed]:
        raise ValueError(f"unexpected frozen actor for seed {seed}")
    return seed, fresh_score.policy(study / "eight/actor.pt")


def guarded(policy):
    # Child CPU is accounted for only after close. Bound this single native
    # child's CPU by elapsed time until then, reserving time for shutdown.
    start = time.monotonic()
    steps = 0

    def act(obs):
        nonlocal steps
        if steps % 128 == 0 and lag.ld.cpu_seconds() + time.monotonic() - start >= BUDGET - 5:
            raise TimeoutError("CPU budget exhausted; no partial score")
        steps += 1
        return policy(obs)

    return act


def compare(pairs):
    gains, losses = [], []
    for raw, adaptive in pairs:
        a = raw["outcome"] == "finished"
        b = adaptive["outcome"] == "finished"
        if a != b:
            (gains if b else losses).append([raw[k] for k in ("seed", "track", "kart", "profile")])
    return {
        "raw": lag.counts([r for r, _ in pairs]),
        "adaptive": lag.counts([r for _, r in pairs]),
        "gains": gains,
        "losses": losses,
    }


def score(rows):
    panel = {(r["seed"], r["track"], r["kart"], r["profile"], r["mode"]): r for r in rows}
    keys = [(s, t, k, p) for s in ACTORS for t, k in PAIRS for p in PROFILES]
    if len(panel) != len(rows) or panel.keys() != {(*key, m) for key in keys for m in MODES}:
        raise ValueError("incomplete or duplicate panel")
    matched = [(panel[*key, "raw"], panel[*key, "adaptive"]) for key in keys]
    for raw, adaptive in matched:
        if raw["profile"] == "clean" and raw["trace_sha256"] != adaptive["trace_sha256"]:
            raise ValueError("clean traces diverged")
    changing = [pair for pair in matched if pair[0]["profile"] != "clean"]
    seeds = {s: compare([pair for pair in changing if pair[0]["seed"] == s]) for s in ACTORS}
    return {
        "profiles": {p: compare([x for x in matched if x[0]["profile"] == p]) for p in PROFILES},
        "changing": compare(changing),
        "changing_by_seed": seeds,
        "all": compare(matched),
        "verified_steps": sum(r["verified_steps"] for r in rows),
        "passed": all(len(x["gains"]) > len(x["losses"]) for x in seeds.values()),
    }


def run(
    original: Path,
    counterpart: Path,
    paired: Path,
    out: Path = Path("runs/scratch-recovery"),
):
    """Use audited study folders and an existing offline native workspace."""
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    tracks = tuple(dict.fromkeys((*fresh_score.BASE, *(t for t, _ in PAIRS))))
    ws = runtime.workspace(tracks, auto_setup=False, allow_node_download=False)
    hashes = {t: file_sha256(ws.track_file(t)) for t in tracks}
    if ws.upstream.commit != KARTSIM_COMMIT or not all(hashes.values()):
        raise ValueError("wrong simulator pin or missing track")
    training = {t: hashes[t] for t in fresh_score.BASE}
    studies = {"counterpart": counterpart, "original": original, "paired": paired}
    policies = dict(load(path, training, name) for name, path in studies.items())
    out.mkdir(parents=True, exist_ok=False)
    plan = freeze(
        out / "plan.json",
        {
            "schema": "scratch-recovery-v1",
            "protocol_sha256": file_sha256(Path("docs/research/scratch-recovery.md")),
            "pin": KARTSIM_COMMIT,
            "engine": "native",
            "eval_seed": lag.dr.SEED,
            "hashes": hashes,
            "actor_sha256": ACTORS,
            "pairs": PAIRS,
            "profiles": PROFILES,
            "modes": MODES,
            "cpu_limit_s": BUDGET,
        },
    )
    rows = []
    for seed, policy in policies.items():
        for track, kart in PAIRS:
            for name, profile in PROFILES.items():
                for mode in MODES:
                    act = guarded(policy)
                    with KartSimEnv(
                        track,
                        config=EnvConfig(kart=kart),
                        mode="eval",
                        workspace=ws,
                        engine="native",
                        engine_fallback=False,
                        auto_setup=False,
                    ) as env:
                        result = lag.race(env, act, profile, adaptive=mode == "adaptive")
                    rows.append(
                        {
                            "seed": seed,
                            "track": track,
                            "kart": kart,
                            "profile": name,
                            "mode": mode,
                            **result,
                        }
                    )
        print(seed, len(rows), round(lag.ld.cpu_seconds(), 2), flush=True)
    summary = score(rows)
    summary.update(cpu_s=lag.ld.cpu_seconds(), plan_sha256=plan)
    freeze(out / "summary.json", {**summary, "rows": rows})
    print(summary)


if __name__ == "__main__":
    tyro.cli(run)
