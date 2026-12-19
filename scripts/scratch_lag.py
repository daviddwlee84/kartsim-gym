"""Fixed and changing delay screen of the independent eight-source scratch policy."""

from __future__ import annotations

from pathlib import Path

import torch
import tyro
from fresh_score import BASE, audit, policy
from lag_score import PROFILES, ad, counts, race
from novel_roads import freeze

from kartsim_gym import KARTSIM_COMMIT, EnvConfig, KartSimEnv, runtime
from kartsim_gym.manifest import file_sha256


def run(study: Path, out: Path):
    torch.set_num_threads(1)
    tracks = tuple(dict.fromkeys((*BASE, *(t for t, _ in ad.PAIRS))))
    ws = runtime.workspace(tracks, auto_setup=False, allow_node_download=False)
    if ws.upstream.commit != KARTSIM_COMMIT:
        raise ValueError("changed pin")
    hashes = {t: file_sha256(ws.track_file(t)) for t in BASE}
    record = audit(study, hashes)["eight"]
    act = policy(study / "eight/actor.pt")
    profiles = {**PROFILES, "fixed": ((0, 2),)}
    out.mkdir(parents=True, exist_ok=False)
    freeze(
        out / "plan.json",
        {
            "actor": record,
            "pin": KARTSIM_COMMIT,
            "profiles": profiles,
            "pairs": ad.PAIRS,
            "engine": "native",
            "eval_seed": ad.dr.SEED,
        },
    )
    rows = []
    for track, kart in ad.PAIRS:
        for name, profile in profiles.items():
            with KartSimEnv(
                track,
                config=EnvConfig(kart=kart),
                mode="eval",
                engine="native",
                engine_fallback=False,
                workspace=ws,
                auto_setup=False,
            ) as env:
                result = race(env, act, profile)
                rows.append({"track": track, "kart": kart, "profile": name, **result})
    cells = {k: counts([r for r in rows if r["profile"] == k]) for k in profiles}
    freeze(out / "summary.json", {"rows": rows, "profiles": cells})
    print(cells)


if __name__ == "__main__":
    tyro.cli(run)
