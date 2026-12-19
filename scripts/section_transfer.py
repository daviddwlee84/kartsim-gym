"""Distinguish local clearance and remaining-lap completion from matched starts."""

from __future__ import annotations

from hashlib import sha256
from itertools import product
from pathlib import Path

import numpy as np
import tyro
from mirror_probe import PARENT, symmetric
from novel_roads import freeze

from kartsim_gym import KARTSIM_COMMIT, EnvConfig, actions, runtime
from kartsim_gym.backend import KRL1Process
from kartsim_gym.manifest import file_sha256
from kartsim_gym.protocol import OUTCOMES

SECTIONS = (4, 5, 6, 7, 20, 40)
TRACKS = ("village_R01_rvs", "village_R12")
SLOTS = 8


def measure(proc, act):
    obs = proc.reset()
    initial = sha256(obs.tobytes()).hexdigest()
    active = np.ones(len(obs), bool)
    peak = np.zeros(len(obs))
    outcomes = ["running"] * len(obs)
    while active.any():
        result = proc.step(actions.encode(act(obs)))
        peak[active] = np.maximum(peak[active], result.progress[active])
        for i in np.flatnonzero(active & (result.done != 0)):
            outcomes[i] = OUTCOMES[int(result.outcome[i])]
            active[i] = False
        obs = result.obs
    finished = np.array([s == "finished" for s in outcomes])
    return {
        "initial": initial,
        "outcomes": outcomes,
        "peak": peak.tolist(),
        "clear": int(((peak >= 100) | finished).sum()),
        "finished": int(finished.sum()),
    }


def run(init: Path, out: Path, sampling: bool = False):
    import torch

    from kartsim_gym.baselines import ppo

    torch.set_num_threads(1)
    ws = runtime.workspace(TRACKS, auto_setup=False, allow_node_download=False)
    if source_mismatch(ws, init):
        raise ValueError("unexpected parent or pin")
    model = ppo.load(init)[0].eval()
    policies = {"ordinary": model.as_policy(True), "mirror": symmetric(model)}
    if sampling:
        policies = {"ordinary": model.as_policy(True), "sampled": model.as_policy(False)}
    alternative = "sampled" if sampling else "mirror"
    out.mkdir(parents=True, exist_ok=False)
    freeze(
        out / "plan.json",
        {
            "pin": KARTSIM_COMMIT,
            "parent": PARENT,
            "sections": SECTIONS,
            "tracks": TRACKS,
            "slots": SLOTS,
            "seed_base": 65100,
            "alternative": alternative,
            "action_seed_base": 71200 if sampling else None,
            "engine": "native",
        },
    )
    rows = []
    for track, section, flying in product(TRACKS, SECTIONS, (False, True)):
        config = EnvConfig(
            official=0,
            laps=1,
            start_section=section,
            flying_start=flying,
            episode_steps=EnvConfig().eval_steps(),
        )
        row = {"track": track, "section": section, "flying": flying}
        torch.manual_seed(71200 + section + 100 * int(flying) + 1000 * TRACKS.index(track))
        for name, act in policies.items():
            with KRL1Process(
                ws, track, SLOTS, 65100 + section, config, engine="native", fallback=False
            ) as proc:
                row[name] = measure(proc, act)
        if row["ordinary"]["initial"] != row[alternative]["initial"]:
            raise RuntimeError("changed initial state")
        rows.append(row)
    freeze(out / "summary.json", rows)
    for track, section in product(TRACKS, SECTIONS):
        cells = [r for r in rows if r["track"] == track and r["section"] == section]
        print(
            track,
            section,
            *[sum(r[arm][k] for r in cells) for arm in policies for k in ("clear", "finished")],
        )


def source_mismatch(ws, init):
    return file_sha256(init) != PARENT or ws.upstream.commit != KARTSIM_COMMIT


if __name__ == "__main__":
    tyro.cli(run)
