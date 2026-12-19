"""Measure signed motion, not a lap record, with fixed controls on a prepared practice section."""

from __future__ import annotations

import json
from pathlib import Path

import tyro

from kartsim_gym import KARTSIM_COMMIT, EnvConfig, KartSimEnv, observation, runtime
from kartsim_gym.manifest import file_sha256

TRACK = "village_R01"
CASES = {"drive": (False, 1), "tail_first": (True, 2), "wrong_way": (False, 2)}


def measure(ws, kart, reverse, accel):
    cfg = EnvConfig(kart=kart, official=0.0, reverse_start=reverse, start_section=0)
    speed, wall = observation.index("forward_speed"), observation.index("wall_contact")
    contacts, samples = 0, []
    with KartSimEnv(TRACK, workspace=ws, config=cfg, engine="js", auto_setup=False) as env:
        obs, _ = env.reset(seed=1)
        if (obs[observation.index("gate0_forward")] < 0) != reverse:
            raise RuntimeError("unexpected orientation at the pinned practice start")
        for step in range(1, 101):
            obs, _, term, trunc, info = env.step([0, accel, 0, 0, 0])
            contacts += int(obs[wall] > 0)
            if step in (75, 100) or term or trunc:
                samples.append(
                    {
                        "decision": step,
                        "time_s": round(step * cfg.decision_seconds(), 3),
                        "forward_kmh": round(float(obs[speed]) * 216, 3),
                        "progress_m": round(float(info["progress"]), 3),
                        "wall_decisions": contacts,
                        "outcome": info.get("outcome", "running"),
                    }
                )
            if term or trunc:
                break
    return samples


def probe(out: Path, karts: tuple[int, ...] = (0, 795, 55795, 51167, 51458), prepare: bool = False):
    """Compare drive, tail-first and wrong-way; --prepare fetches required profiles if absent."""
    if out.exists() or out.is_symlink():
        raise FileExistsError(out)
    if not karts or min(karts) < 0 or len(set(karts)) != len(karts):
        raise ValueError("provide distinct non-negative kart IDs")
    ws = runtime.workspace((TRACK,), auto_setup=prepare, allow_node_download=prepare)
    if ws.upstream.commit != KARTSIM_COMMIT:
        raise ValueError("requires pinned simulator")
    if prepare:
        ws.kart_profiles(karts)
    path = ws.client / "kart-profiles.json"
    profiles = json.loads(path.read_text())["profiles"]
    if absent := [kart for kart in karts if str(kart) not in profiles]:
        raise ValueError(f"missing stock profiles {absent}; run with --prepare")
    results = {}
    for kart in karts:
        results[str(kart)] = {name: measure(ws, kart, *args) for name, args in CASES.items()}
        print(kart, results[str(kart)], flush=True)
    report = {
        "schema": "reverse-practice-v1",
        "track": TRACK,
        "engine": "js",
        "section": 0,
        "seed": 1,
        "pin": KARTSIM_COMMIT,
        "profile_sha256": file_sha256(path),
        "track_sha256": file_sha256(ws.track_file(TRACK)),
        "results": results,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)


if __name__ == "__main__":
    tyro.cli(probe)
