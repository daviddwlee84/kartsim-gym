"""Freeze a second development scout before checking any driving outcomes."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import tyro

from kartsim_gym import KARTSIM_COMMIT, EnvConfig, evaluate, render, runtime
from kartsim_gym.backend import BackendError
from kartsim_gym.build import BuildError
from kartsim_gym.manifest import file_sha256

if __package__:
    from . import road_scout
    from .family_audit import DEVELOPMENT, POOL
else:
    import road_scout
    from family_audit import DEVELOPMENT, POOL

# Fixed before track preparation. No substitutions on extraction or geometry failure.
TRACKS = (
    "fairy_R01",
    "gold_R01",
    "jurassic_R01",
    "mechanic_R01",
    "mine_R01",
    "moonhill_R01",
    "nemo_R01",
    "northeu_R01",
)
HISTORY = tuple(sorted(POOL | DEVELOPMENT)) + road_scout.TRACKS
SAMPLES = 256
MAX_SIMILARITY = 0.99


def signature(line):
    """Centre and normalise a closed planar path resampled at equal arc intervals."""
    line = np.asarray(line, dtype=np.float64)
    if line.ndim != 2 or line.shape[1] != 2 or len(line) < 3 or not np.isfinite(line).all():
        raise ValueError("invalid centreline")
    z = line[:, 0] + 1j * line[:, 1]
    closed = np.append(z, z[0])
    distances = np.r_[0, np.cumsum(np.abs(np.diff(closed)))]
    if not distances[-1]:
        raise ValueError("zero-length route")
    samples = np.interp(np.linspace(0, distances[-1], SAMPLES, endpoint=False), distances, closed)
    samples -= samples.mean()
    return samples / np.linalg.norm(samples)


def similarity(left, right):
    """Peak absolute complex correlation under cyclic shifts, reversal and reflection."""
    a = np.fft.fft(left).conj()
    return min(
        1.0,
        max(
            float(np.abs(np.fft.ifft(a * np.fft.fft(b))).max())
            for b in (right, right[::-1], right.conj(), right[::-1].conj())
        ),
    )


def freeze(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return file_sha256(path)


def screen(ws, source, *, history=HISTORY, candidates=TRACKS):
    """Use the prepared map tool in a private workspace, never building in the source."""
    for extension in ("ts", "mjs"):
        name = f"{render.HELPER}.{extension}"
        shutil.copyfile(source.client / name, ws.client / name)
    routes, hashes = {}, {}
    for track in history:
        if track == "brodi_R01":  # No route admitted by the previous probe.
            continue
        if track in road_scout.TRACKS:
            road_scout.prepare(ws, track)
        else:
            shutil.copyfile(source.track_file(track), ws.track_file(track))
            shutil.copyfile(source.track_info_file(track), ws.track_info_file(track))
        hashes[track] = file_sha256(ws.track_file(track))
        routes[track] = signature(render.track_map(ws, track).centerline)
    planned = []
    for track in candidates:
        try:
            meta = road_scout.prepare(ws, track)
            route = signature(render.track_map(ws, track).centerline)
        except (BuildError, OSError, ValueError) as error:
            info = ws.track_info(track) if ws.track_info_file(track).is_file() else {}
            planned.append(
                {
                    "track": track,
                    "status": "setup_failed",
                    "error": type(error).__name__,
                    "blockers": info.get("blockers", []),
                }
            )
            continue
        scores = {name: similarity(route, ref) for name, ref in routes.items()}
        duplicate = not meta["track_sha256"] or meta["track_sha256"] in hashes.values()
        flagged = duplicate or max(scores.values()) >= MAX_SIMILARITY
        planned.append(
            {
                "track": track,
                **meta,
                "similarity": scores,
                "status": "overlap" if flagged else "eligible",
            }
        )
        routes[track] = route
        hashes[track] = meta["track_sha256"]
    return {"hashes": hashes, "roads": planned}


def drive(ws, roads, policies, archive=None):
    rows = []
    for road in roads:
        if road["status"] != "eligible":
            continue
        track = road["track"]
        if file_sha256(ws.track_file(track)) != road["track_sha256"]:
            raise ValueError("track changed after freeze")
        for model, policy in policies.items():
            row = {"model": model, "track": track}
            try:
                result = evaluate.race(policy, ws, track, engine="js")
            except BackendError:
                row.update(status="backend_failed")
            else:
                if archive is not None and result.finished:
                    path = archive / f"{track}-{model}.json"
                    evaluate.save_actions(result, path, track=track, config=EnvConfig())
                    replay = evaluate.replay(path, ws)
                    if (result.actions, result.seconds, result.outcome) != (
                        replay.actions,
                        replay.seconds,
                        replay.outcome,
                    ):
                        raise RuntimeError("finished actions did not replay")
                    row["verified_actions_sha256"] = file_sha256(path)
                row.update(
                    status="evaluated",
                    outcome=result.outcome,
                    seconds=result.seconds,
                    progress_m=result.progress,
                    decisions=result.decisions,
                )
            rows.append(row)
            print(row, flush=True)
    return rows


def main(expert: Path, generalist: Path, packs: Path, out: Path):
    """Use trusted PPO files, a prepared local JS/render workspace and an offline mirror."""
    import torch

    from kartsim_gym.baselines import ppo

    torch.set_num_threads(1)
    paths = {"expert": expert, "generalist": generalist}
    parents = {k: file_sha256(p) for k, p in paths.items()}
    if None in parents.values() or len(set(parents.values())) != len(paths):
        raise ValueError("need two distinct checkpoints")
    out.mkdir(parents=True, exist_ok=False)
    plan = {
        "schema": "novel-road-scout-v1",
        "split": "development",
        "tracks": TRACKS,
        "prior": HISTORY,
        "excluded_theme": "ice",
        "engine": "js",
        "pin": KARTSIM_COMMIT,
        "seed": evaluate.EVAL_SEED,
        "kart": 0,
        "checkpoint_sha256": parents,
        "samples": SAMPLES,
        "exclude_similarity_at_least": MAX_SIMILARITY,
    }
    registration = freeze(out / "plan.json", plan)
    print("registered", registration, flush=True)
    source = runtime.workspace(auto_setup=False, allow_node_download=False)
    ws = road_scout.isolated(source, packs, out)
    screened = screen(ws, source)
    audit = freeze(out / "screen.json", {"plan_sha256": registration, **screened})
    print("screened", audit, flush=True)
    if {k: file_sha256(p) for k, p in paths.items()} != parents:
        raise ValueError("checkpoint changed after freeze")
    policies = {k: ppo.load(p)[0].eval().as_policy(True) for k, p in paths.items()}
    rows = drive(ws, screened["roads"], policies, out)
    freeze(out / "summary.json", {"screen_sha256": audit, "rows": rows})


if __name__ == "__main__":
    tyro.cli(main)
