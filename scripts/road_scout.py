"""First-look driving on a fixed development panel; no training or automatic downloads."""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

import tyro

from kartsim_gym import KARTSIM_COMMIT, evaluate, runtime
from kartsim_gym.backend import BackendError
from kartsim_gym.build import BuildError, Workspace
from kartsim_gym.manifest import file_sha256

TRACKS = ("beach_R01", "brodi_R01", "castle_R01", "factory_R01")


def isolated(source: Workspace, packs: Path, out: Path) -> Workspace:
    """Use existing JS tools and a local mirror. Never run a downloader on a mounted mirror."""
    if source.upstream.commit != KARTSIM_COMMIT:
        raise ValueError("expected the pinned simulator")
    if not (packs / "track_common.rho").is_file():
        raise FileNotFoundError("expected a local p3553 mirror")
    ws = Workspace(source.upstream, out.resolve() / "workspace", source.node_bin)
    ws.client.mkdir(parents=True)
    ws.site.mkdir()
    for name in (
        "env-server.mjs",
        "track-info.mjs",
        "rho-extract.mjs",
        "practiceV1-param.xml",
        "kart-profiles.json",
    ):
        shutil.copyfile(source.client / name, ws.client / name)
    (ws.site / "p3553").symlink_to(packs.resolve(), target_is_directory=True)
    (ws.site / "__p3553").symlink_to((source.site / "__p3553").resolve(), target_is_directory=True)
    return ws


def prepare(ws, track):
    # The standard setup path fetches missing assets. Here absence is a measured outcome.
    ws.run("node", "track-info.mjs", track, ws.track_info_file(track).name)
    ws.run("node", "rho-extract.mjs", track, "track.1s", ws.track_file(track).name)
    info = ws.track_info(track)
    if info["track"] != track or not info["trainable"] or info["laps"] < 1:
        raise BuildError("unexpected track metadata")
    return {"laps": info["laps"], "track_sha256": file_sha256(ws.track_file(track))}


def scout(ws, policies):
    rows = []
    seen = set()
    for track in TRACKS:
        try:
            metadata = prepare(ws, track)
        except (BuildError, OSError) as error:
            print(f"{track}: {error}", flush=True)
            info = ws.track_info(track) if ws.track_info_file(track).is_file() else {}
            rows.append(
                {
                    "track": track,
                    "status": "setup_failed",
                    "error": type(error).__name__,
                    "blockers": info.get("blockers", []),
                }
            )
            continue
        digest = metadata["track_sha256"]
        if not digest or digest in seen:
            raise ValueError("missing or repeated track bytes")
        seen.add(digest)
        for name, policy in policies.items():
            row = {"track": track, **metadata, "model": name}
            try:
                result = evaluate.race(policy, ws, track, engine="js")
            except BackendError as error:
                print(f"{track}: {error}", flush=True)
                row.update(status="backend_failed", error=type(error).__name__)
            else:
                row.update(
                    status="evaluated",
                    outcome=result.outcome,
                    progress_m=result.progress,
                    seconds=result.seconds,
                    decisions=result.decisions,
                )
            rows.append(row)
            print(row, flush=True)
    return rows


def main(expert: Path, generalist: Path, packs: Path, out: Path):
    """Use trusted state PPO files, prepared JS tools, and a local p3553 pack directory."""
    import torch

    from kartsim_gym.baselines import ppo

    torch.set_num_threads(1)
    paths = {"expert": expert, "generalist": generalist}
    out.mkdir(parents=True, exist_ok=False)
    plan = {
        "schema": "road-scout-v1",
        "split": "development",
        "tracks": TRACKS,
        "pin": KARTSIM_COMMIT,
        "seed": evaluate.EVAL_SEED,
        "engine": "js",
        "kart": 0,
        "checkpoint_sha256": {key: file_sha256(p) for key, p in paths.items()},
    }
    (out / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    start = time.monotonic()
    source = runtime.workspace(auto_setup=False, allow_node_download=False)
    ws = isolated(source, packs, out)
    policies = {k: ppo.load(p)[0].eval().as_policy(True) for k, p in paths.items()}
    rows = scout(ws, policies)
    result = {**plan, "rows": rows, "wall_s": time.monotonic() - start}
    (out / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    tyro.cli(main)
