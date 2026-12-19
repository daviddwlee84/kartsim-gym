"""Qualify a four-frame camera-only student. No teacher, clock or input override."""

from __future__ import annotations

import json
from hashlib import sha256
from pathlib import Path

import tyro

from kartsim_gym import KARTSIM_COMMIT, EnvConfig, actions, evaluate
from kartsim_gym.camera_rgb import CameraRGBEnv
from kartsim_gym.manifest import file_sha256

TRACK = "village_R01"


def drive(env, act):
    frame, info = env.reset(seed=999)
    pixels = sha256()
    commands = []
    while True:
        if (info["decision_id"], info["sim_time_ms"]) != (len(commands), 32 * len(commands)):
            raise RuntimeError("camera clock mismatch")
        pixels.update(frame.tobytes())
        command = act(frame)
        commands.append(int(actions.encode(command)))
        frame, _, term, trunc, info = env.step(command)
        if term or trunc:
            break
    if not info["finished"] or info["outcome"] != "finished" or trunc:
        raise RuntimeError(f"clean non-finish: {info['outcome']} at {info['progress']:.3f} m")
    return evaluate.Race(
        "finished", info["race_time"], info["progress"], len(commands), actions=commands
    ), pixels.hexdigest()


def verify(checkpoint: Path, out: Path):
    import torch
    from distill import student_policy

    torch.set_num_threads(1)
    digest = file_sha256(checkpoint)
    saved = torch.load(checkpoint, weights_only=True, map_location="cpu")
    if (saved["mode"], saved["history"], saved["shape"], saved["stats"]) != (
        "camera_rgb",
        4,
        (27, 48, 3),
        None,
    ):
        raise ValueError("expected the four-frame 48x27 camera student")
    out.mkdir(parents=True, exist_ok=False)
    runs = []
    for _ in range(2):
        with CameraRGBEnv(TRACK, width=48, height=27, auto_setup=False) as env:
            ws = env.workspace
            if ws.upstream.commit != KARTSIM_COMMIT or ws.track_info(TRACK)["laps"] != 2:
                raise ValueError("wrong simulator or lap count")
            runs.append(drive(env, student_policy(checkpoint)))
    if runs[0] != runs[1] or file_sha256(checkpoint) != digest:
        raise RuntimeError("independent runs disagree or weights changed")
    race, frames = runs[0]
    path = evaluate.save_actions(race, out / "actions.json", track=TRACK, config=EnvConfig())
    replay = evaluate.replay(path, ws)
    if not replay.finished or replay.seconds != race.seconds or replay.actions != race.actions:
        raise RuntimeError("JS replay does not match clean inference")
    result = {
        "schema": "camera-qualification-v1",
        "pin": KARTSIM_COMMIT,
        "track": TRACK,
        "seed": 999,
        "laps": 2,
        "checkpoint_sha256": digest,
        "frames_sha256": frames,
        "actions_sha256": sha256(bytes(race.actions)).hexdigest(),
        "seconds": race.seconds,
        "progress_m": race.progress,
        "decisions": race.decisions,
        "clean_runs": 2,
        "replayed": True,
    }
    (out / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(result)


if __name__ == "__main__":
    tyro.cli(verify)
