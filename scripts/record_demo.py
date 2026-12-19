"""Compare two verified solo time trials as a map-free, text-only input movie."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import tyro

from kartsim_gym import KARTSIM_COMMIT, actions, evaluate, runtime
from kartsim_gym.config import EnvConfig
from kartsim_gym.manifest import file_sha256

TRACK = "village_R01"
STEP_MS = round(1000 * EnvConfig().decision_seconds())


def verified(path, workspace):
    data = json.loads(path.read_text())
    if (
        data["format"] != "kartsim-gym-actions-v1"
        or data["track"] != TRACK
        or EnvConfig(**data["config"]) != EnvConfig()
        or data["repeat"] != EnvConfig().repeat
        or data["outcome"] != "finished"
        or not data["actions"]
        or any(type(a) is not int or not 0 <= a < actions.N_ACTIONS for a in data["actions"])
    ):
        raise ValueError("expected finished default village_R01 practice-kart actions")
    result = evaluate.replay(path, workspace)
    if (
        result.engine != "js"
        or not result.finished
        or result.seconds != data["seconds"]
        or result.actions != data["actions"]
        or (len(result.actions) - 1) * STEP_MS >= result.seconds * 1000
        or result.seconds * 1000 > len(result.actions) * STEP_MS
    ):
        raise ValueError("JS replay did not reproduce the full sequence and finish time")
    return result


def display(result, frame):
    if frame >= len(result.actions):
        return f"{result.seconds:07.3f} s", "FINISHED"
    steer, accel, drift, boost, exceed = actions.decode(result.actions[frame])
    flags = zip(("DRIFT", "BOOST", "EXCEED"), (drift, boost, exceed), strict=True)
    buttons = "  ".join(name if on else "-" * len(name) for name, on in flags)
    inputs = f"{actions.STEER[steer]:<6} {actions.ACCEL[accel]:<8} {buttons}"
    return f"{frame * STEP_MS / 1000:07.3f} s", inputs


def encode(video, results):
    from matplotlib import get_data_path
    from PIL import Image, ImageDraw, ImageFont

    font = Path(get_data_path()) / "fonts/ttf/DejaVuSansMono.ttf"
    small, large = (ImageFont.truetype(str(font), size) for size in (17, 34))
    base = Image.new("L", (768, 432), 20)
    text = ImageDraw.Draw(base).text
    text((32, 24), "TIME TRIALS   /   village_R01   /   practice kart", 210, font=small)
    text((32, 70), "PPO expert", 250, font=large)
    text((32, 210), "TAS replay", 250, font=large)
    text((32, 360), "STEER  THROTTLE DRIFT  BOOST  EXCEED", 180, font=small)
    text((32, 392), "Independent runs. One decision per frame (32 ms).", 180, font=small)
    frames = max(len(r.actions) for r in results) + 63
    command = (
        "ffmpeg -v error -nostdin -n -f rawvideo -pixel_format gray -video_size 768x432 "
        f"-framerate 1000/{STEP_MS} -i pipe:0 -an -c:v libx264 -preset veryfast -threads 1 "
        "-pix_fmt yuv420p -movflags +faststart"
    ).split()
    with subprocess.Popen([*command, str(video)], stdin=subprocess.PIPE) as proc:
        for frame in range(frames):
            image = base.copy()
            draw = ImageDraw.Draw(image)
            for y, result in zip((70, 210), results, strict=True):
                clock, inputs = display(result, frame)
                draw.text((525, y), clock, 250, font=large)
                draw.text((32, y + 58), inputs, 230, font=small)
            proc.stdin.write(image.tobytes())
    if proc.returncode:
        raise RuntimeError("ffmpeg failed")
    return frames


def record(expert: Path, tas: Path, checkpoint: Path, out: Path):
    """Replay two action files and verify the expert against a trusted local PPO checkpoint."""
    import torch

    from kartsim_gym.baselines import ppo

    if out.exists():
        raise FileExistsError(out)
    ws = runtime.workspace((TRACK,), auto_setup=False, allow_node_download=False)
    if ws.upstream.commit != KARTSIM_COMMIT:
        raise ValueError("wrong simulator checkout")
    torch.set_num_threads(1)
    results = [verified(path, ws) for path in (expert, tas)]
    policy = ppo.load(checkpoint)[0].as_policy(True)
    driven = evaluate.race(policy, ws, TRACK)
    if driven.actions != results[0].actions or driven.seconds != results[0].seconds:
        raise ValueError("expert recording does not match this checkpoint")
    out.mkdir(parents=True)
    video = out / "inputs.mp4"
    report = {
        "schema": "solo-input-demo-v1",
        "track": TRACK,
        "kart": 0,
        "pin": KARTSIM_COMMIT,
        "engine": "js",
        "seed": evaluate.EVAL_SEED,
        "expert_checkpoint_sha256": file_sha256(checkpoint),
        "step_ms": STEP_MS,
        "frames": encode(video, results),
        "runs": {
            name: {
                "file_sha256": file_sha256(path),
                "decisions": len(result.actions),
                "seconds": result.seconds,
            }
            for name, path, result in zip(("expert", "tas"), (expert, tas), results, strict=True)
        },
    }
    evaluation = out / "evaluation.json"
    evaluation.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    (out / "SHA256SUMS").write_text(
        "".join(f"{file_sha256(f)}  {f.name}\n" for f in (video, evaluation))
    )
    print(json.dumps(report))


if __name__ == "__main__":
    tyro.cli(record)
