"""Record the inputs and post-decision sensors of a deterministic official start."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import torch
import tyro

from kartsim_gym import KartSimEnv, actions, benchmark, observation
from kartsim_gym.baselines import ppo
from kartsim_gym.evaluate import EVAL_SEED
from kartsim_gym.manifest import file_sha256


def trace(policy, track: str) -> tuple[list[dict], dict]:
    task = next((t for t in benchmark.suite_v1().tasks if t.track == track), None)
    seed = task.seed if task else EVAL_SEED
    rows = []
    with KartSimEnv(track, mode="eval", engine="native", auto_setup=False) as env:
        obs, _ = env.reset(seed=seed)
        dt = env.config.decision_seconds()
        while True:
            choice = policy(obs.reshape(1, -1))[0]
            obs, _, terminated, truncated, info = env.step(choice)
            sensor = dict(zip(observation.NAMES, obs.tolist(), strict=True))
            rows.append(
                {
                    "decision": len(rows) + 1,
                    "elapsed_s": round((len(rows) + 1) * dt, 3),
                    "progress_m": round(info["progress"], 4),
                    "forward_kmh": round(sensor["forward_speed"] * 60 * 3.6, 2),
                    "wall": int(sensor["wall_contact"]),
                    "drifting": int(sensor["drifting"]),
                    "gate_forward_m": round(sensor["gate0_forward"] * 100, 2),
                    "gate_right_m": round(sensor["gate0_right"] * 100, 2),
                    "ahead_m": round(sensor["ray+0_distance"] * 80, 2),
                    **dict(zip(actions.HEAD_NAMES, choice.tolist(), strict=True)),
                }
            )
            if terminated or truncated:
                break
    peak = max(rows, key=lambda r: r["progress_m"])
    contact = next((r for r in rows if r["wall"]), None)
    summary = {
        "track": track,
        "seed": seed,
        "outcome": info["outcome"],
        "decisions": len(rows),
        "end_m": rows[-1]["progress_m"],
        "peak_m": peak["progress_m"],
        "peak_s": peak["elapsed_s"],
        "first_wall_s": contact["elapsed_s"] if contact else None,
        "wall_steps": sum(r["wall"] for r in rows),
    }
    return rows, summary


def video_trace(path: Path, rows: list[dict], summary: dict) -> None:
    """One frame per decision. The arrow is a bearing, not a reconstructed track."""
    import math
    import subprocess

    import matplotlib
    from PIL import Image, ImageDraw, ImageFont

    font = Path(matplotlib.get_data_path()) / "fonts/ttf/DejaVuSansMono.ttf"
    small, large = (ImageFont.truetype(str(font), size) for size in (19, 32))
    fps = 1 / rows[0]["elapsed_s"]
    command = [
        "ffmpeg",
        "-loglevel",
        "error",
        "-n",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        "960x540",
        "-r",
        str(fps),
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-threads",
        "2",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(path),
    ]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as proc:
        assert proc.stdin is not None
        for r in rows:
            image = Image.new("RGB", (960, 540), "#101b29")
            draw = ImageDraw.Draw(image)
            white, muted, cyan, orange = "#f2f7fd", "#adc2d7", "#65ded4", "#ffa16b"
            draw.text((38, 26), summary["track"], white, font=large)
            draw.text((925, 46), f"RESET + {r['elapsed_s']:6.3f} s", muted, font=small, anchor="rm")
            draw.line((38, 86, 922, 86), "#3e586e", 2)
            draw.text((202, 122), "NEXT GATE / CAR FRAME", muted, font=small, anchor="mm")
            x, y = 202, 278
            draw.ellipse((x - 114, y - 114, x + 114, y + 114), outline="#536b82", width=2)
            draw.line((x, y - 114, x, y + 114), "#374f69", 2)
            draw.line((x - 114, y, x + 114, y), "#374f69", 2)
            angle = math.atan2(r["gate_right_m"], r["gate_forward_m"])
            tip = (x + 105 * math.sin(angle), y - 105 * math.cos(angle))
            draw.line(((x, y), tip), cyan, 4)
            draw.ellipse((tip[0] - 8, tip[1] - 8, tip[0] + 8, tip[1] + 8), fill=cyan)
            draw.polygon([(x, y - 16), (x + 10, y + 10), (x, y + 6), (x - 10, y + 10)], fill=white)
            for i, (label, value) in enumerate(
                (
                    ("FORWARD SPEED", f"{r['forward_kmh']:+.1f} km/h"),
                    ("PROGRESS", f"{r['progress_m']:.1f} m"),
                    ("FRONT RAY", f"{r['ahead_m']:.1f} m"),
                )
            ):
                draw.text((394, 136 + i * 63), label, muted, font=small, anchor="lm")
                draw.text((919, 136 + i * 63), value, white, font=large, anchor="rm")
            draw.text(
                (394, 317),
                "WALL CONTACT" if r["wall"] else "NO CONTACT",
                orange if r["wall"] else muted,
                font=small,
            )
            first = summary["first_wall_s"]
            if first is not None and r["elapsed_s"] >= first:
                draw.text((394, 359), f"First contact at {first:.3f} s", orange, font=small)
            active = (
                r["steer"] in (1, 3),
                r["steer"] in (2, 3),
                r["accel"] == 1,
                r["accel"] == 2,
                r["drift"],
                r["booster"],
                r["exceed"],
            )
            for i, key in enumerate(("LEFT", "RIGHT", "UP", "DOWN", "DRIFT", "BOOST", "EXCEED")):
                left = 38 + 128 * i
                draw.rounded_rectangle(
                    (left, 429, left + 116, 481), 9, cyan if active[i] else "#22364c"
                )
                draw.text(
                    (left + 58, 455),
                    key,
                    "#101b29" if active[i] else muted,
                    font=small,
                    anchor="mm",
                )
            draw.text((38, 497), f"Decision {r['decision']} / {len(rows)}", muted, font=small)
            if r["decision"] == len(rows):
                draw.text((920, 497), summary["outcome"], orange, font=small, anchor="ra")
            proc.stdin.write(image.tobytes())
    if proc.returncode:
        raise RuntimeError(f"ffmpeg exited {proc.returncode}")


def diagnose(
    checkpoint: Path,
    out: Path,
    tracks: tuple[str, ...] = ("village_R01_rvs", "village_R12"),
    video: bool = False,
) -> None:
    """Run a local .pt on prepared tracks; elapsed time is from reset, not race time."""
    if (
        not tracks
        or len(set(tracks)) != len(tracks)
        or any(not t or not t.replace("_", "").isalnum() for t in tracks)
    ):
        raise ValueError("provide distinct track IDs")
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"choose a fresh output directory: {out}")
    torch.set_num_threads(1)
    policy, _ = ppo.load(checkpoint)
    out.mkdir(parents=True, exist_ok=True)
    summary = {}
    for track in tracks:
        rows, summary[track] = trace(policy.as_policy(True), track)
        with (out / f"{track}.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        if video:
            video_trace(out / f"{track}.mp4", rows, summary[track])
        print(json.dumps(summary[track]))
    report = {"checkpoint_sha256": file_sha256(checkpoint), "tracks": summary}
    (out / "summary.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    tyro.cli(diagnose)
