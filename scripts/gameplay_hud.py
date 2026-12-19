"""Overlay a verified action run on a local, real-time recording supplied by its owner."""

from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path
from typing import Literal

import tyro

from kartsim_gym import KARTSIM_COMMIT, render, runtime, techniques


def sample(race, seconds, go):
    ms = (seconds - go) * 1000
    if not 0 <= ms < race.end_ms:
        return render.keys_text(None), None
    event = techniques.active(race.events, ms)
    return race.keys_at(ms), event.kind if event else None


def frames(race, go, fps, duration, locale):
    from matplotlib import get_data_path
    from PIL import Image, ImageDraw, ImageFont

    path = Path(get_data_path()) / "fonts/ttf/DejaVuSans-Bold.ttf"
    key = ImageFont.truetype(str(path), 19)
    labels, skill = render._technique_font(locale, ImageFont.truetype(str(path), 24))
    layout = [
        ("left", "←", 14, 84),
        ("up", "↑", 69, 36),
        ("down", "↓", 69, 84),
        ("right", "→", 124, 84),
        ("drift", "SHIFT", 193, 36),
        ("boost", "CTRL", 296, 36),
        ("exceed", "SPACE", 193, 84),
    ]
    for index in range(math.ceil(duration * fps)):
        held, kind = sample(race, index / fps, go)
        image = Image.new("RGBA", (402, 150))
        draw = ImageDraw.Draw(image)
        draw.rounded_rectangle((0, 0, 401, 149), radius=15, fill=(12, 18, 26, 209))
        for name, text, x, y in layout:
            w = 48 if len(text) == 1 else 95
            pressed = held[name]
            draw.rounded_rectangle(
                (x, y, x + w, y + 41), radius=7, fill="#ffbf54" if pressed else "#364353"
            )
            draw.text(
                (x + w / 2, y + 20),
                text,
                anchor="mm",
                font=key,
                fill="#12151a" if pressed else "#edf3fb",
            )
        draw.text(
            (14, 17),
            render.format_clock(min(race.end_ms, index * 1000 / fps - go * 1000)),
            anchor="lm",
            font=key,
            fill="white",
        )
        if kind:
            draw.text((388, 17), labels[kind], anchor="rm", font=skill, fill="#ffbf54")
        yield image.tobytes()


def overlay(
    video: Path,
    actions: Path,
    out: Path,
    go: float,
    locale: Literal["zh-TW", "zh-CN", "ko", "en"] = "zh-TW",
    fps: int = 60,
):
    """GO in seconds from the start of this uncut, real-time recording. Use your own footage."""
    if not 1 <= fps <= 120 or not math.isfinite(go) or go < 0:
        raise ValueError("expected nonnegative GO offset and 1-120 fps")
    if out.exists() or out.is_symlink() or out.suffix.lower() != ".mp4":
        raise ValueError("choose a new MP4 output")
    payload = json.loads(actions.read_text())
    if payload["format"] != "kartsim-gym-actions-v1" or payload["outcome"] != "finished":
        raise ValueError("need a completed action file for the same run")
    probe = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,duration",
            "-of",
            "json",
            str(video.resolve(strict=True)),
        ]
    )
    stream = json.loads(probe)["streams"][0]
    duration = float(stream["duration"])
    if (
        not math.isfinite(duration)
        or duration > 900
        or go + payload["seconds"] > duration + 1 / fps
    ):
        raise ValueError("recording does not cover the race or exceeds 15 minutes")
    ws = runtime.workspace((payload["track"],), auto_setup=False, allow_node_download=False)
    if ws.upstream.commit != KARTSIM_COMMIT:
        raise ValueError("simulator pin mismatch")
    race = render.actions_trajectory(ws, actions, techniques=True)
    if (
        race.finish_ms is None
        or round(race.finish_ms) != round(payload["seconds"] * 1000)
        or list(race.actions) != payload["actions"]
    ):
        raise ValueError("race did not reproduce")
    width = max(2, min(stream["width"] * 2 // 5, stream["height"] * 4 // 5) // 2 * 2)
    command = [
        "ffmpeg",
        "-nostdin",
        "-n",
        "-loglevel",
        "error",
        "-i",
        str(video.resolve()),
        "-f",
        "rawvideo",
        "-pixel_format",
        "rgba",
        "-video_size",
        "402x150",
        "-framerate",
        str(fps),
        "-i",
        "pipe:0",
        "-filter_complex",
        f"[1:v]scale={width}:-2[hud];[0:v][hud]overlay=16:H-h-16:eof_action=pass[view]",
        "-map",
        "[view]",
        "-map",
        "0:a?",
        "-map_metadata",
        "-1",
        "-c:v",
        "libx264",
        "-threads",
        "2",
        "-crf",
        "19",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-movflags",
        "+faststart",
        str(out.resolve()),
    ]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as proc:
        assert proc.stdin is not None
        with proc.stdin:
            for frame in frames(race, go, fps, duration, locale):
                proc.stdin.write(frame)
    if proc.returncode:
        raise RuntimeError("ffmpeg could not composite the recording")
    print(
        f"{len(race.events)} inferred events; finish {race.end_ms / 1000:.3f} s; check GO alignment manually"
    )


if __name__ == "__main__":
    tyro.cli(overlay)
