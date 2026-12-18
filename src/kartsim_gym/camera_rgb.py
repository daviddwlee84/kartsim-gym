"""Live, synthetic perspective RGB observations from a single JS simulation.

Unlike SensorRGB, this casts camera rays in 3D, not a projection of policy inputs.
It deliberately uses neither the game's graphics nor its camera implementation.
"""

from __future__ import annotations

import json
import subprocess
from importlib import resources
from typing import Any

import gymnasium as gym
import numpy as np
from numpy.typing import NDArray

from kartsim_gym import render, runtime, spaces
from kartsim_gym.build import Workspace
from kartsim_gym.protocol import OUTCOMES


class CameraRGBEnv(gym.Env[NDArray[np.uint8], Any]):
    """Official starts, practice kart, repeat 2. Each reset or step owns one RGB frame.

    The camera runs in the JS physics process. It stops on the terminal observation;
    the next initial frame is only produced on reset. No KRL1 extension or fallback.
    """

    metadata = {"render_modes": ["rgb_array"]}  # noqa: RUF012
    render_mode = "rgb_array"

    def __init__(
        self,
        track: str = "village_R01",
        *,
        width: int = 96,
        height: int = 54,
        action_mode: spaces.ActionMode = "multidiscrete",
        workspace: Workspace | None = None,
        auto_setup: bool = True,
    ):
        if not isinstance(width, int) or not 16 <= width <= 320:
            raise ValueError("width must be an integer in [16, 320]")
        if not isinstance(height, int) or not 16 <= height <= 180:
            raise ValueError("height must be an integer in [16, 180]")
        if not track.replace("_", "").isalnum():
            raise ValueError("expected a track ID")
        self.track, self.width, self.height = track, width, height
        self.action_mode = action_mode
        self.action_space = spaces.action_space(action_mode)
        self.observation_space = gym.spaces.Box(0, 255, (height, width, 3), dtype=np.uint8)
        self.workspace = workspace or runtime.workspace((track,), auto_setup=auto_setup)
        self._proc: subprocess.Popen[bytes] | None = None
        self._frame: NDArray[np.uint8] | None = None
        self._active = False
        self._episode = self._decision = 0
        self._return = 0.0

    @property
    def episode_id(self) -> int:
        """Session-local packet counter, kept out of reproducible Gymnasium info."""
        return self._episode

    def _start(self) -> None:
        ws = self.workspace
        name = "kartsim-gym-pinhole.ts"
        dep = ws.client / name
        source = resources.files("kartsim_gym").joinpath("_js", name).read_bytes()
        if not dep.is_file() or dep.read_bytes() != source:
            dep.write_bytes(source)
        helper = render._helper(ws, "kartsim-gym-camera", dependency=dep)
        self._proc = subprocess.Popen(
            [
                "node",
                helper.name,
                self.track,
                str(ws.track_info(self.track)["laps"]),
                str(self.width),
                str(self.height),
            ],
            cwd=ws.client,
            env=ws.env(),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
        )
        self._episode = 0

    def _exchange(self, command: str):
        proc = self._proc
        assert proc and proc.stdin and proc.stdout
        try:
            proc.stdin.write((command + "\n").encode("ascii"))
            proc.stdin.flush()
            line = proc.stdout.readline(2048)
            if not line.startswith(b"CAM1 ") or not line.endswith(b"\n"):
                raise RuntimeError("missing or invalid camera header")
            meta = json.loads(line[5:])
            expected_ms = 32 * self._decision
            if (meta["episode"], meta["decision"]) != (self._episode, self._decision):
                raise RuntimeError("stale or misordered camera packet")
            if meta["elapsed"] != expected_ms and not (
                meta["done"] and meta["elapsed"] == expected_ms - 16
            ):
                raise RuntimeError("camera and physics clocks disagree")
            size = self.height * self.width * 3
            pixels = proc.stdout.read(size)
            if len(pixels) != size:
                raise RuntimeError("incomplete camera frame")
            self._frame = np.frombuffer(pixels, dtype=np.uint8).reshape(self.height, self.width, 3)
            self._active = not meta["done"]
            info = {
                "decision_id": self._decision,
                "sim_time_ms": meta["elapsed"],
            }
            return self._frame.copy(), meta, info
        except BaseException:
            self.close()
            raise

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        super().reset(seed=seed)
        if options:
            raise ValueError("camera mode supports only the default official start")
        if self._proc is None:
            self._start()
        self._episode += 1
        self._decision = 0
        self._return = 0.0
        frame, _, info = self._exchange("start")
        return frame, info

    def step(self, action: Any):
        if not self._active:
            raise RuntimeError("call reset() before step() or after the episode ends")
        if not self.action_space.contains(action):
            raise ValueError("invalid camera environment action")
        choice = int(spaces.to_flat(action, self.action_mode, 1)[0])
        self._decision += 1
        frame, meta, info = self._exchange(str(choice))
        reward = float(meta["reward"])
        self._return += reward
        info.update(
            progress=meta["progress"], race_time=meta["raceMs"] / 1000, episode_steps=self._decision
        )
        if meta["done"]:
            outcome = OUTCOMES[meta["outcome"]]
            info.update(
                outcome=outcome, finished=outcome == "finished", episode_return=self._return
            )
        return frame, reward, meta["done"] == 1, meta["done"] == 2, info

    def render(self) -> NDArray[np.uint8]:
        if self._frame is None:
            raise RuntimeError("call reset() before render()")
        return self._frame.copy()

    def close(self) -> None:
        self._frame = None
        self._active = False
        proc, self._proc = self._proc, None
        if proc is not None:
            with proc:
                if proc.stdin:
                    proc.stdin.close()
                try:
                    proc.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    proc.kill()
