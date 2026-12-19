"""Synchronous shared-world JS races, not a batch of independent time trials."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from importlib import resources
from pathlib import Path

import numpy as np
from numpy.typing import ArrayLike

from kartsim_gym import KARTSIM_COMMIT, actions, runtime
from kartsim_gym.build import Workspace
from kartsim_gym.protocol import OBS_DIM

MAX_PEERS = 7
PEER_FEATURES = (
    "forward_m_div30",
    "right_m_div30",
    "up_m_div30",
    "relative_forward_mps_div60",
    "relative_right_mps_div60",
    "relative_up_mps_div60",
    "heading_forward",
    "heading_right",
)
PEER_DIM = len(PEER_FEATURES)
_META = 8
_SLOT_WIDTH = _META + OBS_DIM + MAX_PEERS * PEER_DIM


def _build(ws: Workspace, root: Path) -> Path:
    """Use the upstream solver builder unchanged, with our own entry in a temporary tree."""
    for folder in ("bench", "race", "live"):
        shutil.copytree(ws.upstream.webclone / folder, root / folder)
    entry = resources.files("kartsim_gym").joinpath("_js", "kartsim-gym-pack.ts")
    (root / "bench" / "race-probe.ts").write_bytes(entry.read_bytes())
    dest = root / "out"
    ws.run("node", str(root / "bench" / "build-race-probe.mjs"), str(ws.client), str(dest))
    return dest / "race-probe.mjs"


def _command(action: ArrayLike, racers: int) -> str:
    a = np.asarray(action)
    if a.shape != (racers, len(actions.HEADS)) or not np.issubdtype(a.dtype, np.integer):
        raise ValueError(f"expected an integer ({racers}, 5) pack action")
    return " ".join(map(str, actions.encode(a)))


class PackEnv:
    """Offline stock-kart race with a single clock and no catchup or automatic restart.

    ``state`` is the live Observer's 82 features. ``peers`` is privileged: all
    other active karts in nearest-first order (slot order breaks ties), expressed
    in the ego body frame. ``mask`` distinguishes peers from zero padding. A
    backend step holds a full grid of actions for two 16 ms ticks. Rewards are
    0.05 times signed route metres gained from each grid position, not the solo
    trainer's shaped reward. There is no solo no-progress termination here.

    End flags persist for retired slots. Use the pre-step ``active`` mask in
    losses. No slot resets until a global reset. A timeout truncates only
    survivors; their final observation retains peer features for bootstrapping.
    Official grid starts are deterministic: seed is accepted but not used.
    """

    def __init__(
        self,
        track: str = "village_R01",
        racers: int = 8,
        collisions: bool = True,
        slipstream: bool = True,
        *,
        max_steps: int = 9375,
        workspace: Workspace | None = None,
    ):
        if type(racers) is not int or not 1 <= racers <= 8:
            raise ValueError("racers must be an integer in [1, 8]")
        if type(max_steps) is not int or not 1 <= max_steps <= 9375:
            raise ValueError("max_steps must be an integer in [1, 9375]")
        if not track.isascii() or not track.replace("_", "").isalnum():
            raise ValueError("expected a track ID")
        if type(collisions) is not bool or type(slipstream) is not bool:
            raise ValueError("collisions and slipstream must be booleans")
        self.racers, self.track, self.max_steps = racers, track, max_steps
        self.collisions, self.slipstream = collisions, slipstream
        self.workspace = workspace or runtime.workspace((track,), auto_setup=False)
        if self.workspace.upstream.commit != KARTSIM_COMMIT:
            raise ValueError("pack races require the pinned upstream checkout")
        self._tmp: tempfile.TemporaryDirectory[str] | None = None
        self._proc: subprocess.Popen[bytes] | None = None
        self._active = np.zeros(racers, dtype=bool)
        self._progress = np.zeros(racers, dtype=np.float32)
        self._decision = 0
        self._roster: tuple[int, ...] = ()
        self._gauge = False

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def _start(self):
        ws = self.workspace
        self._tmp = tempfile.TemporaryDirectory(prefix="pack-env-")
        bundle = _build(ws, Path(self._tmp.name))
        self._proc = subprocess.Popen(
            [
                "node",
                str(bundle),
                str(ws.track_file(self.track)),
                self.track,
                str(ws.track_info(self.track)["laps"]),
                str(self.racers),
                str(int(self.collisions)),
                str(int(self.slipstream)),
                "".join(map(str, self._roster)),
                str(int(self._gauge)),
            ],
            cwd=ws.client,
            env=ws.env(),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
        )

    def _exchange(self, command: str):
        try:
            if self._proc is None:
                self._start()
            proc = self._proc
            assert proc and proc.stdin and proc.stdout
            proc.stdin.write((command + "\n").encode("ascii"))
            proc.stdin.flush()
            width = _SLOT_WIDTH + (MAX_PEERS + 6 if self._roster else 0)
            size = 4 * (2 + self.racers * width)
            raw = proc.stdout.read(size)
            if len(raw) != size:
                raise RuntimeError("incomplete JS race packet")
            frame = np.frombuffer(raw, dtype="<f4")
            if not np.isfinite(frame).all():
                raise RuntimeError("non-finite JS race packet")
            ticks, contacts = frame[:2]
            slots = frame[2:].reshape(self.racers, width)
            status, metres, ms, hits, bursts, rescues, count, distance = slots[:, :_META].T
            terminated = status != 0
            if ticks != 2 * self._decision and not (
                terminated.all() and ticks == 2 * self._decision - 1
            ):
                raise RuntimeError("JS race clock disagrees with the decision index")
            if not np.array_equal(count, (~terminated) * max(0, int((~terminated).sum()) - 1)):
                raise RuntimeError("inconsistent active peer count")
            truncated = (~terminated) & (self._decision >= self.max_steps)
            reward = np.where(self._active, (metres - self._progress) * 0.05, 0.0)
            self._progress = metres.copy()
            self._active = ~(terminated | truncated)
            obs = {
                "state": slots[:, _META : _META + OBS_DIM].copy(),
                "peers": slots[:, _META + OBS_DIM : _SLOT_WIDTH]
                .reshape(self.racers, MAX_PEERS, PEER_DIM)
                .copy(),
                "mask": np.arange(MAX_PEERS) < count[:, None],
                "active": self._active.copy(),
            }
            info = {
                "decision_id": self._decision,
                "sim_time_ms": int(ticks) * 16,
                "contacts": int(contacts),
                "progress": metres.copy(),
                "route_m": distance.copy(),
                "finished": status == 1,
                "race_ms": ms.astype(np.int32),
                "kart_impacts": hits.astype(np.int32),
                "slipstream_bursts": bursts.astype(np.int32),
                "rescues": rescues.astype(np.int32),
                "outcome": np.where(
                    truncated,
                    "timeout",
                    np.array(["", "finished", "fell", "stuck"])[status.astype(int)],
                ),
            }
            if self._roster:
                same = slots[:, _SLOT_WIDTH : _SLOT_WIDTH + MAX_PEERS].astype(bool)
                gauge, blue, locked, fills, uses, target = slots[:, -6:].T
                if np.any(same & ~obs["mask"]) or np.any((gauge < 0) | (gauge > 1)):
                    raise RuntimeError("inconsistent team packet")
                obs.update(
                    teammates=same,
                    team_gauge=gauge.copy(),
                    blue_slots=blue.copy(),
                    blue_locked=locked.astype(bool),
                )
                info.update(
                    team_fills=fills.astype(np.int32),
                    blue_uses=uses.astype(np.int32),
                    team_target=target.copy(),
                )
            return obs, reward, terminated, truncated, info
        except BaseException:
            self.close()
            raise

    def reset(self, seed: int | None = None):
        self._decision = 0
        self._active.fill(False)
        obs, _, _, _, info = self._exchange("reset")
        return obs, info

    def step(self, action: ArrayLike):
        if not self._active.any():
            raise RuntimeError("call reset() before stepping or after all slots have ended")
        command = _command(action, self.racers)
        self._decision += 1
        return self._exchange(command)

    def close(self) -> None:
        self._active.fill(False)
        proc, self._proc = self._proc, None
        try:
            if proc is not None:
                with proc:
                    if proc.stdin:
                        proc.stdin.close()
                    try:
                        proc.wait(timeout=2)
                    except subprocess.TimeoutExpired:
                        proc.kill()
        finally:
            if self._tmp is not None:
                self._tmp.cleanup()
                self._tmp = None


class TeamRaceEnv(PackEnv):
    """Offline team-speed race with deterministic local charge delivery.

    The binary roster is fixed until close. ``teammates`` is aligned with
    nearest-first peer rows, not grid indices. Team gauge is the displayed
    gauge, not the underlying target. ``blue_slots`` counts converted nitro;
    ``blue_locked`` reports a temporary slot lock. Keep per-seat progress
    rewards separate from any cooperative objective chosen by the trainer.
    """

    def __init__(
        self,
        track: str = "village_R01",
        *,
        teams: tuple[int, ...] = (0, 1, 0, 1),
        shared_gauge: bool = True,
        collisions: bool = True,
        slipstream: bool = True,
        max_steps: int = 9375,
        workspace: Workspace | None = None,
    ):
        if (
            not 2 <= len(teams) <= 8
            or any(type(t) is not int for t in teams)
            or set(teams) != {0, 1}
            or max(teams.count(0), teams.count(1)) > 4
        ):
            raise ValueError("need two teams with 1 to 4 karts each, labelled 0 and 1")
        if type(shared_gauge) is not bool:
            raise ValueError("shared_gauge must be a boolean")
        super().__init__(
            track, len(teams), collisions, slipstream, max_steps=max_steps, workspace=workspace
        )
        self._roster = tuple(teams)
        self._gauge = shared_gauge

    @property
    def teams(self) -> tuple[int, ...]:
        return self._roster
