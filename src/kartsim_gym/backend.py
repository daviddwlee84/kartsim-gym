"""One KartSim env-server process: ``N`` races on one track, driven over KRL1.

``engine="js"`` runs ``node env-server.mjs`` (the reference). ``engine="native"`` runs the
C++ server from ``KartSim/kart-native`` via KartSim's own ``native_engine`` helper, which
builds it, dumps the race scene and answers the same protocol. KartSim falls back to JS
silently when a race needs it; here that is an error unless ``fallback=True``.
"""

from __future__ import annotations

import contextlib
import io
import itertools
import logging
import os
import subprocess
import tempfile
import threading
from pathlib import Path
from typing import IO, Literal

import numpy as np
from numpy.typing import NDArray

from kartsim_gym import protocol
from kartsim_gym.build import Workspace, _load_module
from kartsim_gym.config import EnvConfig, Mode

log = logging.getLogger(__name__)

Engine = Literal["js", "native"]
_ids = itertools.count()


class BackendError(RuntimeError):
    pass


class KRL1Process:
    """A running env server. Methods mirror the protocol: :meth:`reset`, :meth:`step`, :meth:`telemetry`."""

    def __init__(
        self,
        workspace: Workspace,
        track: str,
        num_envs: int,
        seed: int,
        config: EnvConfig,
        *,
        mode: Mode = "train",
        engine: Engine = "js",
        fallback: bool = False,
        extra_env: dict[str, str] | None = None,
        log_dir: Path | None = None,
    ):
        if not workspace.is_ready(track):
            raise BackendError(f"{track} is not prepared; run `kartsim-gym setup --tracks {track}`")
        self.track, self.num_envs, self.seed, self.mode = track, num_envs, seed, mode
        laps = config.laps or int(workspace.track_info(track)["laps"])
        self.laps = laps
        self.argv = config.argv(workspace.track_file(track).name, num_envs, seed, mode, laps)
        env = {**workspace.env(), **(extra_env or {})}
        command = ["node", "env-server.mjs"]
        self.engine: Engine = "js"
        if engine == "native":
            native = _native_command(workspace, self.argv, env)
            if isinstance(native, list):
                command, self.engine = native, "native"
            elif not fallback:
                raise BackendError(f"the native engine cannot run this race: {native}")
            else:
                log.warning("native engine unavailable (%s); using JS", native)
        log_dir = log_dir or Path(tempfile.gettempdir()) / "kartsim-gym"
        log_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = log_dir / f"env-{os.getpid()}-{next(_ids)}-{track}.log"
        self._log: IO[bytes] = self.log_path.open("wb")
        self.proc = subprocess.Popen(
            [*command, *self.argv],
            cwd=workspace.client,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self._log,  # a file, not a pipe: a chatty server must never block on stderr
            env=env,
        )
        try:
            self.header = protocol.parse_header(self._read(protocol.HEADER_SIZE))
        except BackendError:
            self.close()
            raise
        if self.header.obs_dim != protocol.OBS_DIM or self.header.n_actions < 96:
            self.close()
            raise BackendError(
                f"env server speaks obsDim={self.header.obs_dim} nActions={self.header.n_actions}; "
                f"kartsim-gym expects {protocol.OBS_DIM} / 96 (KartSim version mismatch?)"
            )
        self._pending = False

    @property
    def obs_dim(self) -> int:
        return self.header.obs_dim

    @property
    def lap_length(self) -> float:
        return self.header.lap_length

    def _tail(self) -> str:
        try:
            return self.log_path.read_text("utf-8", errors="replace")[-2000:]
        except OSError:
            return ""

    def _write(self, data: bytes) -> None:
        assert self.proc.stdin is not None
        try:
            self.proc.stdin.write(data)
            self.proc.stdin.flush()
        except (BrokenPipeError, OSError) as error:
            raise BackendError(f"env server exited ({error}); log:\n{self._tail()}") from error

    def _read(self, size: int) -> bytes:
        assert self.proc.stdout is not None
        data = self.proc.stdout.read(size)
        if data is None or len(data) != size:
            self.proc.poll()
            raise BackendError(
                f"env server exited (code {self.proc.returncode}) with {len(data or b'')}/{size} bytes; "
                f"log {self.log_path}:\n{self._tail()}"
            )
        return data

    def reset(self) -> NDArray[np.float32]:
        if self._pending:
            raise BackendError("reset() while a step is in flight")
        self._write(protocol.RESET)
        return protocol.parse_reset(
            self._read(protocol.reset_size(self.num_envs, self.obs_dim)),
            self.num_envs,
            self.obs_dim,
        )

    def step_async(self, actions: NDArray[np.uint8]) -> None:
        if len(actions) != self.num_envs:
            raise ValueError(f"expected {self.num_envs} actions, got {len(actions)}")
        self._write(protocol.step_command(actions))
        self._pending = True

    def step_wait(self) -> protocol.StepBlock:
        if not self._pending:
            raise BackendError("step_wait() without step_async()")
        self._pending = False
        size = protocol.step_size(self.num_envs, self.obs_dim)
        return protocol.parse_step(self._read(size), self.num_envs, self.obs_dim)

    def step(self, actions: NDArray[np.uint8]) -> protocol.StepBlock:
        self.step_async(actions)
        return self.step_wait()

    def telemetry(self) -> dict[str, float]:
        """Driving check-up (``race-telemetry.ts``) of race 0's last finished episode; {} before one."""
        self._write(protocol.TELEMETRY)
        (count,) = np.frombuffer(self._read(4), dtype=np.int32)
        values = np.frombuffer(self._read(4 * int(count)), dtype=np.float32) if count else []
        if len(values) != len(protocol.TELEMETRY_FIELDS):
            return {}
        return {k: float(v) for k, v in zip(protocol.TELEMETRY_FIELDS, values, strict=True)}

    def close(self) -> None:
        if getattr(self, "proc", None) is None:
            return
        if self.proc.poll() is None:
            with contextlib.suppress(BackendError, OSError, ValueError):
                self._write(protocol.QUIT)
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=5)
        for stream in (self.proc.stdin, self.proc.stdout):
            with contextlib.suppress(OSError):
                if stream:
                    stream.close()
        with contextlib.suppress(OSError):
            self._log.close()

    def __enter__(self) -> KRL1Process:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def __del__(self) -> None:
        with contextlib.suppress(Exception):
            self.close()


_native_lock = threading.Lock()


def _native_command(workspace: Workspace, argv: list[str], env: dict[str, str]) -> list[str] | str:
    """KartSim's native_engine.command(), or the reason it declined."""
    with _native_lock:
        os.environ.setdefault("KART_NATIVE_DIR", str(workspace.upstream.native))
        os.environ["PATH"] = env["PATH"]  # native_engine runs node from os.environ
        module = _load_module(workspace.upstream.rl / "native_engine.py", "_kartsim_native_engine")
        module._told.clear()
        captured = io.StringIO()
        with contextlib.redirect_stdout(captured):
            command = module.command(workspace.client, argv, env)
    return command if command else (captured.getvalue().strip() or "unknown reason")
