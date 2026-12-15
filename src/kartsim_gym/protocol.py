"""The KRL1 binary protocol spoken by KartSim's env servers (JS ``env-server.ts`` and C++ ``server.cpp``).

On start the server writes a 20-byte header: ``b"KRL1"``, int32 numEnvs, int32 obsDim,
int32 nActions, float32 lapLength (little endian). Then, per command on stdin:

* ``R``                 -> float32[N * obsDim]: reset every race
* ``S`` + uint8[N]      -> float32[N * (2 * obsDim + 6)]: step every race. The block is next obs
  (after auto-reset), final obs (before reset), then per race: reward, done (0 running,
  1 terminated, 2 truncated), outcome, episode progress (m), episode steps, race time (ms)
* ``T``                 -> int32 count + float32[count]: telemetry of race 0's last finished episode
* ``Q``                 -> exit
"""

from __future__ import annotations

import struct
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

MAGIC = b"KRL1"
HEADER_SIZE = 20
OBS_DIM = 82
STEP_TAIL = 6

RESET, STEP, TELEMETRY, QUIT = b"R", b"S", b"T", b"Q"

OUTCOMES = ("running", "finished", "fell", "stuck", "noProgress", "truncated")
"""``outcome`` codes of a finished episode (``train.OUTCOMES``)."""

# race-telemetry.ts TELEMETRY_FIELDS, as named by train.py's TELEMETRY table.
TELEMETRY_FIELDS = (
    "boost_pct",
    "dual_pct",
    "wall_kmh",
    "slow_s",
    "path_ratio",
    "start_s",
    "start_boost",
    "drifts",
    "drift_s",
    "full_s",
    "cut_s",
    "top_kmh",
    "avg_kmh",
)


class ProtocolError(RuntimeError):
    pass


@dataclass(frozen=True)
class Header:
    num_envs: int
    obs_dim: int
    n_actions: int
    lap_length: float


def parse_header(data: bytes) -> Header:
    if len(data) != HEADER_SIZE or data[:4] != MAGIC:
        raise ProtocolError(f"not a KRL1 header: {data[:24]!r}")
    n, obs_dim, n_actions, lap = struct.unpack("<iiif", data[4:])
    return Header(n, obs_dim, n_actions, lap)


def pack_header(header: Header) -> bytes:
    return MAGIC + struct.pack(
        "<iiif", header.num_envs, header.obs_dim, header.n_actions, header.lap_length
    )


def step_size(num_envs: int, obs_dim: int) -> int:
    return 4 * num_envs * (2 * obs_dim + STEP_TAIL)


def reset_size(num_envs: int, obs_dim: int) -> int:
    return 4 * num_envs * obs_dim


@dataclass(frozen=True)
class StepBlock:
    """One ``S`` answer, split into arrays of shape ``[N, ...]``."""

    obs: NDArray[np.float32]
    final_obs: NDArray[np.float32]
    reward: NDArray[np.float32]
    done: NDArray[np.int8]
    outcome: NDArray[np.int8]
    progress: NDArray[np.float32]
    steps: NDArray[np.int32]
    race_ms: NDArray[np.float32]

    @property
    def terminated(self) -> NDArray[np.bool_]:
        return self.done == 1

    @property
    def truncated(self) -> NDArray[np.bool_]:
        return self.done == 2


def parse_step(data: bytes, num_envs: int, obs_dim: int) -> StepBlock:
    if len(data) != step_size(num_envs, obs_dim):
        raise ProtocolError(
            f"step answer has {len(data)} bytes, expected {step_size(num_envs, obs_dim)}"
        )
    flat = np.frombuffer(data, dtype=np.float32)
    split = num_envs * obs_dim
    obs = flat[:split].reshape(num_envs, obs_dim).copy()
    final = flat[split : 2 * split].reshape(num_envs, obs_dim).copy()
    tail = flat[2 * split :].reshape(num_envs, STEP_TAIL)
    return StepBlock(
        obs=obs,
        final_obs=final,
        reward=tail[:, 0].copy(),
        done=tail[:, 1].astype(np.int8),
        outcome=tail[:, 2].astype(np.int8),
        progress=tail[:, 3].copy(),
        steps=tail[:, 4].astype(np.int32),
        race_ms=tail[:, 5].copy(),
    )


def parse_reset(data: bytes, num_envs: int, obs_dim: int) -> NDArray[np.float32]:
    if len(data) != reset_size(num_envs, obs_dim):
        raise ProtocolError(
            f"reset answer has {len(data)} bytes, expected {reset_size(num_envs, obs_dim)}"
        )
    return np.frombuffer(data, dtype=np.float32).reshape(num_envs, obs_dim).copy()


def step_command(actions: NDArray[np.uint8]) -> bytes:
    return STEP + np.ascontiguousarray(actions, dtype=np.uint8).tobytes()
