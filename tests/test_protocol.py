from __future__ import annotations

import numpy as np
import pytest

from kartsim_gym import protocol


def test_header_roundtrip() -> None:
    header = protocol.Header(8, 82, 96, 3711.5)
    assert protocol.parse_header(protocol.pack_header(header)) == header


def test_bad_header() -> None:
    with pytest.raises(protocol.ProtocolError):
        protocol.parse_header(b"XXXX" + bytes(16))


def test_parse_step_layout() -> None:
    n, d = 3, protocol.OBS_DIM
    obs = np.arange(n * d, dtype=np.float32).reshape(n, d)
    final = -obs
    tail = np.array(
        [[1.5, 0, 0, 10, 5, 160], [2.5, 1, 1, 20, 6, 96000], [0, 2, 5, 30, 7, 0]], np.float32
    )
    block = protocol.parse_step(
        np.concatenate([obs.ravel(), final.ravel(), tail.ravel()]).tobytes(), n, d
    )
    np.testing.assert_array_equal(block.obs, obs)
    np.testing.assert_array_equal(block.final_obs, final)
    np.testing.assert_array_equal(block.reward, [1.5, 2.5, 0])
    np.testing.assert_array_equal(block.terminated, [False, True, False])
    np.testing.assert_array_equal(block.truncated, [False, False, True])
    assert protocol.OUTCOMES[block.outcome[1]] == "finished"
    np.testing.assert_array_equal(block.steps, [5, 6, 7])


def test_size_checks() -> None:
    with pytest.raises(protocol.ProtocolError):
        protocol.parse_step(b"\0" * 8, 1, 82)
    with pytest.raises(protocol.ProtocolError):
        protocol.parse_reset(b"\0" * 8, 1, 82)
    assert protocol.step_command(np.array([3, 95], np.uint8)) == b"S\x03\x5f"


def test_telemetry_fields() -> None:
    assert len(protocol.TELEMETRY_FIELDS) == 13
