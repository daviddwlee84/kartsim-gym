"""The hybrid camera receives one aligned float, not a teacher state."""

import io
import struct
from unittest.mock import MagicMock

import numpy as np
import pytest

from kartsim_gym import observation
from kartsim_gym.camera_rgb import CameraRGBEnv, SpeedCameraEnv, TeacherCameraEnv


def test_camera_channels_are_opt_in():
    with (
        CameraRGBEnv(workspace=MagicMock()) as plain,
        SpeedCameraEnv(workspace=MagicMock()) as speed,
    ):
        assert not hasattr(plain, "teacher_state")
        assert not hasattr(plain, "forward_speed")
        assert not hasattr(speed, "teacher_state")
        assert not isinstance(speed, TeacherCameraEnv)
        with pytest.raises(RuntimeError, match="reset"):
            speed.forward_speed()


def test_speed_packet_and_terminal_frame():
    initial = b'CAMS {"episode":1,"decision":0,"elapsed":0,"done":0}\n'
    terminal = (
        b'CAMS {"episode":1,"decision":1,"elapsed":32,"done":2,'
        b'"reward":0,"progress":0,"raceMs":32,"outcome":1}\n'
    )
    pixels = bytes(16 * 16 * 3)
    stream = io.BytesIO(
        initial + pixels + struct.pack("<f", -0.25) + terminal + pixels + struct.pack("<f", 0.5)
    )
    with SpeedCameraEnv(width=16, height=16, workspace=MagicMock()) as env:
        env._proc = MagicMock(stdout=stream)
        _, info = env.reset()
        assert set(info) == {"decision_id", "sim_time_ms"}
        assert env.forward_speed() == -0.25
        _, _, _, truncated, info = env.step([0, 1, 0, 0, 0])
        assert truncated and stream.read() == b""
        with pytest.raises(RuntimeError, match="reset"):
            env.step([0, 1, 0, 0, 0])
        assert env.forward_speed() == 0.5
    with pytest.raises(RuntimeError, match="reset"):
        env.forward_speed()


@pytest.mark.parametrize(
    ("header", "error"), [(b"CAM1", "header"), (b"CAMS", "incomplete forward speed")]
)
def test_speed_rejects_wrong_channel_or_short_payload(header, error):
    packet = header + b' {"episode":1,"decision":0,"elapsed":0,"done":0}\n' + bytes(16 * 16 * 3 + 3)
    with SpeedCameraEnv(width=16, height=16, workspace=MagicMock()) as env:
        env._proc = MagicMock(stdout=io.BytesIO(packet))
        with pytest.raises(RuntimeError, match=error):
            env.reset()
        with pytest.raises(RuntimeError, match="reset"):
            env.forward_speed()


@pytest.mark.kartsim
def test_speed_and_rgb_match_teacher_sequence(workspace):
    index = observation.index("forward_speed")
    with (
        SpeedCameraEnv(workspace=workspace, width=32, height=18) as speed,
        TeacherCameraEnv(workspace=workspace, width=32, height=18) as teacher,
    ):
        for accel in (1, 2):
            frame, info = speed.reset(seed=999)
            expected, metrics = teacher.reset(seed=999)
            np.testing.assert_array_equal(frame, expected)
            assert info == metrics
            assert speed.forward_speed() == float(teacher.teacher_state()[index])
            values = []
            for steer in [0] * 32 + [1] * 4 + [2] * 4:
                action = [steer, accel, 0, 0, 0]
                frame, *transition = speed.step(action)
                expected, *reference = teacher.step(action)
                np.testing.assert_array_equal(frame, expected)
                assert transition == reference
                value = speed.forward_speed()
                assert isinstance(value, float) and value == float(teacher.teacher_state()[index])
                values.append(value)
            assert max(values) > 0 if accel == 1 else min(values) < 0
