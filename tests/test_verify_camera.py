"""The camera qualification controller receives exactly the pre-action pixels."""

from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def verify(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import verify_camera

    return verify_camera


class Camera:
    def __init__(self, outcome="finished", truncated=False, clock=0):
        self.outcome = outcome
        self.truncated = truncated
        self.clock = clock
        self.frame = np.zeros((27, 48, 3), np.uint8)

    def reset(self, seed):
        assert seed == 999
        return self.frame, {"decision_id": 0, "sim_time_ms": self.clock}

    def step(self, action):
        assert action.tolist() == [0, 1, 0, 0, 0]
        return (
            self.frame,
            0,
            not self.truncated,
            self.truncated,
            {
                "finished": self.outcome == "finished",
                "outcome": self.outcome,
                "race_time": 0.032,
                "progress": 2.5,
            },
        )


def forward(frame):
    assert frame.shape == (27, 48, 3)
    return np.array([0, 1, 0, 0, 0])


def test_records_only_executed_commands(verify):
    camera = Camera()
    race, digest = verify.drive(camera, forward)
    assert digest == sha256(camera.frame.tobytes()).hexdigest()
    assert race.actions == [verify.actions.FORWARD]
    assert race.decisions == 1 and race.finished


@pytest.mark.parametrize("camera", [Camera("stuck"), Camera(truncated=True), Camera(clock=32)])
def test_reject_unqualified(camera, verify):
    with pytest.raises(RuntimeError):
        verify.drive(camera, forward)
