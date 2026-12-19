"""Exercise the donor protocol without a workspace or Torch."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from kartsim_gym import actions


@pytest.fixture
def donor(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import donor_recovery

    return donor_recovery


def test_window_changes_only_steering_and_counts_no_ops(donor):
    clean = [actions.FORWARD] * 500
    clean[32:40] = [95] * 8  # both keys, preserve every non-steering head
    tape, changed = donor.intervene(clean, 32, "right")
    assert changed == 8 and tape[:32] == clean[:32] and tape[40:] == clean[40:]
    assert actions.decode_many(tape[32:40]).tolist() == [[2, *actions.decode(95)[1:]]] * 8
    assert donor.intervene(tape, 32, "right") == (tape, 0)
    assert clean[32] == 95
    with pytest.raises(ValueError, match="local window"):
        donor.intervene(clean, 240, "left")


class FakeJS:
    def reset(self):
        self.steps = 0
        return np.array([[0]])

    def step(self, command):
        self.steps += 1
        return SimpleNamespace(
            obs=np.array([[self.steps, command[0]]]),
            progress=[self.steps * 2],
            done=[self.steps == 5],
            outcome=[1],
            race_ms=[160],
        )


def test_suffix_handoff_cutoff_and_terminal_boundary(donor):
    def policy(obs):
        assert obs[0, 0] >= 2
        return np.array([[1, 1, 0, 0, 0]])

    fixed = donor.drive(FakeJS(), [1, 2, 3])
    feedback = donor.drive(FakeJS(), [1, 2], policy)
    fixed.check_prefix(feedback, 2)
    assert fixed.race.outcome == "tape_exhausted" and fixed.race.actions == [1, 2, 3]
    assert feedback.race.actions == [1, 2, 4, 4, 4]
    assert feedback.race.finished and feedback.race.seconds == 0.16
    assert donor.drive(FakeJS(), feedback.race.actions).race == feedback.race
    fixed.observations[1] = b"unexpected"
    with pytest.raises(RuntimeError, match="prefix mismatch"):
        fixed.check_prefix(feedback, 2)


def test_gain_excludes_override_and_stops_after_exactly_375_decisions(donor):
    progress = [999, 50] + [149] * 375 + [151]
    trace = donor.Trace(None, [], progress)
    assert trace.score(2) == {"release_m": 50, "peak_gain_12s_m": 99, "local_100m": False}
    progress[-2] = 150
    assert trace.score(2)["local_100m"]
    progress[2], progress[-2] = 151, 40
    assert trace.score(2)["peak_gain_12s_m"] == 101


def test_gate_requires_joint_verified_success_on_each_side(donor):
    success = {"local_100m": True, "outcome": "finished", "verified_actions_sha256": "sha"}
    left = {"side": "left", "ppo": success}
    assert not donor.passes_gate([])
    assert not donor.passes_gate([left, left])
    for failure in ({"local_100m": False}, {"verified_actions_sha256": None}, {"outcome": "fell"}):
        assert not donor.passes_gate([left, {"side": "right", "ppo": success | failure}])
    assert donor.passes_gate([left, {"side": "right", "ppo": success}])
