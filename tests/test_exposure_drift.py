import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from kartsim_gym.evaluate import Race


@pytest.fixture
def drift(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import exposure_drift

    return exposure_drift


def trace(commands):
    race = Race("noProgress", None, 12.5, len(commands), actions=commands)
    return race, [bytes(commands[:i]) for i in range(len(commands))]


def test_disagreement_requires_identical_history(drift):
    assert drift.disagreement(trace([39]), trace([14])) == 0
    left, right = trace([3, 5, 3]), trace([3, 4])
    assert drift.disagreement(left, right) == 1
    right[1][1] = b"changed"
    with pytest.raises(ValueError, match="observation"):
        drift.disagreement(left, right)
    with pytest.raises(ValueError, match="no disagreement"):
        drift.disagreement(left, trace([3, 5]))


@pytest.mark.parametrize("width", [1, 8])
def test_live_recipient_resumes_on_donor_state(drift, monkeypatch, width):
    donor = trace([3] + [5] * 10)
    seen = []

    def simulate(choose, ws, track, engine):
        assert track == "china_R09" and engine == "js"
        commands = []
        for _ in range(11):
            commands.append(int(choose(np.array(commands, dtype=np.uint8))[0]))
        return trace(commands)[0]

    def recipient(obs):
        seen.append(obs.tolist())
        return np.array([3 if not obs.size else obs[-1] + 1])

    monkeypatch.setattr(drift.evaluate, "race", simulate)
    race, _ = drift.drive(None, recipient, donor=donor, index=1, width=width)
    assert seen[:2] == [[], [3] + [5] * width]
    assert race.actions[: width + 3] == [3] + [5] * width + [6, 7]
    donor[1][1 + width] = b"changed"
    with pytest.raises(ValueError, match="release mismatch"):
        drift.drive(None, recipient, donor=donor, index=1, width=width)


@pytest.mark.parametrize(
    "change",
    [
        {"outcome": "timeout"},
        {"seconds": 0},
        {"progress_m": 12.50000001},
        {"decisions": 3},
    ],
)
def test_failure_control_is_exact(drift, tmp_path, change):
    race, _ = trace([3, 4])
    with pytest.raises(ValueError, match="original terminal"):
        drift.verify(race, None, tmp_path / "actions.json", drift.terminal(race) | change)


def test_finished_replay_checks_commands_and_terminal(drift, tmp_path, monkeypatch):
    race = Race("finished", 1.0, 100.0, 2, actions=[3, 5])
    path = tmp_path / "actions.json"
    monkeypatch.setattr(drift.evaluate, "replay", lambda *_: race)
    row = drift.verify(race, None, path)
    assert row["replayed"] and json.loads(path.read_text())["actions"] == [3, 5]
    with pytest.raises(ValueError, match="original commands"):
        drift.verify(race, None, path, row | {"verified_actions_sha256": "wrong"})
    with pytest.raises(ValueError, match="digest mismatch"):
        drift.checked(path, "wrong")
    monkeypatch.setattr(drift.evaluate, "replay", lambda *_: replace(race, actions=[3, 4]))
    with pytest.raises(ValueError, match="replay mismatch"):
        drift.verify(race, None, path)
    monkeypatch.setattr(drift.evaluate, "replay", lambda *_: replace(race, progress=99.9))
    with pytest.raises(ValueError, match="replay mismatch"):
        drift.verify(race, None, path)
