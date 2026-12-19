from pathlib import Path

import numpy as np
import pytest

from kartsim_gym import actions, evaluate


@pytest.fixture
def probe(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import anchor_disagreement

    return anchor_disagreement


def test_sustained_requires_consecutive_changes_in_one_head(probe):
    states = np.zeros((6, 1, 82), dtype=np.float32)
    states[:, 0, 0] = np.arange(6)
    driven = states[:4].copy()
    driven[2:, 0, 0] = 99

    def student(obs):
        i = int(obs[0, 0])
        return np.array([[int(i != 2), 0, int(i == 2), 0, 0]])

    row = probe.matched(states, np.zeros((6, 5)), student, driven)
    assert row["first_kinematic_difference"] == 2
    assert row["any"]["first_sustained"] == 0
    assert row["heads"]["steer"] == {"first": 0, "first_sustained": 3, "count": 5, "longest": 3}
    assert row["heads"]["drift"]["first_sustained"] is None
    assert row["heads"]["accel"] == {
        "first": None,
        "first_sustained": None,
        "count": 0,
        "longest": 0,
    }


def test_fail_closed_on_bad_digest_or_changed_loss(probe, tmp_path):
    path = tmp_path / "actor.pt"
    path.write_bytes(b"not a model")
    with pytest.raises(ValueError, match="digest mismatch"):
        probe.policy(path, "0" * 64)
    race = evaluate.Race("noProgress", None, 10.0, 3)
    row = {**probe.metrics(race), "status": "evaluated", "model": "anchor-101"}
    probe.verify(tmp_path, row, race)
    with pytest.raises(ValueError, match="JS result changed"):
        probe.verify(tmp_path, {**row, "progress_m": 9.0}, race)


def test_live_steer_only_and_exact_prefix(probe, monkeypatch):
    start = 2
    n = start + probe.WINDOW + 1
    states = np.arange(n).reshape(n, 1, 1)
    baseline = evaluate.Race("noProgress", None, 10.0, n, actions=[actions.FORWARD] * n)

    def teacher(obs):
        return np.array([[int(obs[0, 0] >= start), 2, 1, 1, 1]])

    def student(obs):
        return np.array([[0, 1, 0, 0, 0]])

    live = states.copy()
    live[start + 1] = 0  # Only a live teacher sees this new state.

    def race(policy, ws, track, engine):
        assert track == "gold_R01" and engine == "js"
        taken = [int(actions.encode(policy(obs))[0]) for obs in live]
        return evaluate.Race("noProgress", None, 8.0, n, actions=taken)

    monkeypatch.setattr(evaluate, "race", race)
    result, info = probe.intervene(None, teacher, student, baseline, states)
    assert info["start"] == start and info["delta_m"] == -2.0
    assert info["edits"] == [start, *range(start + 2, n - 1)]
    assert result.actions[-1] == actions.FORWARD
    assert (actions.decode_many(result.actions)[:, 1:] == [1, 0, 0, 0]).all()
    live[start] = 100
    with pytest.raises(ValueError, match="unmatched prefix"):
        probe.intervene(None, teacher, student, baseline, states)
