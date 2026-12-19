from pathlib import Path

import numpy as np
import pytest

from kartsim_gym import actions, evaluate


@pytest.fixture
def probe(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import first_action

    return first_action


@pytest.mark.parametrize("steer", [0, 1, 2, 3])
def test_one_live_edit_or_exact_no_op(probe, monkeypatch, tmp_path, steer):
    def actor(obs):
        i = int(obs[0, 0])
        return np.array([[steer if i == 1 else 2, i, 1, 0, 1]])

    races = []

    def race(policy, ws, track, engine):
        assert engine == "js"
        taken = [int(actions.encode(policy(np.array([[i]])))[0]) for i in (0, 1)]
        turned = actions.decode(taken[1])[0] != 0
        taken.append(int(actions.encode(policy(np.array([[0 if turned else 2]])))[0]))
        races.append(actions.decode_many(taken))
        return evaluate.Race("stuck", None, 10.0, 3, actions=taken)

    monkeypatch.setattr(evaluate, "race", race)
    row = {
        "track": "test",
        "model": "anchor-101",
        "status": "evaluated",
        **probe.metrics(evaluate.Race("stuck", None, 10.0, 3)),
    }
    record = probe.pair(None, actor, row, tmp_path, tmp_path)
    baseline, changed = races
    np.testing.assert_array_equal(baseline[0], changed[0])
    assert baseline[1].tolist() == [steer, 1, 1, 0, 1]
    assert changed[1].tolist() == [0, 1, 1, 0, 1]
    assert changed[2].tolist() == [2, 2, 1, 0, 1]
    assert probe.counts([record])["no_ops"] == int(steer == 0)
    with pytest.raises(ValueError, match="control mismatch"):
        probe.pair(None, actor, {**row, "progress_m": 9.0}, tmp_path, tmp_path)


@pytest.mark.parametrize("index, error", [(1, "unmatched prefix"), (2, "no-op changed")])
def test_reject_divergence_on_no_op(probe, monkeypatch, tmp_path, index, error):
    def actor(obs):
        return np.array([[0, int(obs[0, 0]), 0, 0, 0]])

    runs = iter((0, 1))

    def race(policy, ws, track, engine):
        states = np.zeros((3, 1, 1))
        states[index] = next(runs)
        taken = [int(actions.encode(policy(obs))[0]) for obs in states]
        return evaluate.Race("stuck", None, 10.0, 3, actions=taken)

    monkeypatch.setattr(evaluate, "race", race)
    row = {
        "track": "test",
        "model": "anchor-101",
        "status": "evaluated",
        **probe.metrics(evaluate.Race("stuck", None, 10.0, 3)),
    }
    with pytest.raises(ValueError, match=error):
        probe.pair(None, actor, row, tmp_path, tmp_path)


def test_reject_changed_replay_even_at_equal_time(probe, monkeypatch, tmp_path):
    def actor(obs):
        return np.array([[1, 1, 0, 0, 0]])

    def race(policy, ws, track, engine):
        taken = [int(actions.encode(policy(np.array([[i]])))[0]) for i in (0, 1)]
        if taken[1] == actions.FORWARD:
            return evaluate.Race("finished", 1.0, 20.0, 2, actions=taken)
        return evaluate.Race("stuck", None, 10.0, 2, actions=taken)

    monkeypatch.setattr(evaluate, "race", race)
    wrong = evaluate.Race("finished", 1.0, 20.0, 2, actions=[actions.FORWARD] * 2)
    monkeypatch.setattr(evaluate, "replay", lambda path, ws: wrong)
    row = {
        "track": "test",
        "model": "anchor-101",
        "status": "evaluated",
        **probe.metrics(evaluate.Race("stuck", None, 10.0, 2)),
    }
    with pytest.raises(ValueError, match="did not replay"):
        probe.pair(None, actor, row, tmp_path, tmp_path)


def test_counts_include_losses_and_no_ops(probe):
    rows = []
    for track, before, after, steer in [
        ("gain", "stuck", "finished", "left"),
        ("loss", "finished", "stuck", "right"),
        ("noop", "finished", "finished", "none"),
    ]:
        rows.append(
            {
                "track": track,
                "control": {"outcome": before},
                "neutral": {"outcome": after},
                "from": steer,
                "delta": int(after == "finished") - int(before == "finished"),
            }
        )
    assert probe.counts(rows) == {
        "pairs": 3,
        "control": 2,
        "neutral": 2,
        "gains": ["gain"],
        "losses": ["loss"],
        "no_ops": 1,
        "replays": 0,
    }
