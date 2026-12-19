"""Causal input-age supervision and matched finish gate, without a workspace."""

from pathlib import Path

import numpy as np
import pytest

from kartsim_gym import actions


@pytest.fixture
def study(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import learned_delay

    return learned_delay


def test_realized_age_not_target_and_future_independence(study):
    commands = np.arange(9)[None]
    targets = np.array([[2, 2, 2, 2, 4, 4, 4, 1, 0]])
    x, ages = study.synthetic(commands, targets)
    assert ages.tolist() == [[0, 1, 2, 2, 3, 4, 4, 1, 0]]
    assert x[0, 0].tolist() == [1] * 7
    assert x[0, 5].tolist() == [0, 0, 0, 0, 1, 0, 0]
    prefix, _ = study.synthetic(commands[:, :5], targets[:, :5])
    assert prefix.equal(x[:, :5])
    repeated, _ = study.synthetic(commands * 0, targets)
    assert repeated.eq(1).all()


def test_streaming_matches_batched_features_and_recurrence(study):
    ids = np.arange(actions.N_ACTIONS)
    targets = np.repeat([0, 4, 2, 0], 24)
    x, ages = study.synthetic(ids[None], targets[None])
    model = study.AgeModel().eval()
    with study.torch.inference_mode():
        logits, final = model(x)
        observer = study.LearnedEcho(model)
        line = study.ad.Actuator()
        check = study.QueueCheck()
        obs = np.zeros(82, np.float32)
        assert observer.pending() == []
        for i, lag in enumerate(targets):
            command = actions.decode(i)
            applied = line.apply(command, lag)
            after = study.dr.forecast(obs, [applied])
            age = check.verify(i, command, lag, line, applied, obs, after)
            assert age == ages[0, i]
            observer.observe(command, after[study.ad.ECHO])
            assert observer.estimate == int(logits[0, i].argmax())
            pending = range(max(0, i + 1 - observer.estimate), i + 1)
            assert observer.pending() == [actions.decode(j) for j in pending]
            obs = after
        study.torch.testing.assert_close(observer.state, final)


def test_rejects_cursor_and_echo_corruption(study):
    command = actions.decode(1)
    line = study.ad.Actuator()
    obs = np.zeros(82, np.float32)
    line.apply(command, 0)
    with pytest.raises(RuntimeError, match="echo"):
        study.QueueCheck().verify(0, command, 0, line, command, obs, obs)
    line.cursor += 1
    with pytest.raises(RuntimeError, match="playout"):
        study.QueueCheck().verify(0, command, 0, line, command, obs, obs)


def test_gate_requires_complete_panel_strict_gain_and_clean_retention(study):
    rows = [
        {"track": t, "kart": k, "profile": p, "mode": m, "outcome": "timeout"}
        for t, k in study.ad.PAIRS
        for p in study.PROFILES
        for m in study.MODES
    ]
    assert study.score(rows[:-1])["gate"] == "incomplete"
    assert study.score(rows)["gate"] == "fail"
    rows[-1]["outcome"] = "finished"
    assert study.score(rows)["gate"] == "pass"
    rows[0]["outcome"] = "finished"
    assert study.score(rows)["gate"] == "fail"


def test_lead_never_uses_the_next_episode(study):
    from lead_policy import Lead, targets

    torch = study.torch
    i, lag, j = targets(100, torch.Generator().manual_seed(12))
    assert torch.all(j == i + lag) and int(j.max()) < 100 and int(lag.min()) >= 1
    actor = Lead()
    with torch.no_grad():
        actor.net[-1].bias.fill_(1)
    assert not actor(torch.ones(3, 82), torch.zeros(3)).any()
