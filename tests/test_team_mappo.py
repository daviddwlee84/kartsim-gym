"""Training-only global state must not reach the deployed actor."""

from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def pilot(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import team_mappo

    return team_mappo


def inputs():
    return {
        "state": np.zeros((4, 82), np.float32),
        "active": np.ones(4, bool),
        "mask": np.ones((4, 7), bool),
        "peers": np.zeros((4, 7, 8), np.float32),
        "teammates": np.eye(4, 7, dtype=bool),
        "team_gauge": np.zeros(4),
        "blue_slots": np.zeros(4),
        "blue_locked": np.zeros(4, bool),
    }, {"route_m": np.arange(4)}


@pytest.mark.parametrize("central", [False, True])
def test_rival_private_state_only_affects_central_values(pilot, central):
    torch = pilot.torch
    model = pilot.Learner(pilot.ppo.Policy(), central)
    # Force a nonconstant actor and a critic that reads one rival's private observation.
    with torch.no_grad():
        model.actor.adapter[-1].weight.fill_(0.1)
        model.value[0].weight.zero_()
        model.value[0].weight[0, pilot.LOCAL + pilot.OBS_DIM + 2] = 1
        model.value[-1].weight[0, 0] = 1
    obs, info = inputs()
    team = (0, 2)
    x = model.features(obs, info, team)
    logits, values = model(x)
    obs["state"][1, 0] = 2.0
    y = model.features(obs, info, team)
    other_logits, other_values = model(y)
    assert torch.equal(x[:, : pilot.LOCAL], y[:, : pilot.LOCAL])
    assert torch.equal(values, other_values) is not central
    assert torch.equal(logits, other_logits)
    local = pilot.context(obs, info, team, True)
    assert torch.equal(model.actor(model.actor.encode(local))[0], other_logits)
    assert not set(model.actor.parameters()).intersection(model.value.parameters())
    other_values.sum().backward()
    assert all(p.grad is None for p in model.actor.parameters())


def test_actor_gradient_has_no_path_to_global_columns(pilot):
    model = pilot.Learner(pilot.ppo.Policy(), True)
    obs, info = inputs()
    x = model.features(obs, info, (1, 3)).requires_grad_()
    logits, _ = model(x)
    logits.sum().backward()
    assert x.grad[:, : pilot.LOCAL].count_nonzero() > 0
    assert x.grad[:, pilot.LOCAL :].count_nonzero() == 0
    assert all(p.grad is None for p in model.value.parameters())


def test_equal_initialization_and_capacity(pilot):
    torch = pilot.torch
    base = pilot.ppo.Policy()
    torch.manual_seed(11)
    local = pilot.Learner(base, False)
    torch.manual_seed(11)
    central = pilot.Learner(base, True)
    for a, b in zip(local.adapter.parameters(), central.adapter.parameters(), strict=True):
        assert torch.equal(a, b)
    obs, info = inputs()
    state = central.features(obs, info, (0, 2))
    assert state[:, pilot.LOCAL :].count_nonzero() > 0
    obs["active"][1] = False
    obs["state"][1].fill(1.0)
    state = central.features(obs, info, (0, 2))
    world = state[:, pilot.LOCAL :].reshape(2, 4, -1)
    assert world[:, 1].count_nonzero() == 0
    assert local.features(obs, info, (0, 2))[:, pilot.LOCAL :].count_nonzero() == 0
