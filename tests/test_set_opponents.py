"""The shared peer encoder must not see row positions or masked values."""

from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def pilot(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import set_opponents

    return set_opponents


def test_nontrivial_permutation_control(pilot):
    torch = pilot.torch
    torch.manual_seed(31)
    base = pilot.ppo.Policy()
    model = pilot.PackPolicy(base, pilot.SHAPE)
    model.adapter = pilot.SetAdapter()
    obs = {
        "state": np.zeros((4, 82), np.float32),
        "peers": np.random.default_rng(5).normal(size=(4, 7, 8)),
        "mask": np.tile(np.arange(7) < 3, (4, 1)),
    }
    x = model.encode(obs)
    assert not model.adapter(x).count_nonzero()
    # A zero readout makes any architecture seem invariant.
    torch.nn.init.normal_(model.adapter.readout[-1].weight)
    model.adapter(x).square().sum().backward()
    assert model.adapter.phi[0].weight.grad.abs().sum() > 0
    for row in pilot.order_control(model, x).values():
        assert row["changed"] == 0
        assert max(row["max_logit_delta"], row["max_value_delta"]) < 1e-5
    flat = pilot.PackPolicy(base, pilot.SHAPE)
    torch.nn.init.normal_(flat.adapter[-1].weight)
    assert pilot.order_control(flat, x)["valid"]["max_logit_delta"] > 0


@pytest.mark.parametrize("count", [0, 1, 4, 7])
def test_padding_is_invisible_even_after_learning(pilot, count):
    torch = pilot.torch
    model = pilot.PackPolicy(pilot.ppo.Policy(), pilot.SHAPE)
    model.adapter = pilot.SetAdapter()
    torch.nn.init.normal_(model.adapter.readout[-1].weight)
    mask = np.arange(7)[None] < count
    obs = {
        "state": np.zeros((1, 82), np.float32),
        "peers": np.ones((1, 7, 8), np.float32),
        "mask": mask,
    }
    reference = model.adapter(model.encode(obs))
    obs["peers"][~mask] = np.nan
    torch.testing.assert_close(reference, model.adapter(model.encode(obs)), rtol=0, atol=0)
    shuffled = np.random.default_rng(20).permutation(7)
    moved = {**obs, "peers": obs["peers"][:, shuffled], "mask": mask[:, shuffled]}
    actual = model.adapter(model.encode(moved))
    assert torch.isfinite(actual).all()
    # SIMD kernels can round a row differently after it moves within a batch.
    torch.testing.assert_close(reference, actual, rtol=1e-6, atol=1e-5)
