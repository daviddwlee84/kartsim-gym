"""Grid-size invariants and the explicit parent fallback."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.fixture
def sweep(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import grid_sweep

    return grid_sweep


@pytest.mark.parametrize("size", range(1, 9))
def test_fixed_peer_width(sweep, size):
    obs = sweep.solo_input(np.zeros((size, 82), np.float32))
    obs["mask"][:, : size - 1] = True
    done = np.zeros(size, bool)
    assert sweep.audit(obs, done, done) == (size * (size - 1), size * (8 - size))
    obs["active"][:] = False
    assert sweep.audit(obs, done, ~done) == (size * (size - 1), size * (8 - size))


def test_retirement_and_invalid_padding(sweep):
    obs = sweep.solo_input(np.zeros((3, 82), np.float32))
    obs["mask"][:2, 0] = True
    obs["active"][2] = False
    done = ~obs["active"]
    timeout = np.zeros(3, bool)
    assert sweep.audit(obs, done, timeout) == (2, 19)
    obs["mask"][2, 0] = True
    with pytest.raises(ValueError, match="mask"):
        sweep.audit(obs, done, timeout)
    obs["mask"][2, 0] = False
    obs["peers"][0, 1, 0] = 1
    with pytest.raises(ValueError, match="padded"):
        sweep.audit(obs, done, timeout)
    obs["peers"][0, 1, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        sweep.audit(obs, done, timeout)


def test_mask_is_not_an_automatic_fallback(sweep):
    model = SimpleNamespace(
        base=SimpleNamespace(as_policy=lambda greedy: lambda x: np.ones((len(x), 5), int)),
        greedy=lambda obs: np.zeros((len(obs["state"]), 5), int),
    )
    obs = sweep.solo_input(np.zeros((1, 82), np.float32))
    assert not sweep.controller(model, "adapter")(obs).any()
    assert sweep.controller(model, "fallback")(obs).all()
    pair = sweep.solo_input(np.zeros((2, 82), np.float32))
    pair["mask"][:, 0] = True
    assert not sweep.controller(model, "fallback")(pair).any()
