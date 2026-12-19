"""Causal pairing and split checks for the vehicle identification study."""

from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def probe(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import vehicle_memory

    return vehicle_memory


def test_no_current_command_or_info(probe, monkeypatch):
    class World:
        def reset(self, seed):
            self.tick = 0
            return np.zeros(82, np.float32), {"kart": 1398}

        def step(self, proposal):
            assert proposal[0] == self.tick
            self.tick += 1
            return np.full(82, self.tick, np.float32), 0, False, False, {"delay": 4}

    monkeypatch.setattr(probe, "STEPS", 3)
    x = probe.episode(World(), lambda obs: np.array([[int(obs[0, 0]), 1, 0, 0, 0]]), 1)
    assert x.shape == (3, 95)
    assert x[:, :82].eq(probe.torch.arange(1, 4)[:, None]).all()
    assert x[:, 82:86].argmax(1).tolist() == [0, 1, 2]
    assert x[:, 82:].sum(1).tolist() == [5, 5, 5]


def test_trajectories_never_mix_and_same_endpoints(probe):
    x = probe.torch.arange(2 * 128 * 95).reshape(2, 128, 95)
    gru = probe.inputs(x, "gru")
    assert gru.shape == (2, 15, 16, 95)
    assert gru[:, 0].equal(x[:, :16]) and gru[:, -1].equal(x[:, -16:])
    assert probe.inputs(x, "mlp").equal(gru[:, :, -1:])
    masked = probe.inputs(x, "gru_no_echo")
    assert not masked[..., probe.PREV : probe.PREV + 5].any()
    assert masked[..., : probe.PREV].equal(gru[..., : probe.PREV])
    assert masked[..., probe.PREV + 5 :].equal(gru[..., probe.PREV + 5 :])
    assert gru[..., probe.PREV].any()


def test_new_episodes_and_new_roads(probe):
    fit, seen, dev = probe.SPLITS.values()
    assert fit[0] == seen[0]
    assert set(fit[1]).isdisjoint(seen[1])
    assert set(fit[0]).isdisjoint(dev[0])
    assert len(set(fit[0])) == 8 and len(set(dev[0])) == 4


def test_wrong_checkpoint_before_setup(probe, tmp_path):
    checkpoint = tmp_path / "wrong.pt"
    checkpoint.write_bytes(b"wrong")
    with pytest.raises(ValueError, match="unexpected"):
        probe.run(checkpoint, tmp_path / "out")
