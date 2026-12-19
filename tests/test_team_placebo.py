"""Presence and ordinary peer rows must be identical across gap controls."""

from pathlib import Path

import numpy as np
import pytest


@pytest.mark.parametrize("factor", [1, 0, -1])
def test_signal_only(monkeypatch, factor):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    from team_placebo import RadioControl

    class Echo:
        def greedy(self, obs):
            return obs

    peers = np.arange(128, dtype=np.float32).reshape(2, 8, 8)
    original = peers.copy()
    obs = {"peers": peers, "mask": np.ones((2, 8), dtype=bool)}
    result = RadioControl(Echo(), factor).greedy(obs)
    assert result["mask"] is obs["mask"]
    np.testing.assert_array_equal(peers, original)
    original[:, -1, 0] *= factor
    np.testing.assert_array_equal(result["peers"], original)
