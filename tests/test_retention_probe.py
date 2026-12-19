"""Control the two policies independently and verify comparison inputs."""

from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def probe(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import retention_probe

    return retention_probe


def test_weighted_logits_use_distinct_normalisation(probe):
    class Driver:
        def __init__(self, offset, pick):
            self.offset = offset
            self.pick = pick

        def norm(self, x):
            return x + self.offset

        def actor(self, x):
            logits = probe.torch.zeros(len(x), sum(probe.actions.HEADS))
            logits[:, self.pick] = x[:, 0]
            logits[:, 5] = 1
            return logits

    a, b = Driver(1, 1), Driver(3, 2)
    obs = np.zeros((2, 82), dtype=np.float32)
    result = probe.mixture(a, b)(obs)
    np.testing.assert_array_equal(result, [[2, 1, 0, 0, 0]] * 2)
    np.testing.assert_array_equal(result, probe.mixture(b, a)(obs))


@pytest.mark.parametrize(
    "key,wrong",
    [
        ("outcome", "stuck"),
        ("seconds", None),
        ("decisions", 99),
        ("progress_m", 4),
        ("progress_m", float("nan")),
    ],
)
def test_reproduction_guard(probe, key, wrong):
    row = {"outcome": "finished", "seconds": 1.0, "decisions": 32, "progress_m": 10.0}
    race = probe.evaluate.Race("finished", 1.0, 10.0, 32)
    probe.verify(row, race)
    with pytest.raises(RuntimeError, match="reproduce"):
        probe.verify({**row, key: wrong}, race)
