from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def probe(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import mirror_probe

    return mirror_probe


def test_reflected_sensor_pairs(probe):
    x = np.arange(82, dtype=np.float32)[None, :]
    y = probe.reflect(x)
    assert np.array_equal(probe.reflect(y), x)
    for i, key in enumerate(probe.ob.NAMES):
        if key in probe.ob.RAYS:
            assert (
                y[0, i]
                == x[
                    0,
                    probe.ob.index(key.translate(str.maketrans("+-", "-+")).replace("-0_", "+0_")),
                ]
            )
        elif i in probe.ODD:
            assert y[0, i] == -x[0, i]
        else:
            assert y[0, i] == x[0, i]
    assert len(probe.ODD) == 17
    assert probe.PERM == [0, 2, 1, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]


def test_mirror_policy(probe):
    torch = pytest.importorskip("torch")
    from kartsim_gym.baselines.ppo import Policy

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(3)
        actor = probe.symmetric(Policy(hidden=16))
    x = np.random.default_rng(2).normal(size=(15, 82)).astype("float32")
    y = actor(x)
    y[:, 0] = np.array([0, 2, 1, 3])[y[:, 0]]
    assert np.array_equal(y, actor(probe.reflect(x)))


def test_fixed_lag_groups(probe):
    from itertools import product

    import mirror_transfer as study

    rows = [
        {"track": t, "kart": k, "lag": lag, "name": name, "outcome": "finished"}
        for t, k, lag, name in product(study.TRACKS, study.KARTS, (1, 3), ("parent", "mirror"))
    ]
    assert len(study.report(rows, (1, 3))) == 6
    with pytest.raises(ValueError, match="incomplete"):
        study.report(rows[:-1], (1, 3))
