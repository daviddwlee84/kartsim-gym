from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def probe(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import approach_probe

    return approach_probe


def test_pulse_only_changes_throttle(probe):
    source = np.ones((1, 5), np.int64)
    actor = probe.intervene(lambda obs: source, 1, 2)
    rows = np.vstack([actor(None) for _ in range(14)])
    assert rows[:, 1].tolist() == [1] + [2] * 12 + [1]
    assert (source == 1).all() and (np.delete(rows, 1, axis=1) == 1).all()


def test_prefix_includes_trigger_state(probe):
    states = [(0, np.zeros(82), i) for i in range(14)]
    changed = states.copy()
    changed[1] = (0, np.ones(82), 1)
    with pytest.raises(ValueError, match="prefix"):
        probe.measure(changed, states, 1)
    changed[1] = states[1]
    changed[2] = (1, np.zeros(82), 615)
    result = probe.measure(changed, states, 1)
    assert result["changed"] == 1 and result["crossed"]
