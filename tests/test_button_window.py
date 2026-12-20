"""Check the transition boundary, no-op treatment and stopped runs."""

from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def study(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import button_window

    return button_window


@pytest.mark.parametrize("head,index", [("booster", 3), ("exceed", 4)])
def test_boundary(study, head, index):
    def decisions(window):
        driver = study.Window(lambda x: x, lambda x: 1 - x, head, window)
        result = np.vstack([driver(np.zeros((1, 5), dtype=int)) for _ in range(study.CUT + 3)])
        assert driver.active == driver.changed == result.sum()
        return result[:, index].tolist(), driver.first

    assert decisions("early") == ([1] * 32 + [0] * 3, 0)
    assert decisions("late") == ([0] * 32 + [1] * 3, 32)
    assert decisions("full") == ([1] * 35, 0)


def test_noop_is_not_a_strict_gain(study):
    rows = [
        {
            "model": a,
            "window": w,
            "steps": 40,
            "active": {"full": 40, "early": 32, "late": 8}[w],
            "changed": 0,
            "first": None,
            "outcome": "finished",
            "tape_sha256": "checked",
            "rescues": 0,
        }
        for a, w in study.GRID
    ]
    assert set(study.validate(rows).values()) == {"no-op"}
    with pytest.raises(ValueError, match="incomplete"):
        study.validate(rows[:-1])
    rows[-1].update(changed=1, first=31)
    with pytest.raises(ValueError, match="outside"):
        study.validate(rows)
    rows[-1].update(first=32, rescues=1)
    assert study.validate(rows)["exceed-late"] == "assisted"
    rows[-1].update(steps=10, active=0, changed=0, first=None)
    assert study.validate(rows)["exceed-late"] == "short"
