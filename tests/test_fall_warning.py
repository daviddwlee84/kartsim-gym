from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def probe(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import fall_warning

    return fall_warning


def test_warning_is_on_a_forward_drop_only(probe):
    obs = np.zeros(82)
    obs[probe.SPEED] = 1
    obs[probe.DISTANCE] = 45 / 80
    assert not probe.signal(obs)
    obs[probe.DROP] = 1
    assert probe.signal(obs)
    obs[probe.DISTANCE] = 46 / 80
    assert not probe.signal(obs)
    obs[probe.DISTANCE] = 0
    assert not probe.signal(obs)
    obs[probe.DISTANCE] = 1 / 80
    obs[probe.SPEED] = -1
    assert not probe.signal(obs)


@pytest.mark.parametrize(
    ("offset", "expected"),
    [
        (1, "late"),
        (31, "late"),
        (32, "middle"),
        (63, "middle"),
        (64, "early"),
        (96, "early"),
        (97, None),
    ],
)
def test_partition_pre_action_flags(probe, offset, expected):
    flags = [False] * 100
    flags[-offset] = True
    found = [k for k, v in probe.windows(flags).items() if v]
    assert found == ([expected] if expected else [])


def test_missing_history_is_not_a_negative(probe):
    assert probe.windows([False] * 63) == {"early": None, "middle": False, "late": False}
    assert all(x is None for x in probe.windows([True] * 30).values())


def test_early_gate_is_not_pooled(probe):
    from fall_report import contrast

    def sample(outcome, early):
        return {
            "outcome": outcome,
            "steps": 128,
            "warned": int(bool(early)),
            "first": 40 if early else None,
            "windows": {"early": early, "middle": False, "late": False},
        }

    good = [sample("fell", True), sample("finished", False)]
    tie = [sample("fell", False), sample("stuck", False)]
    assert contrast(good + tie)["pass"]
    assert not contrast(tie)["pass"]
    assert not contrast([*good, sample("fell", None)])["pass"]
    assert not contrast([])["pass"]


def test_unverified_panel_does_not_publish(probe, tmp_path):
    from fall_report import run

    (tmp_path / "summary.json").write_text('{"seed":151}')
    with pytest.raises(ValueError, match="modified"):
        run((tmp_path,) * 3, tmp_path / "out")
    assert not (tmp_path / "out").exists()
