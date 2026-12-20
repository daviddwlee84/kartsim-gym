"""Charge only directly observed counter changes, including terminal decisions."""

from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def study(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import rescue_signal

    return rescue_signal


@pytest.fixture
def controls():
    ends = np.array([0, 1, 0], dtype=np.int8)
    base = ("physics", np.array([2, 1, 0], dtype=np.float32), ends)
    charged = ("physics", np.array([2, 0.25, 0], dtype=np.float32), ends)
    return base, charged, {"index": 1, "delta": 2, "reward": 1.0}


def test_multi_event_terminal_not_next_spawn(study, controls):
    base, charged, hit = controls
    summary = study.compare(base, base, charged, [hit])
    assert summary["rescues"] == 2 and summary["terminal_hits"] == 1
    assert summary["affected"] == 1 and summary["ends"] == 1
    assert study.compare(base, base, base, [])["rescues"] == 0


@pytest.mark.parametrize(
    "change", [{"delta": True}, {"delta": 0}, {"index": 3}, {"index": -1}, {"reward": 1.1}]
)
def test_invalid_counter_event(study, controls, change):
    base, charged, hit = controls
    with pytest.raises(ValueError, match="event"):
        study.compare(base, base, charged, [{**hit, **change}])


def test_reject_drift_duplicate_and_omission(study, controls):
    base, charged, hit = controls
    with pytest.raises(ValueError, match="mismatch"):
        study.compare(base, base, ("wrong", *charged[1:]), [hit])
    with pytest.raises(ValueError, match="event"):
        study.compare(base, base, charged, [hit, hit])
    with pytest.raises(ValueError, match="misaligned"):
        study.compare(base, base, charged, [])
    with pytest.raises(ValueError, match="misaligned"):
        study.compare(base, base, base, [hit])


def test_fixed_probe_commands(study):
    tape = study.tape(1)
    assert tape.shape == (study.STEPS, study.SLOTS)
    np.testing.assert_array_equal(tape, study.tape(1))
    assert (tape[:, :4] == 3).all() and set(np.unique(tape)) == {3, 4, 5}


def test_smoke_excludes_warmup_and_rejects_different_rollouts(study):
    torch = pytest.importorskip("torch")
    import rescue_smoke as smoke

    a = {k: torch.tensor([0.0]) for k in ("obs_count", "obs_mean", "obs_var", "actor.weight")}
    b = {**a, "actor.weight": torch.tensor([1.0])}
    warm = [{"index": smoke.WARMUP * smoke.SLOTS - 1, "delta": 1}]
    live = [{"index": smoke.WARMUP * smoke.SLOTS, "delta": 1}]
    assert not smoke.compare(a, b, [warm, warm])["pass"]
    assert smoke.compare(a, b, [live, live])["pass"]
    assert not smoke.compare(a, a, [live, live])["pass"]
    with pytest.raises(ValueError, match="different pre-update"):
        smoke.compare(a, b, [warm, live])
