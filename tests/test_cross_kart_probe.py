"""Offline checks for paired timing and replay boundaries; no torch or simulator."""

from contextlib import nullcontext
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest


@pytest.fixture
def probe(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1]))
    from scripts import cross_kart_probe

    return cross_kart_probe


def test_compare_common_prefix_and_strict_gap(probe):
    step = probe.Step
    ref = probe.Trace([step(1, 1, 2), step(1, 3, 4), step(2, 5, 6)], "finished", 0.08, b"")
    run = probe.Trace([step(1, 0, 1), step(3, 1.9, -2)], "noProgress", None, b"")
    result = probe.compare(ref, run)
    assert result["common_decisions"] == 2
    assert result["first_action_difference"] == {"decision": 2, "start_s": 0.032}
    gap = result["first_progress_gap_gt_1m"]
    assert gap["decision"] == 2 and gap["end_s"] == 0.064
    assert gap["trial_minus_reference_m"] == pytest.approx(-1.1)
    assert gap["trial_forward_kmh"] == -2
    assert ref.summary()["finish_s"] == 0.08 != ref.summary()["elapsed_s"]
    assert run.summary()["finish_progress_m"] is None


@pytest.mark.parametrize("finished", [False, True])
def test_fixed_tape_stops_without_padding(probe, monkeypatch, finished):
    obs = np.zeros(82, dtype=np.float32)
    obs[probe.FORWARD] = -0.5
    env = Mock()
    env.reset.return_value = (obs, {})
    info = {"progress": 5, "finished": finished, "outcome": "finished", "race_time": 0.016}
    env.step.return_value = (obs, 0, finished, False, info)
    monkeypatch.setattr(probe, "KartSimEnv", lambda *a, **kw: nullcontext(env))
    trace = probe.race(Mock(), 83, [probe.Step(7, 0, 0)])
    env.step.assert_called_once_with(7)
    assert trace.outcome == ("finished" if finished else "tape_exhausted")
    assert trace.finish_s == (0.016 if finished else None)
    assert trace.summary()["min_forward_kmh"] == -108
