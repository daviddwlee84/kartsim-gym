"""Check progress bins and leave-one-student-out sampling."""

from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def study(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import suffix_coverage

    return suffix_coverage


def test_progress_edges_and_empty_bands(study):
    counts = study.histogram([-1, 0, 499.9, 500, 4999, 5000])
    assert counts == [1, 2, 1, *([0] * 7), 1, 1]
    for values in ([], [[0]], [np.nan], [np.inf]):
        with pytest.raises(ValueError, match="progress"):
            study.histogram(values)


def test_recount_keeps_equal_donor_draws_and_excludes_self(study):
    a, b, c = study.recovery.STUDENTS
    progress = {
        study.DONOR: np.array([0.0, 501.0]),
        a: np.array([1001.0]),
        b: np.array([1501.0]),
        c: np.array([2001.0, 2002.0, 2003.0]),
    }
    q = study.torch.zeros((study.training.UPDATES, len(study.SOURCES), study.PER_ROAD))
    q[:, -1, 20:] = 0.75
    result = study.recount(a, progress, q)
    assert result["donors"] == [b, c]
    assert result["ordinary"][1:3] == [5120, 5120]
    assert result["available"][3:6] == [0, 1, 3]
    assert result["suffix"][3:6] == [0, 5120, 5120]
    assert sum(result["suffix"]) == sum(result["ordinary"]) == 10240
    with pytest.raises(ValueError, match="draws"):
        study.recount(a, progress, q[:1])
    q[0, -1, 0] = 1
    with pytest.raises(ValueError, match="quantiles"):
        study.recount(a, progress, q)


def test_replay_uses_pre_action_progress_and_excludes_prefix(study, monkeypatch):
    states = np.zeros((4, 82), dtype=np.float32)
    packets = [(a, states[i], float(i * 10)) for i, a in enumerate(("start", 0, 1, 2))]
    row = {
        "model": "quarter-281",
        "track": study.TARGET,
        "outcome": "finished",
        "decisions": 3,
        "seconds": 0.096,
        "progress_m": 30.0,
        "rescues": 0,
        "cut": 1,
        "prefix": study.recovery.prefix(packets, 1),
    }
    monkeypatch.setattr(study, "control", lambda *args, **kwargs: (row.copy(), packets))
    x = study.torch.from_numpy(states[1:3].copy())
    assert study.replay_progress(None, row, [0, 1, 2], x).tolist() == [10.0, 20.0]
    x[0, 0] = 1
    with pytest.raises(ValueError, match="state mismatch"):
        study.replay_progress(None, row, [0, 1, 2], x)
    with pytest.raises(ValueError, match="prefix mismatch"):
        study.replay_progress(None, {**row, "prefix": "bad"}, [0, 1, 2], x)
