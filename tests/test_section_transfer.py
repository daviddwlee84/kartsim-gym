from pathlib import Path
from types import SimpleNamespace

import numpy as np


def test_retired_slot_cannot_win_after_autoreset(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    from section_transfer import measure

    obs = np.zeros((2, 82), np.float32)

    def step(done, outcome, progress):
        return SimpleNamespace(
            obs=obs, done=np.array(done), outcome=outcome, progress=np.array(progress)
        )

    stream = iter([step([1, 0], [3, 0], [1, 120]), step([1, 1], [1, 4], [420, 98])])
    result = measure(
        SimpleNamespace(reset=lambda: obs, step=lambda _: next(stream)),
        lambda _: np.zeros((2, 5), int),
    )
    assert result["clear"] == 1 and result["finished"] == 0
    assert result["peak"] == [1, 120]


def test_unconfirmed_siblings_of_exposed_are_excluded(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    from unlisted_roads import remaining

    rows = [
        {"id": "a", "proxy": "a", "reason": "eligible"},
        {"id": "a_rvs", "proxy": "a", "reason": "unconfirmed"},
        {"id": "b", "proxy": "b", "reason": "unconfirmed"},
        {"id": "c", "proxy": "c", "reason": "relative"},
    ]
    assert remaining(rows) == ["b"]
