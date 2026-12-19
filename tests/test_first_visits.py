"""Selection must not depend on result order, score or reserved roads."""

from collections import Counter
from pathlib import Path

import pytest


@pytest.fixture
def visits(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import first_visits

    return first_visits


def candidates():
    return [
        {
            "track": f"demo_R{i:02d}",
            "difficulty": 2 + i % 4,
            "trainable": True,
            "gameType": "speed",
            "laps": 2,
            "blockers": [],
        }
        for i in range(20)
    ]


def test_stable_panel(visits):
    rows = candidates()
    ids = {r["track"] for r in rows}
    history = ("demo_R01", "demo_R02_rvs")
    plan = visits.choose(rows, ids, history)
    assert Counter(level for _, level in plan) == {2: 3, 3: 3, 4: 3, 5: 3}
    assert not {"demo_R01", "demo_R02"} & {t for t, _ in plan}
    extended = [*rows, {**rows[0], "track": "other_R07"}, {**rows[0], "track": "demo_R01_rvs"}]
    assert visits.choose(extended[::-1], ids | {"demo_R01_rvs"}, history) == plan


def test_ineligible_does_not_fill_quota(visits):
    rows = candidates()[:12]
    rows[-1]["trainable"] = False
    with pytest.raises(ValueError, match="insufficient"):
        visits.choose(rows, {r["track"] for r in rows}, ())


def test_bad_parent_fails_without_running_policy(visits, tmp_path):
    with pytest.raises(ValueError, match="parent"):
        visits.register(tmp_path / "missing.pt", (), "known", ())
