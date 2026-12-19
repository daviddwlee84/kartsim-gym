"""The matched-opportunity gate must hold per rival, not just in aggregate."""

from copy import deepcopy
from itertools import product
from pathlib import Path

import pytest


@pytest.fixture
def panel(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import challenge_report as report

    races = []
    for seed, rival, slot, arm in product(
        report.SEEDS, report.RIVALS, (0, 1), ("blind", "visible", "masked")
    ):
        behavior = {
            "following": 0,
            "behind": 0,
            "pass": {"clean_success": 0, "clean": 1},
            "retain": {"clean_success": 0, "clean": 0},
        }
        races.append(
            {
                "seed": seed,
                "rival": rival,
                "slot": slot,
                "arm": arm,
                "ms": {"driver": 1, "rival": 2},
                "winner": "driver",
                "contacts": 3,
                "draft_bursts": 0,
                "behavior": behavior,
            }
        )
    setups = [
        {"rival": r, "slot": i, "included": [22] if i == 0 else [], "omitted": 0}
        for r, i in product(report.RIVALS, (0, 1))
    ]
    forks = {
        "setups": setups,
        "rows": [
            {
                "seed": s,
                "rival": r,
                "slot": 0,
                "start": 22,
                "arms": {
                    m: {"clean_pass": False, "status": "scored", "contacts": 0}
                    for m in report.MODES
                },
            }
            for s, r in product(report.SEEDS, report.RIVALS)
        ],
    }
    better = deepcopy(forks)
    for row in better["rows"]:
        row["arms"]["visible"]["clean_pass"] = True
    return report, races, forks, better


def test_each_rival_has_to_gain(panel):
    report, races, old, new = panel
    assert report.compare(races, races, old, new)["promotion"]
    for r in new["rows"]:
        if r["rival"] == report.RIVALS[0]:
            r["arms"]["visible"]["clean_pass"] = False
    assert not report.compare(races, races, old, new)["promotion"]


@pytest.mark.parametrize("field", ["contacts", "driver", "rival"])
def test_more_passes_cannot_hide_cost(panel, field):
    report, races, old, new = panel
    changed = deepcopy(races)
    row = next(x for x in changed if x["arm"] == "visible")
    if field == "contacts":
        row["contacts"] += 1
    else:
        row["ms"][field] = None
    assert not report.compare(races, changed, old, new)["promotion"]


def test_duplicate_or_moved_prefix_fails(panel):
    report, races, old, new = panel
    new["rows"].append(new["rows"][0])
    with pytest.raises(ValueError, match="duplicate"):
        report.compare(races, races, old, new)
    new["rows"].pop()
    new["setups"][0]["included"] = [23]
    with pytest.raises(ValueError, match="different"):
        report.compare(races, races, old, new)
