"""Exercise the R24 inventory and unconditional paired endpoints without a simulator."""

from itertools import product
from pathlib import Path

import pytest


@pytest.fixture
def study(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import pass_milestones

    return pass_milestones


def grid(study):
    return [{"slot": s, "delay": d, "cut": None} for s, d in product(study.SLOTS, study.DELAYS)]


def test_fresh_complete_signed_grid_keeps_no_opportunities(study):
    histories = grid(study)
    assert len(histories) == 32
    assert set(study.DELAYS) == set(range(-22, 23, 2)) - set(study.HOLDS) - set(study.R22_DELAYS)
    result = study.results(histories, [], [])
    assert result["overall"]["no_setup"] == 32
    assert result["overall"]["pairs"] == 0
    assert not result["measured"] and not any(result["visible_advantage"].values())
    with pytest.raises(ValueError, match="incomplete start"):
        study.validate(histories[1:])
    histories[0].update(cut=36, prefix_sha256="a")
    with pytest.raises(ValueError, match="invalid"):
        study.validate(histories)
    histories[0]["cut"] = 37
    histories[1].update(cut=37, prefix_sha256="a")
    with pytest.raises(ValueError, match="duplicated"):
        study.validate(histories)


def arm(close=False, lead=False, interrupted=False, contacts=0):
    return {
        "steps": 96,
        "status": "interrupted" if interrupted else "scored",
        "contacts": contacts,
        "clean_pass": close and lead and not interrupted and not contacts,
        "close": close,
        "lead": lead,
    }


def test_interrupted_hits_and_lead_without_crossing_are_not_clean(study):
    histories = grid(study)
    controls, rows = [], []
    for slot in study.SLOTS:
        key = {"slot": slot, "prefix_sha256": str(slot)}
        histories[slot * len(study.DELAYS)].update(**key, cut=40)
        controls.append({**key, **arm()})
        rows.extend(
            [
                {**key, "seed": 161, "visible": arm(True, True, True), "masked": arm(lead=True)},
                {**key, "seed": 162, "visible": arm(True, True), "masked": arm(True, True)},
                {**key, "seed": 163, "visible": arm(), "masked": arm(lead=bool(slot))},
            ]
        )
    result = study.results(histories, controls, rows)
    group = result["overall"]
    assert result["measured"] and group["no_setup"] == 30 and group["pairs"] == 6
    assert group["crossing"] == {
        "visible": 4,
        "masked": 2,
        "both": 2,
        "visible_only": 2,
        "masked_only": 0,
        "neither": 2,
        "interrupted_hits": {"visible": 2, "masked": 0},
    }
    assert group["held_lead"]["both"] == 4 and group["held_lead"]["masked_only"] == 1
    assert group["clean"]["both"] == 2 and group["clean"]["neither"] == 4
    assert result["visible_advantage"] == {"crossing": True, "held_lead": False}
    assert not result["original_clean"]["pass"]
    rows[0]["visible"] = arm()
    assert not study.results(histories, controls, rows)["visible_advantage"]["crossing"]
    with pytest.raises(ValueError, match="base controls"):
        study.results(histories, controls[:-1], rows)
    with pytest.raises(ValueError, match="prefix grid"):
        study.results(histories, controls, rows[:-1])
    rows[-1]["visible"]["steps"] = 95
    with pytest.raises(ValueError, match="incomplete branch"):
        study.results(histories, controls, rows)
