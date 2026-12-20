"""Test the fixed training archive, paired counts and unchanged clean endpoint."""

from copy import deepcopy
from pathlib import Path

import pytest


@pytest.fixture
def study(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import pass_spacing

    return pass_spacing


def arm(close=True, lead=True, interrupted=False, contacts=0):
    return {
        "steps": 96,
        "close": close,
        "lead": lead,
        "contacts": contacts,
        "status": "interrupted" if interrupted else "scored",
        "first_interruption": {"step": 2} if interrupted else None,
        "clean_pass": close and lead and not interrupted and contacts == 0,
    }


def test_geometry_does_not_override_motion_or_contacts(study):
    rows = [
        {"visible": arm(close=False), "masked": arm()},
        {"visible": arm(interrupted=True), "masked": arm(contacts=2)},
        {"visible": arm(contacts=2), "masked": arm(lead=False)},
    ]
    result = study.compare([{"cut": None}, {"cut": 200}], rows)
    assert (result["starts"], result["no_setup"], result["pairs"]) == (2, 1, 3)
    assert result["held_lead"]["visible_only"] == 1
    assert result["crossing"]["masked_only"] == 1
    assert result["held_lead"]["interrupted_hits"] == {"visible": 1, "masked": 0}
    assert result["clean_pass"]["masked_only"] == 1
    assert result["clear_lead"]["both"] == 1
    assert result["clear_lead_without_crossing"]["visible_only"] == 1
    assert result["contact_ticks"] == {
        "visible": 2,
        "masked": 2,
        "visible_fewer": 1,
        "visible_more": 1,
        "equal": 1,
    }
    with pytest.raises(ValueError, match="inconsistent"):
        study.flags({**arm(contacts=1), "clean_pass": True})


@pytest.mark.parametrize("field", ["slot", "seed", "prefix_sha256", "contacts"])
def test_different_branch_or_pair_key_is_rejected(study, field):
    row = {"slot": 0, "seed": 161, "prefix_sha256": "a", "visible": arm(), "masked": arm()}
    original = {"controls": [], "rows": [row]}
    replay = deepcopy(original)
    modified = replay["rows"][0]
    if field == "contacts":
        modified["masked"][field] = 1
    else:
        modified[field] = "other"
    with pytest.raises(ValueError):
        study.check_replay(original, replay)


def test_one_slot_or_more_contact_cannot_pass(study):
    cases = [{"slot": i, "prefix_sha256": str(i)} for i in study.SLOTS]
    rows = [
        {**case, "seed": seed, "visible": arm(), "masked": arm(close=False)}
        for case in cases
        for seed in study.SEEDS
    ]
    assert study.summarize(cases, rows)["pass"]
    rows[-1]["visible"] = arm(contacts=1)
    assert not study.summarize(cases, rows)["pass"]
    for row in rows:
        if row["slot"] == 1:
            row["visible"] = arm(close=False)
    assert not study.summarize(cases, rows)["pass"]


def test_local_training_archives_if_present(study):
    if not all((folder / "summary.json").exists() for folder in (study.R22, study.R23)):
        pytest.skip("requires archived R22 and R23 training results")
    plan, histories, rows, gate = study.archive()
    assert (len(histories), len(rows)) == (64, 69)
    overall = study.compare(histories, rows)
    assert (overall["setups"], overall["no_setup"]) == (23, 41)
    for name in study.flags(rows[0]["visible"]):
        metric = overall[name]
        assert sum(metric[k] for k in ("both", "visible_only", "masked_only", "neither")) == 69
    for mode in study.MODES:
        assert overall["clean_pass"][mode] == sum(s[mode]["clean"] for s in gate["slots"])
        assert overall["clear_lead"][mode] == (
            overall["clean_pass"][mode] + overall["clear_lead_without_crossing"][mode]
        )
    if (study.OUT / "summary.json").exists():
        import json

        saved = json.loads((study.OUT / "summary.json").read_text())
        frozen = study.read(study.OUT / "plan.json", saved["plan_sha256"])
        assert frozen.items() >= plan.items()
        assert saved["original_gate"] == gate and saved["overall"] == overall
        assert sum(slot["pairs"] for slot in saved["by_slot"].values()) == 69
        assert sum(seed["pairs"] for seed in saved["by_seed"].values()) == 69
