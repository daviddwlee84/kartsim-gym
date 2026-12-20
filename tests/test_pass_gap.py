"""Audit the offline pass-gap join without private runs or a simulator."""

from pathlib import Path

import pytest


@pytest.fixture
def study(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import pass_gap

    return pass_gap


def geometry(right=8, closing=0.125):
    projected = -5.125 + 81 * closing
    return {
        "gap_m": -5.125,
        "closing_m_per_step": closing,
        "right_m": right,
        "projected_gap_m": projected,
        "eligible": projected >= 5 and abs(right) <= 8,
    }


def test_prediction_uses_step_81_and_both_inclusive_bounds(study):
    assert study.prediction(geometry(-8))["eligible"]
    assert study.prediction(geometry(8))["eligible"]
    assert not study.prediction(geometry(-8.001))["eligible"]
    assert not study.prediction(geometry(closing=0.124))["eligible"]
    for change in ({"eligible": False}, {"projected_gap_m": 6}):
        with pytest.raises(ValueError, match="projection"):
            study.prediction({**geometry(), **change})


def arm(reason):
    interrupted = reason == "interrupted"
    return {
        "status": "interrupted" if interrupted else "scored",
        "steps": 96,
        "clean_pass": reason == "clean",
        "contacts": 2 if reason in ("interrupted", "contact") else 0,
        "reason": reason,
        "first_interruption": {"step": 96} if interrupted else None,
        "close": reason != "no_crossing",
        "lead": reason not in ("no_crossing", "no_lead"),
    }


def score(a):
    return {k: a[k] for k in ("steps", "status", "clean_pass", "contacts")}


@pytest.fixture
def panel():
    key = {"prefix_sha256": "one", "slot": 1}
    cases = [{**key, "geometry": geometry(closing=0.1)}]
    base = arm("contact")
    rows, original = [], []
    for seed, miss in [(161, "no_crossing"), (162, "no_crossing"), (163, "no_lead")]:
        pair = {**key, "seed": seed}
        v, m = arm("clean" if seed == 163 else "interrupted"), arm(miss)
        rows.append({**pair, "visible": v, "masked": m})
        original.append({**pair, "visible": score(v), "masked": score(m)})
    return (
        cases,
        {"controls": [{**key, **score(base)}], "rows": original},
        {"controls": [{**key, **base}], "rows": rows},
    )


def test_preserve_pairs_and_contacts_without_tripling_history_count(study, panel):
    histories = study.join(*panel)
    assert histories[0]["pairs"] == panel[2]["rows"]
    assert not histories[0]["prediction"]["eligible"]
    result = study.breakdown(histories)
    assert result["histories"] == result["any_adapter_clean_histories"] == 1
    assert result["pairs"] == 3
    assert result["base"]["windows"]["contact"] == 1
    assert result["visible"]["windows"]["interrupted"] == 2
    assert result["visible"]["contact_ticks"] == 4
    assert result["masked"]["histories"]["no_crossing"] == 1
    assert result["visible_masked"] == {
        "interrupted/no_crossing": {"pairs": 2, "histories": 1},
        "clean/no_lead": {"pairs": 1, "histories": 1},
    }


@pytest.mark.parametrize("key,value", [("slot", 0), ("seed", 162), ("prefix_sha256", "other")])
def test_reject_wrong_or_missing_pair(study, panel, key, value):
    rows = panel[2]["rows"]
    rows[0][key] = value
    with pytest.raises(ValueError, match="grid"):
        study.join(*panel)
    rows.pop(0)
    with pytest.raises(ValueError, match="grid"):
        study.join(*panel)


def test_reject_changed_control_score_or_diagnosis(study, panel):
    _, original, replay = panel
    base = replay["controls"][0]
    base["slot"] = 0
    with pytest.raises(ValueError, match="control"):
        study.join(*panel)
    base["slot"] = 1
    replay["rows"][0]["visible"]["reason"] = "contact"
    with pytest.raises(ValueError, match="diagnosis"):
        study.join(*panel)
    original["rows"][0]["visible"]["contacts"] = 0
    with pytest.raises(ValueError, match="score"):
        study.join(*panel)


def test_reject_unpinned_interruptions_before_writing(study, panel, tmp_path, monkeypatch):
    monkeypatch.setattr(study, "training_panel", lambda _: panel[:2])
    monkeypatch.setattr(study, "R23", tmp_path)
    (tmp_path / "summary.json").write_text("{}")
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        study.run(tmp_path / "out")
    assert not (tmp_path / "out").exists()
