"""Test the final-round steering comparison without a workspace or trained models."""

import json
from hashlib import sha256
from pathlib import Path

import pytest


@pytest.fixture
def panel(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1]))
    from scripts import replica_panel

    return replica_panel


def trial(start, side, *, progress=150, gain=100, changed=4, outcome="noProgress"):
    return {
        "start": start,
        "direction": side,
        "prefix_matched": True,
        "forced": 8,
        "changed": changed,
        "no_op": not changed,
        "status": "complete",
        "outcome": outcome,
        "decisions": 400,
        "progress_m": progress,
        "clean_recovery": {"success": True},
        "peak_gain_12s_m": gain,
        "success": gain >= 100 or outcome == "finished",
    }


def report(panel):
    return {
        "schema": "camera-steering-panel-v1",
        "seed": 999,
        "track": "village_R01",
        "pin": panel.KARTSIM_COMMIT,
        "clean": {"outcome": "noProgress", "decisions": 400, "progress_m": 150},
        "trials": [trial(*key) for key in panel.WINDOWS],
    }


def primary():
    return {
        "none": {
            "outcome": "noProgress",
            "decisions": 400,
            "progress_m": 150,
            "changed": 0,
            "forced": 0,
        },
        "left": trial(100, "left"),
        "right": trial(100, "right"),
    }


def test_common_denominators_and_new_windows(panel):
    pairs: list[dict] = [
        {"start": i, "teacher_only": trial(i, "left"), "dagger": trial(i, "left")}
        for i in (32, 64, 100, 160, 240)
    ]
    pairs[0]["dagger"] = trial(32, "left", gain=99, progress=90)
    pairs[1]["teacher_only"] = trial(64, "left", changed=0)
    pairs[2]["dagger"] = trial(100, "left", outcome="finished", progress=4000, gain=1)
    pairs[3]["teacher_only"] = {"status": "partial", "no_op": True}
    pairs[4]["dagger"] = {"status": "unreachable"}
    result = panel.aggregate(pairs)
    assert result["teacher_only"]["excluded"] == {"no_op": 1, "partial": 1, "unreachable": 0}
    assert result["dagger"]["excluded"]["unreachable"] == 1
    assert result["teacher_only"]["n"] == 3
    assert result["dagger"]["n"] == 4
    assert result["common"]["dagger"] == {
        "n": 2,
        "local_success": 1,
        "finishes": 1,
        "median_terminal_m": 2045,
        "changed": 8,
        "terminal_wins": 1,
        "sole_success": 0,
    }
    new = result["common_excluding_100"]
    assert new["teacher_only"]["sole_success"] == new["dagger"]["n"] == 1
    assert new["dagger"]["local_success"] == new["dagger"]["finishes"] == 0
    assert result["posthoc_both_clean_excluding_100"] == new
    pairs[0]["teacher_only"]["clean_recovery"]["success"] = False
    filtered = panel.aggregate(pairs)
    assert filtered["posthoc_both_clean_excluding_100"]["dagger"]["n"] == 0
    assert filtered["common_excluding_100"] == new
    assert panel.aggregate([])["common"]["dagger"]["median_terminal_m"] is None


@pytest.mark.parametrize("error", ["grid", "primary mismatch", "prefix mismatch", "changed count"])
def test_invalid_panel(panel, error):
    data = report(panel)
    rows = data["trials"]
    if error == "grid":
        rows[0] = rows[1]
    elif error == "primary mismatch":
        rows[4]["changed"] = 7
    elif error == "prefix mismatch":
        rows[0]["prefix_matched"] = False
    else:
        rows[0]["no_op"] = True
    with pytest.raises(ValueError, match=error):
        panel.index_trials(data, primary())


def test_short_clean_and_partial(panel):
    data, races = report(panel), primary()
    data["clean"]["decisions"] = races["none"]["decisions"] = 245
    data["trials"][0].update(status="partial", forced=4, decisions=36)
    for row in data["trials"][-2:]:
        row.update(status="unreachable")
    rows = panel.index_trials(data, races)
    assert panel.category(rows[32, "left"]) == "partial"
    assert panel.category(rows[240, "right"]) == "unreachable"


def test_pair_by_window_and_check_hash(panel, monkeypatch, tmp_path):
    final = {arm: {"races": primary()} for arm in panel.ARMS}
    audit = {
        "studies": [{"seed": 101, "rounds": [final]}],
        "settings": {"pin": panel.KARTSIM_COMMIT, "track": "village_R01"},
        "final": {},
    }
    monkeypatch.setattr(panel, "summarize", lambda paths: audit)
    (tmp_path / "summary.json").write_text('{"seed": 101}')
    for arm in panel.ARMS:
        data = report(panel)
        data["checkpoint_sha256"] = sha256(arm.encode()).hexdigest()
        (tmp_path / f"{arm}-3.pt").write_bytes(arm.encode())
        data["trials"][0] = trial(32, "left", changed=0)
        if arm == "dagger":
            data["trials"].reverse()
        (tmp_path / f"{arm}.json").write_text(json.dumps(data))
    result = panel.analyze([(tmp_path, tmp_path)])
    assert result["pooled"]["common"]["dagger"]["n"] == 9
    assert result["pooled"]["common_excluding_100"]["teacher_only"]["n"] == 7
    (tmp_path / "dagger-3.pt").write_bytes(b"other")
    with pytest.raises(ValueError, match="SHA256"):
        panel.analyze([(tmp_path, tmp_path)])
