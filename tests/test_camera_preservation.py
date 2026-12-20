"""Synthetic checks for the offline R26 audit; no private archive required."""

import json
from dataclasses import asdict
from hashlib import sha256
from importlib import import_module
from pathlib import Path

import pytest

from kartsim_gym import EnvConfig, actions


@pytest.fixture
def study(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    return import_module("camera_preservation")


def test_prefix_not_agreement_count_and_multiselect_chord(study):
    a = [actions.FORWARD] * 217
    b = a.copy()
    b[216] = 0
    exact = study.compare(a, b)
    assert exact["shared_prefix"] == 216 and exact["first"] is None
    b[0], b[215] = 95, 4
    result = study.compare(a, b)
    assert result["shared_prefix"] == 0
    assert result["first"] == {
        "decision": 0,
        "ids": [3, 95],
        "heads": {
            "steer": [0, 3],
            "accel": [1, 2],
            "drift": [0, 1],
            "booster": [0, 1],
            "exceed": [0, 1],
        },
    }
    assert result["clock_mismatches"] == 2
    assert list(result["clock_head_mismatches"].values()) == [2, 1, 1, 1, 1]
    b[0] = 3
    assert study.compare(a, b)["shared_prefix"] == 215
    with pytest.raises(ValueError, match="incomplete"):
        study.compare(a[:215], b)


def test_bind_summary_before_plan_and_reject_reuse(study, tmp_path, monkeypatch):
    folder = tmp_path / "camera-retention"
    folder.mkdir()
    summary = folder / "summary.json"
    summary.write_bytes(b"not JSON")
    with pytest.raises(ValueError, match="digest mismatch: summary"):
        study.archive(folder, study.RETENTION, 216)
    raw = json.dumps({"plan_sha256": "wrong"}).encode()
    summary.write_bytes(raw)
    (folder / "plan.json").write_bytes(b"not JSON")
    with pytest.raises(ValueError, match="digest mismatch: plan"):
        study.archive(folder, sha256(raw).hexdigest(), 216)
    monkeypatch.setattr(study, "ROOT", tmp_path)
    with pytest.raises(ValueError, match="directory"):
        study.run(folder)
    out = tmp_path / "runs/camera-preservation"
    out.mkdir(parents=True)
    with pytest.raises(FileExistsError):
        study.run(out)


def test_tape_file_and_action_digests_and_domain(study, tmp_path):
    ids = [3] * 224
    data = {
        "format": "kartsim-gym-actions-v1",
        "track": "village_R01",
        "config": asdict(EnvConfig()),
        "repeat": 2,
        "actions": ids,
        "outcome": "stuck",
        "seconds": None,
    }
    path = tmp_path / "a.json"
    row = {"tape": path.name, "decisions": 224, "outcome": "stuck", "seconds": None}

    def save():
        raw = json.dumps(data).encode()
        path.write_bytes(raw)
        row["tape_sha256"] = sha256(raw).hexdigest()
        row["actions_sha256"] = sha256(bytes(ids)).hexdigest()

    save()
    assert study.tape(tmp_path, "a", row) == ids
    for key, bad in (("tape_sha256", "bad"), ("actions_sha256", "bad"), ("decisions", 223)):
        with pytest.raises(ValueError):
            study.tape(tmp_path, "a", {**row, key: bad})
    for invalid in (96, True):
        ids[-1] = invalid
        save()
        with pytest.raises(ValueError, match="invalid action"):
            study.tape(tmp_path, "a", row)


def test_no_op_requires_full_match(study):
    clean = [4] * 225
    baseline = dict.fromkeys(study.MATCH, "same")
    row = dict(
        baseline, proposed_steering=[1] * 8, forced=8, changed=0, no_op=True, effective=False
    )
    assert study.intervention(clean, clean, baseline, row, "left")["no_op"]
    for key in ("frames_sha256", "progress_m", "actions_sha256"):
        with pytest.raises(ValueError, match="no-op"):
            study.intervention(clean, clean, baseline, {**row, key: "different"}, "left")
    with pytest.raises(ValueError, match="no-op"):
        study.intervention(clean, clean[:-1], baseline, row, "left")
    with pytest.raises(ValueError, match="flags"):
        study.intervention(clean, clean, baseline, dict(row, changed=1), "left")


def test_live_proposals_only_match_clean_through_first_override(study):
    clean = [4] * 217 + [5] * 7
    ids = [4] * 218 + [1] * 6
    proposals = [1, 2] + [0] * 6
    row = {
        "proposed_steering": proposals,
        "forced": 8,
        "changed": 7,
        "no_op": False,
        "effective": True,
    }
    result = study.intervention(clean, ids, {}, row, "left")
    assert result["first_change"] == 217
    for i, value, error in ((215, 5, "prefix"), (217, 1, "proposal"), (223, 5, "steering")):
        bad = ids.copy()
        bad[i] = value
        with pytest.raises(ValueError, match=error):
            study.intervention(clean, bad, {}, row, "left")
    proposals[1] = 0
    with pytest.raises(ValueError, match="proposal"):
        study.intervention(clean, ids, {}, row, "left")
