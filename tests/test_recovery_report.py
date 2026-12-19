"""Cross-check shared histories before pooling recovery tests."""

from copy import deepcopy
from pathlib import Path

import pytest


@pytest.fixture
def report(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import recovery_report

    return recovery_report


def test_both_arms_can_share_the_wrong_queue(report):
    original = {
        "donor": {"steps": 900, "snapshots": {"800": {"trace": "equal"}}},
        "tape": [[0, 1, 0, 0, 0]] * 900,
    }
    branch = {
        "steps": 900,
        "snapshots": {
            "800": {"trace": "equal"},
            "808": {"fifo": [[i, [1, 1, 0, 0, 0]] for i in (806, 807)]},
        },
    }
    row = {
        "donor": original["donor"],
        "side": "left",
        "status": "changed",
        "changed": 8,
        "live": branch,
        "fixed": deepcopy(branch),
    }
    report.check_row(row, original, 800)
    row["fixed"]["snapshots"]["800"]["trace"] = "different"
    with pytest.raises(ValueError, match="prefix"):
        report.check_row(row, original, 800)
    row["fixed"] = deepcopy(branch)
    for arm in ("fixed", "live"):
        row[arm]["snapshots"]["808"]["fifo"][0][1][0] = 2
    with pytest.raises(ValueError, match="pending"):
        report.check_row(row, original, 800)


def test_duplicate_timing_rejected_before_counts(report, tmp_path):
    import json

    from kartsim_gym.manifest import file_sha256

    path = tmp_path / "plan.json"
    path.write_text(json.dumps({"offset": 240}))
    (tmp_path / "summary.json").write_text(json.dumps({"plan_sha256": file_sha256(path)}))
    with pytest.raises(ValueError, match="timing plan"):
        report.check(tmp_path, 400)


def test_mismatched_donor_does_not_create_report(report, monkeypatch, tmp_path):
    def check(folder, offset):
        return [], {"gate": "pass"}, {"trajectory": offset}, {}

    monkeypatch.setattr(report, "check", check)
    with pytest.raises(ValueError, match="donors"):
        report.run((tmp_path,) * 3, tmp_path / "out")
    assert not (tmp_path / "out").exists()
