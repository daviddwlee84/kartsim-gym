"""An inventory worksheet cannot certify freshness or authorize a sealed run."""

import json
from pathlib import Path

import pytest


@pytest.fixture
def study(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import exposure_worksheet

    return exposure_worksheet


def sample(study):
    return {
        "entries": [{"direction": "a"}, {"direction": "b"}],
        "counts": {"union": 2},
        "unresolved": list(study.QUESTIONS),
        "independent_attestation": None,
        "sealed_authorized": False,
        "rows_sha256": "example",
    }


def test_blank_review_only(study, tmp_path):
    report = sample(study)
    packet = study.worksheet(report, report, {"rows": "example"})
    assert len(packet["checks"]) == 4 and all(
        c["status"] == "unresolved" and c["evidence"] is None for c in packet["checks"]
    )
    path = tmp_path / "worksheet.json"
    path.write_text(json.dumps(packet))
    study.verify(path, packet)
    path.write_text(json.dumps({**packet, "sealed_authorized": True}))
    with pytest.raises(ValueError, match="unsigned"):
        study.verify(path, packet)
    for k, v in [("sealed_authorized", True), ("independent_attestation", "claimed")]:
        with pytest.raises(ValueError, match="unsigned"):
            study.worksheet({**report, k: v}, report, {"rows": "example"})


def test_missing_duplicate_and_wrong_digest(study):
    report = sample(study)
    with pytest.raises(ValueError, match="ledger"):
        study.worksheet(report, report, {"rows": "other"})
    with pytest.raises(ValueError, match="drift"):
        study.worksheet({**report, "unresolved": []}, report, {"rows": "example"})
    report["entries"][1]["direction"] = "a"
    with pytest.raises(ValueError, match="duplicate"):
        study.worksheet(report, report, {"rows": "example"})


def test_source(study):
    if not (study.R45 / "summary.json").is_file():
        pytest.skip("requires historical inventory")
    result = study.build()
    assert result["counts"] == {"prior_unique": 36, "development": 59, "training": 8, "union": 95}
    assert result["independent_attestation"] is None and result["sealed_authorized"] is False


def test_archive(study):
    root = study.RUNS / "exposure-worksheet-r90"
    if not (root / "summary.json").is_file():
        pytest.skip("requires R90 worksheet")
    report = json.loads((root / "summary.json").read_bytes())
    packet = study.read(root / "worksheet.json", report["worksheet_sha256"])
    assert packet == study.build() and report["inventory_sha256"] == study.REPORT
    assert report["sealed_authorized"] is False and report["independent_attestation"] is None
    assert all(c["review_date"] is None and c["evidence"] is None for c in packet["checks"])
