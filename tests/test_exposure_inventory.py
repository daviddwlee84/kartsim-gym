"""Historical evidence is not independent authorization."""

import json
from pathlib import Path

import pytest


@pytest.fixture
def study(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import exposure_inventory

    return exposure_inventory


def fixture(study):
    origin = {
        "actor": study.ACTOR,
        "pin": study.KARTSIM_COMMIT,
        "parent": None,
        "seed": 143,
        "learner": study.DECISIONS,
        "warmup": 24000,
        "sources": dict.fromkeys(study.BASE, "hash"),
        "unverified": study.UNRESOLVED,
        "sealed_authorized": False,
    }
    history = {
        "train": list(study.BASE) + list(range(8)),
        "development": list(range(8, 13)),
        "first_visit": list(range(13, 24)),
        "overlap": [24],
        "blocked_scout": [25, 26, 27],
    }
    history = {k: list(map(str, v)) for k, v in history.items()}
    groups = {f"dev{i}": {"proxy": str(i % 51), "fold": i % 5 + 1} for i in range(59)}
    rows = [
        {"model": m, "track": t, "status": "evaluated"}
        for m in ["parent", "candidate"]
        for t in groups
    ]
    return origin, history, groups, rows


def test_exposure_is_not_training_or_authorization(study):
    data = study.inventory(*fixture(study))
    assert data["counts"] == {"prior_unique": 36, "training": 8, "development": 59, "union": 95}
    assert not data["sealed_authorized"] and data["independent_attestation"] is None
    assert all(
        not r["candidate_training"] for r in data["entries"] if r["candidate_panel_evaluation"]
    )


def test_no_self_certification_or_duplicate_rows(study):
    origin, h, g, r = fixture(study)
    for invalid in ({"sealed_authorized": True}, {"unverified": []}, {"parent": "unknown"}):
        with pytest.raises(ValueError, match="scratch"):
            study.inventory({**origin, **invalid}, h, g, r)
    with pytest.raises(ValueError, match="evaluation"):
        study.inventory(origin, h, g, [*r[:-1], r[0]])
    h["train"][-1] = "dev1"
    with pytest.raises(ValueError, match="scope"):
        study.inventory(origin, h, g, r)


def test_recorded_exposure(study):
    p = study.RUNS / "exposure-inventory-r45/summary.json"
    if not p.exists():
        pytest.skip("needs private development records")
    r = json.loads(p.read_bytes())
    study.checked(p.with_name("plan.json"), r["plan_sha256"])
    origin, h, g, rows, ledger = study.records()
    assert ledger == r["rows_sha256"]
    assert study.inventory(origin, h, g, rows) == {
        k: v for k, v in r.items() if k not in ("plan_sha256", "rows_sha256", "cpu_s")
    }
