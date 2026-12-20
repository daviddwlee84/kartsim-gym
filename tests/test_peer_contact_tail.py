"""Check paired transfer accounting and whole-prefix sensitivity without simulation."""

import json
from collections import Counter
from pathlib import Path

import pytest


@pytest.fixture
def study(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import peer_contact_tail

    return peer_contact_tail


def arm(ticks=0, interrupted=False, clean=False):
    return {
        "steps": 96,
        "contacts": ticks,
        "status": "interrupted" if interrupted else "scored",
        "clean_pass": clean,
    }


def test_shared_metrics_match_instrumented_scoring_without_imputing_lead(study):
    import pass_spacing

    rows = [
        {"visible": arm(2, True), "masked": arm(15)},
        {"visible": arm(1), "masked": arm(clean=True)},
        {"visible": arm(clean=True), "masked": arm(interrupted=True)},
    ]
    result = study.compare(rows)
    assert result["held_lead"] == "unmeasured"
    assert result["any_contact_rate"] == {"visible": 2 / 3, "masked": 1 / 3}
    assert result["contact_ticks"]["visible"] == 3
    assert result["contact_ticks"]["masked"] == 15
    for row in rows:
        for a in row.values():
            first = 2 if a["status"] == "interrupted" else None
            a.update(close=True, lead=True, first_interruption=first)
    reference = pass_spacing.compare([], rows)
    assert result["contact_ticks"] == reference["contact_ticks"]
    for key in ("contact", "interrupted", "clean_pass"):
        assert reference[key].items() >= result[key].items()


def test_shared_prefix_removed_together_and_one_failing_cell_vetoes(study):
    rows = [
        {
            "rival": rival,
            "slot": slot,
            "prefix_sha256": str(slot),
            "seed": seed,
            "visible": arm(clean=True),
            "masked": arm(),
        }
        for rival in study.RIVALS
        for slot in study.SLOTS
        for seed in (161, 162, 163)
    ]
    assert study.panel(rows)["pass"]
    rows[-1]["visible"] = arm(1)
    result = study.analyze(rows)
    assert not result["primary"]["pass"]
    assert sum(c["pass"] for c in result["primary"]["cells"]) == 5
    assert result["primary"]["overall"]["pairs"] == 18
    assert result["distinct_prefixes"] == 2
    for fold in result["leave_one_out"]:
        assert fold["removed_pairs"] == fold["overall"]["pairs"] == 9
        assert not fold["pass"]
        empty = [c for c in fold["cells"] if str(c["slot"]) == fold["omitted"]]
        assert all(c["pairs"] == 0 and c["any_contact_rate"]["visible"] is None for c in empty)


def test_unpinned_transfer_rejected_before_recount(study, tmp_path):
    (tmp_path / "summary.json").write_text("{}")
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        study.archive(tmp_path)


def test_local_transfer_archive_and_saved_folds_if_present(study):
    if not (study.R22 / "summary.json").exists():
        pytest.skip("requires private transfer archive")
    source, starts, rows = study.archive()
    result = study.analyze(rows)
    primary = result["primary"]
    assert (starts, result["distinct_prefixes"], len(rows)) == (192, 60, 180)
    assert primary["pass"] == source["pass"] is False
    assert not any(c["pass"] for c in primary["cells"])
    for cell in primary["cells"]:
        original = source["reports"][cell["rival"]]["slots"][cell["slot"]]
        assert original["n"] == cell["pairs"]
        for mode in study.MODES:
            assert cell["contact_ticks"][mode] == original[mode]["contacts"]
            assert cell["interrupted"][mode] == original[mode]["interrupted"]
            assert cell["clean_pass"][mode] == original[mode]["clean"]
    changes = Counter((r["visible"]["contacts"] - r["masked"]["contacts"]) for r in rows)
    assert changes == {-1: 4, 0: 174, 1: 2}
    assert primary["overall"]["any_contact_rate"] == {"visible": 37 / 180, "masked": 39 / 180}
    folds = result["leave_one_out"]
    assert len(folds) == 60
    assert {f["omitted"] for f in folds} == {r["prefix_sha256"] for r in rows}
    assert all(f["overall"]["pairs"] == 177 and not f["pass"] for f in folds)
    ticks = [f["overall"]["contact_ticks"] for f in folds]
    assert Counter(t["visible"] - t["masked"] for t in ticks) == {-1: 4, -2: 54, -3: 2}
    if (study.OUT / "summary.json").exists():
        saved = json.loads((study.OUT / "summary.json").read_text())
        plan = study.read(study.OUT / "plan.json", saved["plan_sha256"])
        assert plan["r22_sha256"] == study.REFERENCE
        assert study.read(study.OUT / "pairs.json", saved["pairs_sha256"]) == rows
        assert saved.items() >= result.items()
        assert (saved["starts"], saved["setups"], saved["no_setup"]) == (192, 60, 132)
