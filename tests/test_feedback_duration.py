"""Verify longer holds without changing the 256 ms pilot or its denominators."""

import json
from pathlib import Path

import pytest


@pytest.fixture
def study(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import feedback_duration

    return feedback_duration


def test_hold_boundaries_and_noop_changes(study):
    pilot = study.pilot
    donor = [1] * 408 + [2] * 8 + [3, 4]
    assert pilot.held(donor) == donor
    assert pilot.held(donor, release=416) == [1] * 416 + [3, 4]
    assert pilot.held(donor[:416], release=416) is None
    assert pilot.held(donor[:416]) == donor[:416]
    assert donor[408:416] == [2] * 8
    for release in (399, 400, 416.0, True):
        with pytest.raises(ValueError, match="release"):
            pilot.held(donor, release=release)


def test_compare_checks_full_release_history(study):
    from donor_recovery import Trace

    pilot = study.pilot

    def trace(commands):
        n = len(commands)
        return Trace(
            pilot.evaluate.Race("stuck", None, 0.0, n, actions=commands),
            [b"obs"] * (n + 1),
            [0.0] * n,
        ), {"events": []}

    donor = [1] * 400 + [2] * 20
    frozen = pilot.held(donor, release=416)
    live = trace([*frozen[:416], 3, 4])
    result = pilot.compare(trace(donor), live, trace(frozen), release=416)
    assert result["changed"] == 16 and result["first_tail_difference"] == 416
    live[0].observations[416] = b"changed"
    with pytest.raises(RuntimeError, match="prefix"):
        pilot.compare(trace(donor), live, trace(frozen), release=416)


def test_duration_comparison_uses_only_matched_effective_cases(study):
    def arm(changed, live, eventual, censored):
        return {
            "scores": {
                "changed": changed,
                "live": live,
                "eventual": eventual,
                "exhausted": censored,
            },
            "live_only": sorted(set(live) - set(censored)),
            "frozen_only": [],
            "both": [],
        }

    a = arm("abcd", "abc", "abcd", "b")
    b = arm("bcde", "bde", "bcde", "d")
    result = study.contrast(a, b)
    assert (
        result["common"] == list("bcd")
        and result["short_only"] == ["a"]
        and result["long_only"] == ["e"]
    )
    assert result["short"]["live_only"] == ["c"] and result["long"]["live_only"] == ["b"]
    assert result["censored_short"] == ["b"] and result["censored_long"] == ["d"]
    assert result["retained"]["live"] == ["b"] and result["retained"]["eventual"] == list("bcd")
    assert result["lost"]["live"] == ["c"] and result["gained"]["live"] == ["d"]


def test_private_archive_if_present(study):
    root = study.RUNS / "feedback-duration-r36"
    if not (root / "summary.json").is_file():
        pytest.skip("requires the private R36 duration archive")
    result = json.loads((root / "summary.json").read_bytes())
    plan = json.loads(study.checked(root / "plan.json", result["plan_sha256"]))
    assert plan["reference"] == study.REFERENCE and plan["hold"] == [400, 416]
    assert tuple(plan["models"]) == study.MODELS and set(result["models"]) == set(study.MODELS)
    assert 0 < result["cpu_s"] < plan["limit"] == study.LIMIT
    _, source, _, _ = study.pilot.inputs()
    assert plan["tracks"] == source["tracks"]
    assert plan["actors"] == {m: source["models"][m] for m in study.MODELS}
    original = study.prior_runs(plan["tracks"], plan["actors"])
    for model, data in result["models"].items():
        old_dir, old_sha, short = original[model]
        long = study.replication.verify(
            root / model, data["report"], model, plan["tracks"], plan["actors"][model], release=416
        )
        study.verify_donors(old_dir, old_sha, root / model, data["report"])
        assert data["short"] == short and data["long"] == long
        assert data["contrast"] == study.contrast(short, long)
    assert result["pass"] is all(r["long"]["pass"] for r in result["models"].values())
