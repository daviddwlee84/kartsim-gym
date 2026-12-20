"""Check terminal-progress windows independently of any subsequent trace audit."""

import json
from collections import Counter
from itertools import combinations
from pathlib import Path

import pytest


@pytest.fixture
def study(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import shared_dnf_clusters

    return shared_dnf_clusters


def group(study, positions, track="road"):
    return [
        study.endpoint(
            f,
            s,
            {
                "track": track,
                "outcome": "noProgress",
                "status": "evaluated",
                "decisions": 100,
                "progress_m": x,
            },
        )
        for (f, s), x in zip(study.DRIVERS, positions, strict=True)
    ]


def test_closed_window_and_no_transitive_chaining(study):
    rows = group(study, [0, 0, 100, 10, 10, 101, 20, 20, 102])
    assert study.window(rows, 20)["pass"]
    rows[7]["progress_m"] = 20.001
    assert not study.window(rows, 20)["pass"]
    assert study.window(rows, 50)["pass"]
    rows[7]["progress_m"] = 20
    rows[7]["outcome"] = "fell"
    assert not study.window(rows, 20)["pass"]


def test_prefer_balanced_support_over_largest_window(study):
    rows = group(study, [0, 10, 10, 0, 10, 10, 10, 30, 80])
    result = study.window(rows, 20)
    assert result["pass"] and result["start_m"] == 10 and result["end_m"] == 30
    assert sorted(result["support"].values()) == [2, 2, 2]
    assert study.window(list(reversed(rows)), 20) == result


def test_gate_uses_primary_only_and_rejects_duplicate_endpoints(study):
    tracks = [f"t{i}" for i in range(18)]
    rows = [r for t in tracks for r in group(study, [0, 0, 0, 15, 15, 15, 30, 30, 30], t)]
    result = study.analyze(tracks, rows)
    assert not result["pass"] and result["qualifying"]["50"] == tracks
    with pytest.raises(ValueError, match="grid"):
        study.analyze(tracks, [*rows[:-1], rows[0]])
    for bad in (
        {"outcome": "finished"},
        {"status": "skipped"},
        {"progress_m": float("nan")},
        {"decisions": 0},
    ):
        with pytest.raises(ValueError, match="invalid terminal"):
            study.endpoint("student", 281, {**rows[0], "status": "evaluated", **bad})


def test_local_archive(study):
    root = study.RUNS / "shared-dnf-clusters-r70"
    if not (root / "summary.json").is_file():
        pytest.skip("requires completed R70 audit")
    report = json.loads((root / "summary.json").read_bytes())
    plan = study.read(root / "plan.json", report["plan_sha256"])
    assert plan["pin"] == study.KARTSIM_COMMIT and plan["r69"] == study.R69
    assert plan["primary_m"] == 20 and plan["spans_m"] == [5, 20, 50]
    assert report["cpu_s"] < plan["cpu_limit"]
    tracks, rows = study.inputs()
    assert rows == report["rows"] and len(rows) == 162
    for span in (5, 20, 50):
        found = []
        for track in tracks:
            cases = [r for r in rows if r["track"] == track]
            assert len(cases) == 9
            # A qualifying window contains a six-driver subset with exactly two per family.
            valid = any(
                len({x["outcome"] for x in subset}) == 1
                and max(x["progress_m"] for x in subset) - min(x["progress_m"] for x in subset)
                <= span
                and Counter(x["family"] for x in subset)
                == Counter(dict.fromkeys(study.shift.FAMILIES, 2))
                for subset in combinations(cases, 6)
            )
            window = report["roads"][track]["windows"][str(span)]
            assert window["pass"] == valid
            members = [
                r
                for r in cases
                if r["outcome"] == window["outcome"]
                and window["start_m"] <= r["progress_m"] <= window["end_m"]
            ]
            assert sorted(f"{r['family']}-{r['seed']}" for r in members) == window["members"]
            if valid:
                found.append(track)
        assert found == report["qualifying"][str(span)]
    assert report["pass"] == bool(report["qualifying"]["20"])
