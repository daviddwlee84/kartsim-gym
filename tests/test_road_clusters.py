"""Synthetic endpoints and a local three-file panel; no game workspace required."""

import json
from hashlib import sha256
from pathlib import Path

import pytest


@pytest.fixture
def clusters(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import road_clusters

    return road_clusters


def row(progress, model="parent", track="a", outcome="stuck"):
    return {
        "progress_m": progress,
        "model": model,
        "track": track,
        "status": "evaluated",
        "outcome": outcome,
    }


@pytest.mark.parametrize(
    ("points", "start", "end", "n"),
    [
        ([40, 20, 0], 0, 20, 2),  # Inclusive boundary, no chaining; earliest tie.
        ([0, 19, 51, 50], 50, 51, 2),  # Tightest before earliest.
        ([2, 2, 40, 51, 60], 40, 60, 3),  # Count before span.
        ([1, 1, 1, 21.001], 1, 1, 3),  # Do not round before grouping.
    ],
)
def test_closed_window(clusters, points, start, end, n):
    rows = [row(p, f"default-{i}") for i, p in enumerate(points)]
    window = clusters.tightest(rows, 20)
    assert window == clusters.tightest(rows[::-1], 20)
    assert (window["start_m"], window["end_m"], window["n"]) == (start, end, n)
    assert window["span_m"] == end - start


def test_never_finished_and_sensitivity(clusters):
    report = clusters.analyze(
        [
            row(0),
            row(5, "official75-61"),
            row(20, "official75-62", outcome="fell"),
            row(50, "default-63"),
            row(0, track="b"),
            row(10, "default-63", "b", "finished"),
        ]
    )
    assert report["panel"]["n"] == 6
    (road,) = report["never_finished"]
    assert road["track"] == "a"
    windows = road["windows"]
    assert [windows[k]["n"] for k in ("5", "20", "50")] == [2, 3, 4]
    assert windows["20"]["outcomes"] == {"stuck": 2, "fell": 1}
    assert windows["20"]["arms"] == {"parent": 1, "official75": 2}
    assert windows["20"]["distinct_arms"] == 2


@pytest.fixture
def study(tmp_path, monkeypatch, clusters):
    def write(name, obj):
        raw = json.dumps(obj).encode()
        (tmp_path / f"{name}.json").write_bytes(raw)
        return sha256(raw).hexdigest()

    models = {f"model-{i}": str(i) for i in range(7)}
    roads = [{"track": str(i), "status": "eligible"} for i in range(11)]
    plan = write("plan", {"policy_sha256": models})
    screen = write("screen", {"plan_sha256": plan, "roads": roads})
    rows = [row(0, model, road["track"]) for road in roads for model in models]
    digest = write("summary", {"screen_sha256": screen, "rows": rows})
    monkeypatch.setattr(clusters, "SUMMARY_SHA256", digest)
    return tmp_path


def test_offline_output(clusters, study):
    out = study / "out"
    clusters.run(study, out)
    report = json.loads((out / "summary.json").read_text())
    assert report["panel"]["n"] == 77
    assert report["summary_sha256"] == clusters.SUMMARY_SHA256
    assert len(report["never_finished"]) == 11


@pytest.mark.parametrize("name", ["plan", "screen", "summary"])
def test_exact_bytes(clusters, study, name):
    path = study / f"{name}.json"
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(ValueError, match=r"hash chain|published"):
        clusters.load_panel(study)


@pytest.mark.parametrize("defect", ["missing", "duplicate", "failed", "progress"])
def test_reject_bad_panel(clusters, study, defect):
    path = study / "summary.json"
    summary = json.loads(path.read_text())
    rows = summary["rows"]
    if defect == "missing":
        rows.pop()
    elif defect == "duplicate":
        rows[0] = rows[1]
    elif defect == "failed":
        rows[0]["status"] = "backend_failed"
    else:
        rows[0]["progress_m"] = None
    path.write_text(json.dumps(summary))
    with pytest.raises(ValueError, match=r"evaluated|terminal progress"):
        clusters.load_panel(study)
