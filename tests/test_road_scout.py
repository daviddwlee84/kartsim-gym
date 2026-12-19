"""The scout must retain failures and never substitute an easier road."""

from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def scout(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import road_scout

    return road_scout


def test_frozen_panel(scout):
    assert scout.TRACKS == ("beach_R01", "brodi_R01", "castle_R01", "factory_R01")
    assert len({t.partition("_")[0] for t in scout.TRACKS}) == 4


def test_scout_keeps_denominators(scout, monkeypatch, tmp_path):
    def prepare(ws, track):
        if track == "brodi_R01":
            raise scout.BuildError("unsupported")
        return {"track_sha256": track, "laps": 2}

    def race(policy, ws, track, *, engine):
        assert engine == "js"
        if policy == "a" and track == "castle_R01":
            raise scout.BackendError("failed")
        return scout.evaluate.Race("fell", None, 300, 16)

    monkeypatch.setattr(scout, "prepare", prepare)
    monkeypatch.setattr(scout.evaluate, "race", race)
    info = tmp_path / "track.json"
    info.write_text("{}")
    ws = SimpleNamespace(
        track_info_file=lambda track: info,
        track_info=lambda track: {"blockers": ["special-surface"]},
    )
    rows = scout.scout(ws, {"first": "a", "second": "b"})
    assert [r["status"] for r in rows] == [
        "evaluated",
        "evaluated",
        "setup_failed",
        "backend_failed",
        "evaluated",
        "evaluated",
        "evaluated",
    ]
    assert rows[2]["blockers"] == ["special-surface"]
    assert rows[-1]["track"] == "factory_R01" and rows[-1]["outcome"] == "fell"


def test_reject_repeated_asset(scout, monkeypatch):
    monkeypatch.setattr(scout, "prepare", lambda ws, track: {"track_sha256": "same"})
    with pytest.raises(ValueError, match="repeated"):
        scout.scout(None, {})


def test_refuse_unpinned_source(scout, tmp_path):
    source = SimpleNamespace(upstream=SimpleNamespace(commit="unknown"))
    with pytest.raises(ValueError, match="pinned"):
        scout.isolated(source, tmp_path, tmp_path)
    assert not list(tmp_path.iterdir())
