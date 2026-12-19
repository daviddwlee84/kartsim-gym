"""Offline checks for the second scouting panel."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.fixture
def scout(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import novel_roads

    return novel_roads


def test_panel_themes(scout):
    historical = {track.split("_")[0] for track in scout.HISTORY} | {"ice"}
    candidates = {track.split("_")[0] for track in scout.TRACKS}
    assert len(candidates) == len(scout.TRACKS) == 8
    assert not candidates & historical


def test_route_signature(scout):
    line = np.array([[0, 0], [8, 0], [9, 4], [3, 3], [0, 1]])
    sig = scout.signature(line)
    for matrix in ([[0, -1], [1, 0]], [[1, 0], [0, -1]]):
        transformed = np.roll(line[::-1], 2, axis=0) @ matrix * 2 + [53, 12]
        assert scout.similarity(sig, scout.signature(transformed)) >= scout.MAX_SIMILARITY
    square = scout.signature([[0, 0], [0, 1], [1, 1], [1, 0]])
    assert scout.similarity(sig, square) < scout.MAX_SIMILARITY
    with pytest.raises(ValueError, match="length"):
        scout.signature(np.zeros((4, 2)))


def test_precommitment_cannot_be_overwritten(scout, tmp_path):
    path = tmp_path / "plan.json"
    digest = scout.freeze(path, {"seed": 999})
    with pytest.raises(FileExistsError):
        scout.freeze(path, {"seed": 1})
    assert scout.file_sha256(path) == digest


def test_replay_requires_identical_actions(scout, tmp_path, monkeypatch):
    path = tmp_path / "route"
    path.write_bytes(b"route")
    ws = SimpleNamespace(track_file=lambda track: path)
    roads = [{"track": "a", "status": "eligible", "track_sha256": scout.file_sha256(path)}]
    result = scout.evaluate.Race("finished", 1.0, 100.0, 1, actions=[1])
    other = scout.evaluate.Race("finished", 1.0, 100.0, 1, actions=[2])
    monkeypatch.setattr(scout.evaluate, "race", lambda *args, **kwargs: result)
    monkeypatch.setattr(scout.evaluate, "replay", lambda *args: other)
    with pytest.raises(RuntimeError, match="did not replay"):
        scout.drive(ws, roads, {"expert": None}, tmp_path)


def test_do_not_replace_or_score_blocked_tracks(scout, tmp_path, monkeypatch):
    path = tmp_path / "route"
    path.write_bytes(b"route")
    ws = SimpleNamespace(track_file=lambda track: path)
    roads = [
        {"track": "a", "status": "setup_failed"},
        {"track": "b", "status": "overlap"},
        {"track": "c", "status": "eligible", "track_sha256": scout.file_sha256(path)},
    ]
    trial = SimpleNamespace(outcome="stuck", seconds=None, progress=301, decisions=190)
    monkeypatch.setattr(scout.evaluate, "race", lambda *args, **kwargs: trial)
    rows = scout.drive(ws, roads, {"expert": None, "generalist": None})
    assert [row["track"] for row in rows] == ["c", "c"]
    assert all(row["outcome"] == "stuck" for row in rows)
    roads[2]["track_sha256"] = "different"
    with pytest.raises(ValueError, match="changed after freeze"):
        scout.drive(ws, roads, {"expert": None})
