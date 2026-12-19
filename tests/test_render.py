"""Race rendering: the pure parts run anywhere; drawing needs the render extra (matplotlib)."""

from __future__ import annotations

import math
import shutil
from pathlib import Path

import numpy as np
import pytest

from kartsim_gym import actions, render
from kartsim_gym.cli import main


def stamp(time: int, x: float, y: float, *, yaw: float = math.pi / 2, status: int = 0) -> dict:
    """A ghost stamp for a kart at (x, y) metres whose nose points along ``yaw``."""
    theta = yaw + math.pi / 2  # heading = rotation about z - 90 degrees
    return {
        "time": time,
        "x": round(x * 10),
        "y": round(y * 10),
        "z": 0,
        "w": round(math.cos(theta / 2) * 1e4),
        "qx": 0,
        "qy": 0,
        "qz": round(math.sin(theta / 2) * 1e4),
        "status": status,
    }


def square_map(side: float = 100.0) -> render.TrackMap:
    """A square loop of four sections; world z is minus the top-down y."""
    corners = [(0.0, 0.0), (side, 0.0), (side, side), (0.0, side)]
    sections = [
        {
            "id": i,
            "points": [[a[0], -a[1]], [b[0], -b[1]]],
            "next": [(i + 1) % 4],
            "length": side,
        }
        for i, (a, b) in enumerate(zip(corners, corners[1:] + corners[:1], strict=True))
    ]
    floor = [0.0, 0.0, side, 0.0, side, -side, 0.0, 0.0, side, -side, 0.0, -side]
    payload = {
        "format": render.MAP_FORMAT,
        "track": "square",
        "first": 0,
        "start": {"point": [0.0, 0.0], "forward": [1.0, 0.0]},
        "floor": floor,
        "wall": [0.0, 0.0, side, 0.0, side, 0.0],
        "sections": sections,
    }
    return render.TrackMap.from_payload(payload, laps=2)


def square_race(side: float = 100.0, speed: float = 20.0) -> render.Trajectory:
    """Two laps of the square at ``speed`` m/s, one stamp every 100 ms, after the countdown."""
    stamps = [stamp(0, 0, 0, yaw=0.0)]  # the placeholder the recorder begins with
    stamps += [stamp(t, 0, 0, yaw=0.0) for t in range(0, 71)]
    per_lap = 4 * side
    for k in range(1, round(2 * per_lap / speed * 10) + 1):
        s = (k * speed / 10) % per_lap
        edge, along = int(s // side), s % side
        x, y = [(along, 0), (side, along), (side - along, side), (0, side - along)][edge]
        stamps.append(stamp(70 + k, x, y, yaw=edge * math.pi / 2))
    return render.stamps_to_trajectory(stamps, label="square", finish_ms=2 * per_lap / speed * 1000)


# ---- pure parts ---------------------------------------------------------------------------------
@pytest.mark.parametrize("yaw", [0.0, math.pi / 2, math.pi, -math.pi / 3])
def test_heading_from_quaternion(yaw: float) -> None:
    s = stamp(0, 0, 0, yaw=yaw)
    got = float(render.heading_from_quaternion(s["w"], s["qx"], s["qy"], s["qz"]))
    assert math.isclose(math.remainder(got - yaw, 2 * math.pi), 0.0, abs_tol=1e-3)


def test_start_pose_faces_the_grid_direction() -> None:
    # village_R01's grid stamp: quaternion ~ (0, 0, 0, 1) faces +y, the start's forward.
    assert math.isclose(
        float(render.heading_from_quaternion(4, 0, 0, 9999)), math.pi / 2, abs_tol=1e-3
    )


def test_stamps_to_trajectory_clock_and_units() -> None:
    race = square_race()
    assert race.t_ms[0] == -7000.0  # the countdown comes first
    assert np.all(np.diff(race.t_ms) > 0)  # duplicate 100 ms slots dropped
    assert race.t_ms[-1] == pytest.approx(40_000)
    pos, heading = race.pose(2_500)  # 2.5 s at 20 m/s on the first edge
    assert pos == pytest.approx([50.0, 0.0], abs=0.2)
    assert math.isclose(math.remainder(heading, 2 * math.pi), 0.0, abs_tol=1e-2)
    speed = race.speed_kmh()
    assert np.median(speed[race.t_ms > 0]) == pytest.approx(72.0, rel=0.02)
    assert race.end_ms == 40_000


def test_placeholder_stamp_at_the_origin_is_dropped() -> None:
    rows = [stamp(0, 0, 0), stamp(0, 50, 50), stamp(1, 51, 50), stamp(2, 52, 50)]
    race = render.stamps_to_trajectory(rows)
    assert race.xy[0] == pytest.approx([50.0, 50.0])


def test_trajectory_needs_two_stamps() -> None:
    with pytest.raises(ValueError):
        render.stamps_to_trajectory([stamp(0, 1, 1)])


def test_action_and_status_lookup() -> None:
    race = square_race()
    race.actions = np.array([actions.FORWARD, 3 + 9, 0])
    race.decision_ms = 32.0
    assert race.action_at(-1.0) is None
    assert race.action_at(10.0) == actions.FORWARD
    assert race.action_at(40.0) == 12
    assert race.action_at(1_000.0) is None  # past the recorded decisions
    race.status[:] = render.DRIFTING
    assert race.status_at(1_000.0) == render.DRIFTING


def test_track_map_from_payload() -> None:
    m = square_map()
    assert m.floor.shape == (2, 3, 2)
    assert m.wall.shape == (1, 3, 2)
    assert m.lap_length == pytest.approx(400.0)
    assert m.centerline[1] == pytest.approx([100.0, 0.0])  # y = minus world z
    assert m.bounds() == pytest.approx((0.0, 100.0, 0.0, 100.0))
    with pytest.raises(ValueError):
        render.TrackMap.from_payload({"format": "other"})


def test_progress_unwraps_over_laps() -> None:
    m, race = square_map(), square_race()
    progress = m.progress(race.xy)
    assert progress[0] == pytest.approx(0.0, abs=0.5)
    assert progress[-1] == pytest.approx(800.0, abs=1.0)
    assert np.all(np.diff(progress) > -1e-6)


def test_progress_ignores_a_road_that_passes_close_by() -> None:
    # A hairpin: the way back runs 5 m from the way out; matching stays on the current leg.
    sections = [
        {"id": 0, "points": [[0, 0], [100, 0]], "next": [1], "length": 100},
        {"id": 1, "points": [[100, 0], [100, -5]], "next": [2], "length": 5},
        {"id": 2, "points": [[100, -5], [0, -5]], "next": [3], "length": 100},
        {"id": 3, "points": [[0, -5], [0, 0]], "next": [0], "length": 5},
    ]
    payload = {
        "format": render.MAP_FORMAT,
        "first": 0,
        "start": {"point": [0, 0], "forward": [1, 0]},
        "sections": sections,
    }
    m = render.TrackMap.from_payload(payload)
    xy = np.array([[x, 2.0] for x in range(0, 100, 5)], dtype=float)  # nearer the way back
    assert np.all(np.diff(m.progress(xy)) > 0)


def test_format_clock() -> None:
    assert render.format_clock(102_640) == "1:42.640"
    assert render.format_clock(5_007.4) == "0:05.007"
    assert render.format_clock(-3_000) == "0:00.000"


def test_keys_text() -> None:
    assert not any(render.keys_text(None).values())
    held = render.keys_text(int(actions.encode([3, 2, 1, 1, 1])))
    assert held == dict.fromkeys(render.KEYS, True) | {"up": False}
    assert render.keys_text(actions.FORWARD) == dict.fromkeys(render.KEYS, False) | {"up": True}
    left = render.keys_text(int(actions.encode([1, 0, 0, 0, 0])))
    assert left["left"] and not left["right"]


def test_state_text() -> None:
    assert render.state_text(0) == ""
    assert render.state_text(render.DRIFTING | 3) == "DRIFT  DRIFT BOOST"
    assert render.state_text(render.DUAL_BOOSTER | 1) == "DUAL BOOSTER"
    assert render.state_text(1) == "BOOSTER"


def test_frame_times() -> None:
    t = render.frame_times(-1000, 1000, fps=25, speed=1)
    assert len(t) == 51 and t[0] == -1000 and t[-1] == 1000
    assert np.diff(render.frame_times(0, 1000, fps=10, speed=2)) == pytest.approx(200)
    with pytest.raises(ValueError):
        render.frame_times(0, 1, fps=0)
    with pytest.raises(ValueError):
        render.frame_times(1, 0, fps=10)


def test_kart_shape_points_along_heading() -> None:
    shape = render.kart_shape(np.array([10.0, 5.0]), math.pi / 2, 10.0)
    assert shape[0] == pytest.approx([10.0, 11.0])  # the nose
    assert shape.mean(0)[1] < 11.0


def test_render_needs_exactly_one_source(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["render"]) == 2
    assert main(["render", "--ksv", "a.ksv", "--actions", "b.json"]) == 2
    assert "exactly one" in capsys.readouterr().err


# ---- drawing (render extra) ---------------------------------------------------------------------
@pytest.fixture
def mpl() -> None:
    pytest.importorskip("matplotlib")


def test_painter_frame_size_and_change(mpl: None) -> None:
    race = square_race()
    race.actions = np.full(1300, actions.FORWARD)
    painter = render._Painter(square_map(), [race], height=360, trail_ms=1000, title="square")
    width, height = painter.size
    assert (width, height) == (640, 360)
    early, later = painter.frame(1_000.0), painter.frame(9_000.0)
    assert len(early) == width * height * 3
    assert early != later
    # the kart is drawn where the trajectory says: its colour near the projected position
    image = np.asarray(painter.image(2_500.0))
    x, y = painter.to_px(race.pose(2_500.0)[0][None])[0]
    patch = image[int(y) - 4 : int(y) + 5, int(x) - 4 : int(x) + 5].reshape(-1, 3)
    assert (np.abs(patch.astype(int) - [0xFF, 0x4D, 0x4D]).sum(1) < 30).any()


def test_render_gif(mpl: None, tmp_path: Path) -> None:
    info = render.render([square_race(), square_race(speed=18)], square_map(), tmp_path / "r.gif",
                         height=240, start_s=0, duration_s=2)  # fmt: skip
    assert info.path.suffix == ".gif" and info.bytes > 0
    assert info.frames == len(render.frame_times(0, 2000, 12))  # GIFs are capped at 12 fps
    assert [r["label"] for r in info.races] == ["square", "square"]


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="no ffmpeg")
def test_render_mp4(mpl: None, tmp_path: Path) -> None:
    info = render.render(square_race(), square_map(), tmp_path / "r.mp4", height=240, duration_s=1)
    assert info.path == tmp_path / "r.mp4"
    assert info.path.read_bytes()[4:8] == b"ftyp"


def test_mp4_falls_back_to_gif_without_ffmpeg(
    mpl: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(render, "_ffmpeg", lambda: None)
    info = render.render(
        square_race(), square_map(), tmp_path / "r.mp4", height=240, duration_s=0.5
    )
    assert info.path == tmp_path / "r.gif"


def test_an_unfinished_rival_does_not_stretch_the_video(mpl: None, tmp_path: Path) -> None:
    rival = square_race(speed=5)  # 160 s, and it never finishes
    rival.finish_ms, rival.outcome = None, "truncated"
    info = render.render([square_race(), rival], square_map(), tmp_path / "r.gif", height=240)
    assert info.frames == len(render.frame_times(-1000, 42_000, 12))
    assert info.races[1] == {"label": "square", "outcome": "truncated", "seconds": None}


def test_ghost_phases_and_player_keys():
    race = square_race()
    start = int(np.searchsorted(race.t_ms, 0))
    race.status[:start] = render.DUAL_BOOSTER
    race.status[start : start + 4] = [7, 3, render.DUAL_BOOSTER, 0]
    assert [event.kind for event in render._ghost_events(race)][:3] == ["start", "mini", "dual"]
    race.decision_ms = 8
    race.held_keys = [frozenset({2, 3}), frozenset({4, 8})]
    assert race.keys_at(7)["up"] and race.keys_at(7)["down"]
    assert race.keys_at(8)["exceed"] and not race.keys_at(8)["up"]
    assert not any(race.keys_at(-1).values())


def test_no_system_fonts(mpl, monkeypatch, caplog):
    from matplotlib import font_manager

    monkeypatch.setattr(font_manager.fontManager, "ttflist", [])
    labels, _ = render._technique_font("zh-TW", None)
    assert labels["exceed"] == "Exceed"
    assert "using English" in caplog.text


def test_mismatched_player_track(tmp_path):
    path = tmp_path / "wrong.json"
    path.write_text('{"format":"kart-ai-live-trajectory-v1","race":{"trackId":"other"}}')
    with pytest.raises(render.RenderError, match="other"):
        render.load_race(None, path, "village_R01")


def test_route_tangent_wraps_across_finish():
    from kartsim_gym.techniques import Sample

    road = square_map().road_samples(
        square_race(), [Sample(t) for t in (1000, 2000, 5000, 6000, 19400, 20600)]
    )
    assert road[0].heading == pytest.approx(road[1].heading)
    assert road[2].heading - road[1].heading == pytest.approx(45)
    assert road[3].heading - road[1].heading == pytest.approx(90)
    assert road[-1].heading - road[-2].heading == pytest.approx(90)
    assert road[-1].metres > road[-2].metres
