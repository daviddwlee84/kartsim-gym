"""Top-down race videos: watch a policy drive instead of reading its lap time.

Where the pictures come from (all read at run time on your machine, never shipped):

* **Road**: the floor and wall triangles of the extracted ``<track>-track.1s`` and the route's
  centre line, read by a small Node helper (``_js/kartsim-gym-render.ts``) bundled into the
  workspace next to the KartSim client and cached as ``<track>-kartsim-gym-map.json``.
* **Kart**: a KartSim ghost (``.ksv``), one pose every 100 ms. A checkpoint or an action file is
  first raced (deterministic, official start) with the env server recording that ghost.
* **Keys**: the race's actions, one per decision; a bare ``.ksv`` only tells drift and boosts.

The pure parts (``stamps_to_trajectory``, ``Trajectory``, ``TrackMap``, ``format_clock``,
``keys_text``, ``frame_times``) need neither KartSim nor matplotlib. Drawing needs the
``render`` extra (matplotlib); MP4 needs ``ffmpeg`` on PATH, otherwise a GIF is written.

Do not commit or publish the videos: they show copyrighted game data.
"""

from __future__ import annotations

import contextlib
import json
import logging
import math
import re
import shutil
import subprocess
import tempfile
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

from kartsim_gym import actions as action_ids
from kartsim_gym import fingering, observation
from kartsim_gym import techniques as skills
from kartsim_gym.config import TICK_S, EnvConfig

if TYPE_CHECKING:
    from kartsim_gym.build import Workspace
    from kartsim_gym.evaluate import Policy

log = logging.getLogger(__name__)

HELPER = "kartsim-gym-render"
MAP_FORMAT = "kartsim-gym-map-v1"
KSV_FORMAT = "kartsim-gym-ksv-v1"
COUNTDOWN_MS = 7000
"""A ghost file starts with the 7 s countdown (KartSim ``bench/ksv.ts`` COUNTDOWN_MS)."""
DRIFTING = 128
DUAL_BOOSTER = 8192
BOOST_NAMES = {1: "BOOSTER", 2: "TEAM BOOSTER", 3: "DRIFT BOOST", 7: "START BOOST"}
"""``status & 7`` of a ghost stamp: the camera code of the kart's physics state."""
X264 = ("-preset", "ultrafast", "-crf", "28")
"""libx264 settings. Encoding is most of the time on a 2 vCPU Colab runtime; ultrafast keeps a
103 s race at 540p/20 fps to about 15 s there (veryfast: 22 s, but half the size)."""
COLORS = ("#ff4d4d", "#4dc3ff", "#ffd24d", "#7dff7a")


class RenderError(RuntimeError):
    pass


# ---- data ---------------------------------------------------------------------------------------
@dataclass
class Trajectory:
    """One race as poses on the top-down plane: ``x`` east, ``y`` = minus world z (north).

    ``t_ms`` is the race clock (0 = START). ``actions`` are flat action ids, one per decision of
    ``decision_ms``, starting at START; empty when only a ghost file is known.
    """

    t_ms: NDArray[np.float64]
    xy: NDArray[np.float64]
    heading: NDArray[np.float64]
    """Radians, unwrapped, direction the kart's nose points (not its velocity)."""
    height: NDArray[np.float64]
    status: NDArray[np.int64]
    label: str = "kart"
    finish_ms: float | None = None
    outcome: str = "finished"
    actions: NDArray[np.int64] = field(default_factory=lambda: np.zeros(0, np.int64))
    decision_ms: float = 2 * TICK_S * 1000

    held_keys: list[frozenset[int]] = field(default_factory=list)
    events: list[skills.TechniqueEvent] = field(default_factory=list)
    technique_locale: str = "zh-TW"
    laps: int | None = None

    def keys_at(self, t_ms: float) -> dict[str, bool]:
        if not self.held_keys:
            return keys_text(self.action_at(t_ms))
        i = int(t_ms // self.decision_ms)
        held = self.held_keys[i] if 0 <= i < len(self.held_keys) else frozenset()
        return {name: key in held for key, name in skills.KEYS.items()}

    @property
    def end_ms(self) -> float:
        return float(self.finish_ms if self.finish_ms is not None else self.t_ms[-1])

    def pose(self, t_ms: float) -> tuple[NDArray[np.float64], float]:
        """Interpolated position and heading at race time ``t_ms`` (clamped to the recording)."""
        x = np.interp(t_ms, self.t_ms, self.xy[:, 0])
        y = np.interp(t_ms, self.t_ms, self.xy[:, 1])
        return np.array([x, y]), float(np.interp(t_ms, self.t_ms, self.heading))

    def speed_kmh(self) -> NDArray[np.float64]:
        """Speed at each pose from the distance between neighbours, the way KartSim's ghost viewer does."""
        if len(self.t_ms) < 2:
            return np.zeros(len(self.t_ms))
        d = np.hypot(np.hypot(*np.diff(self.xy, axis=0).T), np.diff(self.height))
        dt = np.maximum(np.diff(self.t_ms), 1.0) / 1000.0
        v = d / dt * 3.6
        mid = np.concatenate([[v[0]], (v[:-1] + v[1:]) / 2, [v[-1]]])
        return mid

    def action_at(self, t_ms: float) -> int | None:
        if not len(self.actions) or t_ms < 0:
            return None
        i = int(t_ms // self.decision_ms)
        return int(self.actions[i]) if i < len(self.actions) else None

    def status_at(self, t_ms: float) -> int:
        i = int(np.searchsorted(self.t_ms, t_ms, side="right")) - 1
        return int(self.status[max(0, min(i, len(self.status) - 1))])


def heading_from_quaternion(w: Any, qx: Any, qy: Any, qz: Any) -> NDArray[np.float64]:
    """Nose direction on the top-down plane from a ghost stamp's body quaternion.

    The client writes the rotation whose columns are (right, -forward, up) in the ghost's
    (x, -z, y) axes (``bench/ksv.ts`` bodyQuaternion), so forward is minus its second column.
    """
    w, x, y, z = (np.asarray(v, dtype=np.float64) for v in (w, qx, qy, qz))
    n = np.sqrt(w * w + x * x + y * y + z * z)
    n = np.where(n > 0, n, 1.0)
    w, x, y, z = w / n, x / n, y / n, z / n
    fx = -2.0 * (x * y - w * z)
    fy = -(1.0 - 2.0 * (x * x + z * z))
    return np.arctan2(fy, fx)


def stamps_to_trajectory(
    stamps: Sequence[dict[str, Any]],
    *,
    label: str = "kart",
    finish_ms: float | None = None,
    countdown_ms: float = COUNTDOWN_MS,
) -> Trajectory:
    """Ghost stamps (``time`` in 100 ms, ``x``/``y`` in 0.1 m, quaternion x 1e4) -> :class:`Trajectory`."""
    rows = list(stamps)
    # A game recording may begin with a placeholder pose at the origin (as ksv_reference.project).
    while (
        len(rows) > 2
        and rows[0]["x"] == rows[0]["y"] == 0
        and (
            rows[0]["time"] == rows[1]["time"]
            or math.hypot(rows[1]["x"], rows[1]["y"]) > 1000  # 100 m in 0.1 m units
        )
    ):
        rows.pop(0)
    if len(rows) < 2:
        raise ValueError("a ghost needs at least two stamps")
    t = np.array([r["time"] for r in rows], dtype=np.float64) * 100.0 - countdown_ms
    # Keep the last stamp of each 100 ms slot so the clock strictly increases.
    keep = np.append(np.diff(t) > 0, True)
    rows = [r for r, k in zip(rows, keep, strict=True) if k]
    t = t[keep]
    xy = np.array([[r["x"], r["y"]] for r in rows], dtype=np.float64) / 10.0
    height = np.array([r.get("z", 0) for r in rows], dtype=np.float64) / 50.0
    heading = np.unwrap(
        heading_from_quaternion(*(np.array([r[k] for r in rows]) for k in ("w", "qx", "qy", "qz")))
    )
    status = np.array([int(r.get("status", 0)) for r in rows], dtype=np.int64)
    return Trajectory(t, xy, heading, height, status, label=label, finish_ms=finish_ms)


@dataclass
class TrackMap:
    """Road geometry on the same top-down plane as :class:`Trajectory`."""

    track: str
    floor: NDArray[np.float64]
    """(n, 3, 2) road floor triangles."""
    wall: NDArray[np.float64]
    """(m, 3, 2) wall triangles (vertical, so they show as thin outlines)."""
    centerline: NDArray[np.float64]
    """(k, 2) one lap of the route's centre line, from the start line."""
    start: NDArray[np.float64]
    start_forward: NDArray[np.float64]
    laps: int = 1
    name: str = ""

    @classmethod
    def from_payload(cls, payload: dict[str, Any], *, laps: int = 1, name: str = "") -> TrackMap:
        if payload.get("format") != MAP_FORMAT:
            raise ValueError(f"not a {MAP_FORMAT} file")

        def plane(flat: Sequence[float]) -> NDArray[np.float64]:
            a = np.asarray(flat, dtype=np.float64).reshape(-1, 3, 2)
            return a * np.array([1.0, -1.0])

        sections = {s["id"]: s for s in payload["sections"]}
        first = payload.get("first", 0)
        points: list[list[float]] = []
        sid, seen = first, set()
        while sid in sections and sid not in seen:
            seen.add(sid)
            points += sections[sid]["points"]
            nxt = sections[sid]["next"]
            sid = nxt[0] if nxt else None
        line = np.asarray(points, dtype=np.float64).reshape(-1, 2) * np.array([1.0, -1.0])
        if len(line) > 1:
            step = np.hypot(*np.diff(line, axis=0).T)
            line = line[np.append(True, step > 1e-6)]
        start = np.asarray(payload["start"]["point"], dtype=np.float64) * np.array([1.0, -1.0])
        forward = np.asarray(payload["start"]["forward"], dtype=np.float64) * np.array([1.0, -1.0])
        return cls(
            payload.get("track", ""),
            plane(payload.get("floor", [])),
            plane(payload.get("wall", [])),
            line,
            start,
            forward,
            laps=max(1, int(laps)),
            name=name,
        )

    @property
    def lap_length(self) -> float:
        if len(self.centerline) < 2:
            return 0.0
        closed = np.vstack([self.centerline, self.centerline[:1]])
        return float(np.hypot(*np.diff(closed, axis=0).T).sum())

    def bounds(self, extra: NDArray[np.float64] | None = None) -> tuple[float, float, float, float]:
        parts = [p.reshape(-1, 2) for p in (self.floor, self.centerline) if p.size]
        if extra is not None and extra.size:
            parts.append(extra.reshape(-1, 2))
        if not parts:
            raise ValueError("the map is empty")
        allp = np.vstack(parts)
        (x0, y0), (x1, y1) = allp.min(0), allp.max(0)
        return float(x0), float(x1), float(y0), float(y1)

    def progress(self, xy: NDArray[np.float64], window: float = 120.0) -> NDArray[np.float64]:
        """Metres along the route (unwrapped over laps) for consecutive positions.

        Each position is matched to the nearest centre-line segment within ``window`` metres of
        route around the previous match, so a road that passes close by later in the lap
        (a bridge, a hairpin) does not make the count jump.
        """
        line = np.vstack([self.centerline, self.centerline[:1]])
        a, b = line[:-1], line[1:]
        seg = b - a
        seg_len = np.hypot(*seg.T)
        s0 = np.concatenate([[0.0], np.cumsum(seg_len)[:-1]])
        lap = float(seg_len.sum())
        if lap <= 0:
            return np.zeros(len(xy))
        out = np.empty(len(xy))
        previous = 0.0
        for i, p in enumerate(np.asarray(xy, dtype=np.float64)):
            t = np.clip(((p - a) * seg).sum(1) / np.maximum(seg_len**2, 1e-12), 0.0, 1.0)
            dist = np.hypot(*(a + seg * t[:, None] - p).T)
            s = s0 + t * seg_len
            # route distance from the previous match, in (-lap/2, lap/2]
            delta = (s - previous % lap + lap / 2) % lap - lap / 2
            near = np.abs(delta) <= window
            if i == 0 or not near.any():
                near = np.ones_like(near)
            j = int(np.flatnonzero(near)[np.argmin(dist[near])])
            current = previous + float(delta[j]) if i else float(delta[j])
            out[i] = previous = current
        return out

    def road_samples(self, race: Trajectory, samples: Sequence[skills.Sample]) -> list[skills.Road]:
        """Estimate the local tangent over 16 metres, wrapping across the start line."""
        if len(self.centerline) < 3 or self.lap_length <= 16:
            return []
        line = np.vstack((self.centerline, self.centerline[:1]))
        distance = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
        clock = [s.ms for s in samples]
        progress = np.interp(clock, race.t_ms, self.progress(race.xy))

        def point(offset: float) -> NDArray[np.float64]:
            return np.column_stack(
                [np.interp((progress + offset) % distance[-1], distance, col) for col in line.T]
            )

        chord = point(8.0) - point(-8.0)
        tangent = np.degrees(np.unwrap(np.arctan2(chord[:, 1], chord[:, 0])))
        nose = np.degrees(np.interp(clock, race.t_ms, race.heading))
        offset = (nose - tangent + 180) % 360 - 180
        return [
            skills.Road(float(m), float(h), float(o))
            for m, h, o in zip(progress, tangent, offset, strict=True)
        ]


# ---- HUD text (pure) ----------------------------------------------------------------------------
def format_clock(ms: float) -> str:
    """Race clock like the game's: ``1:42.640``; negative (countdown) shows as ``0:00.000``."""
    ms = max(0, round(ms))
    return f"{ms // 60000}:{ms // 1000 % 60:02d}.{ms % 1000:03d}"


KEYS = ("up", "left", "down", "right", "drift", "boost", "exceed")


def keys_text(action: int | None) -> dict[str, bool]:
    """Keys a flat action id holds (as the client's AI key overlay: arrows, drift, boost, exceed)."""
    if action is None:
        return dict.fromkeys(KEYS, False)
    steer, accel, drift, boost, exceed = action_ids.decode(action)
    return {
        "up": accel == 1,
        "left": steer in (1, 3),
        "down": accel == 2,
        "right": steer in (2, 3),
        "drift": bool(drift),
        "boost": bool(boost),
        "exceed": bool(exceed),
    }


def state_text(status: int) -> str:
    """What the ghost says the kart is doing: drift and the kind of boost."""
    parts = []
    if status & DRIFTING:
        parts.append("DRIFT")
    if status & DUAL_BOOSTER:
        parts.append("DUAL BOOSTER")
    elif status & 7 in BOOST_NAMES:
        parts.append(BOOST_NAMES[status & 7])
    return "  ".join(parts)


def frame_times(
    start_ms: float, end_ms: float, fps: float, speed: float = 1.0
) -> NDArray[np.float64]:
    """Race times shown by each frame of a ``fps`` video played at ``speed`` x real time."""
    if fps <= 0 or speed <= 0:
        raise ValueError("fps and speed must be positive")
    if end_ms < start_ms:
        raise ValueError("end before start")
    step = 1000.0 * speed / fps
    count = math.floor((end_ms - start_ms) / step) + 1
    return np.asarray(start_ms + step * np.arange(count), dtype=np.float64)


def kart_shape(center: NDArray[np.float64], heading: float, length: float) -> NDArray[np.float64]:
    """A dart (nose, right rear, notch, left rear) ``length`` long pointing along ``heading``."""
    local = np.array([[0.6, 0.0], [-0.4, -0.38], [-0.22, 0.0], [-0.4, 0.38]]) * length
    c, s = math.cos(heading), math.sin(heading)
    return center + local @ np.array([[c, s], [-s, c]])


# ---- workspace helpers (Node) --------------------------------------------------------------------
def _helper(ws: Workspace, name: str = HELPER, *, dependency: Path | None = None) -> Path:
    """Copy our helper next to the KartSim client and bundle it with the client's esbuild script."""
    source = resources.files("kartsim_gym").joinpath("_js", f"{name}.ts").read_bytes()
    ts, mjs = ws.client / f"{name}.ts", ws.client / f"{name}.mjs"
    if not ts.is_file() or ts.read_bytes() != source:
        ts.write_bytes(source)
    if not mjs.is_file() or mjs.stat().st_mtime < max(
        ts.stat().st_mtime, dependency.stat().st_mtime if dependency else 0
    ):
        ws.run("node", "esbuild-bench.mjs", ts.name, mjs.name)
    return mjs


def track_map(ws: Workspace, track: str) -> TrackMap:
    """The road map of ``track``, extracted once into the workspace."""
    cache = ws.client / f"{track}-kartsim-gym-map.json"
    payload: dict[str, Any] | None = None
    if cache.is_file():
        payload = json.loads(cache.read_text("utf-8"))
        if payload.get("format") != MAP_FORMAT:
            payload = None
    if payload is None:
        helper = _helper(ws)
        partial = cache.with_suffix(f".{time.time_ns()}.tmp")
        ws.run(
            "node",
            helper.name,
            "map",
            track,
            ws.track_file(track).name,
            "practiceV1-param.xml",
            str(partial),
        )
        partial.replace(cache)
        payload = json.loads(cache.read_text("utf-8"))
    info = ws.track_info(track) if ws.track_info_file(track).is_file() else {}
    return TrackMap.from_payload(payload, laps=info.get("laps") or 1, name=info.get("name", ""))


def read_ksv(ws: Workspace, path: Path, track: str) -> dict[str, Any]:
    """A ghost file decoded by the client's own KSV codec: ``{track, bestTimeMs, player, stamps}``."""
    helper = _helper(ws)
    with tempfile.TemporaryDirectory(prefix="kartsim-gym-ksv-") as scratch:
        out = Path(scratch) / "ksv.json"
        ws.run("node", helper.name, "ksv", str(Path(path).resolve()), track, str(out))
        payload = json.loads(out.read_text("utf-8"))
    if payload.get("format") != KSV_FORMAT:
        raise RenderError(f"{path}: unexpected helper output")
    return payload


def ksv_trajectory(ws: Workspace, path: Path, track: str, label: str | None = None) -> Trajectory:
    payload = read_ksv(ws, path, track)
    best = payload.get("bestTimeMs") or None
    return stamps_to_trajectory(
        payload["stamps"],
        label=label or payload.get("player") or Path(path).stem,
        finish_ms=float(best) if best else None,
    )


def _json_source(path: Path, player: bool | None = None) -> tuple[str, dict[str, Any], bool]:
    data = json.loads(path.read_text("utf-8-sig"))
    if not isinstance(data, dict):
        raise RenderError("expected a JSON race object")
    is_player = data.get("format") == fingering.FORMAT
    if player is not None and player != is_player:
        raise RenderError(
            "expected a standard fingering" if player else "use --fingering for player input"
        )
    if is_player:
        race = data.get("race")
        track = race.get("trackId") if isinstance(race, dict) else None
    else:
        if not {"actions", "config"} <= data.keys():
            raise RenderError("expected actions or standard fingering JSON")
        track = data.get("track")
    if not isinstance(track, str) or not re.fullmatch(r"[A-Za-z0-9_]{1,64}", track):
        raise RenderError("missing or invalid track ID")
    return track, data, is_player


def json_track(path: Path, *, player: bool) -> str:
    return _json_source(path, player)[0]


def _player_trajectory(
    ws: Workspace, path: Path, track: str, data: dict[str, Any], label: str | None, techniques: bool
) -> Trajectory:
    problems = fingering.standard(ws.upstream).standard_problems(data)
    if problems:
        raise RenderError("; ".join(problems))
    helper = _helper(ws, "kartsim-gym-techniques", dependency=fingering.build_replay(ws))
    with tempfile.TemporaryDirectory(prefix="kartsim-gym-player-") as temp:
        ghost = Path(temp) / "player.ksv"
        samples = Path(temp) / "trace.json"
        done = subprocess.run(
            [
                "node",
                helper.name,
                path.resolve(),
                ws.track_file(track).name,
                "result_r01.ksv",
                ghost,
                samples,
            ],
            cwd=ws.client,
            env=ws.env(),
            capture_output=True,
            text=True,
        )
        if done.returncode:
            reason = next(
                (x for x in done.stderr.splitlines() if x.startswith("Error:")), done.stderr[-500:]
            )
            raise RenderError(f"fingering replay failed: {reason}")
        result = json.loads(samples.read_text("utf8"))
        ticks = data["ticks"]
        if result["consumed"] != sum(len(t["edges"]) for t in ticks) or result[
            "timeMs"
        ] != fingering.expected_ms(data):
            raise RenderError("fingering replay did not reproduce time or event count")
        race = ksv_trajectory(ws, ghost, track, label or path.stem)
    race.finish_ms = result["timeMs"]
    race.laps = data["race"]["laps"]
    race.decision_ms = data["timing"]["tickMs"]
    held: set[int] = set()
    trace = []
    for i, frame in enumerate(result["frames"]):
        edges = tuple((e["action"], e["down"]) for e in ticks[i]["edges"])
        for key, down in edges:
            if down:
                held.add(key)
            else:
                held.discard(key)
        race.held_keys.append(frozenset(held))
        if techniques:
            trace.append(skills.Sample(round(i * race.decision_ms), edges, **frame))
    race.events = (
        skills.detect(trace, track_map(ws, track).road_samples(race, trace)) if trace else []
    )
    return race


def _ghost_events(race: Trajectory) -> list[skills.TechniqueEvent]:
    # KSV camera codes differ from physics phases. There is no exceed bit.
    return skills.detect(
        [
            skills.Sample(
                int(t),
                phase=10 if int(status) & DUAL_BOOSTER else {7: 1, 3: 2}.get(int(status) & 7, 0),
            )
            for t, status in zip(race.t_ms, race.status, strict=True)
            if t >= 0
        ]
    )


def race_trajectory(
    policy: Policy,
    ws: Workspace,
    track: str,
    config: EnvConfig | None = None,
    *,
    label: str = "policy",
    techniques: bool = False,
) -> Trajectory:
    """Race ``policy`` once (deterministic env, official start), recording the ghost and the keys."""
    from kartsim_gym.evaluate import race

    config = config or EnvConfig()
    observations: list[NDArray[np.float32]] = []

    def observed(obs: NDArray[np.float32]) -> NDArray[np.int64]:
        observations.append(obs[0, : len(observation.CAR)].copy())
        return policy(obs)

    with tempfile.TemporaryDirectory(prefix="kartsim-gym-race-") as scratch:
        ghost = Path(scratch) / "race.ksv"
        result = race(
            observed if techniques else policy,
            ws,
            track,
            config,
            ksv=ghost,
            ksv_name=label[:16],
            ksv_partial=True,
        )
        if not ghost.is_file():
            raise RenderError(f"the env server wrote no ghost for this race ({result.outcome})")
        trajectory = ksv_trajectory(ws, ghost, track, label)
    trajectory.finish_ms = result.seconds * 1000 if result.seconds is not None else None
    trajectory.outcome = result.outcome
    trajectory.actions = np.asarray(result.actions, dtype=np.int64)
    trajectory.decision_ms = config.decision_seconds() * 1000
    if techniques:
        trace = []
        before = keys_text(None)
        for i, obs in enumerate(observations):
            # A pre-decision observation describes the preceding decision, not the next one.
            keys = keys_text(result.actions[i - 1] if i else None)
            edges = tuple(
                (key, keys[name]) for key, name in skills.KEYS.items() if before[name] != keys[name]
            )
            trace.append(
                skills.Sample.decision(round(i * trajectory.decision_ms), obs.tolist(), edges)
            )
            before = keys
        trajectory.events = skills.detect(
            trace, track_map(ws, track).road_samples(trajectory, trace)
        )
    return trajectory


def actions_trajectory(
    ws: Workspace, path: Path, label: str | None = None, *, techniques: bool = False
) -> Trajectory:
    """Replay a ``kartsim-gym evaluate --actions`` file and record it."""
    payload = json.loads(Path(path).read_text("utf-8-sig"))
    sequence = iter(payload["actions"])

    def scripted(_: NDArray[np.float32]) -> NDArray[np.int64]:
        return np.array([next(sequence, action_ids.FORWARD)], dtype=np.int64)

    return race_trajectory(
        scripted,
        ws,
        payload["track"],
        EnvConfig(**payload["config"]),
        label=label or Path(path).stem,
        techniques=techniques,
    )


def checkpoint_trajectory(
    ws: Workspace,
    spec: str | Path,
    track: str,
    label: str | None = None,
    *,
    techniques: bool = False,
) -> Trajectory:
    """Race a checkpoint (``best.pt``, SB3 ``model.zip`` or ``hf://<repo>/<file>``) deterministically."""
    spec = str(spec)
    if spec.startswith("hf://"):
        from kartsim_gym import hub

        repo, _, filename = spec[len("hf://") :].rpartition("/")
        path = hub.download(repo, filename)
    else:
        path = Path(spec)
    if path.suffix == ".zip":
        from kartsim_gym.baselines import sb3_ppo

        model, norm = sb3_ppo.load(path)
        policy = sb3_ppo.sb3_policy(model, norm, True)
    else:
        from kartsim_gym.baselines import ppo

        policy = ppo.load(path)[0].as_policy(True)
    default = Path(spec).parent.name + "/" + Path(spec).stem if "/" in spec else Path(spec).stem
    return race_trajectory(policy, ws, track, label=label or default, techniques=techniques)


def load_race(
    ws: Workspace,
    source: str | Path | Trajectory,
    track: str,
    label: str | None = None,
    *,
    techniques: bool = False,
) -> Trajectory:
    """A :class:`Trajectory` from a ``.ksv`` ghost, an actions ``.json`` or a checkpoint."""
    if isinstance(source, Trajectory):
        return source
    text = str(source)
    suffix = Path(text).suffix.lower()
    if suffix == ".ksv":
        race = ksv_trajectory(ws, Path(text), track, label)
        if techniques:
            race.events = _ghost_events(race)
        return race
    if suffix == ".json":
        recorded, data, player = _json_source(Path(text))
        if recorded != track:
            raise RenderError(f"{text} is a race on {recorded}, not {track}")
        if player:
            return _player_trajectory(ws, Path(text), track, data, label, techniques)
        return actions_trajectory(ws, Path(text), label, techniques=techniques)
    return checkpoint_trajectory(ws, text, track, label, techniques=techniques)


# ---- drawing ------------------------------------------------------------------------------------
@dataclass
class VideoInfo:
    path: Path
    frames: int
    fps: float
    seconds: float
    """Render wall time."""
    bytes: int
    races: list[dict[str, Any]] = field(default_factory=list)
    """Label, outcome and finish time of each race drawn."""


def _ffmpeg() -> str | None:
    return shutil.which("ffmpeg")


def _technique_font(locale: str, fallback: Any) -> tuple[dict[str, str], Any]:
    from matplotlib import font_manager
    from PIL import ImageFont

    labels = skills.LABELS[locale]
    if locale == "en":
        return labels, fallback
    preferred = {
        "zh-TW": ("PingFang TC", "Microsoft JhengHei", "Noto Sans CJK TC", "STHeiti"),
        "zh-CN": ("PingFang SC", "Microsoft YaHei", "Noto Sans CJK SC", "STHeiti"),
        "ko": ("Apple SD Gothic Neo", "Malgun Gothic", "Noto Sans CJK KR", "NanumGothic"),
    }[locale]
    glyphs = set("".join(labels.values())) - {" "}

    def rank(path: str) -> int:
        name = Path(path).stem.lower().replace(" ", "").replace("-", "")
        return next(
            (i for i, family in enumerate(preferred) if family.lower().replace(" ", "") in name),
            len(preferred),
        )

    paths = {entry.fname for entry in font_manager.fontManager.ttflist}
    for path in sorted(paths, key=lambda path: (rank(path), path)):
        try:
            charmap = font_manager.get_font(path).get_charmap()
            if all(ord(char) in charmap for char in glyphs):
                return labels, ImageFont.truetype(path, fallback.size)
        except (OSError, ValueError, RuntimeError):
            continue
    log.warning("No font covers %s technique names; using English", locale)
    return skills.LABELS["en"], fallback


class _Painter:
    """The map and the HUD's fixed parts drawn once with matplotlib; each frame then copies that
    picture and draws karts, trails and HUD values on it with Pillow (about 1 ms a frame)."""

    BG, ROAD, WALL, PANEL, TEXT, DIM, LIT, CAP = (
        "#14171c",
        "#3b414d",
        "#9aa3b2",
        "#1b1f26",
        "#e8ecf2",
        "#5b6372",
        "#ffb84d",
        "#262b34",
    )

    def __init__(
        self,
        track_map: TrackMap,
        races: Sequence[Trajectory],
        *,
        height: int,
        trail_ms: float,
        title: str,
    ) -> None:
        import matplotlib
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.collections import PolyCollection
        from matplotlib.figure import Figure
        from PIL import ImageFont

        self.races, self.trail_ms = list(races), trail_ms
        self.speeds = [r.speed_kmh() for r in self.races]
        self.progress = [track_map.progress(r.xy) for r in self.races]
        self.lap_length = track_map.lap_length or 1.0
        self.laps = races[0].laps or track_map.laps
        height = max(240, height - height % 2)
        width = round(height * 16 / 9)
        width -= width % 2
        self.size = (width, height)
        self.unit = height / 720  # layout is designed at 720 px
        dpi = 100
        fig = Figure(figsize=(width / dpi, height / dpi), dpi=dpi, facecolor=self.BG)
        canvas = FigureCanvasAgg(fig)
        self.split = split = round(height)  # the map is the left square
        ax = fig.add_axes((0.0, 0.0, split / width, 1.0))
        ax.set_facecolor(self.BG)
        ax.set_axis_off()
        x0, x1, y0, y1 = track_map.bounds(np.vstack([r.xy for r in self.races]))
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        half = max(x1 - x0, y1 - y0) / 2 * 1.04 + 5
        ax.set_xlim(cx - half, cx + half)
        ax.set_ylim(cy - half, cy + half)
        ax.set_aspect("equal")
        lw = 72 / dpi * self.unit  # points per 720p pixel
        if track_map.floor.size:
            road = PolyCollection(
                list(track_map.floor),
                facecolors=self.ROAD,
                edgecolors=self.ROAD,
                linewidths=0.6 * lw,
            )
            ax.add_collection(road)
        if track_map.wall.size:
            walls = PolyCollection(
                list(track_map.wall),
                facecolors="none",
                edgecolors=self.WALL,
                linewidths=0.8 * lw,
                alpha=0.7,
            )
            ax.add_collection(walls)
        if len(track_map.centerline) > 1:
            closed = np.vstack([track_map.centerline, track_map.centerline[:1]])
            ax.plot(*closed.T, color=self.DIM, lw=0.8 * lw, ls=(0, (4, 6)), alpha=0.8)
        forward = track_map.start_forward / (np.hypot(*track_map.start_forward) or 1.0)
        across = np.array([-forward[1], forward[0]]) * 7.0
        line = np.array([track_map.start - across, track_map.start + across])
        ax.plot(*line.T, color="white", lw=3 * lw)
        for i, r in enumerate(self.races):
            ax.plot(*r.xy.T, color=COLORS[i % len(COLORS)], lw=1.0 * lw, alpha=0.28)
        # metres -> pixels (top-left origin), the same for x and y since the aspect is equal
        self.scale = height / (2 * half)
        self.origin = np.array([cx - half, cy + half])
        canvas.draw()
        self.base = np.asarray(canvas.buffer_rgba())[:, :, :3].copy()
        self.pixels = [self.to_px(r.xy) for r in self.races]
        self.kart_px = 18.0 * self.unit

        fonts = Path(matplotlib.get_data_path()) / "fonts" / "ttf"

        def font(size: float, bold: bool = False, mono: bool = False) -> Any:
            name = f"DejaVuSans{'Mono' if mono else ''}{'-Bold' if bold else ''}.ttf"
            return ImageFont.truetype(str(fonts / name), max(6, round(size * self.unit * 100 / 72)))

        self.font = font
        self.f_title, self.f_small = self.font(15, bold=True), self.font(9.5)
        self.f_clock, self.f_speed = self.font(42, bold=True, mono=True), self.font(28, bold=True)
        self.f_state, self.f_lap = self.font(13, bold=True), self.font(15)
        self.f_arrow, self.f_key, self.f_racer = (
            self.font(16, bold=True),
            self.font(12, bold=True),
            self.font(11),
        )
        # keys, laid out like the client's AI key overlay (查看跑法): arrows, Shift, Ctrl, Space
        w = 0.13
        self.keys: dict[str, tuple[float, float, float, str]] = {
            "up": (0.08 + w + 0.015, 0.33, w, "↑"),
            "left": (0.08, 0.245, w, "←"),
            "down": (0.08 + w + 0.015, 0.245, w, "↓"),
            "right": (0.08 + 2 * (w + 0.015), 0.245, w, "→"),
            "drift": (0.56, 0.33, 0.34, "SHIFT drift"),
            "boost": (0.56, 0.245, 0.34, "CTRL boost"),
        }
        main = self.races[0]
        if main.events:
            self.technique_names, self.technique_font = _technique_font(
                main.technique_locale, self.f_state
            )
        if any(8 in keys for keys in main.held_keys) or any(
            action_ids.decode(int(a))[4] for a in np.unique(self.races[0].actions)
        ):
            self.keys["exceed"] = (0.56, 0.16, 0.34, "SPACE exceed")  # only when the run uses it
        self.keys_known = bool(len(main.actions) or main.held_keys)
        self._texts: dict[tuple[str, int, str, str], tuple[Any, int, int]] = {}
        self._caps: dict[tuple[str, bool], Any] = {}
        self._static_hud(title)

    # -- geometry ---------------------------------------------------------------------------------
    def to_px(self, xy: NDArray[np.float64]) -> NDArray[np.float64]:
        p = (np.asarray(xy, dtype=np.float64) - self.origin) * self.scale
        return p * np.array([1.0, -1.0])

    def hud_xy(self, fx: float, fy: float) -> tuple[float, float]:
        """HUD layout fractions (x right, y up) -> pixels."""
        width, height = self.size
        return self.split + fx * (width - self.split), (1.0 - fy) * height

    def _box(self, fx: float, fy: float, fw: float, fh: float) -> list[float]:
        x0, y1 = self.hud_xy(fx, fy)
        x1, y0 = self.hud_xy(fx + fw, fy + fh)
        return [x0, y0, x1, y1]

    def _static_hud(self, title: str) -> None:
        from PIL import Image, ImageDraw

        image = Image.fromarray(self.base)
        draw = ImageDraw.Draw(image)
        width, height = self.size
        draw.rectangle([self.split, 0, width, height], fill=self.PANEL)
        draw.text(self.hud_xy(0.08, 0.93), title, font=self.f_title, fill=self.TEXT, anchor="ls")
        draw.text(
            self.hud_xy(0.08, 0.885),
            "top-down replay, drawn locally from your KartSim files",
            font=self.f_small,
            fill=self.DIM,
            anchor="ls",
        )
        draw.rectangle(self._box(0.08, 0.475, 0.84, 0.018), fill="#2c323c")
        if not self.keys_known:
            draw.text(
                self.hud_xy(0.08, 0.2),
                "keys unknown: a ghost file has no inputs",
                font=self.f_small,
                fill=self.DIM,
                anchor="ls",
            )
        for i in range(len(self.races)):
            y = 0.085 - i * 0.04
            draw.rectangle(self._box(0.08, y - 0.012, 0.03, 0.024), fill=COLORS[i % len(COLORS)])
        self.base_image = image

    # -- per frame --------------------------------------------------------------------------------
    def _progress(self, i: int, t_ms: float) -> float:
        return float(np.interp(t_ms, self.races[i].t_ms, self.progress[i]))

    def _racer_line(self, i: int, t_ms: float) -> str:
        r = self.races[i]
        if r.finish_ms is not None and t_ms >= r.finish_ms:
            result = format_clock(r.finish_ms)
            if i and self.races[0].finish_ms is not None:
                result += f"  ({(r.finish_ms - self.races[0].finish_ms) / 1000:+.3f} s)"
            return f"{r.label}  {result}"
        if r.finish_ms is None and t_ms >= r.t_ms[-1]:
            return f"{r.label}  {r.outcome}"
        lap = min(self.laps, int(max(0.0, self._progress(i, t_ms)) // self.lap_length) + 1)
        return f"{r.label}  lap {lap}/{self.laps}"

    def frame(self, t_ms: float) -> bytes:
        """The picture at race time ``t_ms`` as packed RGB bytes."""
        return self.image(t_ms).tobytes()

    def _text(
        self, image: Any, xy: tuple[float, float], text: str, font: Any, fill: str, anchor: str
    ) -> None:
        """Paste ``text`` rendered once and cached: FreeType is most of a frame's cost otherwise."""
        from PIL import Image, ImageDraw

        if not text:
            return
        key = (text, id(font), fill, anchor)
        cached = self._texts.get(key)
        if cached is None:
            x0, y0, x1, y1 = font.getbbox(text, anchor=anchor)
            patch = Image.new("RGBA", (max(1, x1 - x0), max(1, y1 - y0)), (0, 0, 0, 0))
            ImageDraw.Draw(patch).text((-x0, -y0), text, font=font, fill=fill, anchor=anchor)
            cached = self._texts[key] = (patch, x0, y0)
            if len(self._texts) > 4096:
                self._texts.clear()
        patch, x0, y0 = cached
        image.paste(patch, (round(xy[0] + x0), round(xy[1] + y0)), patch)

    def _clock(self, image: Any, xy: tuple[float, float], text: str) -> None:
        """The race clock, glyph by glyph (the font is monospaced, so each glyph is cached)."""
        advance = self.f_clock.getlength("0")
        for k, ch in enumerate(text):
            self._text(image, (xy[0] + k * advance, xy[1]), ch, self.f_clock, self.TEXT, "ls")

    def _key(self, image: Any, name: str, on: bool) -> None:
        from PIL import Image, ImageDraw

        fx, fy, fw, label = self.keys[name]
        box = [round(v) for v in self._box(fx, fy, fw, 0.075)]
        cached = self._caps.get((name, on))
        if cached is None:
            w, h = box[2] - box[0] + 1, box[3] - box[1] + 1
            cached = Image.new("RGB", (w, h), self.PANEL)
            draw = ImageDraw.Draw(cached)
            draw.rounded_rectangle(
                [0, 0, w - 1, h - 1],
                radius=4 * self.unit,
                fill=self.LIT if on else self.CAP,
                outline="#3a414d",
            )
            draw.text(
                (w / 2, h / 2),
                label,
                font=self.f_arrow if len(label) == 1 else self.f_key,
                fill=self.BG if on else self.DIM,
                anchor="mm",
            )
            self._caps[(name, on)] = cached
        image.paste(cached, (box[0], box[1]))

    def image(self, t_ms: float) -> Any:
        """The picture at race time ``t_ms`` (a ``PIL.Image``)."""
        from PIL import ImageDraw

        image = self.base_image.copy()
        draw = ImageDraw.Draw(image)
        # karts, the primary race drawn last so it stays on top
        for i in reversed(range(len(self.races))):
            r, px = self.races[i], self.pixels[i]
            tt = min(t_ms, r.end_ms + 500) if r.finish_ms is not None else t_ms
            lo = int(np.searchsorted(r.t_ms, tt - self.trail_ms))
            hi = int(np.searchsorted(r.t_ms, tt))
            pos = np.array([np.interp(tt, r.t_ms, px[:, 0]), np.interp(tt, r.t_ms, px[:, 1])])
            heading = -float(np.interp(tt, r.t_ms, r.heading))  # y points down in pixels
            color = COLORS[i % len(COLORS)]
            trail = [tuple(p) for p in px[lo:hi]] + [tuple(pos)]
            if len(trail) > 1:
                draw.line(trail, fill=color, width=max(2, round(4 * self.unit)), joint="curve")
            shape = kart_shape(pos, heading, self.kart_px)
            draw.polygon([tuple(p) for p in shape], fill=color, outline="white")
        main = self.races[0]
        live = 0 < t_ms < main.end_ms
        self._clock(image, self.hud_xy(0.08, 0.74), format_clock(min(max(t_ms, 0.0), main.end_ms)))
        kmh = float(np.interp(min(t_ms, main.end_ms), main.t_ms, self.speeds[0])) if t_ms > 0 else 0
        self._text(image, self.hud_xy(0.08, 0.64), f"{kmh:.0f} km/h", self.f_speed, self.TEXT, "ls")
        if live:
            event = skills.active(main.events, t_ms)
            state = self.technique_names[event.kind] if event else state_text(main.status_at(t_ms))
            self._text(
                image,
                self.hud_xy(0.08, 0.585),
                state,
                self.technique_font if event else self.f_state,
                self.LIT,
                "ls",
            )
        total = self.lap_length * self.laps
        progress = min(max(0.0, self._progress(0, min(t_ms, main.end_ms))) / total, 1.0)
        finished = main.finish_ms is not None and t_ms >= main.finish_ms
        lap = min(self.laps, int(progress * total // self.lap_length) + 1)
        text = "FINISH" if finished else f"LAP {lap}/{self.laps}   {progress * 100:4.1f} %"
        self._text(image, self.hud_xy(0.08, 0.515), text, self.f_lap, self.TEXT, "ls")
        if finished:
            progress = 1.0
        if progress > 0:
            draw.rectangle(self._box(0.08, 0.475, 0.84 * progress, 0.018), fill=COLORS[0])
        held = main.keys_at(t_ms) if live else keys_text(None)
        if not self.keys_known and live:
            held["drift"] = bool(main.status_at(t_ms) & DRIFTING)
        for name in self.keys:
            self._key(image, name, held.get(name, False))
        for i in range(len(self.races)):
            line = self._racer_line(i, t_ms)
            self._text(
                image, self.hud_xy(0.13, 0.085 - i * 0.04), line, self.f_racer, self.TEXT, "lm"
            )
        return image


def render(
    races: Trajectory | Sequence[Trajectory],
    track_map: TrackMap,
    out: str | Path = "race.mp4",
    *,
    fps: float = 20.0,
    speed: float = 1.0,
    height: int = 540,
    start_s: float | None = None,
    duration_s: float | None = None,
    trail_s: float = 3.0,
    title: str | None = None,
) -> VideoInfo:
    """Draw ``races`` (the first one gets the HUD) on ``track_map`` into an MP4, or a GIF.

    ``out`` ending in ``.gif``, or no ``ffmpeg`` on PATH, writes a GIF (at most 12 fps, half size).
    ``start_s`` / ``duration_s`` pick a window of race time; by default the whole race plus a
    second before START and two after the finish.
    """
    races = [races] if isinstance(races, Trajectory) else list(races)
    if not races:
        raise ValueError("nothing to render")
    out = Path(out)
    gif = out.suffix.lower() == ".gif"
    ffmpeg = _ffmpeg()
    if not gif and ffmpeg is None:
        out = out.with_suffix(".gif")
        gif = True
        log.warning("ffmpeg not found on PATH: writing %s instead", out)
    # until the last finisher (a race that never finishes would run to the 300 s limit)
    end = max([races[0].end_ms] + [r.end_ms for r in races if r.finish_ms is not None]) + 2000.0
    begin = -1000.0 if start_s is None else start_s * 1000.0
    if duration_s is not None:
        end = min(end, begin + duration_s * 1000.0)
    if gif:
        fps = min(fps, 12.0)
        height = min(height, 360)
    times = frame_times(begin, end, fps, speed)
    title = title if title is not None else track_map.track
    started = time.time()
    painter = _Painter(track_map, races, height=height, trail_ms=trail_s * 1000, title=title)
    out.parent.mkdir(parents=True, exist_ok=True)
    if gif:
        _write_gif(painter, times, out, fps)
    else:
        assert ffmpeg is not None
        _write_mp4(painter, times, out, fps, ffmpeg)
    elapsed = time.time() - started
    summary = [
        {
            "label": r.label,
            "outcome": r.outcome,
            "seconds": None if r.finish_ms is None else r.finish_ms / 1000,
        }
        for r in races
    ]
    info = VideoInfo(out, len(times), fps, elapsed, out.stat().st_size, summary)
    log.info(
        "rendered %s: %d frames in %.1f s (%.1f MB)", out, len(times), elapsed, info.bytes / 1e6
    )
    return info


def _write_mp4(
    painter: _Painter, times: NDArray[np.float64], out: Path, fps: float, ffmpeg: str
) -> None:
    width, height = painter.size
    command = [
        ffmpeg, "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", f"{fps:g}", "-i", "-",
        "-an", "-c:v", "libx264", *X264,
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out),
    ]  # fmt: skip
    with tempfile.TemporaryFile() as err:
        proc = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=err)
        assert proc.stdin is not None
        try:
            for t in times:
                proc.stdin.write(painter.frame(float(t)))
        except BrokenPipeError:
            pass
        finally:
            with contextlib.suppress(BrokenPipeError):
                proc.stdin.close()
            code = proc.wait()
        if code != 0:
            err.seek(0)
            message = err.read().decode(errors="replace")[-800:]
            raise RenderError(f"ffmpeg failed ({code}): {message}")


def _write_gif(painter: _Painter, times: NDArray[np.float64], out: Path, fps: float) -> None:
    from PIL import Image

    frames: list[Any] = []
    palette = None
    for t in times:
        rgb = painter.image(float(t))
        if palette is None:
            palette = rgb.quantize(colors=96)
        frames.append(rgb.quantize(palette=palette, dither=Image.Dither.NONE))
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=round(1000 / fps), loop=0)


def render_race(
    source: str | Path | Trajectory,
    out: str | Path = "race.mp4",
    *,
    track: str = "village_R01",
    versus: Sequence[str | Path | Trajectory] = (),
    labels: Sequence[str] = (),
    workspace: Workspace | None = None,
    techniques: bool = False,
    technique_locale: str = "zh-TW",
    **options: Any,
) -> VideoInfo:
    """Render a race to ``out``: ``source`` (and each ``versus`` race, drawn alongside) is a
    ``.ksv`` ghost, an actions ``.json`` (``kartsim-gym evaluate --actions``), a checkpoint
    (``best.pt``, ``model.zip``, ``hf://<repo>/<file>``) or a :class:`Trajectory`.

    ``options`` go to :func:`render` (``fps``, ``speed``, ``height``, ``start_s``, ``duration_s``,
    ``trail_s``, ``title``). Returns the written file (a GIF when ffmpeg is missing) and timings.
    """
    if workspace is None:
        from kartsim_gym import runtime

        workspace = runtime.workspace((track,))
    sources = [source, *versus]
    named = (list(labels) + [None] * len(sources))[: len(sources)]
    if technique_locale not in skills.LABELS:
        raise RenderError(f"unknown technique locale: {technique_locale}")
    races = [
        load_race(workspace, s, track, n, techniques=techniques and i == 0)
        for i, (s, n) in enumerate(zip(sources, named, strict=True))
    ]
    races[0].technique_locale = technique_locale
    return render(races, track_map(workspace, track), out, **options)
