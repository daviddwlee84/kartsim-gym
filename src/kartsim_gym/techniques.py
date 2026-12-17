"""Race-clock technique detection. No drawing, simulator or video frame rate required."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import pairwise

from kartsim_gym import observation

# DrivingAction numbers, NOT flat policy action IDs.
KEYS = {0: "left", 1: "right", 2: "up", 3: "down", 4: "drift", 5: "boost", 8: "exceed"}
LABELS = {
    "zh-TW": {
        "start": "起步噴",
        "mini": "小噴",
        "dual": "雙重加速",
        "exceed": "開三段",
        "short": "小甩",
        "snap": "急抽",
        "double": "雙噴",
        "chain": "連噴",
        "link": "Link 噴",
        "spin": "360",
    },
    "zh-CN": {
        "start": "起步喷",
        "mini": "小喷",
        "dual": "双重加速",
        "exceed": "超越",
        "short": "点漂",
        "snap": "短漂接长漂",
        "double": "双喷",
        "chain": "连喷",
        "link": "Link 双喷",
        "spin": "360",
    },
    "ko": {
        "start": "출발 부스터",
        "mini": "순간 부스터",
        "dual": "듀얼 부스터",
        "exceed": "익시드",
        "short": "숏드립",
        "snap": "숏풀",
        "double": "순간 부스터 2회",
        "chain": "연속 순간 부스터",
        "link": "Link 연속 부스터",
        "spin": "360",
    },
    "en": {
        "start": "Start boost",
        "mini": "Mini boost",
        "dual": "Dual boost",
        "exceed": "Exceed",
        "short": "Short drift",
        "snap": "Short + long",
        "double": "Double mini",
        "chain": "Mini chain",
        "link": "Link boost",
        "spin": "360",
    },
}
Edge = tuple[int, bool]


@dataclass(frozen=True, slots=True)
class Sample:
    """Vehicle after applying edges. An empty edge list means no change."""

    ms: int
    edges: tuple[Edge, ...] = ()
    phase: int = 0
    exceed: bool = False
    mini_remaining: float = 0
    drifting: bool = False
    yaw_rate: float = 0
    interrupted: bool = False
    ordered: bool = True

    @classmethod
    def decision(cls, ms: int, obs: Sequence[float], edges: tuple[Edge, ...]) -> Sample:
        """Decode the *next* observation after a decision (kartrl.ts RlEnv.observe)."""

        def value(name: str) -> float:
            return float(obs[observation.index(name)])

        phase = next(
            (
                code
                for name, code in [
                    ("start_boost_phase", 1),
                    ("drift_boost_phase", 2),
                    ("dual_booster_phase", 10),
                ]
                if value(name)
            ),
            0,
        )
        return cls(
            ms,
            edges,
            phase,
            bool(value("exceed_active")),
            drifting=bool(value("drifting")),
            yaw_rate=3 * value("yaw_rate"),
            interrupted=bool(value("wall_contact")),
            ordered=False,
        )


@dataclass(frozen=True)
class TechniqueEvent:
    kind: str
    start_ms: int
    confirmed_ms: int
    evidence: str

    @property
    def end_ms(self) -> int:
        return self.confirmed_ms + 800


def active(events: Sequence[TechniqueEvent], ms: float) -> TechniqueEvent | None:
    """Pick one label without consulting later events, including in cropped clips."""
    return max(
        (e for e in events if e.confirmed_ms <= ms < e.end_ms),
        key=lambda e: (
            e.kind == "exceed",
            e.kind in {"spin", "snap", "double", "link", "chain"},
            e.confirmed_ms,
        ),
        default=None,
    )


@dataclass
class _Drift:
    start: int
    direction: int
    throttle: bool
    end: int = 0
    angle: float = 0
    travel: float = 0
    brake: bool = False
    counter: int = -1

    @property
    def short(self) -> bool:
        return 32 <= self.end - self.start <= 320 and 1 <= self.travel <= 30


def _combo(drifts: list[_Drift], fires: list[tuple[int, int]]) -> TechniqueEvent | None:
    """D1 D2 B1 [D3 B2 ...] Bn. Do not join isolated single exits."""
    count = len(fires)
    if not 2 <= count <= len(drifts):
        return None
    group = drifts[-count:]
    if not group[0].throttle or any(d.throttle for d in group[1:]):
        return None
    if any(d.direction != group[0].direction or d.counter < 0 or not d.end for d in group):
        return None
    if any(b.start - a.end > 350 for a, b in pairwise(group)):
        return None
    for i, drift in enumerate(group[1:]):
        if drift.start > fires[i][0] or (i and drift.start <= fires[i - 1][0]):
            return None
        if drift.counter >= fires[i + 1][1]:
            return None
    t = fires[-1][0]
    if t - group[-1].end > 500 or group[0].counter >= fires[0][1]:
        return None
    kind = "chain" if count > 2 else "link" if group[1].counter < fires[0][1] else "double"
    return TechniqueEvent(
        kind, group[0].start, t, "countersteer + repeated throttle and mini boosts"
    )


def detect(samples: Sequence[Sample]) -> list[TechniqueEvent]:
    """Use distinct physics drifts, not Shift taps. Thresholds are in ms and degrees."""
    events: list[TechniqueEvent] = []
    held: set[int] = set()
    drifts: list[_Drift] = []
    current: _Drift | None = None
    chain: list[tuple[int, int]] = []  # (effect time, throttle edge order)
    previous = Sample(0)
    shift_ms = -1000
    order = 0
    for s in samples:
        t = s.ms
        dt = max(0, t - previous.ms)
        throttle = -1
        order += 1
        for key, down in s.edges:
            if s.ordered:
                order += 1
            if down and key not in held:
                if key == 4:
                    shift_ms = t
                if key == 2:
                    throttle = order
                if (
                    drifts
                    and key in (0, 1)
                    and key != drifts[-1].direction
                    and drifts[-1].counter < 0
                ):
                    drifts[-1].counter = order
            if down:
                held.add(key)
            else:
                held.discard(key)
        if s.exceed and not previous.exceed:
            events.append(TechniqueEvent("exceed", t, t, "instant acceleration active"))
        if s.interrupted:
            current = None
            drifts.clear()
            chain.clear()
            shift_ms = -1000
        elif s.drifting:
            if not previous.drifting:
                steering = held & {0, 1}
                if len(steering) == 1 and t - shift_ms <= 120:
                    current = _Drift(t, next(iter(steering)), 2 in held)
                    drifts.append(current)
                    shift_ms = -1000
                else:
                    drifts.clear()
                    chain.clear()
            if current:
                delta = math.degrees(s.yaw_rate * dt / 1000)
                current.angle += delta
                current.travel += abs(delta)
                current.brake |= 3 in held
        elif current:
            current.end = t
            duration = t - current.start
            if current.short:
                events.append(TechniqueEvent("short", current.start, t, "short drift + small yaw"))
            elif (
                current.brake
                and duration <= 2000
                and 340 <= abs(current.angle) <= 380
                and current.travel - abs(current.angle) < 15
                and current.counter >= 0
            ):
                events.append(
                    TechniqueEvent("spin", current.start, t, "brake, countersteer, one rotation")
                )
            elif len(drifts) >= 2 and duration >= 400 and current.travel >= 30:
                first = drifts[-2]
                if (
                    first.short
                    and current.start - first.end <= 240
                    and first.direction == current.direction
                ):
                    events.append(
                        TechniqueEvent("snap", first.start, t, "short then long, same direction")
                    )
            current = None

        if s.phase != previous.phase or (
            s.phase == 2 and s.mini_remaining > previous.mini_remaining
        ):
            kind = {1: "start", 2: "mini", 10: "dual"}.get(s.phase)
            if kind:
                events.append(TechniqueEvent(kind, t, t, "physics phase or mini timer restart"))
            if kind == "mini":
                if not drifts or throttle < 0 or s.interrupted:
                    chain.clear()
                else:
                    if chain and t - chain[-1][0] > 600:
                        chain.clear()
                    chain.append((t, throttle))
                    combo = _combo(drifts, chain)
                    if combo:
                        events.append(combo)
        previous = s
    # A completed combination owns its component labels, but not unrelated boosts.
    combos = [e for e in events if e.kind in {"snap", "double", "chain", "link"}]
    return [
        e
        for e in events
        if not any(
            c.start_ms <= e.start_ms
            and e.confirmed_ms <= c.confirmed_ms
            and (
                e.kind == "short"
                or (c.kind != "snap" and e.kind == "mini")
                or (c.kind == "chain" and e.kind in {"double", "link", "chain"} and e != c)
            )
            for c in combos
        )
    ]
