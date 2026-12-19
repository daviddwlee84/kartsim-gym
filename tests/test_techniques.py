from __future__ import annotations

import math
from dataclasses import replace

import pytest

from kartsim_gym.techniques import LABELS, Road, Sample, active, detect


def kinds(samples):
    return [e.kind for e in detect(samples)]


def test_locales_cover_the_same_ids():
    assert set(LABELS) == {"zh-TW", "zh-CN", "ko", "en"}
    assert all(
        names.keys() == LABELS["en"].keys() and all(names.values()) for names in LABELS.values()
    )
    assert LABELS["zh-TW"]["exceed"] == "開三段"
    assert LABELS["ko"]["mini"] == "순간 부스터"


def test_activation_not_button_and_cropped_timing():
    samples = [
        Sample(0, ((8, True),)),
        Sample(32, exceed=True),
        Sample(64, phase=10, exceed=True),
        Sample(96, phase=10),
    ]
    events = detect(samples)
    assert kinds(samples) == ["exceed", "dual"]
    assert active(events, 31) is None
    assert active(events, 32) == active(events, 800) == events[0]
    assert active(events, 832) == events[1]
    assert active(events, 864) is None


@pytest.mark.parametrize("side", [0, 1])
def test_short_snap_and_interruptions(side):
    enter = Sample(32, ((side, True), (4, True)), drifting=True, yaw_rate=1)
    exit_drift = Sample(192, ((4, False),))
    first = [Sample(0), enter, exit_drift]
    assert kinds(first) == ["short"]
    assert kinds([*first[:-1], replace(exit_drift, ms=353)]) == []
    second = [
        Sample(288, ((4, True),), drifting=True, yaw_rate=1),
        Sample(640, drifting=True, yaw_rate=2),
        Sample(720),
    ]
    assert kinds(first + second) == ["snap"]
    assert kinds([*first, Sample(224, interrupted=True), *second]) == ["short"]
    assert kinds([*first, Sample(224, ((side, False), (1 - side, True))), *second]) == ["short"]
    assert kinds([*first, replace(second[0], edges=()), *second[1:]]) == ["short"]


def sprays(link=True):
    counter = ((0, False), (1, True))
    tap = ((2, False), (2, True))
    return [
        Sample(0),
        Sample(32, ((2, True), (0, True), (4, True)), drifting=True, yaw_rate=2),
        Sample(320, ((4, False), *counter), drifting=True, yaw_rate=2),
        Sample(400),
        Sample(480, ((2, False), (1, False), (0, True), (4, True)), drifting=True, yaw_rate=1),
        Sample(576, counter + tap if link else tap + counter, phase=2, mini_remaining=0.5),
        Sample(608, ((4, False),), phase=2, mini_remaining=0.468),
        Sample(656, tap, phase=2, mini_remaining=0.5),
    ]


def test_link_vs_double_same_tick_and_missing_evidence():
    assert kinds(sprays()) == ["link"]
    assert kinds(sprays(False)) == ["double"]
    ambiguous = [replace(s, ordered=False) for s in sprays()]
    assert "link" not in kinds(ambiguous)
    missing = [*sprays()[:-1], Sample(656, phase=2, mini_remaining=0.42)]
    assert "single" in kinds(missing) and "link" not in kinds(missing)
    assert kinds([Sample(0), Sample(32, ((2, True),), phase=10)]) == ["dual"]


def test_chain_replaces_double():
    third = [
        Sample(704, ((2, False), (1, False), (0, True), (4, True)), drifting=True),
        Sample(768, ((0, False), (1, True))),
        Sample(832, ((2, True),), phase=2),
    ]
    assert "chain" not in kinds(sprays() + third)
    samples = [
        *sprays()[:-1],
        *third,
        Sample(864, ((2, False), (2, True)), phase=2, mini_remaining=0.5),
    ]
    assert kinds(samples) == ["chain"]


def test_spin_requires_braking_correction_and_no_crash():
    samples = [
        Sample(0),
        Sample(100, ((0, True), (4, True), (3, True)), drifting=True, yaw_rate=math.pi),
        *[Sample(i * 100, drifting=True, yaw_rate=math.pi) for i in range(2, 21)],
        Sample(2100, ((1, True),)),
    ]
    assert kinds(samples) == ["spin"]
    samples[9] = replace(samples[9], interrupted=True)
    assert "spin" not in kinds(samples)


def test_same_keys_different_road_and_charge():
    trace = [
        Sample(0),
        Sample(100, ((2, True), (0, True), (4, True)), drifting=True),
        Sample(200, ((4, False),), drifting=True, gauge=0.05),
        Sample(300, ((0, False), (1, True), (4, True)), drifting=True, gauge=0.15),
        Sample(400, gauge=0.17),
    ]
    straight = [Road(i * 6, 0, offset) for i, offset in enumerate([0, 1, 24, 17, 4])]
    assert [e.kind for e in detect(trace, straight)] == ["cut"]
    bend = [replace(r, heading=h) for r, h in zip(straight, [0, 0, 30, 15, 0], strict=True)]
    assert not detect(trace, bend)  # S bend: no net turn, but not a straight
    assert not detect([replace(s, gauge=0) for s in trace], straight)
    assert not detect(trace)
    assert not detect(
        [*trace[:3], replace(trace[3], edges=((0, False), (1, True))), trace[4]], straight
    )
    assert not detect([*trace[:3], replace(trace[3], interrupted=True), trace[4]], straight)
    split = [
        *trace[:4],
        Sample(400, gauge=0.16),
        Sample(416, ((4, False), (4, True)), drifting=True, gauge=0.17),
        Sample(616, gauge=0.18),
    ]
    assert [
        e.kind
        for e in detect(split, [*straight[:4], Road(24, 0, 16), Road(25, 0, 15), Road(37, 0, 3)])
    ] == ["cut"]


def test_drag_needs_sustained_bend_and_steering_input():
    trace = [
        Sample(0),
        Sample(100, ((2, True), (0, True), (4, True)), drifting=True),
        Sample(400, ((0, False),), drifting=True, gauge=0.12),
        Sample(700, ((0, True),), drifting=True, gauge=0.22),
        Sample(1000, gauge=0.31),
    ]
    bend = [Road(i * 13, i * 16, 22) for i in range(len(trace))]
    events = detect([*trace, Sample(1048, ((2, False), (2, True)), phase=2)], [*bend, bend[-1]])
    assert [e.kind for e in events] == ["drag", "single"]
    assert active(events, 1100) == events[0]
    assert active(events, 1350) == events[1]
    assert not detect(trace, [replace(r, heading=0) for r in bend])
    assert not detect([replace(s, edges=()) if s.ms == 700 else s for s in trace], bend)


def test_single_after_reentry_and_bare_mini():
    trace = [
        Sample(0),
        Sample(32, ((0, True), (4, True)), drifting=True),
        Sample(624, ((4, False),)),
        Sample(640, ((4, True),), drifting=True),
        Sample(672, ((2, True),), phase=2, drifting=True),
    ]
    assert kinds(trace) == ["single"]
    assert kinds(trace[-1:]) == ["mini"]
    assert kinds([*trace[:-1], replace(trace[-1], edges=())]) == ["mini"]


def test_single_takes_over_after_same_tick_route_label():
    from kartsim_gym.techniques import TechniqueEvent

    for move in ("cut", "drag"):
        events = [TechniqueEvent(move, 0, 700, "test"), TechniqueEvent("single", 0, 700, "test")]
        assert active(events, 999) == events[0]
        assert active(events, 1000) == events[1]


@pytest.mark.parametrize("side", [0, 1])
def test_drag_requires_inside_steering(side):
    trace = [
        Sample(0),
        Sample(100, ((2, True), (side, True), (4, True)), drifting=True),
        Sample(400, ((side, False),), drifting=True, gauge=0.12),
        Sample(700, ((side, True),), drifting=True, gauge=0.22),
        Sample(1000, gauge=0.31),
    ]
    bend = [Road(i * 13, i * 16 * (1 if side == 0 else -1), 22) for i in range(len(trace))]
    assert [e.kind for e in detect(trace, bend)] == ["drag"]
    assert not detect(trace, [replace(pt, heading=-pt.heading) for pt in bend])


def test_cut_respects_chord_order_and_is_not_counted_twice():
    trace = [
        Sample(0),
        Sample(100, ((2, True), (0, True), (4, True)), drifting=True),
        Sample(200, ((4, False),), drifting=True, gauge=0.05),
        Sample(300, ((0, False), (1, True), (4, True)), drifting=True, gauge=0.15),
        Sample(400, gauge=0.17),
    ]
    straight = [Road(i * 6, 0, v) for i, v in enumerate([0, 1, 24, 17, 4])]
    wrong = replace(trace[3], edges=((4, True), (0, False), (1, True)))
    assert not detect([*trace[:3], wrong, trace[-1]], straight)
    split = [
        *trace,
        Sample(416, ((4, False), (4, True)), drifting=True, gauge=0.17),
        Sample(616, gauge=0.18),
    ]
    labels = detect(split, [*straight, Road(25, 0, 15), Road(37, 0, 3)])
    assert [e.kind for e in labels].count("cut") == 1
