from __future__ import annotations

import math
from dataclasses import replace

import pytest

from kartsim_gym.techniques import LABELS, Sample, active, detect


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
    assert "mini" in kinds(missing) and "link" not in kinds(missing)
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
