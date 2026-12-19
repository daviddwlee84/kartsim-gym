"""Synthetic pre-action telemetry for the collection-only takeover scheduler."""

import pytest

from kartsim_gym.baselines.takeover import Takeover


def drive(t: Takeover) -> None:
    for i in range(33):
        assert not t.request(progress_m=100 + i, forward_kmh=112, wall=False)


def stall(t: Takeover, n: int, *, wall: bool = False) -> list[bool]:
    return [t.request(progress_m=132, forward_kmh=0, wall=wall) for _ in range(n)]


def test_spawn_grace_and_movement_relative_to_spawn() -> None:
    t = Takeover()
    assert not any(stall(t, 100, wall=True))
    assert not t.request(progress_m=136.9, forward_kmh=0, wall=True)
    t.reset()
    assert not t.request(progress_m=127, forward_kmh=0, wall=False)
    assert not any(stall(t, 31, wall=True))
    assert stall(t, 1, wall=True) == [True]


def test_fast_glance_and_continued_progress_do_not_trigger() -> None:
    t = Takeover()
    drive(t)
    for i in range(60):
        assert not t.request(progress_m=132, forward_kmh=145, wall=i == 30)
    for i in range(60):
        assert not t.request(progress_m=132 + i * 0.375, forward_kmh=42, wall=True)
    assert t.assisted_steps == t.bursts == 0


@pytest.mark.parametrize(("fast_steps", "trigger"), [(2, True), (3, False)])
def test_recent_wall_includes_only_last_twelve_samples(fast_steps: int, trigger: bool) -> None:
    t = Takeover()
    drive(t)
    assert not t.request(progress_m=132, forward_kmh=120, wall=True)
    for _ in range(fast_steps):
        assert not t.request(progress_m=132, forward_kmh=45, wall=False)
    assert not any(stall(t, 8))
    assert stall(t, 1) == [trigger]


def test_no_wall_requires_persistent_slow_progress() -> None:
    t = Takeover()
    drive(t)
    assert not any(stall(t, 24))
    assert not t.request(progress_m=132, forward_kmh=45, wall=False)
    assert not any(stall(t, 24))
    assert t.request(progress_m=131, forward_kmh=-10, wall=False)
    assert (t.bursts, t.assisted_steps, t.burst_remaining) == (1, 1, 23)
    # Recovery does not split a burst or extend it.
    for _ in range(23):
        assert t.request(progress_m=133, forward_kmh=100, wall=False)
    assert (t.burst_remaining, t.cooldown_remaining) == (0, 48)


@pytest.mark.parametrize("budget", [0, 1, 24, 25, 96])
def test_exact_bursts_cooldowns_and_episode_cap(budget: int) -> None:
    t = Takeover(max_assisted_steps=budget)
    drive(t)
    expected = [False] * 8
    for start in range(0, budget, 24):
        expected.extend([True] * min(24, budget - start) + [False] * 48)
    expected.extend([False] * 100)
    assert stall(t, len(expected), wall=True) == expected
    assert t.steps == 33 + len(expected)
    assert t.assisted_steps == budget
    assert t.bursts == (budget + 23) // 24
    assert t.burst_remaining == t.cooldown_remaining == 0


@pytest.mark.parametrize("budget", [1, 96])
def test_reset_during_cooldown_or_burst(budget: int) -> None:
    t = Takeover(max_assisted_steps=budget)
    for _ in range(2):
        drive(t)
        assert stall(t, 9, wall=True) == [False] * 8 + [True]
        t.reset()
        assert t.steps == t.bursts == t.assisted_steps == 0
        assert t.burst_remaining == t.cooldown_remaining == 0
    assert not any(stall(t, 100, wall=True))


@pytest.mark.parametrize("invalid", [-1, 1.5, True])
def test_invalid_budget(invalid: int) -> None:
    with pytest.raises(ValueError, match="max_assisted_steps"):
        Takeover(max_assisted_steps=invalid)


def test_nonfinite_sample_does_not_advance_state() -> None:
    t = Takeover()
    with pytest.raises(ValueError, match="finite"):
        t.request(progress_m=float("nan"), forward_kmh=0, wall=False)
    assert t.steps == 0
