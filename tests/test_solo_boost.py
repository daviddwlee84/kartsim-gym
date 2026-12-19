"""Do not mistake a different race or direct conversions for a solo team meter."""

from pathlib import Path

import pytest

from kartsim_gym.evaluate import Race


@pytest.fixture
def probe(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import solo_boost

    return solo_boost


@pytest.fixture
def race():
    return Race("finished", 0.032, 2.0, 1, actions=[8])


@pytest.fixture
def counters():
    return {
        "raceMs": 32,
        "decisions": 1,
        "team": False,
        "direct": False,
        "external": False,
        "peak": 0,
        "fills": 0,
        "blueTicks": 0,
        "lockedTicks": 0,
        "uses": 0,
    }


def test_verify(probe, race, counters):
    probe.check(race, race, counters, False)
    probe.check(race, race, {**counters, "team": True, "peak": 0.4}, True)
    with pytest.raises(ValueError, match="replay"):
        probe.check(race, Race("finished", 0.032, 2.0, 1, actions=[9]), counters, False)


@pytest.mark.parametrize("field", ["raceMs", "decisions", "direct", "external", "team", "uses"])
def test_reject(probe, race, counters, field):
    counters[field] = 2
    with pytest.raises(ValueError):
        probe.check(race, race, counters, False)
