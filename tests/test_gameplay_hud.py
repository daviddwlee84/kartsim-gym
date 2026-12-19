"""Align a recording clock with the pre-action timeline."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from kartsim_gym.techniques import TechniqueEvent


@pytest.fixture
def hud(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import gameplay_hud

    return gameplay_hud


def test_only_show_confirmed_events(hud):
    race = SimpleNamespace(
        end_ms=1000,
        events=[TechniqueEvent("cut", 0, 250, "example")],
        keys_at=lambda ms: {"up": True},
    )
    assert not any(hud.sample(race, 1.9, 2)[0].values())
    assert hud.sample(race, 2, 2) == ({"up": True}, None)
    assert hud.sample(race, 2.25, 2)[1] == "cut"
    assert hud.sample(race, 3, 2)[1] is None


def test_no_overwrite(hud, tmp_path):
    target = tmp_path / "original.mp4"
    target.write_bytes(b"original")
    with pytest.raises(ValueError, match="new MP4"):
        hud.overlay(target, tmp_path / "unused", target, 0)
    assert target.read_bytes() == b"original"
