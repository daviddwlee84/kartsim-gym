from __future__ import annotations

import pytest

from kartsim_gym.config import PRESETS, EnvConfig, preset


def test_default_argv_matches_worker_layout() -> None:
    argv = EnvConfig().argv("village_R01-track.1s", 32, 7, "train", 2)
    assert len(argv) == 34  # env-server slots 0..33; optional slots follow only when used
    assert argv[:9] == [
        "village_R01-track.1s",
        "practiceV1-param.xml",
        "32",
        "7",
        "train",
        "2",
        "1000",
        "0.25",
        "2",
    ]
    assert argv[9:14] == ["0.0", "0", "0.4", "-1", "0"]  # gauge, flying, wall, start section, kart
    assert argv[28:31] == ["0", "7", "国服"]


def test_eval_ignores_practice_rewards() -> None:
    argv = preset("pace").argv("t.1s", 1, 999, "eval", 2)
    assert argv[6] == str(int(300 / (2 * 0.016)))  # 300 s of game time
    assert argv[7] == "1"  # always the official start
    assert argv[9:12] == ["0.0", "0", "0.4"]
    assert len(argv) == 34


def test_weak_start_lands_in_slot_37() -> None:
    argv = preset("pace").argv("t.1s", 4, 1, "train", 2)
    assert len(argv) == 38 and argv[37] == "0.6" and argv[34:37] == ["", "", ""]
    assert argv[18] == "0.3"  # wall speed penalty
    assert argv[10] == "1"  # flying start


def test_episode_steps_follow_repeat() -> None:
    assert EnvConfig(repeat=1).resolved_episode_steps() == 2000
    assert EnvConfig(repeat=4).resolved_episode_steps() == 500
    assert EnvConfig(episode_steps=10).resolved_episode_steps() == 10


def test_presets() -> None:
    assert set(PRESETS) >= {"base", "pace", "polish", "default"}
    assert preset("base").gauge_reward == 100
    assert preset("base", repeat=1).repeat == 1
    with pytest.raises(ValueError):
        preset("nope")
