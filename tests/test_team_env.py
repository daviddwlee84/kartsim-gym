"""Exercise team events on the installed JS physics, without a lobby."""

import os

import pytest

from kartsim_gym.pack_env import TeamRaceEnv


@pytest.mark.parametrize("teams", [(0,), (1, 1), (0, 2), (0, 0, 0, 0, 0, 1), (True, 0)])
def test_invalid_teams(teams):
    with pytest.raises(ValueError, match="two teams"):
        TeamRaceEnv(teams=teams)


@pytest.mark.kartsim
def test_roster(workspace):
    with TeamRaceEnv(workspace=workspace, teams=(1, 0, 1, 1, 0)) as env:
        obs, info = env.reset()
        assert obs["teammates"].sum(1).tolist() == [2, 1, 2, 2, 1]
        assert not (obs["teammates"] & ~obs["mask"]).any()
        assert not info["team_fills"].any() and not obs["blue_slots"].any()


@pytest.mark.kartsim
@pytest.mark.parametrize("mode", ["full", "off", "isolated"])
def test_shared_gauge(workspace, mode):
    path = os.environ.get("KARTSIM_GYM_PARITY_CHECKPOINT")
    if not path:
        pytest.skip("needs a local home expert")
    torch = pytest.importorskip("torch")
    from kartsim_gym.baselines import ppo
    from kartsim_gym.cli.commands import _resolve_checkpoint

    torch.set_num_threads(1)
    drive = ppo.load(_resolve_checkpoint(path))[0].eval().as_policy(True)
    with TeamRaceEnv(
        workspace=workspace,
        shared_gauge=mode != "off",
        collisions=mode != "isolated",
        slipstream=mode != "isolated",
        max_steps=2500 if mode == "isolated" else 9375,
    ) as env:
        obs, info = env.reset()
        locked = converted = False
        while obs["active"].any():
            a = drive(obs["state"]).copy()
            a[~obs["active"]] = 0
            if mode == "isolated":
                a[1:] = 0
            obs, _, _, _, info = env.step(a)
            locked |= bool(obs["blue_locked"].any())
            converted |= bool(obs["blue_slots"].any())
            if mode == "isolated":
                assert not info["team_target"][1::2].any() and not obs["team_gauge"][1::2].any()
                assert info["team_fills"][0] == info["team_fills"][2]
            assert not (obs["teammates"] & ~obs["mask"]).any()
        print(
            mode,
            "finish",
            info["finished"],
            "ms",
            info["race_ms"],
            "fills",
            info["team_fills"],
            "uses",
            info["blue_uses"],
            "contact",
            info["contacts"],
        )
        if mode == "off":
            assert not (locked or converted or info["team_fills"].any() or info["blue_uses"].any())
        elif mode == "isolated":
            assert info["team_fills"][2] > 0 and not info["team_fills"][1::2].any()
        else:
            assert (
                locked
                and converted
                and info["team_fills"].min() > 0
                and info["blue_uses"].sum() > 0
            )
        obs, info = env.reset()
        assert not info["team_target"].any() and not info["blue_uses"].any()
        assert not obs["team_gauge"].any() and not info["team_fills"].any()
