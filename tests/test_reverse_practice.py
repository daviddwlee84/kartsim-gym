"""Reverse practice changes the kart heading, not the route or the official start."""

from __future__ import annotations

import json

import numpy as np
import pytest

from kartsim_gym import backend, observation
from kartsim_gym.baselines.args import PpoArgs
from kartsim_gym.config import EnvConfig, preset


@pytest.mark.parametrize("stage", ["base", "pace", "polish"])
def test_reverse_argv(stage) -> None:
    cfg = preset(stage)
    reverse = cfg.replace(reverse_start=True)
    expected = cfg.argv("t.1s", 4, 7, "train", 2)
    assert expected[23] == "0"
    expected[23] = "1"
    assert reverse.argv("t.1s", 4, 7, "train", 2) == expected
    assert reverse.argv("t.1s", 1, 999, "eval", 2) == cfg.argv("t.1s", 1, 999, "eval", 2)


def test_reverse_is_a_training_flag() -> None:
    import tyro

    from kartsim_gym.cli.commands import TrainPpo

    assert tyro.cli(TrainPpo, args=["--kart", "51167"]).kart == 51167
    with pytest.raises(ValueError, match="--kart"):
        PpoArgs(kart=51167, config_overrides={"kart": 0}).workers(2)
    assert not TrainPpo().reverse_start
    assert tyro.cli(TrainPpo, args=["--reverse-start"]).reverse_start
    with pytest.raises(ValueError, match="--reverse-start"):
        PpoArgs(config_overrides={"reverse_start": 1.0}).workers(1)


def test_reverse_changes_only_accel_logits() -> None:
    torch = pytest.importorskip("torch")
    from kartsim_gym.baselines.ppo import Policy

    obs = torch.zeros(82)
    forward = Policy(hidden=16).actor(obs).tolist()
    reverse = Policy(hidden=16, reverse_start=True).actor(obs).tolist()
    assert forward[4:7] == [0.0, 1.5, -0.5]
    forward[4:7] = [-0.5, -1.0, 1.5]
    assert reverse == forward


@pytest.mark.kartsim
def test_reverse_reset(workspace) -> None:
    def reset(cfg, engine="js"):
        with backend.KRL1Process(workspace, "village_R01", 4, 7, cfg, engine=engine) as proc:
            assert proc.engine == engine
            return proc.reset()

    cfg = EnvConfig(official=0.0)
    forward = reset(cfg)
    reverse = reset(cfg.replace(reverse_start=True))
    gate = observation.index("gate0_forward")
    remaining = observation.index("km_to_finish")
    assert np.all(forward[:, gate] > 0)
    np.testing.assert_allclose(reverse[:, gate], -forward[:, gate])
    np.testing.assert_array_equal(reverse[:, remaining], forward[:, remaining])
    official = cfg.replace(official=1.0)
    assert reset(official).tobytes() == reset(official.replace(reverse_start=True)).tobytes()
    if workspace.native_binary.is_file():
        assert reset(cfg.replace(reverse_start=True), "native").tobytes() == reverse.tobytes()


@pytest.mark.kartsim
@pytest.mark.parametrize("resume", [False, True])
def test_reverse_warmup_and_checkpoint(workspace, tmp_path, monkeypatch, resume) -> None:
    torch = pytest.importorskip("torch")
    from kartsim_gym.baselines import ppo

    init = None
    if resume:
        init = tmp_path / "init.pt"
        torch.save({"policy": ppo.Policy().state_dict()}, init)

    accel = []
    step = ppo.KartSimVectorEnv.step

    def observe_step(env, actions):
        assert env.config.reverse_start
        accel.append(actions[:, 1].copy())
        return step(env, actions)

    def timed_race(policy, ws, track, config, *, engine):
        assert not config.reverse_start
        return ppo.Race("finished", 105.0, 7400.0, 1, actions=[3])

    monkeypatch.setattr(ppo.KartSimVectorEnv, "step", observe_step)
    monkeypatch.setattr(ppo, "race", timed_race)
    monkeypatch.setattr(ppo.runtime, "workspace", lambda tracks: workspace)
    args = PpoArgs(
        out=tmp_path,
        init=init,
        reverse_start=True,
        chain="base",
        rounds=1,
        num_workers=1,
        envs_per_worker=4,
        threads=1,
        rollout=2,
        epochs=1,
        lr=0.0,  # Isolate the initial weights from the PPO update.
    )
    ppo.train(args)
    policy, saved = ppo.load(tmp_path / "last.pt")
    assert saved["args"]["kart"] == 0
    payload = json.loads((tmp_path / "best_actions.json").read_text())
    assert payload["config"]["kart"] == 0 and not payload["config"]["reverse_start"]
    assert payload["actions"] == [3]
    logits = policy.actor(torch.zeros(82)).tolist()[4:7]
    warmup = accel[: -args.rollout]
    if resume:
        assert not warmup
        assert logits == [0.0, 1.5, -0.5]
    else:
        assert len(warmup) == 150
        assert np.mean(np.asarray(warmup) == 2) > 0.8
        assert logits == [-0.5, -1.0, 1.5]
