"""Fixed track and kart assignments without starting KartSim."""

from __future__ import annotations

from contextlib import closing
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

from kartsim_gym import EnvConfig, KartSimVectorEnv, manifest, protocol, vector_env


def test_weighted_cartesian_product() -> None:
    with closing(
        KartSimVectorEnv(
            "home",
            extra_tracks=("away", "third"),
            home_weight=2,
            config=EnvConfig(kart=83),
            extra_karts=(0, 1398),
            num_workers=24,
            workspace=Mock(),
        )
    ) as env:
        assert env.worker_tracks == ("home", "home", "away", "third") * 6
        assert env.worker_karts == ((83,) * 4 + (0,) * 4 + (1398,) * 4) * 2
        env.workspace.kart_profiles.assert_not_called()


@pytest.mark.parametrize(
    "kart, extras", [(0, (0,)), (83, (1, 1)), (-1, (1,)), (0, (-1,)), (0, (1.5,))]
)
def test_invalid_karts(kart, extras) -> None:
    with pytest.raises(ValueError, match="kart IDs"):
        KartSimVectorEnv(
            config=EnvConfig(kart=kart), extra_karts=extras, num_workers=6, workspace=Mock()
        )


def test_incomplete_product() -> None:
    # Divisible by both dimensions, but not their product.
    with pytest.raises(ValueError, match="multiple"):
        KartSimVectorEnv(
            "home", extra_tracks=("away",), extra_karts=(83,), num_workers=2, workspace=Mock()
        )


@pytest.mark.parametrize("auto_setup", [True, False])
def test_profile_setup(monkeypatch, auto_setup) -> None:
    workspace = Mock()
    monkeypatch.setattr(vector_env.runtime, "workspace", workspace)
    with closing(
        KartSimVectorEnv(
            config=EnvConfig(kart=83), extra_karts=(1398,), num_workers=4, auto_setup=auto_setup
        )
    ) as env:
        assert env.worker_karts == (83, 1398, 83, 1398)
        if auto_setup:
            env.workspace.kart_profiles.assert_called_once_with((83, 1398))
        else:
            env.workspace.kart_profiles.assert_not_called()


class Worker:
    laps = 2
    engine = "js"
    closed = False

    def __init__(self, workspace, track, num_envs, seed, config, *, mode, **kwargs):
        self.num_envs = num_envs
        self.seed = seed
        self.argv = config.argv(f"{track}-track.1s", num_envs, seed, mode, self.laps)

    def reset(self):
        return np.zeros((self.num_envs, protocol.OBS_DIM), np.float32)

    def close(self):
        self.closed = True


def test_restart_and_manifest(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(vector_env, "KRL1Process", Worker)
    config = EnvConfig(kart=83, repeat=3, gauge_reward=10.0)
    with closing(
        KartSimVectorEnv(
            "home",
            extra_tracks=("away",),
            config=config,
            extra_karts=(0,),
            num_workers=4,
            envs_per_worker=2,
            workspace=Mock(),
        )
    ) as env:
        env.reset(seed=3)
        original = env.workers
        env.reset(seed=7)
        assert all(w.closed for w in original)
        assert env.config == config
        record = manifest.describe_vector_env(env, "mixed")
        path = manifest.write(
            tmp_path / "manifest.json", {"format": manifest.FORMAT, "envs": [record]}
        )
        saved = manifest.load(path)["envs"][0]
        assert saved["config"]["kart"] == 83
        expected = [("home", 83), ("away", 83), ("home", 0), ("away", 0)]
        assert [(p["track"], p["kart"]) for p in saved["processes"]] == expected
        for i, (track, kart) in enumerate(expected):
            cfg = config.replace(kart=kart)
            name = f"{track}-track.1s"
            assert original[i].argv == cfg.argv(name, 2, 300 + i, "train", 2)
            proc = saved["processes"][i]
            assert proc["seed"] == 700 + i
            assert proc["argv"] == cfg.argv(name, 2, 700 + i, "train", 2)


def test_single_kart_keeps_manifest_shape(monkeypatch) -> None:
    monkeypatch.setattr(vector_env, "KRL1Process", Worker)
    monkeypatch.setattr(vector_env.runtime, "workspace", Mock())
    with closing(KartSimVectorEnv(config="base", num_workers=2)) as env:
        env.reset()
        assert env.worker_karts == (0, 0)
        env.workspace.kart_profiles.assert_not_called()
        assert all("kart" not in p for p in manifest.describe_vector_env(env, "base")["processes"])
