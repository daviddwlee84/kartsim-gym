"""Track assignment, process lifecycle and equal-budget PPO training."""

from __future__ import annotations

import json
from contextlib import closing
from pathlib import Path

import numpy as np
import pytest

from kartsim_gym import KartSimVectorEnv, manifest, vector_env
from kartsim_gym.baselines.args import PpoArgs
from kartsim_gym.vector_env import assign_tracks

HOME = "village_R01"
OTHER = "village_R03"


def test_auto_workers_and_assignment() -> None:
    args = PpoArgs(track=HOME, extra_tracks=(OTHER, "forest_R02", "desert_R01"))
    assert [args.workers(n) for n in (2, 8, 10, 64)] == [4, 8, 8, 16]
    assert assign_tracks(HOME, args.extra_tracks, 8) == (HOME, *args.extra_tracks) * 2
    assert assign_tracks(HOME, (), 3) == (HOME,) * 3
    for extra, workers in [((HOME,), 2), ((OTHER,), 3), (("",), 2), ((OTHER,), 1)]:
        with pytest.raises(ValueError):
            assign_tracks(HOME, extra, workers)
    with pytest.raises(ValueError, match="positive"):
        PpoArgs(rounds=0).workers(4)
    with pytest.raises(ValueError, match="mutually exclusive"):
        PpoArgs(rounds=10, target_seconds=99).workers(4)


def test_weighted_workers() -> None:
    args = PpoArgs(extra_tracks=(OTHER, "forest_R02"), home_weight=3)
    assert args.workers(8) == 5
    assert (
        assign_tracks(HOME, args.extra_tracks, 10, 3) == (HOME, HOME, HOME, OTHER, "forest_R02") * 2
    )
    for workers, weight in [(8, 3), (3, 0), (3, -1)]:
        with pytest.raises(ValueError):
            assign_tracks(HOME, args.extra_tracks, workers, weight)
    with pytest.raises(ValueError):
        assign_tracks(HOME, (), 2, 2)


def test_partial_startup_closes_workers(monkeypatch) -> None:
    closed = []

    class Worker:
        def __init__(self, workspace, track, *args, **kwargs):
            self.track = track
            if track == OTHER:
                raise RuntimeError("unsupported scene")

        def close(self):
            closed.append(self.track)

    monkeypatch.setattr(vector_env, "KRL1Process", Worker)
    env = KartSimVectorEnv(HOME, extra_tracks=(OTHER,), num_workers=2, workspace=object())
    with pytest.raises(RuntimeError, match="unsupported scene"):
        env.reset()
    assert closed == [HOME] and env.workers == []


@pytest.mark.kartsim
def test_mixed_workers_match_standalone(workspace) -> None:
    from kartsim_gym.backend import KRL1Process

    if not workspace.is_ready(OTHER):
        pytest.skip(f"prepare {OTHER} for mixed-track integration")
    with closing(
        KartSimVectorEnv(
            HOME, extra_tracks=(OTHER,), num_workers=2, envs_per_worker=2, workspace=workspace
        )
    ) as env:
        obs, _ = env.reset(seed=7)
        np.testing.assert_equal(env.worker_tracks, (HOME, OTHER))
        processes = manifest.describe_vector_env(env, "mixed")["processes"]
        assert [(p["track"], p["laps"], p["seed"]) for p in processes] == [
            (HOME, 2, 700),
            (OTHER, 1, 701),
        ]
        actual = env.step(np.array([[0, 1, 0, 0, 0]] * 4))[0]
        for i, track in enumerate((HOME, OTHER)):
            with KRL1Process(workspace, track, 2, 700 + i, env.config) as ref:
                part = slice(2 * i, 2 * i + 2)
                np.testing.assert_array_equal(obs[part], ref.reset())
                np.testing.assert_array_equal(
                    actual[part], ref.step(np.array([3, 3], np.uint8)).obs
                )


@pytest.mark.kartsim
def test_fixed_rounds(workspace, tmp_path: Path) -> None:
    pytest.importorskip("torch")
    from kartsim_gym.baselines import ppo

    if not workspace.is_ready(OTHER):
        pytest.skip(f"prepare {OTHER} for mixed-track integration")
    args = PpoArgs(
        track=HOME,
        extra_tracks=(OTHER,),
        rounds=3,
        home_weight=2,
        minutes=0,
        out=tmp_path,
        num_workers=3,
        envs_per_worker=2,
        threads=1,
        rollout=8,
        minibatch=32,
        epochs=1,
    )
    result = ppo.train(args)
    assert result["rounds"] == 3 and result["decisions_by_track"] == {HOME: 96, OTHER: 48}
    meta = json.loads((tmp_path / "manifest.json").read_text())
    assert [t["id"] for t in meta["training_tracks"]] == [HOME, OTHER]
    assert all(t["track_1s_sha256"] for t in meta["training_tracks"])
    assert [e["label"] for e in meta["envs"] if e["mode"] == "train"] == ["base", "pace", "polish"]
    _, checkpoint = ppo.load(tmp_path / "last.pt")
    assert checkpoint["kartsim_gym"]["training_tracks"] == (HOME, OTHER)


def test_study_design(tmp_path, monkeypatch) -> None:
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import compare_tracks as study

    init = tmp_path / "init.pt"
    arms = {}
    for group in ("scale", "strategy", "rehearsal"):
        arms.update(study.plan(init, tmp_path, group, 250, 1, 2))
    assert len(arms) == 5
    for name, args in arms.items():
        assert args.num_workers * args.envs_per_worker * args.rollout * args.rounds == 10_240_000
        assert (args.init is None) == (name == "scratch")
        assert len(args.extra_tracks) == (3 if name == "four" else 7)
        assert args.home_weight == (3 if name == "rehearsal" else 1)
    pair = study.plan(init, tmp_path, "expert", 64, 1, 2)
    assert pair["single"].extra_tracks == ()
    assert pair["eight"].extra_tracks == study.EXPANDED
    for args in pair.values():
        assert args.init == init and args.seed == 1 and args.engine == "native"
        assert args.chain == "race" and args.lr == 1e-4
        assert args.num_workers * args.envs_per_worker * args.rollout * args.rounds == 2_621_440
    karts = study.plan(init, tmp_path, "karts", 16, 1, 2)
    for name, args in karts.items():
        assert args.workers(8) == 24 and args.envs_per_worker == 4
        assert args.extra_tracks == study.EXPANDED
        assert args.extra_karts == ((1398, 83) if name == "mixed_karts" else ())
        assert args.num_workers * args.envs_per_worker * args.rollout * args.rounds == 393_216
    assert arms["scratch"].chain == arms["curriculum"].chain == "kartsim"
    assert arms["eight"].chain == arms["rehearsal"].chain == "race"
    monkeypatch.setattr(study, "EXPANDED", ("village_R12",))
    with pytest.raises(ValueError, match="benchmark tracks"):
        study.plan(init, tmp_path, "scale", 250, 1, 2)


def test_diagnostic_terminal_alignment(monkeypatch) -> None:
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import diagnose

    from kartsim_gym import EnvConfig, observation

    class OneStep:
        config = EnvConfig()

        def reset(self, seed):
            assert seed == 1000
            return np.zeros(82), {}

        def step(self, choice):
            assert choice.tolist() == [2, 1, 1, 0, 0]
            obs = np.zeros(82)
            obs[observation.index("forward_speed")] = -0.5
            obs[observation.index("wall_contact")] = 1
            return obs, 0.0, True, False, {"progress": 12, "outcome": "noProgress"}

        def close(self):
            pass

    monkeypatch.setattr(diagnose, "KartSimEnv", lambda *a, **kw: closing(OneStep()))
    rows, meta = diagnose.trace(lambda obs: np.array([[2, 1, 1, 0, 0]]), "village_R01_rvs")
    assert len(rows) == 1 and rows[0]["forward_kmh"] == -108
    assert rows[0]["steer"] == 2 and rows[0]["drift"] == 1 and not rows[0]["drifting"]
    assert meta["first_wall_s"] == 0.032 and meta["outcome"] == "noProgress"
