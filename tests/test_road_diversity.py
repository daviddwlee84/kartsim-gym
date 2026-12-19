"""Both arms must see the same budget without touching a reserved theme."""

from pathlib import Path

import pytest


@pytest.fixture
def study(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import road_diversity

    return road_diversity


def test_balanced_training(study, tmp_path):
    from family_audit import POOL, RETIRED_THEMES

    from kartsim_gym.vector_env import assign_tracks

    assert set(study.BASE) == POOL
    assert all(t.split("_")[0] in RETIRED_THEMES for t in (*study.ADDED, study.DEV[-1]))
    for name, arm in study.plan(tmp_path / "init.pt", tmp_path, 51, 64).items():
        schedule = assign_tracks(arm.track, arm.extra_tracks, arm.workers(8), arm.home_weight)
        assert not set(schedule).intersection(study.DEV)
        assert len(set(schedule)) == (8 if name == "eight" else 16)
        assert arm.envs_per_worker * len(schedule) * arm.rollout * arm.rounds == 524288
        assert arm.init == tmp_path / "init.pt" and arm.seed == 51


def test_reject_overlap(study, tmp_path, monkeypatch):
    monkeypatch.setattr(study, "DEV", (*study.DEV[:-1], study.ADDED[0]))
    with pytest.raises(ValueError, match="overlap"):
        study.plan(tmp_path / "init.pt", tmp_path, 51, 64)


def test_starts_change_only_reset_distribution(study, tmp_path):
    from dataclasses import asdict

    arms = study.plan(tmp_path / "init.pt", tmp_path, 61, 128, True)
    assert set(arms) == {"default", "official75"}
    a, b = map(asdict, arms.values())
    assert a.pop("config_overrides") == {} and b.pop("config_overrides") == {"official": 0.75}
    assert a.pop("out") != b.pop("out") and a == b
    assert len(a["extra_tracks"]) == 15
    assert a["num_workers"] * a["envs_per_worker"] * a["rollout"] * a["rounds"] == 1048576
