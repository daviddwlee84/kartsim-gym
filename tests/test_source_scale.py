from dataclasses import asdict
from pathlib import Path

import pytest


@pytest.fixture
def study(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import source_scale

    return source_scale


@pytest.mark.parametrize("seed", [151, 152, 153])
def test_only_track_count_changes(study, tmp_path, seed):
    tracks = tuple(f"example_R{i:02d}" for i in range(16))
    arms = study.configs(seed, tmp_path, tracks)
    assert list(arms) == (["eight", "sixteen"] if seed % 2 else ["sixteen", "eight"])
    left, right = arms["eight"], arms["sixteen"]
    assert left.init is None and left.seed == seed
    assert (left.track, *left.extra_tracks) == tracks[:8]
    assert (right.track, *right.extra_tracks) == tracks
    assert {k for k, v in asdict(left).items() if getattr(right, k) != v} == {"extra_tracks", "out"}
    assert left.num_workers == 16 and left.envs_per_worker == 10
    assert left.rounds * left.num_workers * left.envs_per_worker * left.rollout == 5242880


def test_reject_unregistered_sources(study, tmp_path):
    with pytest.raises(ValueError, match="unique"):
        study.configs(151, tmp_path, ("duplicate",) * 16)
