from dataclasses import asdict
from pathlib import Path

import pytest


@pytest.mark.parametrize("seed", [151, 152, 153])
def test_equal_decisions_per_training_road(seed, tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import exposure

    tracks = tuple(f"test_R{i:02d}" for i in range(16))
    short = exposure.configs(seed, tmp_path, tracks)
    long = exposure.settings(seed, tmp_path, tracks)
    assert asdict(short["sixteen"]) | {"rounds": 256} == asdict(long)
    assert long.init is None
    for arm in (short["eight"], long):
        assert (
            arm.rounds
            * arm.rollout
            * arm.num_workers
            * arm.envs_per_worker
            // (len(arm.extra_tracks) + 1)
            == 655360
        )
