"""A tiny benchmark subset in the real simulator (JS engine; needs `kartsim-gym setup`)."""

from __future__ import annotations

import numpy as np
import pytest

from kartsim_gym import benchmark
from kartsim_gym.benchmark import Task

pytestmark = pytest.mark.kartsim

TRACK = "village_R01"


def steer_on_rays(obs: np.ndarray) -> np.ndarray:
    """Hold forward and steer toward the longer side ray: a crude, deterministic driver."""
    obs = np.asarray(obs).reshape(-1, 82)
    left, right = obs[:, 58 + 2], obs[:, 58 + 8]  # ray-40 / ray+40 distances
    steer = np.where(left > right + 0.05, 1, np.where(right > left + 0.05, 2, 0))
    out = np.zeros((len(obs), 5), dtype=np.int64)
    out[:, 0], out[:, 1] = steer, 1
    return out


def test_tiny_subset_is_reproducible(workspace, tmp_path) -> None:
    suite = benchmark.Suite(
        "integration",
        TRACK,
        (
            Task("random-start", "start", 200, start="standing", deterministic=2),
            Task("action-delay", "disturbance", 700, disturbance="delay", params={"delay": 2}),
        ),
    )
    make = benchmark.kartsim_env_factory(workspace, "js")
    first = benchmark.run(suite, steer_on_rays, None, make, seed_policy=None)
    again = benchmark.run(suite, steer_on_rays, None, make, seed_policy=None)
    for a, b in zip(first, again, strict=True):
        assert [e.to_json() for e in a.episodes] == [e.to_json() for e in b.episodes]
    episodes = [e for r in first for e in r.episodes]
    assert all(e.engine == "js" and e.decisions > 0 for e in episodes)
    assert all(0.0 <= e.completion <= 1.0 for e in episodes)
    assert first[0].process and first[0].process["argv"][4] == "train"
    doc = benchmark.report(suite, first, policy={"spec": "steer_on_rays"})
    assert benchmark.validate(doc) == []
    json_path, md_path = benchmark.write(tmp_path, doc)
    assert json_path.is_file() and "random-start" in md_path.read_text("utf-8")
