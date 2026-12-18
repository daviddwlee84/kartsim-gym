"""Exercise the clearance protocol without a checkpoint or simulator."""

from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from kartsim_gym import actions, observation


@pytest.fixture
def probe(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import clearance_probe

    return clearance_probe


def test_follow_uses_rays_and_reduces_speed(probe):
    obs = np.zeros((3, observation.OBS_DIM), dtype=np.float32)
    obs[:, probe.GATES[0]] = [0.5, 0]
    for i, angle in enumerate((-25, 25, 0)):
        obs[i, observation.index(f"ray{angle:+d}_distance")] = 1
    obs[:, probe.SPEED] = np.array([0, 20, 15.5]) / 60
    assert probe.follow(obs).tolist() == [[1, 1, 0, 0, 0], [2, 2, 0, 0, 0], [0, 0, 0, 0, 0]]


def test_first_episode_first_passage_and_strict_deadline(probe):
    initial = np.zeros((4, observation.OBS_DIM), dtype=np.float32)
    calls = 0

    def step(ids):
        nonlocal calls
        calls += 1
        assert ids.tolist() == [actions.FORWARD] * 4
        assert calls <= 375
        obs, final = initial.copy(), initial.copy()
        if calls == 1:
            # A finish short of the threshold, a clean crossing and two ongoing slots.
            final[0, probe.WALL] = 1
            return SimpleNamespace(
                obs=obs,
                final_obs=final,
                done=np.array([1, 0, 0, 0]),
                outcome=np.array([1, 0, 0, 0]),
                progress=np.array([99.9, 100, 0, 0]),
            )
        obs[:2, probe.WALL] = 1
        last = calls == 375
        final[2, probe.WALL] = 1
        return SimpleNamespace(
            obs=obs,
            final_obs=final,
            done=np.array([0, 0, 2 if last else 0, 0]),
            outcome=np.array([0, 0, 5 if last else 0, 0]),
            progress=np.array([120, 150, 100 if last else 0, 99]),
        )

    rows = probe.measure(SimpleNamespace(step=step), lambda obs: [[0, 1, 0, 0, 0]] * 4, initial)
    assert [row["clear"] for row in rows] == [False, True, True, False]
    assert [row["steps"] for row in rows] == [1, 1, 375, 375]
    assert rows[0]["first_wall"]["step"] == 1
    assert rows[1]["first_wall"] is None
    assert rows[2]["first_wall"]["step"] == 375
    assert rows[3]["first_wall"] is None


def test_pair_rejects_mismatched_starts_and_closes_workers(probe, monkeypatch):
    launched = closed = 0

    @contextmanager
    def worker(ws, track, slots, seed, config, engine):
        nonlocal launched, closed
        assert launched == closed
        assert (track, seed, engine) == (probe.TARGET, 42006, "native")
        assert config.official == 0 and config.start_section == 6 and config.flying_start
        assert config.decision_seconds() * config.episode_steps == 12
        launched += 1
        try:
            yield SimpleNamespace(reset=lambda: np.full((slots, observation.OBS_DIM), launched))
        finally:
            closed += 1

    monkeypatch.setattr(probe, "KRL1Process", worker)
    monkeypatch.setattr(probe, "measure", lambda *args: [])
    with pytest.raises(RuntimeError, match="unpaired"):
        probe.paired(None, None, 6, True, 42006)
    assert closed == 2
