"""Check direction semantics, timestamps and early stopping without private kart profiles."""

from contextlib import nullcontext
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

from kartsim_gym import observation


@pytest.fixture
def probe(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1]))
    from scripts import reverse_probe

    return reverse_probe


@pytest.mark.parametrize(("reverse", "accel"), [(False, 1), (False, 2), (True, 2)])
def test_probe_measure(probe, monkeypatch, reverse, accel):
    env = Mock()
    obs = np.zeros(82, np.float32)
    obs[observation.index("gate0_forward")] = -1 if reverse else 1
    env.reset.return_value = (obs, {})

    def make(track, *, config, **kwargs):
        assert config.kart == 51167 and config.reverse_start is reverse
        assert config.start_section == 0 and not config.flying_start and config.official == 0
        return nullcontext(env)

    monkeypatch.setattr(probe, "KartSimEnv", make)
    wrong = not reverse and accel == 2
    obs[0] = 0.5 if accel == 1 else -0.5
    env.step.return_value = (
        obs,
        0,
        wrong,
        False,
        {"progress": -45 if wrong else 15, "outcome": "stuck" if wrong else "running"},
    )
    samples = probe.measure(None, 51167, reverse, accel)
    env.step.assert_called_with([0, accel, 0, 0, 0])
    assert [r["time_s"] for r in samples] == ([0.032] if wrong else [2.4, 3.2])
    assert samples[0]["forward_kmh"] == (108 if accel == 1 else -108)
    assert samples[-1]["progress_m"] == (-45 if wrong else 15)


def test_refuse_overwrite(probe, tmp_path):
    with pytest.raises(FileExistsError):
        probe.probe(tmp_path)
