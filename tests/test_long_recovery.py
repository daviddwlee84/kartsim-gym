"""Exercise the post-recovery protocol without a simulator or checkpoint."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.fixture
def study(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import long_recovery

    return long_recovery


def test_first_contact_lag_and_slow_contact_have_independent_clocks(study):
    obs = np.zeros((8, 82), dtype=np.float32)
    obs[[2, 3, 5, 6, 7], study.WALL] = 1
    obs[3, study.SPEED] = -40 / 216
    obs[5, study.SPEED] = 19 / 216
    control = study.donor.Trace(
        None, [x.tobytes() for x in obs], [20, 120, 140, 145, 146, 147, 148]
    )
    clean = SimpleNamespace(progress=[20, 220, 239, 245])
    events = study.diagnose(control, clean, 1)
    assert events["milestone"] == 2
    assert events["first_wall"]["cut"] == 3
    assert events["first_wall"]["lag_m"] == 99
    assert events["first_lag"]["cut"] == 4
    assert events["trigger"]["cut"] == 5
    assert events["trigger"]["lag_m"] is None
    control.observations[5:7] = [obs[0].tobytes()] * 2
    assert study.diagnose(control, clean, 1)["trigger"] is None  # terminal auto-reset


@pytest.mark.parametrize("cut", [None, 4])
def test_release_only_clears_live_steering_for_eight_commands(study, cut):
    live = np.array([[3, 2, 1, 0, 1]])
    release = study.Release(lambda _: live, 2, cut)
    for i in range(2, 14):
        expected = 0 if cut and 4 <= i < 12 else 3
        assert release(None).tolist() == [[expected, 2, 1, 0, 1]]
    assert release.changed == (8 if cut else 0)
    assert live[0, 0] == 3


def test_prefix_includes_trigger_observation_and_entire_no_trigger_run(study):
    race = SimpleNamespace(actions=[1, 2], decisions=2)
    control = study.donor.Trace(race, [b"reset", b"a", b"b"], [1, 2])
    branch = study.donor.Trace(race, [b"reset", b"a", b"c"], [1, 2])
    with pytest.raises(RuntimeError, match="prefix mismatch"):
        study.verify(control, branch, study.Release(None, 0, None))
    release = study.Release(None, 0, 1, changed=1)
    assert study.verify(control, branch, release) == 1
    branch.observations[1] = b"different"
    with pytest.raises(RuntimeError, match="prefix mismatch"):
        study.verify(control, branch, release)


def test_diagnosis_is_not_a_benefit_and_losses_are_not_excluded(study):
    finish = {"outcome": "finished", "seconds": 160, "verified_actions_sha256": "ok"}
    dnf = {"outcome": "stuck", "progress_m": 1000}
    row = {"trigger": {"cut": 3}, "changed": 1, "first_lag": {}, "ppo": dnf, "release": finish}
    shorter = row | {"release": dnf | {"progress_m": 999}}
    loss = row | {"ppo": finish, "release": dnf}
    slower = row | {"ppo": finish, "release": finish | {"seconds": 161}}
    unchanged = row | {"changed": 0, "release": dnf}
    no_trigger = unchanged | {"trigger": None}
    stats = study.tally([row, shorter, loss, slower, unchanged, no_trigger])
    assert stats["pairs"] == 6 and stats["effective"] == 4
    assert stats["trigger_no_change"] == stats["no_trigger"] == 1
    assert (
        stats["rescued"] == stats["lost"] == stats["slower_finishes"] == stats["shorter_dnfs"] == 1
    )
    assert stats["diagnosis_gate"] and not stats["benefit_gate"]
    assert not study.tally([row, unchanged, no_trigger])["diagnosis_gate"]
    assert study.tally([row, shorter])["benefit_gate"]
    with pytest.raises(RuntimeError, match="unverified"):
        study.tally([row | {"release": {"outcome": "finished"}}])
