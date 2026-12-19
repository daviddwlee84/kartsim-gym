"""Contact forks without a workspace or checkpoint."""

from dataclasses import replace
from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest


@pytest.fixture
def study(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import contact_response

    return contact_response


def step(study, progress=0, **changes):
    base = study.rf.Step(3, 3, b"obs", progress, False, 0, None, 0)
    return replace(base, **changes)


def test_align_next_command_earliest_tie_and_not_terminal(study):
    clean = [step(study, p) for p in (10, 20, 30, 40)]
    assert study.align(clean, 25) == (2, -5)
    assert study.align(clean, 40) == (3, -10)


def test_matched_history_and_pending_commands_are_required(study):
    s = step(study)
    trace = [s] * 6
    with pytest.raises(RuntimeError, match="prefix mismatch"):
        study.contrast(trace, [replace(s, post_obs=b"bad"), *trace[1:]], 3)
    with pytest.raises(RuntimeError, match="delay queue"):
        study.contrast(trace, [*trace[:3], replace(s, applied=4), s, s], 3)
    with pytest.raises(RuntimeError, match="state diverged"):
        study.contrast(trace, [*trace[:3], replace(s, post_obs=b"bad"), s, s], 3)


def test_no_op_local_gain_and_dnf_are_separate(study):
    s = step(study, 50)
    end = replace(s, outcome="noProgress")
    trace = [s] * 375 + [step(study, 150), end]
    score = study.contrast(trace, trace, 1)
    assert score["local_100m"] and score["no_op"] and score["finish_s"] is None
    late = [s, *trace]
    assert not study.contrast(late, late, 1)["local_100m"]
    short = study.contrast(trace, trace[:4], 1)
    assert short["outcome"] == "tape_exhausted" and short["local_100m"] is None
    assert not short["no_op"]


def test_blind_window_ignores_states_then_resumes(study):
    def policy(batch):
        assert batch == "fresh"
        return ["live"]

    tape = [step(study)] * study.PULSE
    replay = study.brief_replay(policy, tape)
    for _ in tape:
        assert replay(None) == [(0, 1, 0, 0, 0)]
    assert replay("fresh") == ["live"]


@pytest.mark.parametrize("slow", [False, True])
def test_first_slow_contact_and_two_step_playout(study, slow):
    class Fake(gym.Env):
        def reset(self, *, seed, options=None):
            assert seed == 20700
            self.i = 0
            self.obs = np.zeros(82, np.float32)
            return self.obs, {}

        def step(self, action):
            self.i += 1
            self.obs = study.ad.dr.forecast(self.obs, [action])
            self.obs[study.rf.WALL] = self.i in (2, 5, 50)
            self.obs[study.rf.SPEED] = 0 if self.i == 50 or (slow and self.i == 5) else -1
            info = {"progress": self.i, "race_time": self.i * 0.032}
            if self.i == 50:
                info["outcome"] = "noProgress"
            return self.obs, 0, self.i == 50, False, info

    def policy(batch):
        steer = int(batch[0, study.ad.dr.PREV] == 0)
        return np.array([[steer, 1, 0, 0, 0]])

    result = study.study(Fake(), policy)
    assert result["live"]["outcome"] == "noProgress"
    if not slow:
        assert result["cut"] is None and "tape" not in result
        return
    assert result["cut"] == result["tape_start"] == 5
    for name in ("tape", "pulse"):
        branch = result[name]
        assert result["prefix_sha256"] == branch["prefix_sha256"]
        assert branch["changed_applied"] > 0
        assert branch["first_change_vs_failure"] == branch["first_proposal_change"] + 2


def test_mask_only_wall(study):
    obs = np.ones((2, 82), np.float32)
    result = study.without_wall(lambda x: x)(obs)
    assert (obs == 1).all()
    assert not result[:, study.rf.WALL].any()
    assert (result != obs).sum() == 2
