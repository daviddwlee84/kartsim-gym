"""Check attribution independently of the private R22 panel and policy exports."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.fixture
def study(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import pass_interruptions

    return pass_interruptions


def window(study):
    infos = [
        {"route_m": np.full(2, float(i)), "rescues": np.array([2, 1])}
        for i in range(study.HORIZON + 1)
    ]
    frames = [SimpleNamespace(moving=True) for _ in range(study.HORIZON)]
    return infos, frames


@pytest.mark.parametrize("slot", [0, 1])
def test_first_step_is_relative_to_cut_and_later_rescues_count(study, slot):
    infos, frames = window(study)
    infos[1]["route_m"][slot] = 0.319
    infos[1]["route_m"][1 - slot] = 0.32
    infos[-1]["rescues"][1 - slot] += 2
    frames[0].moving = frames[-1].moving = False
    result = study.motion(infos, frames, slot)
    assert result["first_interruption"] == {
        "step": 1,
        "flags": ["ego_progress"],
        "ego_m": 0.319,
        "rival_m": 0.32,
    }
    assert result["flag_counts"] == {"ego_progress": 1, "rival_rescue": 1}
    assert result["rescues"] == {"ego": 0, "rival": 2}


def test_simultaneous_flags_are_one_event_and_do_not_hide_rescue(study):
    infos, frames = window(study)
    infos[-1]["route_m"][:] = 95
    infos[-1]["rescues"][1] += 1
    frames[-1].moving = False
    result = study.motion(infos, frames, 1)
    assert result["first_interruption"]["step"] == 96
    assert result["first_interruption"]["flags"] == ["ego_progress", "ego_rescue", "rival_progress"]
    assert result["rescues"] == {"ego": 1, "rival": 0}


def test_reject_incomplete_or_inconsistent_motion(study):
    infos, frames = window(study)
    with pytest.raises(ValueError, match="incomplete"):
        study.motion(infos[1:], frames, 0)
    frames[0].moving = False
    with pytest.raises(ValueError, match="inconsistent"):
        study.motion(infos, frames, 0)
    infos[1]["rescues"][0] -= 1
    with pytest.raises(ValueError, match="decreased"):
        study.motion(infos, frames, 0)


def test_all_paired_strata_retain_ordinary_misses_and_interrupted_contacts(study):
    infos, frames = window(study)
    miss = dict(study.motion(infos, frames, 0), status="scored", reason="no_lead", contacts=0)
    infos[-1]["route_m"][1] = 94
    frames[-1].moving = False
    slow = dict(
        study.motion(infos, frames, 0), status="interrupted", reason="interrupted", contacts=3
    )
    rows = [{"visible": v, "masked": m} for v in (miss, slow) for m in (miss, slow)]
    result = study.comparisons([miss], rows)
    assert result["base"]["first"] == {"uninterrupted": 1}
    assert result["visible"]["first"] == {"uninterrupted": 2, "rival_progress": 2}
    assert result["masked"]["contacts"] == 6
    for row in rows:
        group = result[f"{row['visible']['status']}/{row['masked']['status']}"]
        for mode, arm in row.items():
            assert group[mode]["outcomes"] == {arm["reason"]: 1}


def test_replay_checks_prefix_and_original_score(study, monkeypatch):
    obs = {"active": np.ones(2, dtype=bool), "peers": np.zeros((2, 1, 7))}

    def info(t):
        # Close from 20 to 5 m behind over the setup, then maintain that gap.
        return {
            "route_m": np.array([t + min(t, 16), t + 21], dtype=float),
            "rescues": np.zeros(2, dtype=int),
            "contacts": 1 + int(t == 112),
        }

    class Env:
        def reset(self, seed):
            self.t = 0
            return obs, info(0)

        def step(self, action):
            self.t += 1
            return obs, 0, False, False, info(self.t)

    monkeypatch.setattr(study, "commands_for", lambda *args: None)
    prefix = SimpleNamespace(
        env=Env(),
        slot=0,
        commands=[np.zeros(2)] * 16,
        packets=[study.packet(obs, info(t)) for t in range(17)],
    )
    expected = {"status": "scored", "clean_pass": False, "steps": 96, "contacts": 1}
    result = study.replay(prefix, None, None, "visible", expected)
    assert result["reason"] == "no_crossing" and result["first_interruption"] is None
    with pytest.raises(ValueError, match="score mismatch"):
        study.replay(prefix, None, None, "visible", {**expected, "contacts": 0})
    prefix.packets[-1] = b"different"
    with pytest.raises(ValueError, match="prefix mismatch"):
        study.replay(prefix, None, None, "visible", expected)
