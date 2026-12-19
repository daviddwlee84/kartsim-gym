"""Control checks for short two-kart pursuit rollouts."""

import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def study(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import challenge_train

    return challenge_train


def test_reject_changed_start_or_smoke(study, monkeypatch):
    starts = [{"slot": 1, "steps": 3}, {"slot": 0, "steps": 4}]
    monkeypatch.setattr(
        study, "STARTS_SHA", sha256(json.dumps(starts, sort_keys=True).encode()).hexdigest()
    )
    plan = {"starts": starts, "rounds": 128, "limit": study.LIMIT, "holds": list(study.HOLDS)}
    study.validate_starts(plan)
    with pytest.raises(ValueError, match="unregistered"):
        study.validate_starts({**plan, "rounds": 2})
    starts[1]["steps"] += 1
    with pytest.raises(ValueError, match="unregistered"):
        study.validate_starts(plan)


def test_prefix_is_not_learner_budget(study):
    plan = {"starts": [{"slot": 1, "steps": 1515}, {"slot": 0, "steps": 187}]}
    rows = [{"case": i % 2, "slot": 1 - i % 2, "samples": 128} for i in range(128)]
    meta = {
        "challenge": True,
        "training": rows,
        "rounds": 128,
        "rollout": 128,
        "prefix_steps": 64 * 1702,
    }
    study.validate_updates(meta, plan)
    with pytest.raises(ValueError, match="sampling"):
        study.validate_updates({**meta, "prefix_steps": 0}, plan)
    rows[3]["slot"] = 1
    with pytest.raises(ValueError, match="sampling"):
        study.validate_updates(meta, plan)


def test_restore_checks_actual_observation(study):
    obs = {"active": np.ones(2, bool), "state": np.zeros((2, 82))}
    info = {"route_m": np.zeros(2), "contacts": 0}

    class Env:
        def reset(self, seed):
            return obs, info

    case = {"commands": [], "state": study.fingerprint(obs, info)}
    study.restore(Env(), case)
    obs["state"][1, 0] = 1
    with pytest.raises(ValueError, match="challenge start"):
        study.restore(Env(), case)


def test_one_update_and_short_branch(study, tmp_path, monkeypatch):
    torch = study.torch
    torch.set_num_threads(1)
    monkeypatch.setattr(study, "LENGTH", 4)
    initial = tmp_path / "initial.pt"
    torch.save({"policy": study.ppo.Policy().state_dict()}, initial)
    obs = {
        "state": np.zeros((2, 82), np.float32),
        "peers": np.zeros((2, 7, 8), np.float32),
        "mask": np.zeros((2, 7), bool),
        "active": np.ones(2, bool),
    }
    info = {"route_m": np.zeros(2), "contacts": 0}

    class Env:
        def reset(self, seed):
            return obs, info

        def step(self, commands):
            return obs, np.zeros(2), np.zeros(2, bool), np.zeros(2, bool), info

    case = {"slot": 1, "commands": [], "state": study.fingerprint(obs, info)}
    study.fit(Env(), [case], initial, initial, 161, True, tmp_path / "short", rounds=1)
    meta = json.loads((tmp_path / "short/summary.json").read_text())
    assert meta["active_decisions"] == 4 and meta["updates"] == 4

    class Early(Env):
        def step(self, commands):
            return obs, np.zeros(2), np.array([False, True]), np.zeros(2, bool), info

    with pytest.raises(RuntimeError, match="short challenge"):
        study.fit(Early(), [case], initial, initial, 161, False, tmp_path / "early", rounds=1)
    assert not (tmp_path / "early/last.pt").exists()
