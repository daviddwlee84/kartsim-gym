"""Controls for the training-only sticky actuator and paired PPO pilot."""

import json
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def study(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import robust_ppo

    return robust_ppo


def test_slot_resets_and_repeated_action(study):
    applied = []

    class Fake:
        def step(self, choices):
            applied.append(choices.copy())
            end = len(applied) == 2
            return None, None, np.array([end, False, False]), np.array([False, end, False]), {}

    actuator = study.ppo._StickyRollout(1, seed=42)
    for i in range(3):
        proposal = np.full((3, 5), i)
        actuator.step(Fake(), proposal)
        assert (proposal == i).all()
    assert (applied[1] == 0).all()
    assert np.array_equal(applied[2][:, 0], [2, 2, 0])
    actuator.step(Fake(), applied[2])
    assert actuator.report()["changed"] == 4
    assert actuator.report()["repeated"] == 7


@pytest.mark.parametrize("value", [-0.1, 1.01, float("nan")])
def test_reject_invalid_probability(study, value):
    with pytest.raises(ValueError, match="sticky_p"):
        study.ppo.train(study.ppo.Args(), sticky_p=value)


def test_budget_and_eval(study, tmp_path):
    assert set(study.ARMS.values()) == {(p, w) for p in (0, 0.25) for w in (1, 2)}
    for _, multiplier in study.ARMS.values():
        args = study.arm_args(tmp_path / "init.pt", tmp_path, 1, 16, multiplier)
        assert args.num_workers * args.envs_per_worker * args.rollout * args.rounds == 131072
        assert len({args.track, *args.extra_tracks}) == 8
        assert args.config_overrides == {"wall_speed_penalty": 0.3 * multiplier}
        assert args.chain == "race" and args.lr == 1e-4 and args.engine == "native"
    clean, sticky, delay = study.SUITE.tasks
    assert clean.episodes == 1 and clean.disturbance is None
    assert sticky.episodes == 16 and sticky.params == {"p": 0.25} and sticky.seed == 31400
    assert delay.params == {"delay": 2} and delay.episodes == 1
    assert all(task.mode == "eval" and not task.sampled for task in study.SUITE.tasks)


def test_paired_never_drops_failures(study):
    def group(times):
        return {
            "episodes": [
                {"seed": i, "finished": t is not None, "seconds": t} for i, t in enumerate(times)
            ]
        }

    a = group([None, 100, None, 90])
    b = group([None, None, 120, 95])
    assert study.paired(a, b) == {
        "both": 1,
        "reference_only": 1,
        "candidate_only": 1,
        "neither": 1,
        "mean_delta_s": 5,
    }
    b["episodes"][1]["seed"] = 22
    with pytest.raises(ValueError, match="mismatched"):
        study.paired(a, b)


def test_report_uses_last_and_equal_budgets(study, tmp_path, monkeypatch):
    from types import SimpleNamespace

    init = tmp_path / "parent.pt"
    init.write_bytes(b"parent")
    ws = SimpleNamespace(upstream=SimpleNamespace(commit=study.KARTSIM_COMMIT))
    monkeypatch.setattr(study.runtime, "workspace", lambda *a, **kw: ws)
    monkeypatch.setattr(study, "Settings", lambda: SimpleNamespace(mlflow=False))
    monkeypatch.setattr(study.torch, "set_num_threads", lambda _: None)

    def train(args, *, sticky_p):
        assert args.init == init
        assert sticky_p == study.ARMS[args.out.name][0]
        args.out.mkdir()
        (args.out / "last.pt").write_bytes(b"last")
        return {
            "decisions": 131072,
            "decisions_by_track": dict.fromkeys(study.TRACKS, 16384),
            "rounds": 16,
            "sticky_training": {
                "decisions": 131072,
                "proposal_sha256": "a",
                "applied_sha256": "b" if sticky_p else "a",
            },
        }

    def evaluate(workspace, path):
        assert workspace is ws and (path == init or path.name == "last.pt")
        return {
            t.name: {"episodes": [{"seed": t.seed, "finished": False, "seconds": None}]}
            for t in study.SUITE.tasks
        }

    monkeypatch.setattr(study.ppo, "train", train)
    monkeypatch.setattr(study, "evaluate", evaluate)
    out = tmp_path / "study"
    study.study(init, out)
    result = json.loads((out / "summary.json").read_text())
    assert len(result["paired"]) == 4 and len(result["results"]) == 5
    assert result["training"]["control"]["raw_wall_per_kmh_lost"] == -0.015
    assert result["training"]["both"]["raw_wall_per_kmh_lost"] == -0.03
    assert result["training"]["wall"]["last_sha256"] == study.file_sha256(out / "wall/last.pt")


@pytest.mark.kartsim
def test_policy_updates_use_proposals(study, workspace, tmp_path, monkeypatch):
    ppo = study.ppo
    torch = study.torch
    init = tmp_path / "init.pt"
    torch.save({"policy": ppo.Policy().state_dict()}, init)
    choices, actual, updates = [], [], []
    act, step, evaluate = ppo.Policy.act, ppo.KartSimVectorEnv.step, ppo.Policy.evaluate

    def propose(policy, obs):
        result = act(policy, obs)
        choices.extend(result[0].tolist())
        return result

    def observe(env, action):
        actual.extend(action.tolist())
        return step(env, action)

    def loss(policy, x, action):
        updates.append(action.tolist())
        return evaluate(policy, x, action)

    monkeypatch.setattr(ppo.Policy, "act", propose)
    monkeypatch.setattr(ppo.KartSimVectorEnv, "step", observe)
    monkeypatch.setattr(ppo.Policy, "evaluate", loss)
    monkeypatch.setattr(ppo.runtime, "workspace", lambda tracks: workspace)
    monkeypatch.setattr(ppo, "race", lambda *a, **kw: ppo.Race("stuck", None, 0, 1))
    args = ppo.Args(
        init=init,
        out=tmp_path,
        chain="race",
        rounds=2,
        epochs=1,
        threads=1,
        rollout=4,
        num_workers=1,
        envs_per_worker=4,
    )
    audit = ppo.train(args, sticky_p=1)["sticky_training"]
    assert audit["decisions"] == 32 and audit["changed"] > 0
    assert audit["proposal_sha256"] != audit["applied_sha256"]
    for i in (0, 1):
        start = 16 * i
        assert sorted(choices[start : start + 16]) == sorted(updates[2 * i])
        assert actual[start : start + 4] == choices[start : start + 4]
    assert (
        audit == json.loads((tmp_path / "manifest.json").read_text())["results"]["sticky_training"]
    )
