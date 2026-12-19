"""Transfer blocks must start from matched practice, not matched weights."""

import json

import numpy as np
import pytest

from kartsim_gym.baselines.args import PpoArgs


def test_transfer_needs_fixed_budget():
    pytest.importorskip("torch")
    from kartsim_gym.baselines import ppo

    with pytest.raises(ValueError, match="fixed rounds"):
        ppo.train(PpoArgs(), transfer_controls=True)


@pytest.mark.kartsim
def test_transfer_warmup_snapshots_and_rng(workspace, tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    from kartsim_gym.baselines import ppo

    init = tmp_path / "parent.pt"
    torch.save({"policy": ppo.Policy().state_dict()}, init)
    step = ppo.KartSimVectorEnv.step
    actions = []

    def observe(env, choice):
        actions.append(choice.copy())
        return step(env, choice)

    def race(*args, **kwargs):
        torch.rand(23)
        np.random.rand(11)
        return ppo.Race("finished", 105.0, 7400.0, 1, actions=[3])

    monkeypatch.setattr(ppo, "race", race)
    monkeypatch.setattr(ppo.KartSimVectorEnv, "step", observe)
    monkeypatch.setattr(ppo.runtime, "workspace", lambda tracks: workspace)
    runs = []
    for label, parent, interval in [("fresh", None, 8), ("loaded", init, 8), ("often", init, 1)]:
        actions.clear()
        out = tmp_path / label
        args = PpoArgs(
            init=parent,
            out=out,
            chain="base",
            rounds=8,
            eval_every=interval,
            num_workers=1,
            envs_per_worker=4,
            rollout=2,
            epochs=1,
            threads=1,
        )
        summary = ppo.train(args, transfer_controls=True)
        assert summary["decisions"] == 64
        assert (out / "round-0008.pt").is_file()
        meta = json.loads((out / "manifest.json").read_text())
        assert meta["transfer_controls"]["warmup_per_env"] == 150
        runs.append(np.stack(actions))
    assert runs[0].shape[0] == 166
    np.testing.assert_array_equal(runs[0][:150], runs[1][:150])
    np.testing.assert_array_equal(runs[1], runs[2])
