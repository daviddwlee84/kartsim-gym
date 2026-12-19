from pathlib import Path

import pytest


@pytest.fixture
def module(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import pack_ppo

    return pack_ppo


def test_relative_reward_tracks_seat_swaps(module):
    rewards = module.torch.tensor([0.5, 0.25])
    both = module.torch.tensor([True, True])
    assert module.duel_rewards(rewards, both).tolist() == [0.25, -0.25]
    assert module.duel_rewards(rewards.flip(0), both).tolist() == [-0.25, 0.25]
    assert module.duel_rewards(rewards, ~both).tolist() == [0.5, 0.25]
    assert module.duel_rewards(rewards, module.torch.tensor([True, False])).tolist() == [0.5, 0.25]
    with pytest.raises(ValueError, match="two seats"):
        module.duel_rewards(rewards[:1], both)


def test_exclude_self_play(module, tmp_path):
    with pytest.raises(ValueError, match="one fixed rival"):
        module.train(tmp_path / "unused", tmp_path / "out", racers=2, relative=True)


def test_seed_pairing(module, monkeypatch, tmp_path):
    import relative_duels

    calls = []
    monkeypatch.setattr(relative_duels, "study", lambda *a, **kwargs: calls.append(kwargs))
    relative_duels.run(tmp_path, tmp_path, tmp_path, tmp_path / "out", 112)
    assert calls == [{"relative": True, "seeds": (112,)}, {"relative": False, "seeds": (112,)}]


def test_six_way_grid(module):
    from itertools import product

    import relative_report as report

    rows = [
        {
            "reward": reward,
            "arm": arm,
            "seed": 111,
            "rival": r,
            "slot": slot,
            "winner": "driver",
            "ms": {"driver": 1, "rival": 2},
            "contacts": 1,
            "behavior": {
                "pass": [
                    {"status": "scored", "clean": True, "success": True},
                    {"status": "interrupted"},
                    {"status": "scored", "clean": False, "success": True},
                ],
                "retain": [],
            },
        }
        for reward, arm, r, slot in product(report.REWARDS, report.ARMS, report.RIVALS, (0, 1))
    ]
    rows[0]["ms"]["rival"] = None
    result = report.metrics(rows, (111,))
    assert result["own-blind"]["wins"] == 7
    assert all(
        r["contacts"] == 8 and r["common"] == 7 and r["pass"] == [7, 7] for r in result.values()
    )
    with pytest.raises(ValueError, match="missing"):
        report.metrics(rows[:-1], (111,))


def test_incremental_contact_cost(module, tmp_path):
    assert module.contact_penalty(8, 6, 0.05) == 0.1
    assert module.contact_penalty(8, 8, 0.05) == 0.0
    with pytest.raises(ValueError, match="at most two"):
        module.contact_penalty(0, 4, 0.05)
    for cost in (-1, float("nan"), 0.05):
        with pytest.raises(ValueError, match="contact cost"):
            module.train(
                tmp_path / "unused", tmp_path / "out", racers=2, relative=True, contact_cost=cost
            )


def test_own_contact_pair(module, monkeypatch, tmp_path):
    import contact_duels

    calls = []
    monkeypatch.setattr(contact_duels, "study", lambda *a, **kw: calls.append(kw))
    contact_duels.run(tmp_path, tmp_path, tmp_path, tmp_path / "out", 121)
    assert calls == [
        {"contact_cost": 0.0, "seeds": (121,)},
        {"contact_cost": 0.05, "seeds": (121,)},
    ]
