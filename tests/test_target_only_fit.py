"""Guard the R28 pairing, target exposure and all-seed driving criterion."""

import hashlib
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def study(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import target_only_fit

    return target_only_fit


def test_only_replace_other_roads(study):
    sizes = [3, 4, 5, 6, 7, 11]
    assert study.SEEDS == (281, 282, 283)
    assert study.WIDTH == 256 and study.LR == 0.0003
    mixed = study.draws(sizes, 281)
    digest = hashlib.sha256(mixed.numpy().tobytes()).hexdigest()
    target = study.target_draws(sizes, 281, digest)
    start = sum(sizes[:-1])
    assert target.shape == mixed.shape == (1024, 240)
    assert int((mixed >= start).sum()) == 40960
    assert int(target.min()) >= start and int(target.max()) < sum(sizes)
    assert study.torch.equal(mixed[:, -40:], target[:, -40:])
    assert study.torch.equal(target, study.target_draws(sizes, 281, digest))
    with pytest.raises(ValueError, match="mixed draws"):
        study.target_draws(sizes, 282, digest)


def test_non_actor_state_must_match(study):
    torch = study.torch
    state = {"actor.bias": torch.zeros(1), "critic.bias": torch.zeros(1), "obs_mean": torch.ones(1)}
    control = SimpleNamespace(state_dict=lambda: state)
    changed = {**state, "actor.bias": torch.ones(1)}
    target = SimpleNamespace(state_dict=lambda: changed)
    study.check_pair(control, target)
    for key in ("critic.bias", "obs_mean"):
        changed[key] = state[key] + 1
        with pytest.raises(ValueError, match=key):
            study.check_pair(control, target)
        changed[key] = state[key]


def test_strict_all_seeds_not_lower_kl(study):
    rows, models = [], {}
    for seed in study.SEEDS:
        for arm in ("w256", "target"):
            name = f"{arm}-{seed}"
            row = {"model": name, "track": study.TARGET, "rescues": 0, "outcome": "noProgress"}
            if arm == "target":
                row.update(outcome="finished", tape_sha256="verified")
            rows.append(row)
            models[name] = {"fit": {"kl": 0.01 if arm == "target" else 0.02}}
    assert study.summarize(rows, models)["pass"]
    rows[-1]["rescues"] = 1
    assert not study.summarize(rows, models)["pass"]
    del rows[-1]["tape_sha256"]
    with pytest.raises(ValueError, match="unverified"):
        study.summarize(rows, models)
    rows[-1].update(outcome="noProgress", rescues=0)
    assert not study.summarize(rows, models)["pass"]
    with pytest.raises(ValueError, match="missing or duplicated"):
        study.summarize(rows[:-1], models)
    with pytest.raises(ValueError, match="missing or duplicated"):
        study.summarize([*rows, rows[0]], models)
