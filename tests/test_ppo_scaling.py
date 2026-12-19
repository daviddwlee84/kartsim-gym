"""Weight embedding controls for the development scaling experiment."""

from pathlib import Path

import pytest


@pytest.fixture
def study(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import ppo_scaling

    return ppo_scaling


@pytest.mark.parametrize("width", [16, 32, 64])
def test_embedding_and_reload(study, tmp_path, width):
    torch = study.torch
    base = study.ppo.Policy(hidden=16)
    x = torch.randn(32, 82)
    base.update_norm(x)
    child = study.widen(base, width)
    for net in ("actor", "critic"):
        before = getattr(base, net)(base.norm(x))
        after = getattr(child, net)(child.norm(x))
        torch.testing.assert_close(before, after)
        after.square().sum().backward()
        if width > 16:
            assert getattr(child, net)[4].weight.grad[:, 16:].abs().sum() > 0
    saved = tmp_path / "saved.pt"
    torch.save({"policy": child.state_dict()}, saved)
    loaded, _ = study.ppo.load(saved)
    assert loaded.actor[0].out_features == width
    torch.testing.assert_close(loaded.value(x), child.value(x))


def test_no_shrinking_and_invalid_decay(study):
    with pytest.raises(ValueError, match="shrink"):
        study.widen(study.ppo.Policy(hidden=16), 8)
    with pytest.raises(ValueError, match="adamw_decay"):
        study.ppo.train(study.ppo.Args(), adamw_decay=-1)
