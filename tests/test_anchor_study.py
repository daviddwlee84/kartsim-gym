from pathlib import Path

import pytest


@pytest.fixture
def study(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import anchor_study

    return anchor_study


def test_anchor_scope_and_rng(study):
    torch = study.torch
    teacher = study.ppo.Policy(hidden=8)
    student = study.ppo.Policy(hidden=8)
    student.load_state_dict(teacher.state_dict())
    batch = torch.randn(150, 82)
    penalty = study.ParentKL(teacher, batch, 101)
    rng = torch.get_rng_state()
    assert abs(penalty(student).item()) < 1e-6
    with torch.no_grad():
        student.actor[-1].bias[0] += 1
    loss = penalty(student)
    assert loss > 0 and penalty.steps == 2
    loss.backward()
    assert torch.equal(rng, torch.get_rng_state())
    assert all(p.grad is None for p in teacher.parameters())
    assert all(p.grad is None for p in student.critic.parameters())
    assert student.actor[-1].bias.grad.abs().sum() > 0
    assert torch.equal(student.obs_count, teacher.obs_count)


def test_donors_never_include_score_panel(study):
    assert len(set(study.DEMOS)) == 3
    assert set(study.DEMOS) <= set(study.BASE + study.ADDED)
    assert not set(study.DEMOS) & set(study.DEV + study.EXTRA)
