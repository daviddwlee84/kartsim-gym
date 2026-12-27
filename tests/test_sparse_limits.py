import json
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch", exc_type=ModuleNotFoundError)
ppo = import_module("kartsim_gym.baselines.ppo")
sd = import_module("kartsim_gym.baselines.sparse_diag")
args = SimpleNamespace(gamma=1.0, lam=0.5)
cases = json.loads(Path(__file__).with_name("limits.json").read_text())


def prepare(case, sink):
    rew, done, val = torch.tensor(case["rows"], dtype=torch.float32).unbind(-1)
    diag = sd.Sparse(sink, case["round"])
    for t, row in enumerate(rew):
        before = row.clone()
        labels = ["practice"] * len(row)
        for k, i, r in case["events"]:
            if k == t:
                labels[i] = "official"
                before[i] = r
        diag.select(t, labels, done[t].bool())
        diag.capture(before)
        assert len(diag.events) <= sd.record.size * sink.event_limit
    return diag, (torch.zeros(rew.shape[1]), rew, done, val)


def compute(case, sink):
    diag, buffers = prepare(case, sink)
    stub = SimpleNamespace(value=lambda x: x)
    orig = ppo._rollout_targets(stub, args, *buffers)
    got = ppo._rollout_targets(stub, args, *buffers, diag=diag)
    for a, b in zip(orig, got, strict=True):
        assert a.numpy().tobytes() == b.numpy().tobytes()
    return got


@pytest.mark.parametrize(
    "index,expected",
    [
        (0, sd.Targets(7, 2, 1, "changed", -3, 3, 5, 2, 2)),
        (1, sd.Targets(8, 1, 0, "no_events", 0, 0, 0, 0, 0)),
        (2, sd.Targets(9, 1, 1, "zero_diff", 0, 0, 0, 1, 0)),
        (3, sd.Targets(10, 2, 2, "event_limit")),
        (4, sd.Targets(11, 2, 0, "nonfinite")),
    ],
)
def test_target_status(index, expected):
    case = cases[index]
    sink = sd.Diagnostics(event_limit=case.get("limit", 1))
    adv, ret = compute(case, sink)
    if index == 4:
        assert torch.isfinite(adv).all() and torch.isinf(ret[0, 0])
    print(sink.records)
    assert sink.records == [expected]


def test_alternative_return_overflow():
    sink = sd.Diagnostics()
    case = dict(cases[4], rows=[[[2.5e38, 0, 2e38]], [[0, 1, 0]]], events=[[1, 0, 3e38]])
    adv, ret = compute(case, sink)
    assert torch.isfinite(adv).all() and torch.isfinite(ret).all()
    assert sink.records == [sd.Targets(11, 2, 1, "nonfinite")]


@pytest.mark.parametrize("limit", [0, 1])
def test_retention_invalidates_series(limit):
    sink = sd.Diagnostics(round_limit=limit)
    for case in cases[:3]:
        compute(case, sink)
    assert sink.overflow_at == 7 + limit and sink.records == []


def test_failure_before_target_completion():
    sink = sd.Diagnostics()
    diag, buffers = prepare(cases[0], sink)

    def fail(x):
        raise FloatingPointError("primary")

    with pytest.raises(FloatingPointError, match="primary"):
        ppo._rollout_targets(SimpleNamespace(value=fail), args, *buffers, diag=diag)
    assert not sink.records and sink.overflow_at is None


def test_skip_non_cpu_or_non_float32():
    assert not sd.supported(torch.empty(1, device="meta"))
    sink = sd.Diagnostics()
    diag, buffers = prepare(cases[0], sink)
    ppo._rollout_targets(
        SimpleNamespace(value=lambda x: x), args, *(x.double() for x in buffers), diag=diag
    )
    assert sink.records == [sd.Targets(7, 2, 1, "unsupported")]


def test_zero_denominator():
    sink = sd.Diagnostics()
    x = torch.empty((0, 1))
    ppo._rollout_targets(
        SimpleNamespace(value=lambda x: x), args, torch.zeros(1), x, x, x, diag=sd.Sparse(sink, 1)
    )
    assert sink.records == [sd.Targets(1, 0, 0, "no_events", 0, 0, 0, 0, 0)]
