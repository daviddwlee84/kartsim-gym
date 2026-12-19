"""Offline checks for warm-up accounting and whole-round time projections."""

import json
from pathlib import Path

import pytest

from kartsim_gym import manifest


@pytest.fixture
def tool(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import training_clock

    return training_clock


def sample(repeat=2, warm=150):
    costs = manifest.Throughput()
    costs.add(2 * 128 + warm, 4, repeat)
    return {
        "decisions": 1024,
        "envs": 4,
        "rounds": 2,
        "totals": costs.totals(10) | {"eval_decisions": 93},
    }


def test_warmup_does_not_pay_for_target_decisions(tool):
    data = sample()
    result = tool.clock(data, 1025)
    assert result["train_nominal_s"] == 32.768
    assert result["warmup_nominal_s"] == 19.2
    assert result["aggregate_nominal_s"] == 51.968
    assert result["per_slot_nominal_s"] == 12.992
    assert result["train_decisions_per_wall_s"] == 102.4
    assert result["all_decisions_per_s"] == 162.4
    assert result["projection"] == {
        "requested_train_decisions": 1025,
        "rounds": 3,
        "train_decisions": 1536,
        "train_nominal_s": 49.152,
        "estimated_wall_s": 15,
    }


def test_manifest_equivalence_and_repeat(tool, tmp_path, capsys):
    data = sample(3, 0)
    record = {
        "format": manifest.FORMAT,
        "kind": "train-ppo",
        "envs": [{"mode": "train", "action_repeat": 3}],
        "results": data,
        "totals": data["totals"].copy(),
    }
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(record))
    tool.main(path)
    report = json.loads(capsys.readouterr().out)
    assert report == tool.clock(data)
    assert report["repeat"] == 3 and report["warmup_decisions"] == 0
    assert "projection" not in report
    record["envs"].append({"mode": "train", "action_repeat": 2})
    with pytest.raises(ValueError, match="training repeat"):
        tool.clock(record)
    record["totals"]["decisions"] += 1
    with pytest.raises(ValueError, match="totals disagree"):
        tool.clock(record)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("wall_clock_s", 0),
        ("wall_clock_s", float("nan")),
        ("physics_ticks", 43),
        ("decisions", 1023),
        ("simulated_s", 42),
        ("env_steps", 4),
    ],
)
def test_reject_inconsistent_totals(tool, field, value):
    data = sample()
    data["totals"][field] = value
    with pytest.raises(ValueError):
        tool.clock(data)


def test_reject_wrong_kind_and_target(tool):
    with pytest.raises(ValueError, match="train-ppo"):
        tool.clock({"kind": "benchmark"})
    with pytest.raises(ValueError, match="target_decisions"):
        tool.clock(sample(), -1)
