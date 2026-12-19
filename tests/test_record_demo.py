"""Verification and frame timing for the text-only comparison."""

import json
from pathlib import Path

import pytest

from kartsim_gym import actions, evaluate
from kartsim_gym.config import EnvConfig


@pytest.fixture
def demo(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import record_demo

    return record_demo


@pytest.fixture
def recording(tmp_path, monkeypatch):
    result = evaluate.Race("finished", 0.048, 1.0, 2, actions=[actions.FORWARD, 95])
    monkeypatch.setattr(evaluate, "replay", lambda *_: result)
    return evaluate.save_actions(
        result, tmp_path / "test.json", track="village_R01", config=EnvConfig()
    )


def test_last_decision_can_end_after_one_tick(demo, recording):
    result = demo.verified(recording, None)
    assert "forward" in demo.display(result, 0)[1]
    assert "both" in demo.display(result, 1)[1]
    assert demo.display(result, 1)[0] == "000.032 s"
    assert demo.display(result, 2) == ("000.048 s", "FINISHED")
    assert demo.display(result, 8) == demo.display(result, 2)


@pytest.mark.parametrize(
    "change",
    [
        {"actions": [actions.FORWARD]},
        {"actions": [actions.FORWARD, 95, 0]},
        {"actions": [actions.FORWARD, 96]},
        {"seconds": 0.064},
        {"track": "village_R12"},
        {"config": {"kart": 1398}},
        {"repeat": 1},
        {"outcome": "stuck"},
    ],
)
def test_reject_mismatches(demo, recording, change):
    recording.write_text(json.dumps(json.loads(recording.read_text()) | change))
    with pytest.raises(ValueError):
        demo.verified(recording, None)
