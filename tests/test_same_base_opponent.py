"""Exercise R27 selection, exact replay and the two-slot gate without a JS worker."""

import json
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def study(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import same_base_opponent

    return same_base_opponent


def test_registration(study):
    spec = study.registration()
    assert spec["delays"] == list(range(56, 71, 2))
    assert spec["max_steps"] == 6000


class Duel:
    """Closing well before release; one crossing, then a contact outside the window."""

    def __init__(self, stop=180, rescue=False):
        self.stop = stop
        self.rescue = rescue

    def reset(self, seed):
        self.step_id = 0
        return self.frame()

    def step(self, command):
        self.step_id += 1
        obs, info = self.frame()
        return obs, None, None, None, info

    def frame(self):
        t = self.step_id
        obs = {
            "active": np.array([t < self.stop, t < self.stop]),
            "state": np.zeros((2, 82)),
            "peers": np.zeros((2, 1, 7)),
        }
        info = {
            "route_m": np.array([t * 1.16 - 19, t]),
            "contacts": int(t >= 168),
            "rescues": np.array([int(self.rescue and t >= 85), 0]),
            "outcome": np.array(["", ""]),
        }
        return obs, info


def expert(state):
    return np.ones((len(state), 5), dtype=np.int64)


def rival(state):
    return np.zeros((len(state), 5), dtype=np.int64)


@pytest.mark.parametrize(
    ("stop", "rescue", "status", "clean"),
    [(180, False, "scored", True), (180, True, "interrupted", False), (90, False, "short", False)],
)
def test_first_setup_and_fixed_horizon(study, stop, rescue, status, clean):
    case, race, contacts = study.drive(Duel(stop, rescue), expert, rival, 0, 56)
    assert (case["cut"], case["steps"]) == (71, stop)
    assert contacts == 0
    assert all((cmd[0] == int(t >= 56)).all() for t, cmd in enumerate(race.commands))
    row = study.verify(case, race, contacts, expert, rival)
    assert row["replay"]["status"] == status
    assert row["natural"]["clean_pass"] is clean
    race.packets[1] = b"different"
    with pytest.raises(RuntimeError, match="prefix mismatch"):
        study.verify(case, race, contacts, expert, rival)


def test_gate_needs_two_distinct_exact_replays_and_keeps_misses(study):
    a = {"slot": 0, "delay": 56, "cut": 71, "prefix_sha256": "a", "steps": 200}
    b = {**a, "slot": 1, "prefix_sha256": "b"}
    miss = {"slot": 1, "delay": 56, "cut": None}
    clean = {"steps": 96, "status": "scored", "contacts": 0, "clean_pass": True}
    rows = [{"case": h, "natural": clean, "replay": clean.copy()} for h in (a, b)]
    assert study.summarize([a, b], [56], rows)["pass"]
    one = study.summarize([a, miss], [56], rows[:1])
    assert not one["pass"] and one["coverage"][1]["no_setup"] == 1
    with pytest.raises(ValueError, match="incomplete"):
        study.summarize([a], [56], rows[:1])
    with pytest.raises(ValueError, match="duplicated"):
        study.summarize([a, {**b, "prefix_sha256": "a"}], [56], rows)
    with pytest.raises(ValueError, match="unmatched"):
        study.summarize([a, b], [56], rows[:1])
    rows[1]["replay"]["clean_pass"] = False
    with pytest.raises(ValueError, match="invalid replay"):
        study.summarize([a, b], [56], rows)


def test_saved_calibration_if_present(study):
    out = study.OUT
    if not (out / "summary.json").exists():
        pytest.skip("no local R27 calibration")
    summary = json.loads((out / "summary.json").read_text())
    panel = json.loads((out / "panel.json").read_text())
    plan = json.loads((out / "plan.json").read_text())
    assert summary["panel_sha256"] == study.file_sha256(out / "panel.json")
    assert panel["plan_sha256"] == study.file_sha256(out / "plan.json")
    assert plan.items() >= study.registration().items()
    assert (plan["expert"], plan["single_141"]) == (study.PARENT, study.TRAINER)
    assert summary["cpu_seconds"] <= study.BUDGET
    for h in panel["histories"]:
        tape = out / f"tape-{h['slot']}-{h['delay']}.json"
        assert study.file_sha256(tape) == h["tape_sha256"]
        assert len(json.loads(tape.read_text())) == h["steps"] <= plan["max_steps"]
    result = study.summarize(panel["histories"], plan["delays"], summary["rows"])
    assert result == {k: summary[k] for k in result}


def test_protocol_boundary(study, tmp_path, monkeypatch):
    original = study.PROTOCOL.read_bytes()
    frozen = study.registration()
    copy = tmp_path / "study.md"
    monkeypatch.setattr(study, "PROTOCOL", copy)
    copy.write_bytes(original + b"new backlink")
    assert study.registration() == frozen
    copy.write_bytes(b"changed rule\n" + original)
    with pytest.raises(ValueError, match="registered protocol changed"):
        study.registration()
