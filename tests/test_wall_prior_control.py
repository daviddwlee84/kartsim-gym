"""Check prior correction and separate trigger feasibility from driving outcomes."""

import json
from pathlib import Path

import pytest


@pytest.fixture
def study(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import wall_prior_control

    return wall_prior_control


def test_adjust_uses_odds_not_a_probability_multiplier(study):
    assert study.adjust(0, 1, 49) == 0
    assert study.adjust(1, 1, 49) == 1
    assert study.adjust(0.5, 1, 49) == pytest.approx(0.02)
    assert study.adjust(0.98, 1, 49) == pytest.approx(0.5)
    for score in (0.1, 0.5, 0.95):
        assert study.adjust(score, 5, 5) == pytest.approx(score)
    for invalid in ((-0.1, 1, 1), (1.1, 1, 1), (float("nan"), 1, 1), (0.5, 0, 1), (0.5, 1, 0)):
        with pytest.raises(ValueError, match="invalid"):
            study.adjust(*invalid)


def test_first_alarm_boundary_and_tied_peaks(study):
    assert study.crossing([0.49, 0.50, 0.9]) == 1
    assert study.crossing([0.49]) is None
    assert study.ranking([0.8, 0.8, 0.4], 2)["possible"] is False
    assert study.ranking([0.7, 0.8, 0.4], 2)["possible"] is True
    assert study.ranking([0.8, 0.7, 0.4], 2)["possible"] is False
    assert study.ranking([0.1, 0.2], 2) == {
        "earlier_peak": None,
        "timely_peak": 0.2,
        "possible": True,
    }
    for scores in ([], [0.4, float("nan")]):
        with pytest.raises(ValueError, match="invalid"):
            study.ranking(scores, 16)


def test_monotone_adjustment_cannot_fix_bad_order(study):
    raw = [0.6, 0.99, 0.3, 0.95, 0.98]
    adjusted = [study.adjust(s, 1, 49) for s in raw]
    assert study.crossing(raw) == 0 and study.crossing(adjusted) == 1
    assert not study.ranking(raw, 2)["possible"]
    assert not study.ranking(adjusted, 2)["possible"]


def test_gate_needs_both_timely_improvement_and_driving(study, monkeypatch):
    before = {"rows": [{"alert": "false_alarm"}]}
    hit = [{"alert": "hit"}]
    monkeypatch.setattr(study.live, "summarize", lambda _: {"pass": True})
    assert study.decision(hit, before)["pass"]
    assert not study.decision(before["rows"], before)["pass"]
    monkeypatch.setattr(study.live, "summarize", lambda _: {"pass": False})
    assert not study.decision(hit, before)["pass"]


def test_training_counts_and_model_sources(study):
    if not (study.ROOT / "summary.json").is_file():
        pytest.skip("requires frozen R58 detector archive")
    models, old, records = study.load_frozen()
    assert len(old["rows"]) == len(records) == 18
    for seed, model in models.items():
        assert model.positive > 0 and model.negative > model.positive
        split = study.live.split(records, seed)
        assert len(split) == 10 and all(
            r["seed"] != seed and r["track"] != study.live.TARGET for r in split
        )
        threshold = model.negative / (model.positive + model.negative)
        assert study.adjust(threshold, model.positive, model.negative) == pytest.approx(0.5)


def test_local_replays_if_present(study):
    root = study.RUNS / "wall-prior-control-r59"
    if not (root / "summary.json").exists():
        pytest.skip("requires complete R59 archive")
    report = json.loads((root / "summary.json").read_bytes())
    plan = study.read(root / "plan.json", report["plan_sha256"])
    assert plan["source"] == study.REFERENCE and plan["pin"] == study.KARTSIM_COMMIT
    assert report["cpu_s"] < plan["cpu_limit"]
    models, old, records = study.load_frozen()
    assert plan["counts"] == {str(s): [m.positive, m.negative] for s, m in models.items()}
    rows = report["rows"]
    # Independent check: compare the raw score to the equivalent training cutoff.
    # The first occurrence of the global maximum is the latest possible first crossing.
    for row, ref, prior, diagnostic in zip(
        rows, records, old["rows"], report["diagnostics"], strict=True
    ):
        assert row["student"] == prior["student"] and row["reactive"] == prior["reactive"]
        assert (row["seed"], row["track"]) == (ref["seed"], ref["track"])
        model = models[row["seed"]]
        x = study.states(ref)
        wall = next(i for i, obs in enumerate(x) if obs[study.live.WALL])
        assert wall == diagnostic["wall"] == row["student"]["first_wall"]
        scores = [model.frozen.risk(obs[None]) for obs in x[:wall]]
        raw_cutoff = model.negative / (model.negative + model.positive)
        cut = next((i for i, score in enumerate(scores) if score >= raw_cutoff), None)
        original = next((i for i, score in enumerate(scores) if score >= 0.5), None)
        assert original == diagnostic["original"] == prior["predictive"]["trigger"]
        assert cut == diagnostic["adjusted"] == row["predictive"]["trigger"]
        assert diagnostic["possible"] == (scores.index(max(scores)) >= wall - 16)
        expected = "miss" if cut is None else "hit" if wall - cut <= 16 else "false_alarm"
        assert row["alert"] == expected
    logs = study.checked(root / study.live.LOG, report["counters_sha256"]).read_bytes().splitlines()
    assert len(rows) == 18 and len(logs) == 54
    for i, row in enumerate(rows):
        student = row["student"]
        base = study.read(root / "{model}-{track}.json".format(**student), student["tape_sha256"])
        for j, arm in enumerate(study.live.ARMS):
            r = row[arm]
            tape = study.read(root / "{model}-{track}.json".format(**r), r["tape_sha256"])
            assert len(tape) == r["decisions"]
            assert (
                study.live.check_counter(json.loads(logs[3 * i + j]), 0, len(tape)) == r["events"]
            )
            if not r["changes"]:
                assert tape == base
            else:
                first = r["changes"][0]
                assert tape[:first] == base[:first] and tape[first] != base[first]
                assert all(r["trigger"] <= k < r["trigger"] + 8 for k in r["changes"])
    verdict = study.decision(rows, old)
    assert verdict == {k: report[k] for k in verdict}
