"""Check matched deadlines, censoring and frozen actor identity."""

import json
from pathlib import Path

import pytest


@pytest.fixture
def study(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import feedback_replication

    return feedback_replication


def race(outcome="finished", steps=500, events=()):
    return {"steps": steps, "outcome": outcome, "events": list(events)}


def grid(*pairs):
    tracks = list("abcdefghij")
    rows = [
        {"track": t, "donor": race(), "status": "changed", "live": a, "frozen": b}
        for t, (a, b) in zip(tracks[: len(pairs)], pairs, strict=True)
    ]
    rows.extend({"track": t, "status": "no_op"} for t in tracks[len(pairs) : -1])
    rows.append({"track": tracks[-1], "status": "short"})
    return rows, tracks


def test_late_or_censored_outcome_cannot_win(study):
    rows, tracks = grid(
        (race(steps=501), race("stuck")),
        (race(), race(study.pilot.CUTOFF)),
        (race(events=[817]), race("noProgress")),
        (race(), race()),
    )
    result = study.paired(rows, tracks)
    assert result["scores"]["eventual"] == list("abd")
    assert result["scores"]["exhausted"] == ["b"]
    assert result["live_only"] == [] and result["both"] == ["d"]
    assert result["lost_by_deadline"] == ["a", "c"]
    assert not result["pass"]


def test_gain_without_an_opposite_loss(study):
    rows, tracks = grid((race(), race("stuck")), (race("stuck"), race("noProgress")))
    assert study.paired(rows, tracks)["pass"]
    rows[1]["frozen"] = race()
    result = study.paired(rows, tracks)
    assert result["live_only"] == ["a"] and result["frozen_only"] == ["b"]
    assert not result["pass"]
    with pytest.raises(ValueError, match="panel"):
        study.paired(rows[:-1], tracks)


def test_refuse_unregistered_actor(study):
    with pytest.raises(ValueError, match="unregistered"):
        study.pilot.inputs("w512-282")


def test_local_replications_if_present(study):
    root = study.RUNS / "feedback-replication-r35"
    if not (root / "summary.json").is_file():
        pytest.skip("requires the private R35 replication")
    result = json.loads((root / "summary.json").read_bytes())
    plan = json.loads(study.checked(root / "plan.json", result["plan_sha256"]))
    assert tuple(plan["models"]) == study.MODELS and plan["pilot"] == study.REFERENCE
    assert set(result["reports"]) == set(result["replications"]) == set(study.MODELS)
    assert 0 < result["cpu_s"] < plan["limit"] == study.LIMIT
    for model in (study.pilot.MODEL, *study.MODELS):
        folder = (
            study.RUNS / "transfer-feedback-r34" if model == study.pilot.MODEL else root / model
        )
        digest = study.REFERENCE if model == study.pilot.MODEL else result["reports"][model]
        expected = result["pilot"] if model == study.pilot.MODEL else result["replications"][model]
        _, source, refs, _ = study.pilot.inputs(model)
        assert plan["actors"][model] == source["models"][model]
        assert plan["tracks"] == source["tracks"]
        assert (
            study.verify(folder, digest, model, plan["tracks"], plan["actors"][model]) == expected
        )
        report = json.loads(study.checked(folder / "summary.json", digest))
        for row in report["rows"]:
            t = row["track"]
            ref, counter = refs[t]
            assert row["donor"]["counter"] == counter
            assert all(row["donor"][k] == ref[k] for k in ("outcome", "steps", "seconds"))
            tapes = {}
            for arm in ("donor", "live", "frozen"):
                if arm not in row:
                    continue
                r = row[arm]
                tape = json.loads(study.checked(folder / f"{t}-{arm}.json", r["tape_sha256"]))
                assert (tape["track"], tape["outcome"], tape["seconds"], len(tape["actions"])) == (
                    t,
                    r["outcome"],
                    r["seconds"],
                    r["steps"],
                )
                assert study.pilot.check_counter(r["counter"], 0, r["steps"]) == r["events"]
                tapes[arm] = tape["actions"]
            held = study.pilot.held(tapes["donor"])
            if held is None:
                assert row["status"] == "short" and set(tapes) == {"donor"}
            else:
                assert tapes["frozen"] == held[: len(tapes["frozen"])]
                assert tapes["live"][:408] == tapes["frozen"][:408]
    assert result["passed"] is all(v["pass"] for v in result["replications"].values())
