"""Synthetic R6 records only: no game files, trained policies or simulator."""

import json
from hashlib import sha256
from pathlib import Path

import pytest


@pytest.fixture
def audit(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import selection_audit

    return selection_audit


def test_ties_do_not_use_target_or_input_order(audit):
    scores = {"a": 2, "b": 2, "c": 2}
    result = audit.selection(scores, {"a": 1, "b": 4, "c": 1})
    assert result["top"] == ["a", "b", "c"]
    assert result["top_mean"] == 2 and result["top_range"] == [1, 4]
    assert result["tau_b"] is None
    assert result["score_only_ties"] == 2 and result["both_tied"] == 1
    assert result == audit.selection(dict(reversed(scores.items())), {"a": 4, "b": 1, "c": 1})


def test_tau_b_with_target_ties(audit):
    result = audit.selection({"a": -1, "b": -2, "c": -3}, {"a": 1, "b": 2, "c": 2})
    assert result["top"] == ["a"]
    assert result["tau_b"] == pytest.approx(-2 / 6**0.5)
    assert result["target_only_ties"] == 1 and result["discordant"] == 2


def save(path, obj):
    data = json.dumps(obj).encode()
    path.write_bytes(data)
    return sha256(data).hexdigest()


@pytest.fixture
def records(audit, tmp_path, monkeypatch):
    prior = [f"old{i}" for i in range(21)]
    roads = [f"new{i}" for i in range(11)]
    tracks = [prior[0], *prior[8:]]
    hashes = {t: sha256(t.encode()).hexdigest() for t in prior}
    weights = {"parent": "original"}
    rows = []
    studies = []
    for seed in audit.SEEDS:
        directory = tmp_path / str(seed)
        studies.append(directory)
        summary = {"initial": dict.fromkeys(tracks)}
        for arm in audit.RESETS:
            name = f"{arm}-{seed}"
            (directory / arm).mkdir(parents=True)
            (directory / arm / "last.pt").write_bytes(name.encode())
            weights[name] = sha256(name.encode()).hexdigest()
            summary[arm] = {
                "sha256": weights[name],
                "decisions": 1_048_576,
                "evaluation": dict.fromkeys(tracks),
            }
            for i, track in enumerate(tracks):
                rows.append(
                    {
                        "track": track,
                        "child": weights[name],
                        "seed": seed,
                        "arm": arm,
                        "child_finish": seed if i in (0, 1) else None,
                        "parent_finish": 60 if i in (0, 2) else None,
                        "mixed_finish": 1,
                    }
                )
        save(directory / "summary.json", summary)
        save(
            directory / "plan.json",
            {
                "schema": "road-start-study-v1",
                "pin": "fixed",
                "parent": weights["parent"],
                "training_overrides": audit.RESETS,
                "seed": seed,
                "rounds": 128,
                "source": prior[:8],
                "added": prior[8:16],
                "development": prior[16:],
                "hashes": hashes,
            },
        )
    controls = tmp_path / "controls.json"
    save(
        controls,
        {
            "schema": "retention-probe-v1",
            "pin": "fixed",
            "engine": "js",
            "seed": 999,
            "parent": weights["parent"],
            "hashes": {t: hashes[t] for t in tracks},
            "rows": rows,
            "control_mismatches": [],
        },
    )
    plan = {
        "engine": "js",
        "seed": 999,
        "pin": "fixed",
        "prior": prior,
        "policy_sha256": weights,
    }
    monkeypatch.setattr(audit, "PLAN", save(tmp_path / "plan.json", plan))
    screen = {
        "plan_sha256": audit.PLAN,
        "hashes": hashes,
        "roads": [{"track": t, "status": "eligible"} for t in roads],
    }
    monkeypatch.setattr(audit, "SCREEN", save(tmp_path / "screen.json", screen))
    visits = {
        "screen_sha256": audit.SCREEN,
        "rows": [
            {"track": t, "model": k, "status": "evaluated", "outcome": "stuck", "seconds": None}
            for k in weights
            for t in roads
        ],
    }
    monkeypatch.setattr(audit, "VISITS", save(tmp_path / "summary.json", visits))
    return studies, controls, tmp_path


def test_gains_and_losses_survive_zero_net_and_ignore_mixtures(audit, records):
    result = audit.audit(*records)
    assert result["selection"]["home"]["top"] == ["default-61", "official75-61"]
    changes = result["models"]["default-61"]["dev_plus_added"]
    assert changes == {"kept": 0, "gained": 1, "lost": 1, "finished": 1}
    assert result["uniform_mean"] == 0


@pytest.mark.parametrize("case", ["engine", "hash", "missing", "duplicate", "parent", "nan"])
def test_invalid_controls(audit, records, case):
    _, path, _ = records
    report = audit.read(path)
    rows = report["rows"]
    if case == "engine":
        report["engine"] = "native"
    elif case == "hash":
        rows[0]["child"] = "other"
    elif case == "missing":
        rows.pop()
    elif case == "duplicate":
        rows[-1] = rows[0]
    elif case == "parent":
        rows[0]["parent_finish"] = None
    else:
        rows[0]["child_finish"] = float("nan")
    save(path, report)
    with pytest.raises(ValueError, match=r"control|seconds"):
        audit.audit(*records)


def test_reject_other_weights(audit, records):
    studies, _, _ = records
    (studies[0] / "default" / "last.pt").write_bytes(b"wrong")
    with pytest.raises(ValueError, match="weights"):
        audit.audit(*records)


def test_missing_first_visit_is_not_a_loss(audit, records, monkeypatch):
    path = records[2] / "summary.json"
    summary = audit.read(path)
    summary["rows"].pop()
    digest = save(path, summary)
    with pytest.raises(ValueError, match="published"):
        audit.audit(*records)
    monkeypatch.setattr(audit, "VISITS", digest)
    with pytest.raises(ValueError, match="incomplete first-visit"):
        audit.audit(*records)
