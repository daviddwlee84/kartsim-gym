"""Synthetic metadata only; no checkout, registration, simulator or checkpoint needed."""

import json
from hashlib import sha256
from pathlib import Path

import pytest


@pytest.fixture
def audit(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import fold_audit

    registry = fold_audit.registry
    monkeypatch.setattr(registry, "POOL", {"old_R01"})
    monkeypatch.setattr(registry, "DEVELOPMENT", set())
    monkeypatch.setattr(registry, "RETIRED_THEMES", {"dev"})
    monkeypatch.setattr(fold_audit.support_audit, "TOTAL", 1)
    digest = registry.fingerprint([("reserved_r01", False)])
    monkeypatch.setattr(fold_audit.support_audit, "MEMBERSHIP", digest)
    return fold_audit


def track(key, *aliases, code=2):
    return {
        "id": key,
        "theme": key.partition("_")[0],
        "aliases": list(aliases),
        "gameType": "speed",
        "reverse": key.endswith("_rvs"),
        "difficulty": code,
    }


def admitted(key):
    return {"track": key, "gameType": "speed", "trainable": True, "laps": 2, "blockers": []}


def inputs():
    rows = [
        track("old_R01", "old_R02"),
        track("old_R02_snow", "facelift_dev_R03"),
        track("dev_R03_rvs"),
        track("dev_R04"),
        track("dev_R04_rvs"),
        track("dev_R05", "dev_R05_extra"),
        track("dev_R06"),
        track("dev_R07"),
        track("dev_R08", code=0),
        track("dev_R08_rvs", code=None),
        *[track(f"dev_R{i}") for i in range(10, 14)],
        track("reserved_R01"),
    ]
    accepted = [
        {"id": key, "gameType": "speed"} for row in rows for key in (row["id"], *row["aliases"])
    ]
    maps = [admitted(r["id"]) for r in rows if r["id"] not in {"dev_R06", "dev_R07"}]
    maps.append(dict(admitted("dev_R05_extra"), laps=1))
    maps.append(dict(admitted("dev_R07"), trainable=False, blockers=["rail-config"]))
    return rows, accepted, maps, {"train": ["OLD_R02"], "overlap": ["dev_R04"]}


def test_proxy_quarantine_and_accounting(audit):
    plan = audit.audit(*inputs())
    summary = plan["summary"]
    assert summary["disposition"] == {
        "train": 1,
        "relative": 3,
        "overlap": 1,
        "catalog_blocked": 1,
        "unconfirmed": 2,
        "eligible": 6,
    }
    assert summary["admitted_training_ids"] == 1
    assert summary["admitted_in_training_proxies"] == 3
    assert summary["training_proxy_overlap"] == summary["exposed_proxy_overlap"] == 0
    assert summary["aliases"] == 3
    assert summary["by_code"]["0"]["eligible"] == summary["by_code"]["missing"]["eligible"] == 1
    assert summary["by_code"]["2"]["unconfirmed"] == 2
    assert len(plan["ledger"]) == sum(summary["disposition"].values()) == 14
    assert "reserved_R01" not in json.dumps(plan)
    assert "dev_R" not in json.dumps(summary)
    assert ["dev_R08", "dev_R08_rvs"] in plan["folds"]
    assert all(fold == sorted(fold) for fold in plan["folds"])


def test_sorted_seal_and_no_overwrite(audit, tmp_path):
    rows, accepted, maps, history = inputs()
    plan = audit.audit(rows, accepted, maps, history)
    repeat = audit.audit(rows[::-1], accepted[::-1], maps[::-1], history)
    path = tmp_path / "plan.json"
    digest = audit.seal(plan, path)
    assert audit.seal(repeat, tmp_path / "repeat.json") == digest
    with pytest.raises(FileExistsError):
        audit.seal({}, path)
    assert digest == sha256(path.read_bytes()).hexdigest()


def test_block_reserve_drift_and_ambiguous_inputs(audit, monkeypatch):
    rows, accepted, maps, history = inputs()
    with pytest.raises(ValueError, match="exposure"):
        audit.audit(rows, accepted, maps, {"train": ["reserved_R01"]})
    with pytest.raises(ValueError, match="exposure"):
        audit.audit(rows, accepted, maps, {"train": ["old_R01", "old_R02"]})
    with pytest.raises(ValueError, match="ambiguous"):
        audit.audit(rows, accepted, [*maps, admitted("OLD_R01")], history)
    monkeypatch.setattr(audit.support_audit, "MEMBERSHIP", "wrong")
    with pytest.raises(ValueError, match="reserve"):
        audit.audit(rows, accepted, maps, history)


def test_detect_split_family(audit, monkeypatch):
    original = audit.registry.balanced_folds

    def broken(rows, family, k):
        if k == audit.FOLDS:
            return [rows[i::k] for i in range(k)]
        return original(rows, family, k)

    monkeypatch.setattr(audit.registry, "balanced_folds", broken)
    with pytest.raises(ValueError, match="leakage"):
        audit.audit(*inputs())


def test_registration_and_pin_fail_closed(audit, tmp_path, monkeypatch, capsys):
    path = tmp_path / "registration.json"
    path.write_text("{}")
    with pytest.raises(ValueError, match="published"):
        audit.exposure(path)
    monkeypatch.setattr(audit.subprocess, "check_output", lambda *a, **kw: b"wrong")
    assert audit.main(tmp_path, path) == 4
    assert json.loads(capsys.readouterr().out) == {"gate": "blocked"}
