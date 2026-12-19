from pathlib import Path

import pytest


@pytest.fixture
def study(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import fold_drive

    return fold_drive


def test_duplicate_with_previous_and_same_group(study):
    row = {"track": "B", "status": "overlap", "startup": True, "similarity": {"A": 1.0}}
    hashes = {"A": "1", "B": "2"}
    assert study.conflicts([row], {"B": "b"}, hashes) == ["b"]
    assert study.conflicts([row], {"B": "b", "A": "a"}, hashes) == ["a", "b"]
    assert not study.conflicts([row], {"B": "b", "A": "b"}, hashes)
    row["startup"] = False
    assert study.conflicts([row], {"B": "b", "A": "b"}, hashes) == ["b"]


def test_proxy_weight_and_missing_rows(study):
    groups = {
        str(i): {"proxy": str(i), "fold": i, "reverse": False, "code": "3"} for i in range(1, 6)
    }
    groups["reverse"] = {**groups["1"], "reverse": True}
    groups["unique"] = {**groups["1"], "proxy": "other"}
    rows = [
        {
            "track": t,
            "model": m,
            "status": "evaluated",
            "outcome": "stuck" if t == "reverse" else "finished",
        }
        for t in groups
        for m in ("candidate", "parent")
    ]
    assert study.metrics(rows, groups)["parent"]["primary"] == 0.75
    with pytest.raises(ValueError, match="incomplete"):
        study.metrics(rows[:-1], groups)
