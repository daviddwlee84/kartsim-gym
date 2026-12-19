"""Metadata-only synthetic layouts. No geometry, simulator, network or private IDs."""

import json
from pathlib import Path

import pytest


@pytest.fixture
def registry(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import coverage_registry

    monkeypatch.setattr(coverage_registry, "DEVELOPMENT", {"old_R01"})
    monkeypatch.setattr(coverage_registry, "RETIRED_THEMES", {"blocked"})
    monkeypatch.setattr(coverage_registry, "POOL", set())
    return coverage_registry


def track(name, *aliases, mode="speed"):
    return {
        "id": name,
        "theme": name.split("_")[0],
        "gameType": mode,
        "reverse": name.endswith("_rvs"),
        "aliases": list(aliases),
    }


def accepted(rows):
    return [
        {"id": key, "gameType": row["gameType"]}
        for row in rows
        for key in (row["id"], *row["aliases"])
    ]


def test_count_direction_once_and_group_variants(registry):
    rows = [
        track("old_R01"),
        track("blocked_R03"),
        track("novel_R01", "facelift_novel_R01"),
        track("novel_R01_rvs"),
        track("novel_R01_snow"),
        track("novel_I02", mode="item"),
    ]
    result = registry.inventory(rows, accepted(rows))
    assert registry.inventory(rows[::-1], accepted(rows)[::-1]) == result
    assert "novel" not in json.dumps(result)
    assert result["all_types"]["all"]["accepted"] == 7
    assert result["all_types"]["reserved"]["canonical"] == 4
    speed = result["speed"]["reserved"]
    assert (speed["forward"], speed["reverse"], speed["family_proxies"]) == (2, 1, 1)
    assert (
        registry.inventory(rows, accepted(rows), ["FACELIFT_NOVEL_R01"])["speed"]["reserved"][
            "canonical"
        ]
        == 0
    )


def test_alias_and_theme_exposure_propagates(registry):
    rows = [
        track("old_R01"),
        track("bridge_R03", "facelift_old_R02"),
        track("other_R01", "bridge_R99"),
        track("other_I03"),
        track("unused_R01"),
    ]
    report = registry.inventory(rows, accepted(rows))
    assert report["speed"]["reserved"]["canonical"] == 1
    with pytest.raises(ValueError, match="exposure"):
        registry.inventory(rows, accepted(rows), ["missing_R01"])


def test_reject_ambiguous_registry(registry):
    rows = [track("old_R01"), track("other_R01")]
    with pytest.raises(ValueError, match="disagree"):
        registry.inventory(rows, accepted(rows)[:-1])
    with pytest.raises(ValueError, match="game type"):
        registry.inventory(rows, accepted([rows[0], track("other_R01", mode="item")]))
    rows.append(track("alias_R01", "OLD_R01"))
    with pytest.raises(ValueError, match="ambiguous"):
        registry.inventory(rows, accepted(rows))


def test_check_pack_sizes_without_reading_contents(registry, tmp_path, monkeypatch):
    file = tmp_path / "pack.rho"
    entry = {"name": file.name, "size": 4}
    with pytest.raises(ValueError, match="missing pack"):
        registry.pack_count(tmp_path, [entry])
    file.write_bytes(b"test")
    monkeypatch.setattr(Path, "open", lambda *a, **kw: pytest.fail("must not open a pack"))
    assert registry.pack_count(tmp_path, [entry]) == 1
    for invalid in [[entry, entry], [dict(entry, size=20)], [dict(entry, name="../pack.rho")], []]:
        with pytest.raises(ValueError):
            registry.pack_count(tmp_path, invalid)


def test_stratified_proxy_folds_do_not_touch_reserve(registry):
    rows = [
        track("old_R01"),
        track("old_R01_rvs"),
        track("old_R02"),
        track("old_R03"),
        track("novel_R01"),
    ]
    for row, code in zip(rows, [6, 6, 0, None, 1], strict=True):
        row["difficulty"] = code

    def run(items):
        return registry.inventory(items, accepted(items), folds=3, include_development_ids=True)

    report = run(rows)
    assert report == run(rows[::-1])
    folds = report["development_validation_ids"]
    assert len(folds) == 3 and all(folds)
    assert sorted(t for part in folds for t in part) == sorted(r["id"] for r in rows[:-1])
    assert any({"old_R01", "old_R01_rvs"} <= set(part) for part in folds)
    assert "novel" not in json.dumps(report)
    assert report["speed"]["development"]["difficulty"] == {"6": 2, "0": 1, "missing": 1}
    assert report["speed"]["development"]["groups_per_difficulty"]["6"] == 1
    assert report["speed"]["reserved"]["difficulty"] == {"1": 1}
    with pytest.raises(ValueError, match="folds"):
        registry.inventory(rows, accepted(rows), folds=4)
    with pytest.raises(ValueError, match="difficulty"):
        run([{**rows[0], "difficulty": -1}, *rows[1:]])


def test_five_balanced_groups_per_level(registry):
    rows = [{**track(f"old_R{i:02d}"), "difficulty": i % 3} for i in range(1, 16)]
    report = registry.inventory(rows, accepted(rows), folds=5)
    assert "development_validation_ids" not in report
    assert all(f["difficulty"] == {"0": 1, "1": 1, "2": 1} for f in report["development_folds"])
