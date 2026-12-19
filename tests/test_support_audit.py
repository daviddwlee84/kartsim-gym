"""Synthetic metadata only. No KartSim checkout, assets or private IDs required."""

import json
import subprocess
from hashlib import sha256
from pathlib import Path

import pytest


@pytest.fixture
def audit(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import support_audit

    return support_audit


def entry(key, **updates):
    return {
        "track": key,
        "gameType": "speed",
        "laps": 2,
        "trainable": True,
        "blockers": [],
        **updates,
    }


@pytest.mark.parametrize(
    ("updates", "expected"),
    [
        ({"relaxedBlockers": ["special-surface"]}, "catalog_trainable"),
        ({"trainable": False, "blockers": ["special-surface"]}, "catalog_blocked"),
        (
            {"trainable": False, "blockers": ["moving-road", "road-descriptor", "special-surface"]},
            "catalog_blocked",
        ),
        (
            {
                "trainable": False,
                "laps": 0,
                "gameType": "",
                "blockers": ["no-lap-count-in-the-track-table"],
            },
            "catalog_blocked",
        ),
        ({"trainable": False, "blockers": ["load-error:missing"]}, "unconfirmed"),
        ({"trainable": False, "blockers": ["unknown"]}, "unconfirmed"),
        ({"trainable": False}, "unconfirmed"),
        ({"blockers": ["special-surface"]}, "unconfirmed"),
        ({"gameType": "item"}, "unconfirmed"),
        ({"laps": True}, "unconfirmed"),
        ({"laps": 0}, "unconfirmed"),
        ({"track": "sample_rvs"}, "unconfirmed"),
    ],
)
def test_admission(audit, updates, expected):
    assert audit.admission(entry("sample", **updates), False) == expected


@pytest.fixture
def panel(audit, monkeypatch):
    reg = audit.registry
    monkeypatch.setattr(reg, "POOL", set())
    monkeypatch.setattr(reg, "DEVELOPMENT", set())
    monkeypatch.setattr(reg, "RETIRED_THEMES", {"old"})
    directory = []
    accepted = []
    for key in ("old_R01", "old_R02", "sealed_R01", "sealed_R01_rvs", "sealed_R02", "item_R01"):
        mode = "item" if key.startswith("item") else "speed"
        aliases = ["nickname"] if key == "sealed_R02" else []
        row = {"id": key, "theme": key.split("_")[0], "gameType": mode, "aliases": aliases}
        directory.append({**row, "reverse": key.endswith("_rvs")})
        accepted.extend({"id": k, "gameType": mode} for k in [key, *aliases])
    frozen = reg.inventory(directory, accepted)
    monkeypatch.setattr(audit, "TOTAL", 3)
    monkeypatch.setattr(audit, "MEMBERSHIP", frozen["speed"]["reserved"]["membership_sha256"])
    maps = [
        entry("old_R01"),
        entry("SEALED_R01"),
        entry("sealed_R01_rvs", trainable=False, blockers=["special-surface"]),
        entry("nickname"),
    ]
    return directory, accepted, maps, frozen


def test_no_alias_substitution_or_double_counting(audit, panel):
    directory, accepted, maps, frozen = panel
    result = audit.audit(*panel)
    assert result == {
        "reserved_total": 3,
        "blocker_counts_nonexclusive": {"special-surface": 1},
        "membership_sha256": audit.MEMBERSHIP,
        "catalog_trainable": 1,
        "catalog_blocked": 1,
        "unconfirmed": 1,
        "runtime_support": "unconfirmed",
    }
    maps.append(entry("sealed_R02", trainable=False, blockers=["moving-road"]))
    assert audit.audit(directory, accepted, maps[::-1], frozen) == result
    maps[-1] = entry("sealed_R02")
    assert audit.audit(*panel)["catalog_trainable"] == 2
    maps.append(entry("NICKNAME"))
    with pytest.raises(ValueError, match="ambiguous"):
        audit.audit(*panel)


def test_offline_aggregate_and_redacted_failure(audit, panel, monkeypatch, tmp_path, capsys):
    directory, accepted, maps, frozen = panel
    base = audit.registry.CATALOG
    blobs = {
        base + "track-directory.json": json.dumps({"tracks": directory}).encode(),
        base + "tracks.json": json.dumps({"tracks": accepted}).encode(),
        audit.MAPS: json.dumps(maps).encode(),
    }
    frozen.update(
        schema="coverage-registry-v2",
        pin=audit.KARTSIM_COMMIT,
        metadata_sha256={k: sha256(v).hexdigest() for k, v in blobs.items() if k != audit.MAPS},
    )
    path = tmp_path / "registry.json"
    original = json.dumps(frozen)
    path.write_text(original)

    def git(cmd, *, stderr):
        assert cmd[:4] == ["git", "--no-lazy-fetch", "-C", str(tmp_path)]
        assert stderr == subprocess.DEVNULL
        if cmd[4:] == ["rev-parse", "HEAD"]:
            return audit.KARTSIM_COMMIT.encode()
        assert cmd[4] == "show" and cmd[5].startswith(audit.KARTSIM_COMMIT + ":")
        return blobs[cmd[5].split(":")[1]]

    monkeypatch.setattr(subprocess, "check_output", git)
    assert audit.main(tmp_path, path) == 0
    out, err = capsys.readouterr()
    assert not err
    assert json.loads(out) == {
        **audit.audit(*panel),
        "maps_sha256": sha256(blobs[audit.MAPS]).hexdigest(),
    }
    assert path.read_text() == original

    for field, wrong in [("TOTAL", 2), ("MEMBERSHIP", "0" * 64)]:
        with monkeypatch.context() as patch:
            patch.setattr(audit, field, wrong)
            assert audit.main(tmp_path, path) == 4
            assert capsys.readouterr() == ('{"audit": "unconfirmed"}\n', "")
    blobs[audit.MAPS] = b'[{"sealed_R02": false}]'
    assert audit.main(tmp_path, path) == 4
    assert capsys.readouterr() == ('{"audit": "unconfirmed"}\n', "")


def test_known_blocker_categories_are_redacted_and_deduplicated(audit):
    assert audit.categories(
        [
            "special-surface",
            "special-surface",
            "runtime-object:one",
            "runtime-object:two",
            "load-error:sensitive",
        ]
    ) == {"runtime-object", "special-surface"}
