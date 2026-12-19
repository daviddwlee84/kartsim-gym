"""Synthetic labels only. The external catalogues stay in the pinned checkout."""

from pathlib import Path

import pytest

from kartsim_gym.names import Catalogue, Entry, _table


@pytest.fixture
def catalog():
    tracks = [
        {"id": "a_R01", "aliases": ["renewed_a_R01"], "reverse": False, "title": "Base"},
        {"id": "a_R01_rvs", "aliases": [], "reverse": True, "title": "Back"},
    ]
    vehicles = [
        {"itemId": 0, "internalId": "old", "systemKey": "old", "title": "Old"},
        {"itemId": 0, "internalId": "new", "systemKey": "practiceKart", "title": "New"},
        {"itemId": 9, "internalId": "nine", "title": "nine (9)"},
        {"itemId": 11, "internalId": "echo", "title": "Echo"},
        {"itemId": 50111, "internalId": "import", "title": "Import"},
        {"itemId": 55011, "internalId": "echo", "title": "Variant"},
    ]
    return Catalogue.from_tables(
        tracks,
        vehicles,
        {"a_R01": ["Base", "Road A", "Alpha"]},
        {"New": ["Learner", "Practice"], "Echo": ["Echo", "Double"]},
        {},
        {"3:11": "Echo"},
        [{"id": "renewed_a_R01", "title": "Rebuilt", "reverse": False}],
        [
            {
                "source": "taiwan",
                "definition": {"itemId": 50111, "title": "Local"},
                "sourceTwItemId": 111,
            }
        ],
        [{"itemId": 55011, "title": "Variant", "cnItemId": 11}],
    )


def test_track_alias_and_direction(catalog):
    row = catalog.lookup("track", "RENEWED_A_R01")
    assert row.id == "a_R01" and row.display("zh-TW") == "Rebuilt (a_R01)"
    reverse = catalog.lookup("track", "A_R01_RVS")
    assert reverse.labels["en"] == "[Reverse] Road A"
    assert reverse.display("zh-TW") == "a_R01_rvs"
    assert catalog.lookup("track", "custom") is None
    assert len(catalog.search("roadA")) == 2


def test_kart_identity_is_not_a_label(catalog):
    assert catalog.lookup("kart", 0).internal == "new"
    assert catalog.lookup("kart", 9).labels == {}
    assert catalog.lookup("kart", 111) is None
    assert [e.id for e in catalog.taiwan_karts(111)] == ["50111"]
    assert not catalog.taiwan_karts(11)
    assert catalog.lookup("kart", 55011).cn_variant_of == 11
    assert [e.id for e in catalog.search("echo")] == ["11", "55011"]
    assert catalog.lookup("kart", 55011).labels == {"zh-TW": "Variant"}
    with pytest.raises(ValueError, match="empty"):
        catalog.search("  ")


def test_duplicate_alias_is_not_accepted():
    with pytest.raises(ValueError, match="ambiguous"):
        Catalogue([Entry("track", "A", {}, ("B",)), Entry("track", "b", {})])


def test_table_reads_data_not_code(tmp_path):
    path = tmp_path / "test.ts"
    path.write_text('export const names: string = {\n"abc":["def"],\n};\n')
    assert _table(path, "names") == {"abc": ["def"]}
    path.write_text("export const names = doSomething();")
    with pytest.raises(ValueError, match="unsupported"):
        _table(path, "names")


def test_report_keys_only(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    from catalogue_names import references

    sample = {
        "model": "other",
        "race": [{"track": "a", "kart": 0}],
        "decisions_by_track": {"b": 8},
        "player": "secret",
    }
    assert list(references(sample)) == [("track", "a"), ("kart", "0"), ("track", "b")]
