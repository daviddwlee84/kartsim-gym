"""Synthetic transfer-v1 records, not provenance or a real route review."""

import json
from hashlib import sha256
from itertools import combinations
from pathlib import Path

import pytest


@pytest.fixture
def gate(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import family_audit

    return family_audit


def digest(label):
    return sha256(label.encode()).hexdigest()


@pytest.fixture
def proposal(gate):
    def layout(track):
        return {"track": track, "sha256": digest(track), "aliases": []}

    pool = sorted(gate.POOL - gate.DEVELOPMENT)
    groups = []
    for split, tracks in (
        ("source", pool[:4]),
        ("adaptation", [f"target{i}" for i in range(4)]),
        ("sealed", [f"sealed{i}" for i in range(4)]),
        ("development", [*pool[4:], "china_R07", "wkc_R04", "village_R12", "village_R01"]),
    ):
        for track in tracks:
            groups.append({"family": track, "split": split, "layouts": [layout(track)]})
    groups[-1]["layouts"].append(layout("village_R01_rvs"))
    groups[4]["layouts"][0]["aliases"] = ["alternate"]
    return {
        "schema_version": "transfer-v1",
        "kartsim_commit": gate.KARTSIM_COMMIT,
        "engine": "native",
        "init": "random",
        "settings_sha256": digest("settings"),
        "seeds": [1, 2, 3],
        "history_sha256": digest("logs"),
        "lineage": [
            {
                "checkpoint": digest("root"),
                "parent": "random",
                "manifest_sha256": digest("first"),
                "tracks": ["village_R01"],
                "karts": [0],
            },
            {
                "checkpoint": digest("child"),
                "parent": digest("root"),
                "manifest_sha256": digest("second"),
                "tracks": sorted(gate.POOL),
                "karts": [0],
            },
        ],
        "inspected": sorted(gate.DEVELOPMENT),
        "families": groups,
        "reviews": [
            {
                "left": a["sha256"],
                "right": b["sha256"],
                "verdict": "disjoint",
                "evidence_sha256": digest("synthetic review"),
            }
            for left, right in combinations(groups, 2)
            for a in left["layouts"]
            for b in right["layouts"]
        ],
    }


@pytest.mark.parametrize("label", ["gold_R01", "MeChAniC_R01_rvs", "brodi_R02", "nemo_R01"])
def test_reject_scouted_themes_even_as_aliases(gate, proposal, label):
    proposal["families"][4]["layouts"][0]["aliases"].append(label)
    with pytest.raises(ValueError, match="scouted theme"):
        gate.audit(proposal)


def test_example(gate, proposal, tmp_path, capsys):
    path = tmp_path / "example.json"
    path.write_text(json.dumps(proposal))
    assert gate.main(path) == 0
    assert json.loads(capsys.readouterr().out)["families"] == {
        "source": 4,
        "adaptation": 4,
        "sealed": 4,
        "development": 7,
    }
    path.write_text('{"lineage": [], "lineage": []}')
    assert gate.main(path) == 4
    assert "duplicate JSON key" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("key", "value"),
    [("lineage", []), ("seeds", [1, 2]), ("kartsim_commit", "old"), ("init", digest("root"))],
)
def test_registration(gate, proposal, key, value):
    proposal[key] = value
    with pytest.raises(ValueError):
        gate.audit(proposal)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("parent", digest("missing")),
        ("parent", digest("child")),
        ("checkpoint", digest("root")),
        ("karts", []),
        ("karts", [False]),
        ("tracks", ["forest_R02"]),
        ("manifest_sha256", "unknown"),
        ("manifest_sha256", "0" * 64),
    ],
)
def test_incomplete_history(gate, proposal, key, value):
    proposal["lineage"][1][key] = value
    with pytest.raises(ValueError):
        gate.audit(proposal)


@pytest.mark.parametrize("track", ["alternate", "sealed2", "missing"])
def test_ancestor_or_inspection_exposure(gate, proposal, track):
    proposal["lineage"][0]["tracks"].append(track)
    with pytest.raises(ValueError, match=r"exposure|missing historical"):
        gate.audit(proposal)
    proposal["lineage"][0]["tracks"].pop()
    proposal["inspected"].append(track)
    with pytest.raises(ValueError, match=r"exposure|missing historical"):
        gate.audit(proposal)


@pytest.mark.parametrize("alias", ["alternate", "ALTERNATE_rvs", "village_R01", "target1_RVS"])
def test_alias_collision(gate, proposal, alias):
    proposal["families"][8]["layouts"][0]["aliases"].append(alias)
    with pytest.raises(ValueError, match="alias"):
        gate.audit(proposal)


def test_hash_collision(gate, proposal):
    proposal["families"][8]["layouts"][0]["sha256"] = digest("target0")
    with pytest.raises(ValueError, match="duplicate track hash"):
        gate.audit(proposal)


@pytest.mark.parametrize("index", [0, 4, 8])
def test_short_split(gate, proposal, index):
    proposal["families"][index]["split"] = "development"
    with pytest.raises(ValueError, match="distinct families"):
        gate.audit(proposal)


def test_development_cannot_be_source(gate, proposal):
    proposal["families"][-1]["split"] = "source"
    with pytest.raises(ValueError, match="eligible"):
        gate.audit(proposal)


def test_duplicate_family(gate, proposal):
    proposal["families"][8]["family"] = "TARGET0"
    with pytest.raises(ValueError, match="duplicate family"):
        gate.audit(proposal)


@pytest.mark.parametrize("bad", ["missing", "duplicate", "unknown", "overlap", "stale", "no proof"])
def test_review_coverage(gate, proposal, bad):
    reviews = proposal["reviews"]
    if bad == "missing":
        reviews.pop()  # A non-representative layout still needs review.
    elif bad == "duplicate":
        reviews[-1] = reviews[0]
    elif bad == "stale":
        proposal["families"][0]["layouts"][0]["sha256"] = digest("updated")
    elif bad == "no proof":
        del reviews[0]["evidence_sha256"]
    else:
        reviews[0]["verdict"] = bad
    with pytest.raises(ValueError, match=r"review|route evidence"):
        gate.audit(proposal)
