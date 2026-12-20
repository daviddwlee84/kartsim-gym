"""Protect the development split and paired transfer comparison."""

import json
from pathlib import Path

import pytest


@pytest.fixture
def study(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import width_transfer

    return width_transfer


@pytest.fixture
def panel():
    groups = {f"{f}-{n}": {"fold": f, "proxy": f"{f}-{n}"} for f in range(1, 6) for n in range(4)}
    ledger = [{"id": "train", "proxy": "retired"}, *({"id": t, "proxy": t} for t in groups)]
    groups["1-0"]["proxy"] = "retired"
    ledger[2]["proxy"] = "retired"
    groups["2-1"]["proxy"] = "2-0"
    return groups, ledger


def test_exclude_training_and_merged_groups(study, panel):
    groups, ledger = panel
    selected = study.select(groups, ledger, ["train"])
    assert selected == study.select(dict(reversed(list(groups.items()))), ledger, ["train"])
    assert len(selected) == len({groups[t]["proxy"] for t in selected}) == 10
    assert set(selected[:2]) == {"1-2", "1-3"}
    assert [groups[t]["fold"] for t in selected] == [1, 1, 2, 2, 3, 3, 4, 4, 5, 5]
    with pytest.raises(ValueError, match="ledger"):
        study.select(groups, ledger[1:], ["train"])
    with pytest.raises(ValueError, match="ledger"):
        study.select(groups, [*ledger, ledger[0]], ["train"])
    del groups["1-2"]
    with pytest.raises(ValueError, match="not enough"):
        study.select(groups, ledger, ["train"])


def test_strict_gains_must_retain_every_control(study, panel):
    groups, ledger = panel
    tracks = study.select(groups, ledger, ["train"])
    scores = {f"w{w}-{seed}": {"strict": tracks[:2]} for w in study.WIDTHS for seed in study.SEEDS}
    scores["w512-281"] = {"strict": tracks[:3]}
    scores["w512-282"] = {"strict": tracks[1:4]}
    result = study.compare(scores, tracks, groups)
    assert result[281]["pass"] and result[281]["fold_counts"][1] == [2, 1, 0, 0, 0]
    assert not result[282]["pass"] and result[282]["loss"] == tracks[:1]
    assert not result[283]["pass"]
    with pytest.raises(ValueError, match="panel"):
        study.compare(scores, tracks[:-1], groups)
    scores["w256-283"] = {"strict": ["train"]}
    with pytest.raises(ValueError, match="unexpected"):
        study.compare(scores, tracks, groups)


def test_reject_wrong_lineage_or_unpaired_draws(study, tmp_path, monkeypatch):
    hashes = {t: str(i) for i, t in enumerate(study.SOURCES)}
    weights = {"donor": "original"}
    plan = {
        "pin": study.KARTSIM_COMMIT,
        "parent": None,
        "weights": weights,
        "tracks": hashes,
        "sources": [study.BANK, study.GAP_REPORT],
        "seeds": study.SEEDS,
        "widths": study.WIDTHS,
        "updates": study.UPDATES,
        "per_road": study.PER_ROAD,
        "reset": 999,
        "kart": 0,
    }
    models = {
        f"w{w}-{s}": {"sha256": f"{w}-{s}", "draws": str(s)}
        for w in study.WIDTHS
        for s in study.SEEDS
    }

    def load():
        for file in ("plan.json", "summary.json"):
            (tmp_path / file).unlink(missing_ok=True)
        digest = study.freeze(tmp_path / "plan.json", plan)
        report = study.freeze(tmp_path / "summary.json", {"plan_sha256": digest, "models": models})
        monkeypatch.setattr(study, "REPORT", report)
        return study.students(tmp_path, hashes, weights)

    assert set(load()) == set(models)
    plan["parent"] = "unknown"
    with pytest.raises(ValueError, match="registration"):
        load()
    plan["parent"] = None
    models["w256-281"]["draws"] = "other"
    with pytest.raises(ValueError, match="unpaired"):
        load()
    models["w256-281"]["sha256"] = models["w512-281"]["sha256"]
    with pytest.raises(ValueError, match="exports"):
        load()
    (tmp_path / "plan.json").write_text(json.dumps({**plan, "kart": 1}))
    with pytest.raises(ValueError, match="digest mismatch"):
        study.students(tmp_path, hashes, weights)


def test_archived_retry_if_present(study):
    original = study.RUNS / "width-transfer-r29"
    retry = study.RUNS / "width-transfer-r29-retry"
    if not (retry / "summary.json").is_file():
        pytest.skip("requires the private R29 evaluation archives")
    first_plan = json.loads(
        study.checked(
            original / "plan.json",
            "ed077b1746ad63f362ebfe8f3b0658b15adb488b4f5c91c17239862a6a162c0e",
        )
    )
    report = json.loads((retry / "summary.json").read_bytes())
    plan = json.loads(study.checked(retry / "plan.json", report["plan_sha256"]))
    assert first_plan["cpu_limit"] == 350
    assert plan == {**first_plan, "cpu_limit": 480}
    assert report["cpu_s"] < plan["cpu_limit"]
    ledger = "workspace/webclone/KartSim-src/client/counts.jsonl"
    previous = study.checked(
        original / ledger, "13310e0fede3203efcbf003744a4445118a78d7a614cac2921de3e1f63e6d6dd"
    ).splitlines()
    current = (retry / ledger).read_bytes().splitlines()
    assert len(previous) == 59 and current[:59] == previous
    rows = report["rows"]
    assert len(current) == len(rows) == 60
    tracks = list(first_plan["tracks"])
    order = [(m, t) for m in first_plan["models"] for t in tracks]
    assert [(r["model"], r["track"]) for r in rows] == order
    repeated = set()
    for i, (row, line) in enumerate(zip(rows, current, strict=True)):
        events = study.check_counter(json.loads(line), 0, row["steps"])
        assert len(events) == row["rescues"]
        if row["outcome"] != "finished":
            continue
        name = "{model}-{track}.json".format(**row)
        raw = study.checked(retry / name, row["tape_sha256"])
        tape = json.loads(raw)
        assert tape["track"] == row["track"] and tape["outcome"] == "finished"
        assert tape["seconds"] == row["seconds"] and len(tape["actions"]) == row["steps"]
        if i < len(previous):
            assert raw == (original / name).read_bytes()
            repeated.add(name)
    assert len(repeated) == 36 and repeated == {p.name for p in original.glob("w*.json")}
    scores = study.counts(rows, plan["models"], tracks)
    assert scores == report["scores"]
    pairs = study.compare(scores, tracks, plan["groups"])
    assert {str(s): v for s, v in pairs.items()} == report["pairs"]
    assert report["passed"] is all(p["pass"] for p in pairs.values())
