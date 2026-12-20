"""Match recovery draws and separate paired effective holds from clean retention."""

import json
from itertools import product
from pathlib import Path

import pytest


@pytest.fixture
def study(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import recovery_rehearsal

    return recovery_rehearsal


def test_matched_draws_keep_uncovered_roads(study):
    bank = {t: (range(100), None) for t in study.SOURCES}
    windows = {study.SOURCES[1]: (range(96), None)}
    a, b = study.indices(bank, windows, 281)
    changed = (a != b).reshape(256, 6, 40)
    assert changed[:, 1, :8].all() and changed.sum() == 256 * 8
    assert b[a != b].min() >= 600 and b[a != b].max() < 696


def test_noops_short_cases_and_rescues_are_not_wins(study):
    rows = [
        {
            "seed": s,
            "arm": a,
            "track": t,
            "cut": c,
            "outcome": "finished",
            "rescues": 0,
            "status_hold": "clean" if c is None else "effective",
        }
        for s, a, t, c in product(study.SEEDS, study.ARMS, study.SOURCES, study.TEST)
    ]
    for row in rows:
        if row["arm"] == "ordinary" and row["cut"] == 512:
            row["rescues"] = 1
    assert study.verdict(rows)["pass"]
    for row in rows:
        if row["seed"] == 281 and row["cut"] == 512 and row["arm"] == "recovery":
            row["status_hold"] = "noop"
    result = study.verdict(rows)
    assert not result["pass"] and result["pairs"][281]["effective"] == 6
    rows[18]["rescues"] = 1
    assert study.verdict(rows)["pairs"][281]["clean_lost"] == [study.SOURCES[0]]
    with pytest.raises(ValueError, match="race"):
        study.verdict(rows[:-1])


def test_local_archive(study):
    root = study.RUNS / "recovery-rehearsal-r43"
    if not (root / "summary.json").is_file():
        pytest.skip("requires private training runs")
    report = json.loads((root / "summary.json").read_bytes())
    plan = json.loads(study.checked(root / "plan.json", report["plan_sha256"]).read_bytes())
    assert (plan["test"], plan["source"], plan["updates"], plan["replace"]) == (
        [None, 512, 1024],
        study.SOURCE,
        256,
        8,
    )
    exports = json.loads(
        study.checked(root / "exports.json", report["exports_sha256"]).read_bytes()
    )
    assert len(exports) == 6
    for name, sha in exports.items():
        study.checked(root / f"{name}.pt", sha)
    bank, tracks, weights, _ = study.inputs()
    windows = study.load_windows(tracks, weights)
    for s in study.SEEDS:
        assert [study.digest(x) for x in study.indices(bank, windows, s)] == plan["draws"][str(s)]
    for r in report["rows"]:
        if r["outcome"] == "finished":
            p = root / "{model}-{track}-{cut}.json".format(**r)
            tape = json.loads(study.checked(p, r["tape_sha256"]).read_bytes())
            if r["cut"] is not None:
                t = r["cut"]
                assert tape[t : t + 8] == [tape[t - 1]] * 8
    assert len(report["rows"]) == 108
    for seed in study.SEEDS:
        paired = report["pairs"][str(seed)]
        clean, held, effective = [], [], []
        for arm in ("ordinary", "recovery"):
            rows = [r for r in report["rows"] if r["seed"] == seed and r["arm"] == arm]
            assert len(rows) == 18
            strict = {
                (r["track"], r["cut"])
                for r in rows
                if r["outcome"] == "finished" and r["rescues"] == 0
            }
            clean.append({t for t, c in strict if c is None})
            held.append({k for k in strict if k[1] is not None})
            effective.append(
                {
                    (r["track"], r["cut"])
                    for r in rows
                    if r["cut"] is not None and r["changed"] > 0 and r["decisions"] >= r["cut"] + 8
                }
            )
        common = effective[0] & effective[1]
        assert len(common) == paired["effective"]
        assert clean[0] - clean[1] == set(paired["clean_lost"])
        assert (held[1] - held[0]) & common == set(map(tuple, paired["wins"]))
        assert (held[0] - held[1]) & common == set(map(tuple, paired["losses"]))
    assert json.loads(json.dumps(study.verdict(report["rows"]))) == {
        k: report[k] for k in ("pass", "pairs")
    }
