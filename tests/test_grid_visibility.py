"""Require identical openings, focal-only divergence and paired traffic scoring."""

import json
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def study(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import grid_visibility

    return grid_visibility


def test_mask_after_cut_only(study):
    class Model:
        def greedy(self, ego):
            return np.array([[int(ego["mask"].any()), 1, 0, 0, 0]])

    obs = {
        "state": np.zeros((3, 82)),
        "active": np.ones(3, dtype=bool),
        "mask": np.ones((3, 7), dtype=bool),
    }
    for mode in study.MODES:
        driver = study.Driver(Model(), lambda x: np.full((len(x), 5), 1), 1, mode)
        for _ in range(study.CUT):
            assert driver(obs)[1, 0] == 1
        assert driver(obs)[1, 0] == int(mode == "visible")
        assert driver.differences == [study.CUT] and obs["mask"].all()
        retired = {**obs, "active": np.array([True, False, True])}
        assert not driver(retired)[1].any()


def test_presence_keeps_valid_rows_and_hides_only_features(study):
    class Model:
        def greedy(self, ego):
            assert ego["mask"].tolist() == [[True, True, False, False, False, False, False]]
            assert ego["state"][0, 0] == 7
            return np.array([[int(ego["peers"].any()), 1, 0, 0, 0]])

    obs = {
        "active": np.ones(3, bool),
        "state": np.full((3, 82), 7.0),
        "peers": np.ones((3, 7, 8)),
        "mask": np.tile(np.arange(7) < 2, (3, 1)),
    }
    for mode in study.MODES:
        driver = study.Driver(Model(), lambda x: np.ones((len(x), 5)), 0, mode, presence=True)
        driver.step = study.CUT - 1
        assert driver(obs)[0, 0] == 1
        assert driver(obs)[0, 0] == int(mode == "visible")
        assert driver.differences == [study.CUT] and obs["peers"].all()


def test_first_divergence_cannot_include_rival(study):
    visible = {
        "frames": [{"active": [True] * 3}] * (study.CUT + 2),
        "commands": [[0] * 3 for _ in range(study.CUT + 1)],
    }
    masked = {**visible, "commands": [r.copy() for r in visible["commands"]]}
    assert study.check_prefix(visible, masked, [], 1) is None
    masked["commands"][-1][1] = 2
    assert study.check_prefix(visible, masked, [study.CUT], 1) == study.CUT
    masked["commands"][-1][0] = 1
    with pytest.raises(ValueError, match="focal"):
        study.check_prefix(visible, masked, [study.CUT], 1)
    with pytest.raises(ValueError, match="no-op"):
        study.check_prefix(visible, masked, [], 1)


def test_require_every_size_and_preserve_other_seats(study):
    rows = [
        {
            "size": n,
            "slot": i,
            **{
                a: {
                    "gains": int(a == "visible"),
                    "losses": 0,
                    "post_hits": 1,
                    "post_contacts": 1,
                    "strict": list(range(n)),
                }
                for a in study.MODES
            },
        }
        for n in study.order.grid.SIZES
        for i in range(n)
    ]
    assert study.summarize(rows)["pass"]
    rows[0]["visible"]["strict"].remove(2)
    result = study.summarize(rows)
    assert not result["pass"] and result["scores"]["3"]["lost"] == [[0, 2]]
    with pytest.raises(ValueError, match="grid"):
        study.summarize(rows[:-1])


def test_local_sources(study):
    if not (study.R89 / "summary.json").is_file():
        pytest.skip("requires R89")
    _, plan, _, _, refs = study.inputs()
    assert len(refs) == 16 and plan["cut"] == 128 and all(r["arm"] == "set" for r in refs)


@pytest.mark.parametrize("folder", ["grid-visibility-r91", "grid-presence-r92"])
def test_archive(study, folder):
    root = study.RUNS / folder
    if not (root / "summary.json").is_file():
        pytest.skip("requires " + folder)
    d = json.loads((root / "summary.json").read_bytes())
    plan = study.read(root / "plan.json", d["plan_sha256"])
    _, spec, _, _, refs = study.inputs()
    if folder == "grid-presence-r92":
        spec, originals = study.presence_inputs(spec)
        assert plan["keep_mask"] and plan["hidden_field"] == "peers"
        assert [r["visible"] for r in d["rows"]] == [r["visible"] for r in originals]
    assert spec == plan and d["cpu_s"] < plan["cpu_limit"]
    for r, ref in zip(d["rows"], refs, strict=True):
        n, i = r["size"], r["slot"]
        assert (n, i) == (ref["size"], ref["slot"]) and r["visible_sha256"] == ref["sha256"]
        v = study.read(study.order.ROOT / f"{n}-{i}-set.json", ref["sha256"])
        b = study.read(root / f"{n}-{i}-masked.json", r["masked_sha256"])
        first = next(
            (
                k
                for k, (a, c) in enumerate(zip(v["commands"], b["commands"], strict=False))
                if a != c
            ),
            None,
        )
        assert first == r["first"]
        if first is None:
            assert v == b
        else:
            assert first >= 128 and v["frames"][: first + 1] == b["frames"][: first + 1]
            assert [j for j in range(n) if v["commands"][first][j] != b["commands"][first][j]] == [
                i
            ]
        for mode, record in [("visible", v), ("masked", b)]:
            assert r[mode] == study.metrics(record, n, i)
            f = record["frames"]
            assert r[mode]["post_contacts"] == f[-1]["contacts"] - f[128]["contacts"]
            for e in r[mode]["events"]:
                if e["kind"] == "none":
                    continue
                j = e["rival"]
                start = 128 + e["start"]
                end = 128 + e["end"]
                sign = 1 if e["kind"] == "gain" else -1
                assert all(
                    sign * (x["route"][i] - x["route"][j]) <= -5 for x in f[start : start + 16]
                )
                assert all(
                    sign * (x["route"][i] - x["route"][j]) >= 5 for x in f[end - 15 : end + 1]
                )
                assert e["clean"] == all(
                    f[start - 1][key][k] == f[end][key][k]
                    for k in (i, j)
                    for key in ("hits", "rescues")
                )
    assert all(d[k] == v for k, v in study.summarize(d["rows"]).items())
