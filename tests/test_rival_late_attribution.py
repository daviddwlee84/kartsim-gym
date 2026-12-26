"""Check target identity, masked null, factual recovery and per-window counts."""

import json
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def study(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import rival_late_attribution

    return rival_late_attribution


def test_replace_only_target(study):
    obs = {
        "state": np.ones((1, 82)),
        "peers": np.arange(24).reshape(1, 3, 8),
        "mask": np.array([[True, True, False]]),
    }
    swapped = study.replace(obs, 1, np.full(8, -1))
    assert swapped["state"] is obs["state"]
    assert np.all(swapped["peers"][0, 1] == -1)
    assert np.array_equal(swapped["peers"][0, [0, 2]], obs["peers"][0, [0, 2]])
    assert np.array_equal(obs["mask"], swapped["mask"]) and obs["peers"][0, 1, 0] == 8
    assert not study.replace(obs, 1, 0, True)["mask"][0, 1]
    with pytest.raises(ValueError, match="invisible"):
        study.replace(obs, 2, 0)


def test_reordered_target_and_unresolved(study, monkeypatch):
    def fake(model, ego, index, donor, command):
        return index, donor[0]

    monkeypatch.setattr(study, "anchor", fake)
    a = {"peers": np.array([[[99], [12]]]), "mask": np.ones((1, 2), bool), "state": [1]}
    b = {**a, "peers": np.array([[[42], [99]]])}
    result = study.sample(None, [(a, [3, 1]), (b, [1, 3])], 1, [0, 0], 46)
    assert result["normal"] == (1, 42) and result["lift"] == (0, 12) and result["same_others"]
    assert study.sample(None, [(a, [3, 1]), (b, [4, 3])], 1, [0, 0], 46)["unresolved"]


def test_both_anchors_required(study):
    def anchor(x, y):
        return {"choices": {"factual": {"exceed": x}, "swap": {"exceed": y}}}

    s = {"normal": anchor(0, 1), "lift": anchor(1, 0)}
    assert study.follows(s, "exceed")
    s["lift"] = anchor(1, 1)
    assert not study.follows(s, "exceed")


def test_local_archive(study):
    root = study.RUNS / "rival-late-attribution-r107"
    if not (root / "summary.json").exists():
        pytest.skip("requires R106 and R107 archives")
    data = json.loads((root / "summary.json").read_bytes())
    plan = study.checked(root / "plan.json", data["plan_sha256"])
    assert plan["gate"] == study.GATE and data["cpu_s"] < plan["cpu_limit"]
    prior = study.checked(study.ROOT / "summary.json", study.REPORT)
    focus = None
    for row, old in zip(data["rows"], [r for r in prior["rows"] if r.get("usable")], strict=True):
        name = row["id"] + ".json"
        records = study.checked(study.ROOT / name, old["sha256"])
        samples = study.checked(root / name, row["sha256"])
        assert [s["offset"] for s in samples] == old["offsets"]
        assert all(row[k] == v for k, v in study.metrics(samples).items())
        for s in samples:
            if row["id"] == study.FOCUS and s["offset"] == 46:
                focus = s
            if s["unresolved"]:
                continue
            if s["same_ego"] and s["same_others"]:
                assert s["normal"]["scores"]["swap"] == s["lift"]["scores"]["factual"]
                assert s["lift"]["scores"]["swap"] == s["normal"]["scores"]["factual"]
            for b in ("normal", "lift"):
                q = s[b]
                cmd = records[b]["commands"][s["offset"]][old["slot"]]
                assert tuple(q["choices"]["factual"].values()) == study.actions.decode(cmd)
                for key, vector in q["scores"].items():
                    assert study.choices(np.asarray(vector)) == q["choices"][key]
                assert (
                    study.logits.contrasts(q["scores"]["factual"], q["scores"]["swap"])
                    == q["heads"]
                )
    assert focus["same_ego"] and focus["same_others"]
    assert focus["normal"]["index"] == 3 and focus["lift"]["index"] == 0
    assert all(data[k] == v for k, v in study.summarize(data["rows"], focus).items())
