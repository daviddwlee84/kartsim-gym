"""Check signed attribution without re-ranking the solo or count-only head."""

import json
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def study(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import rival_margin_source

    return rival_margin_source


def test_fixed_actions_and_signed_components(study):
    a, b, c = np.zeros((3, 13))
    a[4:7] = [9, 1, 6]
    b[4:7] = [8, 6, 5]
    c[4:7] = [0, 10, 8]
    result = study.attribute(a, b, c)
    assert result["accel"] == {
        "winner": 1,
        "runner": 2,
        "solo": -5,
        "presence": 6,
        "measurement": 1,
        "gap": 2,
        "solo_choice": 0,
    }
    assert result["steer"]["winner"] == 0 and result["steer"]["runner"] == 1
    a[0] = np.nan
    with pytest.raises(ValueError, match="invalid"):
        study.attribute(a, b, c)


def test_both_branches_strict_half_and_inclusive_ninety(study):
    h = {"gap": 2, "solo": 3, "presence": 0, "measurement": -1, "winner": 1, "solo_choice": 1}
    equal = {**h, "solo": 1, "presence": 2}
    pairs = [[h, h] for _ in range(9)] + [[h, equal]]
    result = study.head_score(pairs)
    assert result["pass"] and result["dominant"] == 9
    assert not study.head_score(pairs[1:])["pass"]
    with pytest.raises(ValueError, match="sum"):
        study.head_score([[h, {**h, "gap": 1}]])
    with pytest.raises(ValueError, match="paired"):
        study.head_score([[h]])


def test_reconstruction_checks_presence_even_without_a_choice_flip(study):
    from types import SimpleNamespace

    torch = study.torch
    base = torch.arange(13, dtype=torch.float32).reshape(1, 13)
    model = SimpleNamespace(
        base=SimpleNamespace(actor=lambda _: base),
        encode=lambda obs: torch.as_tensor(obs["peers"], dtype=torch.float32),
        adapter=lambda x: torch.ones((1, 14)) * x.sum(),
    )
    obs = {"peers": np.ones((1, 1))}
    full = (base + 1)[0].tolist()
    anchor = {
        "scores": [full],
        "presence": [base[0].tolist()],
        "heads": study.probe.contrasts(full, full),
    }
    assert study.decompose(model, obs, anchor, 0)["heads"]["accel"]["gap"] == 1
    anchor["presence"][0][0] += 0.25
    with pytest.raises(ValueError, match="reconstruct"):
        study.decompose(model, obs, anchor, 0)


def test_local_source(study):
    if not (study.ROOT / "summary.json").is_file():
        pytest.skip("requires R96")
    _, plan, _, _, selected, reference = study.inputs()
    assert len(plan["pairs"]) == len(selected) == len(reference) == 13
    assert sum(len(r["samples"]) for r in reference) == 184


def test_local_archive(study):
    root = study.RUNS / "rival-margin-source-r97"
    if not (root / "summary.json").is_file():
        pytest.skip("requires R97 archive")
    data = json.loads((root / "summary.json").read_bytes())
    _, plan, _, _, _, reference = study.inputs()
    assert study.read(root / "plan.json", data["plan_sha256"]) == plan
    assert data["cpu_s"] < plan["cpu_limit"]
    counts = {3: [], 5: [], 8: []}
    for r, old in zip(data["rows"], reference, strict=True):
        assert all(r[k] == old[k] for k in ("size", "slot", "steps"))
        for sample, prior in zip(r["samples"], old["samples"], strict=True):
            assert sample["offset"] == prior["offset"]
            flags = []
            for i, (p, a) in enumerate(zip(sample["parts"], prior["anchors"], strict=True)):
                offset = 0
                for head, width in zip(study.actions.HEAD_NAMES, study.actions.HEADS, strict=True):
                    full = a["scores"][i][offset : offset + width]
                    blank = a["presence"][i][offset : offset + width]
                    base = p["base"][offset : offset + width]
                    win, runner = sorted(range(width), key=full.__getitem__, reverse=True)[:2]
                    h = p["heads"][head]
                    assert (win, runner) == (h["winner"], h["runner"])
                    assert h["gap"] == full[win] - full[runner]
                    assert h["solo"] == base[win] - base[runner]
                    assert h["presence"] == pytest.approx(
                        (blank[win] - base[win]) - (blank[runner] - base[runner])
                    )
                    assert h["measurement"] == pytest.approx(
                        (full[win] - blank[win]) - (full[runner] - blank[runner])
                    )
                    if head == "accel":
                        flags.append(h["gap"] > 0 and h["solo"] > h["gap"] / 2)
                    offset += width
            assert len(flags) == 2
            counts[r["size"]].append(all(flags))
    for n, flags in counts.items():
        assert data["scores"][str(n)]["accel"]["dominant"] == sum(flags)
    assert data["pass"] == all(sum(flags) / len(flags) >= 0.9 for flags in counts.values())
    assert all(data[k] == v for k, v in study.summarize(data["rows"], plan["pairs"]).items())
