"""Check the paired gate and independently rank individual archive heads."""

from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def study(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import rival_residual_scale

    return rival_residual_scale


def test_lift_only_and_changed_ego(study):
    scores = np.zeros((3, 2, 2, 13))
    scores[..., 5] = 2
    scores[:, :, 1, 6] = 1.5
    scores[1, 0, 0, 6] = 1.5
    scores[2, 0, 1, 6] = 0
    reference = np.zeros_like(scores)
    reference[..., 5] = 2
    commands = np.tile([0, 1, 0, 0, 0], (3, 1))
    result = study.evaluate(scores, reference, commands, 2)["offsets"]
    assert result["lift"]["accel"] == [1, 2, 3]
    assert result["normal"]["accel"] == [2]
    assert result["lift_only"]["accel"] == [1, 3]
    assert result["both_egos"]["accel"] == [1]
    scores[0, 0, 1, 6] = 3
    with pytest.raises(ValueError, match="1x"):
        study.evaluate(scores, reference, commands, 1)
    scores[0, 0, 1, 6] = np.nan
    with pytest.raises(ValueError, match="invalid"):
        study.winners(scores)


def test_slots_not_offsets_and_no_normal_switches(study):
    rows = []
    for size, (slots, n) in study.PANEL.items():
        for i in range(slots):
            offsets = {
                k: dict.fromkeys(study.actions.HEAD_NAMES, ()) for k in ("normal", "lift_only")
            }
            offsets["lift_only"]["accel"] = [1, 2] if i < 2 else []
            rows.append(
                {
                    "size": size,
                    "slot": i,
                    "n": n // slots + int(i < n % slots),
                    "offsets": offsets,
                    "min_forward_gap": -1,
                }
            )
    assert study.summarize(rows)["pass"]
    rows[-1]["offsets"]["normal"]["accel"] = [1]
    assert not study.summarize(rows)["pass"]
    rows[-1]["offsets"]["normal"]["accel"] = []
    rows[0]["offsets"]["lift_only"]["accel"] = []
    assert not study.summarize(rows)["pass"]
    with pytest.raises(ValueError, match="incomplete"):
        study.summarize(rows[:-1])


def test_input_hash(study, tmp_path):
    path = tmp_path / "example.json"
    path.write_text("{}")
    with pytest.raises(ValueError, match="archive drift"):
        study.checked(path, "0" * 64)


def test_archive_scalar_ranking(study):
    root = study.RUNS / "scale-inputs"
    if not root.exists():
        pytest.skip("requires private R96 and R97 summaries and plans under runs/scale-inputs")
    _, pairs = study.load(root)
    results = study.sweep(pairs)
    assert len(results) == 8
    for label, report in results.items():
        mode, scale = label.split("-")
        assert not report["pass"] and report["min_forward_gap"] > 6
        for (old, new), row in zip(pairs, report["rows"], strict=True):
            for s, t in zip(old["samples"], new["samples"], strict=True):
                command = study.actions.decode(s["command"])
                for i, key in enumerate(("normal", "lift")):
                    a = s["anchors"][i]
                    ref = t["parts"][i]["base"] if mode == "full" else a["presence"][i]
                    scores = [
                        int(scale) * x - (int(scale) - 1) * y
                        for x, y in zip(a["scores"][i], ref, strict=True)
                    ]
                    start = 0
                    for h, w, c in zip(
                        study.actions.HEAD_NAMES, study.actions.HEADS, command, strict=True
                    ):
                        part = scores[start : start + w]
                        assert (part.index(max(part)) != c) == (
                            s["offset"] in row["offsets"][key][h]
                        )
                        start += w
    for mode, events, offsets in [("full", 13, 137), ("measurement", 11, 48)]:
        grids = results[f"{mode}-8"]["grids"].values()
        counts = [g["counts"]["normal"]["any"] for g in grids]
        assert sum(x["events"] for x in counts) == events
        assert sum(x["offsets"] for x in counts) == offsets
