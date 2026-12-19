"""Visual memory must not become a sequencer or read unselected episodes."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from kartsim_gym.manifest import file_sha256


@pytest.fixture
def retrieval(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import visual_retrieval

    return visual_retrieval


def image(value):
    return np.full((27, 48, 3), value, dtype=np.uint8)


def test_train_only_reset_and_chosen_actions(tmp_path, retrieval):
    rows = []
    for i, greedy in enumerate((True, False)):
        path = tmp_path / f"demo-{i}.npz"
        np.savez(
            path,
            camera_rgb=np.stack([image(i), image(100)]),
            actions=np.array([[i, 1, 0, 0, 0], [2, 1, 0, 1, 0]]),
        )
        rows.append(
            {
                "split": "train",
                "teacher_greedy": greedy,
                "file": path.name,
                "sha256": file_sha256(path),
                "decisions": 2,
            }
        )
    rows.append({"split": "validation", "file": "missing.npz"})
    samples = list(retrieval.examples(tmp_path, rows, False))
    assert len(samples) == 4
    assert samples[2][0] == retrieval.History().push(image(1))[0]
    assert samples[1][0] != samples[3][0]  # same current frame, different past
    rows[0]["sha256"] = "wrong"
    sampled = list(retrieval.examples(tmp_path, rows, True))
    assert [s[2] for s in sampled] == [(1, 1, 0, 0, 0), (2, 1, 0, 1, 0)]
    with pytest.raises(ValueError, match="invalid dataset file"):
        list(retrieval.examples(tmp_path, rows, False))


@pytest.mark.parametrize("prefer_max", [True, False])
def test_ties_are_order_independent_and_choose_one_actual_action(retrieval, prefer_max):
    low = (0, 1, 0, 1, 1)
    high = (2, 1, 0, 0, 0)
    expected = high if prefer_max else low
    black = retrieval.History().push(image(0))
    gray = retrieval.History().push(image(80))
    for other, query, exact in [
        (black, black, True),
        (gray, retrieval.History().push(image(40)), False),
    ]:
        samples = [(*black, low, "low"), (*other, high, "high")]
        for order in (samples, samples[::-1]):
            memory = retrieval.Memory(order, prefer_max)
            action, source = memory.nearest(*query)
            assert tuple(action) == expected
            assert source == (("high" if prefer_max else "low") if exact else None)


def test_fine_detail_beats_pooled_tie_and_miss_uses_nearest(retrieval):
    samples = [
        (*retrieval.History().push(image(value)), (steer, 1, 0, 0, 0), str(value))
        for steer, value in enumerate([0, 1, 240])
    ]
    memory = retrieval.Memory(samples, prefer_max=False)
    for value, steer, exact in [(1, 1, True), (216, 2, False), (1, 1, True)]:
        action, source = memory.nearest(*retrieval.History().push(image(value)))
        assert action[0] == steer and (source is not None) is exact


def test_rollout_resets_history_and_counts_only_exact_queries(retrieval, monkeypatch):
    def rollout(track, mode, act, steer):
        assert (track, mode, steer) == ("village_R01", "camera_rgb", 2)
        act(image(0))
        act(image(1))
        return {"decisions": 2, "forced": 1, "changed": 0}

    monkeypatch.setattr(retrieval, "rollout", rollout)
    memory = retrieval.Memory([(*retrieval.History().push(image(0)), (2, 1, 0, 0, 0), "a")], False)
    for _ in range(2):
        result = retrieval.evaluate(memory, 2)
        assert result["exact_fraction"] == 0.5
        assert result["exact_by_demo"] == {"before": {"a": 1}, "during": {}, "after": {}}
        assert result["forced"] == 1 and result["changed"] == 0


def demo(data, name, value, steer, greedy=False):
    path = data / name
    np.savez(path, camera_rgb=image(value)[None], actions=np.array([[steer, 1, 0, 0, 0]]))
    return {
        "file": name,
        "split": "train",
        "teacher_greedy": greedy,
        "decisions": 1,
        "sha256": file_sha256(path),
    }


@pytest.fixture
def controls(tmp_path, retrieval, monkeypatch):
    monkeypatch.setattr(retrieval, "MATCHED_RGB", hashlib.sha256(image(80).tobytes()).hexdigest())
    monkeypatch.setattr(
        retrieval, "MATCHED_ACTIONS", hashlib.sha256(bytes([1, 1, 0, 0, 0])).hexdigest()
    )
    return [
        demo(tmp_path, "renamed.npz", 80, 1),
        demo(tmp_path, "greedy.npz", 0, 0, greedy=True),
        demo(tmp_path, "race-1.npz", 0, 2),  # filename alone must not decide
        {"split": "validation", "file": "missing.npz", "sha256": "unused"},
    ]


@pytest.mark.parametrize(("value", "steer"), [(80, 1), (80, 2), (20, 1), (20, 2)])
def test_reject_duplicate_partial_or_absent_match(tmp_path, retrieval, controls, value, steer):
    if (value, steer) == (20, 2):
        controls.pop(0)
    controls.append(demo(tmp_path, "copy.npz", value, steer))
    with pytest.raises(ValueError, match="training demonstration"):
        retrieval.split_matched(tmp_path, controls)


def test_only_six_leave_out_controls_and_exact_phase_sources(
    tmp_path, retrieval, monkeypatch, controls
):
    dataset = {
        "schema": "aligned-teacher-v1",
        "track": "village_R01",
        "pin": retrieval.KARTSIM_COMMIT,
        "checkout": retrieval.KARTSIM_COMMIT,
        "teacher_sha256": "teacher",
        "races": controls,
    }
    (tmp_path / "dataset.json").write_text(json.dumps(dataset))
    calls = []

    def rollout(track, mode, act, steer):
        calls.append(steer)
        for _ in range(109):
            act(image(0))
        return {"decisions": 109}

    monkeypatch.setattr(retrieval, "rollout", rollout)
    out = tmp_path / "out"
    retrieval.compare(tmp_path, out, leave_out_matched=True)
    report = json.loads((out / "report.json").read_text())
    assert report["excluded_match"]["file"] == "renamed.npz"
    assert calls == [0, 1, 2] * 2
    assert [(r["tie"], r["condition"]) for r in report["runs"]] == [
        (tie, condition) for tie in ("max", "min") for condition in ("clean", "left", "right")
    ]
    for row in report["runs"]:
        assert row["examples_by_demo"] == {"greedy.npz": 1, "race-1.npz": 1}
        source = "race-1.npz" if row["tie"] == "max" else "greedy.npz"
        assert row["exact_by_demo"] == {
            "before": {source: 100},
            "during": {source: 8},
            "after": {source: 1},
        }
        assert row["post_window_decisions"] == 1
