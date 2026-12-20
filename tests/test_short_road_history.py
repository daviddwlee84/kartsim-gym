"""Check temporal alignment, matched actor initialization, and dual control scoring."""

import json
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def study(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import short_road_history

    return short_road_history


@pytest.mark.parametrize("arm", ["duplicate", "history"])
def test_live_matches_training_at_reset_and_four_steps(study, arm):
    obs = np.zeros((1, 82), dtype=np.float32)
    for start, length in [(100, 10), (300, 2), (500, 1)]:
        x = np.arange(start, start + length, dtype=np.float32)[:, None].repeat(82, axis=1)
        data = study.trajectory(study.torch.from_numpy(x), arm).numpy()
        act = study.driver(lambda state: state, arm)
        for i, frame in enumerate(x):
            obs[0] = frame
            live = act(obs)
            expected = i if arm == "duplicate" else max(0, i - 4)
            np.testing.assert_array_equal(live[0], np.concatenate((frame, x[expected])))
            np.testing.assert_array_equal(live[0], data[i])
    with pytest.raises(ValueError, match="single"):
        act(np.zeros((2, 82)))


def test_score_resets_history_between_tracks(study, monkeypatch, tmp_path):
    from types import SimpleNamespace

    ws = SimpleNamespace(upstream=None, node_bin=None)
    monkeypatch.setattr(study.runtime, "workspace", lambda **_: ws)
    monkeypatch.setattr(study, "Workspace", lambda *_: ws)
    monkeypatch.setattr(study, "build", lambda *_, **__: ws)
    monkeypatch.setattr(study, "NAMES", ("history-281",))
    model = SimpleNamespace(as_policy=lambda _: lambda obs: obs)
    monkeypatch.setattr(study, "load_student", lambda *_: model)
    monkeypatch.setattr(study, "budget", lambda: None)
    monkeypatch.setattr(study.transfer, "LOG", "counts.jsonl")
    monkeypatch.setattr(study, "verify_rows", lambda *_: None)
    (tmp_path / "counts.jsonl").touch()

    def drive(out, workspace, stock, name, act, track, index):
        reset = np.full((1, 82), index * 100, dtype=np.float32)
        np.testing.assert_array_equal(act(reset), np.tile(reset, (1, 2)))
        for step in range(1, 6):
            frame = act(reset + step)
            np.testing.assert_array_equal(frame[:, 82:], reset + max(0, step - 4))
        return track, None

    monkeypatch.setattr(study.transfer, "drive", drive)
    tracks = {"first": "a", "second": "b"}
    assert study.score(tmp_path, tracks, {"history-281": {"sha256": "test"}}) == list(tracks)


def test_capacity_and_zero_extra_weights(study):
    torch = study.torch
    x = torch.randn(11, 82)
    net = study.initial_model(x, 281)
    for name in ("obs_mean", "obs_var"):
        v = getattr(net, name)
        assert torch.equal(v[:82], v[82:])
    for module in (net.actor, net.critic):
        assert torch.count_nonzero(module[0].weight[:, 82:]) == 0
        a, b = (module(net.norm(study.trajectory(x, arm))) for arm in study.ARMS)
        assert torch.equal(a, b)


def test_export_and_preprocessing_identity(study, tmp_path):
    torch = study.torch
    x = torch.randn(20, 82)
    features = {a: study.trajectory(x, a) for a in study.ARMS}
    idx = torch.arange(20).reshape(2, 10)
    exports = study.paired_fit(tmp_path, x, features, torch.randn(20, 13), idx, 281)
    assert len({v["initial_logits"] for v in exports.values()}) == 1
    assert len({v["draws"] for v in exports.values()}) == 1
    for name, entry in exports.items():
        arm = name.split("-")[0]
        path = tmp_path / f"{name}.pt"
        study.load_student(path, entry["sha256"], arm)
        other = next(a for a in study.ARMS if a != arm)
        with pytest.raises(ValueError, match="preprocessing"):
            study.load_student(path, entry["sha256"], other)


def test_gate_requires_same_seed_against_both(study, monkeypatch):
    def decision(rows, sources, tracks, groups, arm, *, control_arm="w256"):
        assert arm == "history"
        winners = {"duplicate": {281, 282}, "w256": {282, 283}}[control_arm]
        return {"pairs": {s: {"pass": s in winners} for s in study.SEEDS}}

    monkeypatch.setattr(study, "decision", decision)
    result = study.results([], [], {}, {}, {})
    assert result["passed_seeds"] == [282] and not result["pass"]


def test_local_archive(study):
    from student_state_rehearsal import read

    root = study.RUNS / "short-road-history-r61"
    if not (root / "summary.json").is_file():
        pytest.skip("requires R61 short history archive")
    report = json.loads((root / "summary.json").read_bytes())
    plan = read(root / "plan.json", report["plan_sha256"])
    exports = read(root / "exports.json", report["exports_sha256"])
    bank, sources, tracks, groups, teachers, parents, indices, prior = study.registration()
    assert report["cpu_s"] < plan["cpu_limit"] and plan["pin"] == study.KARTSIM_COMMIT
    assert (plan["dim"], plan["lag"], plan["padding"]) == (164, 4, "reset")
    assert (sources, tracks, teachers, parents) == (
        plan["sources"],
        plan["development"],
        plan["teachers"],
        plan["controls"],
    )
    torch = study.torch
    x, y = (torch.cat(parts) for parts in zip(*bank.values(), strict=True))
    assert study.digest(y) == plan["labels"]
    for arm in study.ARMS:
        parts = []
        for states, _ in bank.values():
            past = (
                states if arm == "duplicate" else torch.cat((states[:1].repeat(4, 1), states[:-4]))
            )
            parts.append(torch.cat((states, past), dim=1))
        assert study.digest(torch.cat(parts)) == plan["inputs"][arm]
    for seed in study.SEEDS:
        base = study.initial_model(x, seed)
        hashes = set()
        for arm in study.ARMS:
            name = f"{arm}-{seed}"
            info = exports[name]
            assert info["draws"] == plan["draws"][str(seed)] == study.digest(indices[seed])
            hashes.add(info["initial_logits"])
            student = study.load_student(root / f"{name}.pt", info["sha256"], arm)
            study.check_pair(base, student)
        assert len(hashes) == 1
    logs = (
        study.checked(root / study.transfer.LOG, report["counters_sha256"])
        .read_bytes()
        .splitlines()
    )
    rows = report["rows"]
    assert len(rows) == len(logs) == 96
    study.verify_rows(root, rows, logs, study.NAMES, {**sources, **tracks}, {})
    result = study.results(rows, prior, sources, tracks, groups)
    assert json.loads(json.dumps(result)) == {k: report[k] for k in result}

    def strict(name, roads):
        return {
            r["track"]
            for r in [*prior, *rows]
            if r["model"] == name
            and r["track"] in roads
            and r["outcome"] == "finished"
            and r["rescues"] == 0
        }

    passed = []
    for seed in study.SEEDS:
        history = f"history-{seed}"
        controls = (f"duplicate-{seed}", f"w256-{seed}")
        if all(
            strict(history, sources) >= strict(control, sources)
            and len(strict(history, tracks)) > len(strict(control, tracks))
            for control in controls
        ):
            passed.append(seed)
    assert report["passed_seeds"] == passed
    assert report["pass"] == (passed == list(study.SEEDS))
