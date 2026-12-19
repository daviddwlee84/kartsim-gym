import json
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def score(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import exposure_score

    return exposure_score


def write(path, data):
    path.write_text(json.dumps(data))


@pytest.fixture
def study(score, tmp_path):
    root = tmp_path / "study"
    folder = root / "sixteen"
    folder.mkdir(parents=True)
    tracks = score.TRACKS
    hashes = {t: str(i) for i, t in enumerate(tracks)}
    pin = score.KARTSIM_COMMIT
    write(
        root / "plan.json",
        {
            "schema": "exposure-v1",
            "pin": pin,
            "seed": 152,
            "rounds": 256,
            "tracks": tracks,
            "hashes": hashes,
            "parent": None,
        },
    )
    args = replace(score.configs(152, root, tracks)["sixteen"], rounds=256)
    totals = {
        "rounds": 256,
        "workers": 16,
        "envs": 160,
        "worker_tracks": tracks,
        "decisions": 10_485_760,
        "decisions_by_track": dict.fromkeys(tracks, 655_360),
    }
    write(folder / "summary.json", totals)
    write(
        folder / "manifest.json",
        {
            "format": score.manifest.FORMAT,
            "kind": "train-ppo",
            "kartsim": {"pinned_commit": pin, "checkout_commit": pin},
            "command": {"args": {**asdict(args), "out": "elsewhere"}},
            "seeds": {"torch": 152, "numpy": 152, "eval": 999, "stage_resets": [152000, 152001]},
            "transfer_controls": {"warmup_per_env": 150, "snapshot_interval": 8, "seed": 152},
            "training_tracks": [{"id": t, "track_1s_sha256": hashes[t]} for t in tracks],
            "results": totals,
        },
    )
    (folder / "last.pt").write_bytes(b"never deserialize")
    (folder / "actor.pt").write_bytes(b"actor")
    export(score, root)
    return root, hashes


def export(score, root):
    folder = root / "sixteen"
    write(
        root / "summary.json",
        {
            "sixteen": {
                "sha256": score.file_sha256(folder / "last.pt"),
                "actor_sha256": score.file_sha256(folder / "actor.pt"),
                "decisions": 10_485_760,
            }
        },
    )


@pytest.mark.parametrize(
    "change",
    ["actor.pt", "last.pt", "parent", "source", "init", "init_sha256", "rounds", "budget", "pin"],
)
def test_reject_training_drift(score, study, change):
    root, hashes = study
    folder = root / "sixteen"
    if change.endswith(".pt"):
        (folder / change).write_bytes(b"changed")
    elif change == "parent":
        path = root / "plan.json"
        write(path, {**score.scale_score.read(path), "parent": "unexpected"})
    else:
        path = folder / "manifest.json"
        data = score.scale_score.read(path)
        if change == "source":
            data["training_tracks"][-1]["track_1s_sha256"] = "changed"
        elif change == "pin":
            data["kartsim"]["checkout_commit"] = "changed"
        elif change == "budget":
            counts = data["results"]["decisions_by_track"]
            counts[score.TRACKS[0]] -= 1
            counts[score.TRACKS[-1]] += 1
            write(folder / "summary.json", data["results"])
        elif change == "init_sha256":
            data[change] = "unexpected"
        else:
            data["command"]["args"][change] = 128
        write(path, data)
    with pytest.raises(ValueError, match=r"manifest|budget|plan|checkpoint"):
        score.audit(root, hashes)


def row(model, track, finish=False):
    return {
        "model": model,
        "track": track,
        "status": "evaluated",
        "outcome": "finished" if finish else "stuck",
    }


@pytest.fixture
def reference(score, tmp_path, monkeypatch):
    folder = tmp_path / "reference"
    folder.mkdir()
    groups = {
        f"road{i}": {
            "fold": i % 51 % 5 + 1,
            "proxy": str(i % 51),
            "code": ("5", 6, "5", "5")[i] if i < 4 else "2",
            "reverse": i >= 51,
        }
        for i in range(59)
    }
    plan = {
        "schema": "scale-score-v1",
        "training_seed": 152,
        "pin": score.KARTSIM_COMMIT,
        "arms": {"parent": "eight", "candidate": "sixteen"},
        "engine": "js",
        "kart": 0,
        "mirror": False,
        "seed": 999,
        "server": score.fresh_score.SERVER,
        "screen": score.fresh_score.SCREEN,
        "fold_plan": score.fresh_score.PLAN,
        "diagnostic": score.BASE[0],
    }
    rows = []
    for model, win in (("parent", "road0"), ("candidate", "road1")):
        trace = score.freeze(folder / f"{win}-{model}.json", [1])
        for track in groups:
            r = row(model, track, track == win)
            if track == win:
                r["verified_actions_sha256"] = trace
            rows.append(r)
    summary = {
        "training_seed": 152,
        "plan_sha256": score.freeze(folder / "plan.json", plan),
        "rows_sha256": score.freeze(folder / "rows.json", rows),
        "metrics": score.metrics(rows, groups),
        "home": [row(m, score.BASE[0]) for m in plan["arms"]],
    }
    monkeypatch.setattr(score, "R15", tmp_path / "aggregate.json")
    bind(score, folder, summary, monkeypatch)
    return folder, groups, rows


def bind(score, folder, summary, monkeypatch):
    write(folder / "summary.json", summary)
    digest = score.file_sha256(folder / "summary.json")
    write(score.R15, {"seeds": [151, 152, 153], "sources": ["first", digest, "third"]})
    monkeypatch.setattr(score, "R15_SHA256", score.file_sha256(score.R15))


@pytest.mark.parametrize(
    "change", ["aggregate", "summary", "rows", "replay", "seed", "pin", "metrics", "grid"]
)
def test_r15_chain_and_original_rows(score, reference, monkeypatch, change):
    folder, groups, rows = reference
    summary = score.scale_score.read(folder / "summary.json")
    seed = 152
    if change == "seed":
        seed = 151
    elif change == "aggregate":
        write(score.R15, {})
    elif change == "replay":
        (folder / "road0-parent.json").unlink()
    elif change in ("summary", "rows"):
        write(folder / f"{change}.json", {})
    else:
        if change == "grid":
            write(folder / "rows.json", rows[:-1])
            summary["rows_sha256"] = score.file_sha256(folder / "rows.json")
        elif change == "pin":
            path = folder / "plan.json"
            write(path, {**score.scale_score.read(path), "pin": "other"})
            summary["plan_sha256"] = score.file_sha256(path)
        else:
            summary["metrics"]["candidate"]["finishes"] += 1
        bind(score, folder, summary, monkeypatch)
    with pytest.raises(ValueError, match=r"digest|replay|protocol|metrics|grid"):
        score.verify_reference(folder, seed, groups)


@pytest.mark.parametrize("fail_home", [False, True])
def test_only_new_flat_actor_and_separate_home(
    score, study, reference, tmp_path, monkeypatch, fail_home
):
    from kartsim_gym.backend import BackendError

    root, hashes = study
    folder, groups, _ = reference
    actor = root / "sixteen" / "actor.pt"
    score.torch.save(score.fresh_score.ppo.Policy().state_dict(), actor)
    export(score, root)
    ws = SimpleNamespace(track_file=lambda track: tmp_path / track)
    roads = []
    for track in [*groups, score.BASE[0]]:
        path = ws.track_file(track)
        path.write_text(track)
        roads.append(
            {"track": track, "track_sha256": score.file_sha256(path), "status": "eligible"}
        )
    hashes[score.BASE[0]] = roads.pop()["track_sha256"]
    plan = score.scale_score.read(root / "plan.json")
    write(root / "plan.json", {**plan, "hashes": hashes})
    manifest = score.scale_score.read(root / "sixteen" / "manifest.json")
    manifest["training_tracks"][0]["track_1s_sha256"] = hashes[score.BASE[0]]
    write(root / "sixteen" / "manifest.json", manifest)
    monkeypatch.setattr(score.scale_score, "panel", lambda *_: (ws, groups, roads, hashes))
    calls, loads, replays = [], [], []
    load = score.torch.load
    finish = score.evaluate.Race("finished", 12.0, 100, 1, actions=[1])

    def checked_load(stream, *, weights_only, map_location):
        assert weights_only is True and map_location == "cpu"
        loads.append(stream.getvalue())
        return load(stream, weights_only=True, map_location="cpu")

    def race(policy, ws, track, *, engine):
        assert engine == "js"
        calls.append(track)
        if fail_home and track == score.BASE[0]:
            raise BackendError("Home failed")
        return finish

    def replay(path, ws):
        replays.append(path)
        return finish

    monkeypatch.setattr(score.torch, "load", checked_load)
    monkeypatch.setattr(score.evaluate, "race", race)
    monkeypatch.setattr(score.evaluate, "replay", replay)
    out = tmp_path / "out"
    if fail_home:
        with pytest.raises(ValueError, match="incomplete Home"):
            score.run(root, folder, tmp_path, tmp_path, out)
        assert not (out / "summary.json").exists()
        return
    score.run(root, folder, tmp_path, tmp_path, out)
    result = score.scale_score.read(out / "summary.json")
    assert loads == [actor.read_bytes()]
    assert calls == [*groups, score.BASE[0]] and len(replays) == 60
    assert len(score.scale_score.read(out / "rows.json")) == 59
    assert result["training_seed"] == 152 and result["pair_pass"]
    assert result["metrics"]["finishes"] == 59
    assert result["hard"][score.MODEL] == {"code-5": [3, 3], "code-6": [1, 1]}
    assert result["comparisons"]["eight"]["delta"]["primary"] == 1
    assert len(result["comparisons"]["sixteen"]["gained"]) == 58
    assert result["home"][score.MODEL]["verified_actions_sha256"]
    assert result["rows_sha256"] == score.file_sha256(out / "rows.json")
    from exposure_report import verify

    assert verify(root, folder, out, groups, hashes) == result
    for key, replacement in [("training_seed", 151), ("metrics", {}), ("pair_pass", False)]:
        write(out / "summary.json", {**result, key: replacement})
        with pytest.raises(ValueError, match=r"protocol|summary"):
            verify(root, folder, out, groups, hashes)
    write(out / "summary.json", result)
    (out / f"{score.BASE[0]}-{score.MODEL}.json").unlink()
    with pytest.raises(ValueError, match="replay"):
        verify(root, folder, out, groups, hashes)


@pytest.mark.parametrize(("lost", "arm"), [("road0", "eight"), ("road1", "sixteen")])
def test_hard_replacement_cannot_offset_loss(score, reference, lost, arm):
    _, groups, original = reference
    rows = [row(score.MODEL, t, t != lost) for t in groups]
    _, comparisons = score.compare(original, rows, groups)
    assert comparisons[arm]["hard_lost"] == [lost]
    assert comparisons["eight"]["delta"]["primary"] > 0
    assert not score.pair_pass(comparisons)
    with pytest.raises(ValueError, match="grid"):
        score.compare(original, rows[:-1], groups)


@pytest.mark.parametrize("metric", ["finishes", "primary"])
def test_strict_gate_in_every_seed_only_against_eight(score, metric):
    summaries = [
        {
            "training_seed": seed,
            "comparisons": {
                "eight": {"delta": {"finishes": 1, "primary": 0.1}, "hard_lost": []},
                "sixteen": {"delta": {"finishes": -1, "primary": -0.1}, "hard_lost": []},
            },
        }
        for seed in (151, 152, 153)
    ]
    assert score.study_pass(summaries)
    summaries[-1]["comparisons"]["eight"]["delta"][metric] = 0
    assert not score.study_pass(iter(summaries))
    with pytest.raises(ValueError, match="registered seed"):
        score.study_pass(summaries[:2] + summaries[:1])
