import json
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def score(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import scale_score

    return scale_score


@pytest.fixture
def inputs(score, tmp_path, monkeypatch):
    paths = {k: tmp_path / k for k in ("study", "screened", "baseline", "out")}
    study, screened, baseline = paths["study"], paths["screened"], paths["baseline"]
    pin = score.KARTSIM_COMMIT
    fresh = score.fresh_score
    ws = fresh.Workspace(SimpleNamespace(commit=pin), screened / "workspace")
    ws.client.mkdir(parents=True)
    monkeypatch.setattr(fresh.runtime, "workspace", lambda **kwargs: ws)
    server = ws.client / "env-server.mjs"
    server.write_bytes(b"test")
    monkeypatch.setattr(fresh, "SERVER", score.file_sha256(server))
    tracks = score.BASE + score.ADDED
    directions = [f"road{i}" for i in range(59)]
    hashes = {}
    for t in (*tracks, *directions):
        ws.track_file(t).write_text(t)
        hashes[t] = score.file_sha256(ws.track_file(t))
    history = {t: hashes[t] for t in tracks}
    registration = score.freeze(screened / "plan.json", {"pin": pin, "history": history})
    roads = [{"track": t, "track_sha256": hashes[t]} for t in directions]
    screen = {"registration": registration, "roads": roads, "hashes": hashes}
    monkeypatch.setattr(fresh, "SCREEN", score.freeze(screened / "screen.json", screen))
    groups = {
        t: {"proxy": str(i % 51), "fold": i % 51 % 5 + 1, "reverse": i >= 51, "code": 5 + i % 2}
        for i, t in enumerate(directions)
    }
    baseline.mkdir()
    plan = {"pin": pin, "seed": 999, "screen": fresh.SCREEN, "groups": groups}
    monkeypatch.setattr(fresh, "PLAN", score.freeze(baseline / "plan.json", plan))
    study.mkdir()
    seed = 152  # Trainer writes sixteen first for this seed.
    score.freeze(
        study / "plan.json",
        {
            "schema": "source-scale-v1",
            "pin": pin,
            "seed": seed,
            "rounds": 128,
            "sources": {"eight": score.BASE, "sixteen": tracks},
            "hashes": history,
            "parent": None,
            "workers": 16,
            "slots": 10,
            "rollout": 256,
        },
    )
    report = {}
    for name, args in score.configs(seed, study, tracks).items():
        folder = study / name
        folder.mkdir()
        sources = (args.track, *args.extra_tracks)
        totals = {
            "rounds": 128,
            "workers": 16,
            "envs": 160,
            "worker_tracks": sources * (16 // len(sources)),
            "decisions": 5_242_880,
            "decisions_by_track": dict.fromkeys(sources, 5_242_880 // len(sources)),
        }
        score.freeze(folder / "summary.json", totals)
        score.freeze(
            folder / "manifest.json",
            {
                "format": score.manifest.FORMAT,
                "kind": "train-ppo",
                "kartsim": {"pinned_commit": pin, "checkout_commit": pin},
                "command": {"args": {**asdict(args), "out": name}},
                "seeds": {
                    "torch": seed,
                    "numpy": seed,
                    "eval": 999,
                    "stage_resets": [152000, 152001],
                },
                "transfer_controls": {"warmup_per_env": 150, "snapshot_interval": 8, "seed": seed},
                "training_tracks": [{"id": t, "track_1s_sha256": hashes[t]} for t in sources],
                "results": totals,
            },
        )
        (folder / "last.pt").write_text(name)
        score.torch.save(fresh.ppo.Policy().state_dict(), folder / "actor.pt")
        report[name] = {
            "actor_sha256": score.file_sha256(folder / "actor.pt"),
            "sha256": score.file_sha256(folder / "last.pt"),
            "decisions": 5_242_880,
        }
    score.freeze(study / "summary.json", report)
    return paths


def test_raw_js_grid_and_home(score, inputs, monkeypatch):
    finish = score.evaluate.Race("finished", 12.0, 100, 1, actions=[1])
    dnf = score.evaluate.Race("stuck", None, 0, 1)
    calls, replays, loads = [], [], []
    load = score.torch.load

    def checked_load(stream, *, weights_only, map_location):
        assert weights_only is True and map_location == "cpu"
        loads.append(stream.getvalue())
        return load(stream, weights_only=weights_only, map_location=map_location)

    def race(policy, ws, track, *, engine):
        assert engine == "js"
        calls.append(track)
        return finish if track == score.BASE[0] or len(calls) % 2 == 0 else dnf

    def replay(path, ws):
        replays.append(path)
        return finish

    monkeypatch.setattr(score.torch, "load", checked_load)
    monkeypatch.setattr(score.evaluate, "race", race)
    monkeypatch.setattr(score.evaluate, "replay", replay)
    score.run(**inputs)
    out = inputs["out"]
    plan = score.read(out / "plan.json")
    result = score.read(out / "summary.json")
    assert loads == [
        (inputs["study"] / name / "actor.pt").read_bytes() for name in ("eight", "sixteen")
    ]
    assert plan["mirror"] is False and plan["arms"] == {"parent": "eight", "candidate": "sixteen"}
    assert len(calls) == 120 and len(replays) == 61
    assert len(score.read(out / "rows.json")) == 118
    assert result["training_seed"] == 152 and result["pair_pass"]
    assert result["delta"] == {"primary": 1, "pooled": 1, "finishes": 59}
    assert result["hard"]["candidate"] == {"code-5": [30, 30], "code-6": [29, 29]}
    assert result["hard"]["parent"] == {"code-5": [0, 30], "code-6": [0, 29]}
    assert [r["track"] for r in result["home"]] == [score.BASE[0]] * 2
    assert all(r["verified_actions_sha256"] for r in result["home"])
    assert result["plan_sha256"] == score.file_sha256(out / "plan.json")
    assert result["rows_sha256"] == score.file_sha256(out / "rows.json")
    from scale_report import verify

    _, groups, _, hashes = score.panel(inputs["screened"], inputs["baseline"])
    assert verify(inputs["study"], out, groups, hashes) == result
    result["metrics"]["candidate"]["finishes"] -= 1
    (out / "summary.json").write_text(json.dumps(result))
    with pytest.raises(ValueError, match="summary disagrees"):
        verify(inputs["study"], out, groups, hashes)


@pytest.mark.parametrize("change", ["bytes", "id", "hash", "history", "screen"])
def test_guard_added_sources(score, inputs, monkeypatch, change):
    fresh = score.fresh_score
    ws = fresh.runtime.workspace()
    t = score.ADDED[-1]
    if change == "bytes":
        ws.track_file(t).write_bytes(b"changed")
    else:
        original = fresh.panel

        def altered(*args):
            ws, groups, roads, hashes = original(*args)
            if change == "id":
                groups[t] = groups.pop("road0")
                roads[0]["track"] = t
            elif change == "hash":
                roads[0]["track_sha256"] = score.file_sha256(ws.track_file(t))
            else:
                path = inputs["screened"] / ("plan.json" if change == "history" else "screen.json")
                data = score.read(path)
                del data["history" if change == "history" else "hashes"][t]
                path.write_text(json.dumps(data))
            return ws, groups, roads, hashes

        monkeypatch.setattr(fresh, "panel", altered)
    with pytest.raises(ValueError, match="training"):
        score.run(**inputs)
    assert not inputs["out"].exists()


@pytest.mark.parametrize(
    "change",
    [
        "actor.pt",
        "last.pt",
        "budget",
        "seed",
        "parent",
        "source",
        "init",
        "lr",
        "warmup",
        "sticky_training",
        "delayed_training",
    ],
)
def test_reject_before_loading(score, inputs, monkeypatch, change):
    study = inputs["study"]
    folder = study / "sixteen"
    monkeypatch.setattr(score.torch, "load", lambda *a, **kw: pytest.fail("early load"))
    if change.endswith(".pt"):
        (folder / change).write_bytes(b"changed")
    elif change == "parent":
        path = study / "plan.json"
        path.write_text(json.dumps({**score.read(path), "parent": "warm"}))
    else:
        path = folder / "manifest.json"
        data = score.read(path)
        if change == "budget":
            data["results"]["decisions_by_track"][score.ADDED[-1]] -= 1
            (folder / "summary.json").write_text(json.dumps(data["results"]))
        elif change == "source":
            data["training_tracks"][-1]["track_1s_sha256"] = "changed"
        elif change == "warmup":
            data["transfer_controls"]["warmup_per_env"] = 0
        elif change in ("seed", "init", "lr"):
            data["command"]["args"][change] = 151
        else:
            data[change] = {}
        path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match=r"plan|budget|settings|checkpoint"):
        score.run(**inputs)
    assert not inputs["out"].exists()


@pytest.mark.parametrize("failure", ["home", "replay"])
def test_no_summary_on_failure(score, inputs, monkeypatch, failure):
    from kartsim_gym.backend import BackendError

    def race(policy, ws, track, *, engine):
        if failure == "home" and track == score.BASE[0]:
            raise BackendError("failed")
        return score.evaluate.Race("finished", 10.0, 100, 1, actions=[1])

    def replay(path, ws):
        seconds = 11.0 if failure == "replay" else 10.0
        return score.evaluate.Race("finished", seconds, 100, 1, actions=[1])

    monkeypatch.setattr(score.evaluate, "race", race)
    monkeypatch.setattr(score.evaluate, "replay", replay)
    with pytest.raises((ValueError, RuntimeError), match=r"incomplete Home|did not replay"):
        score.run(**inputs)
    assert not (inputs["out"] / "summary.json").exists()


def test_all_three_pairs_require_more_finishes_but_allow_equal_minimum(score):
    summaries = [
        {
            "training_seed": seed,
            "metrics": {
                "parent": {"finishes": 10, "primary": 0.2},
                "candidate": {"finishes": 11, "primary": 0.2},
            },
        }
        for seed in (151, 152, 153)
    ]
    assert score.study_pass(summaries)
    candidate = summaries[-1]["metrics"]["candidate"]
    candidate.update(finishes=10, primary=0.3)
    assert not score.study_pass(summaries)
    candidate.update(finishes=20, primary=0.1)
    assert not score.study_pass(iter(summaries))
    with pytest.raises(ValueError, match="registered seed"):
        score.study_pass(summaries[:2] + summaries[:1])


def test_three_direction_proxy_regression_blocks_one_seed(score):
    groups = {
        t: {"fold": i, "proxy": t, "code": 3, "reverse": False} for i, t in enumerate("cdefg", 1)
    }
    for t in ("a", "a_rvs", "b"):
        groups[t] = {**groups["c"], "proxy": "a", "reverse": t == "a_rvs"}

    summaries = []
    for seed in (151, 152, 153):
        # Seed 152 loses a singleton and gains two directions in one proxy.
        wins = {"parent": {"c" if seed == 152 else "a"}, "candidate": {"a", "a_rvs"}}
        rows = [
            {
                "model": model,
                "track": t,
                "status": "evaluated",
                "outcome": "finished" if g["fold"] > 1 or t in won else "stuck",
            }
            for model, won in wins.items()
            for t, g in groups.items()
        ]
        metrics = score.metrics(rows, groups)
        assert (metrics["parent"]["finishes"], metrics["candidate"]["finishes"]) == (5, 6)
        assert metrics["parent"]["primary"] == (1 / 2 if seed == 152 else 1 / 6)
        assert metrics["candidate"]["primary"] == 1 / 3
        summaries.append({"training_seed": seed, "metrics": metrics})

    # Every pair gains a finish and the mean minimum rises, but seed 152 regresses.
    assert not score.study_pass(summaries)


def test_hard_selection(score):
    from hard_draws import select

    groups = {str(i): {"code": c} for i, c in enumerate(("3", "5", "5", "5", "6"))}
    rows = [{"track": k} for k in groups]
    assert select(groups, rows) == rows[1:]
    with pytest.raises(ValueError, match="four hard"):
        select(groups, rows[:-1])
