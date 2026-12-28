import json
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def score(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import fresh_score

    return fresh_score


@pytest.fixture
def inputs(score, tmp_path, monkeypatch):
    paths = {k: tmp_path / k for k in ("study", "screened", "baseline", "out")}
    study, screened, baseline = paths["study"], paths["screened"], paths["baseline"]
    upstream = SimpleNamespace(commit=score.KARTSIM_COMMIT)
    ws = score.Workspace(upstream, screened / "workspace")
    ws.client.mkdir(parents=True)
    monkeypatch.setattr(score.runtime, "workspace", lambda **kwargs: ws)
    server = ws.client / "env-server.mjs"
    server.write_bytes(b"test")
    monkeypatch.setattr(score, "SERVER", score.file_sha256(server))
    hashes = {}
    tracks = [f"road{i}" for i in range(59)]
    for track in (*score.BASE, *tracks):
        ws.track_file(track).write_text(track)
        hashes[track] = score.file_sha256(ws.track_file(track))
    sources = {t: hashes[t] for t in score.BASE}
    pin = score.KARTSIM_COMMIT
    registration = score.freeze(screened / "plan.json", {"pin": pin, "history": sources})
    roads = [{"track": t, "track_sha256": hashes[t], "status": "overlap"} for t in tracks]
    screen = {"registration": registration, "roads": roads, "hashes": hashes}
    monkeypatch.setattr(score, "SCREEN", score.freeze(screened / "screen.json", screen))
    groups = {
        t: {"proxy": str(i % 51), "fold": i % 51 % 5 + 1, "reverse": i >= 51, "code": 2}
        for i, t in enumerate(tracks)
    }
    baseline.mkdir()
    plan = {"pin": pin, "seed": 999, "screen": score.SCREEN, "groups": groups}
    monkeypatch.setattr(score, "PLAN", score.freeze(baseline / "plan.json", plan))
    study.mkdir()
    score.freeze(
        study / "plan.json",
        {
            "schema": "scratch-pair-v1",
            "pin": pin,
            "rounds": 128,
            "seeds": {"single": 141, "eight": 142},
            "sources": {"single": [score.BASE[0]], "eight": list(score.BASE)},
            "hashes": sources,
            "parent": None,
        },
    )
    report = {}
    for name, training in score.SOURCES.items():
        folder = study / name
        folder.mkdir()
        (folder / "last.pt").write_text(name)  # Never deserialize the trainer checkpoint.
        score.torch.save(score.ppo.Policy().state_dict(), folder / "actor.pt")
        report[name] = {
            "actor_sha256": score.file_sha256(folder / "actor.pt"),
            "sha256": score.file_sha256(folder / "last.pt"),
            "decisions": 5_242_880,
        }
        score.freeze(
            folder / "summary.json",
            {
                "rounds": 128,
                "decisions": 5_242_880,
                "decisions_by_track": dict.fromkeys(training, 5_242_880 // len(training)),
            },
        )
    score.freeze(study / "summary.json", report)
    return paths


def test_grid_replays_and_excludes_home(score, inputs, monkeypatch):
    loaded, replayed = [], []
    load = score.torch.load
    finish = score.evaluate.Race("finished", 12.0, 100, 1, actions=[1])
    dnf = score.evaluate.Race("stuck", None, 0, 1)

    def checked_load(path, *, weights_only, map_location):
        assert path.name == "actor.pt" and weights_only is True and map_location == "cpu"
        loaded.append(path.parent.name)
        return load(path, weights_only=weights_only, map_location=map_location)

    calls = []

    def race(policy, ws, track, *, engine):
        assert engine == "js"
        calls.append(track)
        return finish if track == score.BASE[0] or len(calls) % 2 == 0 else dnf

    def replay(path, ws):
        replayed.append(path)
        return finish

    monkeypatch.setattr(score.torch, "load", checked_load)
    monkeypatch.setattr(score.evaluate, "race", race)
    monkeypatch.setattr(score.evaluate, "replay", replay)
    score.run(**inputs)
    out = inputs["out"]
    result = json.loads((out / "summary.json").read_text())
    assert loaded == ["single", "eight"]
    assert len(calls) == 120 and len(replayed) == 61
    assert len(json.loads((out / "rows.json").read_text())) == 118
    assert result["metrics"]["parent"]["finishes"] == 0
    assert result["delta"] == {"primary": 1, "pooled": 1, "finishes": 59}
    assert [r["track"] for r in result["home"]] == [score.BASE[0]] * 2
    assert all(r["verified_actions_sha256"] for r in result["home"])
    assert result["plan_sha256"] == score.file_sha256(out / "plan.json")


@pytest.mark.parametrize("change", ["seed", "parent", "source", "budget", "actor.pt", "last.pt"])
def test_reject_changed_training_before_driving(score, inputs, change):
    study = inputs["study"]
    if change.endswith(".pt"):
        (study / "eight" / change).write_bytes(b"changed")
    elif change == "budget":
        path = study / "eight" / "summary.json"
        totals = json.loads(path.read_text())
        totals["decisions_by_track"]["road1"] = totals["decisions_by_track"].pop(score.BASE[1])
        path.write_text(json.dumps(totals))
    else:
        path = study / "plan.json"
        plan = json.loads(path.read_text())
        if change == "seed":
            plan["seeds"]["single"] = 142
        elif change == "parent":
            plan["parent"] = "warm start"
        else:
            plan["hashes"][score.BASE[0]] = "changed"
        path.write_text(json.dumps(plan))
    with pytest.raises(ValueError, match=r"scratch plan|checkpoint"):
        score.run(**inputs)
    assert not inputs["out"].exists()


@pytest.mark.parametrize("training", [True, False])
def test_reject_changed_workspace_bytes(score, inputs, training):
    ws = score.runtime.workspace()
    ws.track_file(score.BASE[-1] if training else "road58").write_bytes(b"changed")
    with pytest.raises(ValueError, match="training track" if training else "changed direction"):
        score.run(**inputs)
    assert not inputs["out"].exists()


def test_reject_direction_with_training_bytes(score, inputs, monkeypatch):
    screened, baseline = inputs["screened"], inputs["baseline"]
    path = screened / "screen.json"
    screen = json.loads(path.read_text())
    screen["roads"][0]["track_sha256"] = screen["hashes"][score.BASE[0]]
    path.write_text(json.dumps(screen))
    monkeypatch.setattr(score, "SCREEN", score.file_sha256(path))
    path = baseline / "plan.json"
    plan = json.loads(path.read_text())
    path.write_text(json.dumps({**plan, "screen": score.SCREEN}))
    monkeypatch.setattr(score, "PLAN", score.file_sha256(path))
    with pytest.raises(ValueError, match="training overlap"):
        score.run(**inputs)


def test_mirror_normalizes_each_raw_view_before_averaging(score, monkeypatch):
    import numpy as np

    from kartsim_gym import observation

    torch = score.torch
    lateral = observation.index("lateral_speed")
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        model = score.ppo.Policy()
        for param in model.actor.parameters():
            param.zero_()
        model.obs_mean[lateral] = 2
        model.actor[0].weight[0, lateral] = 1
        model.actor[2].weight[0, 0] = 1
        model.actor[-1].weight[1, 0] = 1
        model.actor[-1].bias[1:3] = 2
        monkeypatch.setattr(torch, "load", lambda *args, **kwargs: model.state_dict())
        act = score.policy(Path("synthetic.pt"), mirror=True)

    # Left and Right scores are 2 + h(x)/2 and 2 + h(-x)/2, respectively,
    # where h is the increasing two-tanh path through the normalizer.
    obs = np.zeros((3, len(observation.NAMES)), dtype=np.float32)
    obs[:, lateral] = [1, -1, 0]
    # At zero the scores tie; argmax takes Left (the lower index).
    assert act(obs)[:, 0].tolist() == [1, 2, 1]


def test_reject_nonflat_and_nonfinite(score, tmp_path):
    path = tmp_path / "actor.pt"
    state = score.ppo.Policy().state_dict()
    score.torch.save({"model": state}, path)
    with pytest.raises(ValueError, match="flat PPO"):
        score.policy(path)
    state["obs_mean"][0] = float("nan")
    score.torch.save(state, path)
    with pytest.raises(ValueError, match="flat PPO"):
        score.policy(path)


@pytest.mark.parametrize("failure", ["backend", "home", "replay"])
def test_no_score_on_incomplete_or_unverified_races(score, inputs, monkeypatch, failure):
    from kartsim_gym.backend import BackendError

    def race(policy, ws, track, *, engine):
        if failure == "backend" or (failure == "home" and track == score.BASE[0]):
            raise BackendError("failed")
        if failure == "replay":
            return score.evaluate.Race("finished", 1.0, 100, 1, actions=[1])
        return score.evaluate.Race("stuck", None, 0, 1)

    monkeypatch.setattr(score.evaluate, "race", race)
    failed = score.evaluate.Race("stuck", None, 0, 1)
    monkeypatch.setattr(score.evaluate, "replay", lambda *_: failed)
    with pytest.raises((ValueError, RuntimeError), match=r"incomplete|did not replay"):
        score.run(**inputs)
    assert not (inputs["out"] / "summary.json").exists()


def test_reassemble_seeds_without_cross_pairing(score):
    from fresh_driver import SCHEDULES
    from paired_scratch import matched

    assert sorted(
        (seed, k) for schedule in SCHEDULES.values() for k, seed in schedule.items()
    ) == sorted((seed, arm) for seed in (141, 142, 143) for arm in ("single", "eight"))
    groups = {
        str(i): {"fold": i, "proxy": str(i), "code": "2", "reverse": False} for i in range(1, 6)
    }
    grid = {
        (s, k): [
            {
                "track": t,
                "model": k,
                "outcome": "finished" if k == "candidate" else "stuck",
                "status": "evaluated",
            }
            for t in groups
        ]
        for s in (141, 142, 143)
        for k in ("parent", "candidate")
    }
    assert matched(grid, groups)["pass"]
    grid[143, "candidate"][0]["outcome"] = "stuck"
    assert not matched(grid, groups)["pass"]
    del grid[142, "parent"]
    with pytest.raises(ValueError, match="six actors"):
        matched(grid, groups)


def test_scratch_lag_only_raw_eight(score, monkeypatch, tmp_path):
    from contextlib import nullcontext

    import scratch_lag as lag

    selected = []
    calls = []
    ws = SimpleNamespace(
        upstream=SimpleNamespace(commit=lag.KARTSIM_COMMIT),
        track_file=lambda _: tmp_path / "missing",
    )
    monkeypatch.setattr(lag.runtime, "workspace", lambda *a, **kw: ws)
    monkeypatch.setattr(lag, "audit", lambda *a: {"eight": {"actor_sha256": "test"}})
    monkeypatch.setattr(lag, "policy", lambda p: selected.append(p))
    monkeypatch.setattr(lag, "KartSimEnv", lambda *a, **kw: nullcontext(None))

    def race(env, actor, profile):
        calls.append(profile)
        return {"outcome": "stuck", "first_slow_contact": None}

    monkeypatch.setattr(lag, "race", race)
    lag.run(tmp_path, tmp_path / "out")
    assert selected == [tmp_path / "eight/actor.pt"]
    assert len(calls) == 30 and calls.count(((0, 2),)) == 5


def test_reject_mismatched_warmup(score):
    from paired_scratch import verify_settings

    args = {
        "lr": 0.0003,
        "hidden": 256,
        "chain": "race",
        "rounds": 128,
        "num_workers": 8,
        "envs_per_worker": 20,
        "rollout": 256,
        "max_kl": 0.0,
        "home_weight": 1,
        "seed": 141,
    }
    manifest = {
        "command": {"args": args},
        "transfer_controls": {"warmup_per_env": 150, "snapshot_interval": 8, "seed": 141},
    }
    verify_settings(manifest, 141)
    manifest["transfer_controls"]["warmup_per_env"] = 0
    with pytest.raises(ValueError, match="warm-up"):
        verify_settings(manifest, 141)


def test_equal_logit_combination_not_argmax_vote(score):
    from scratch_blend import combine

    torch = score.torch

    class Model:
        def __init__(self, value):
            self.value = value

        def norm(self, x):
            return x + self.value

        def actor(self, x):
            outputs = torch.zeros((len(x), 13))
            outputs[:, 1] = x[:, 0]
            outputs[:, 2] = 1.0
            return outputs

    actors = [Model(0), Model(0), Model(4)]
    assert combine(actors)(torch.zeros((1, 82))).tolist() == [[1, 0, 0, 0, 0]]
    with pytest.raises(ValueError, match="three"):
        combine(actors[:2])
