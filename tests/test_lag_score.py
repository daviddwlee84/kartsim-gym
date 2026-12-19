"""Offline integrity and scoring checks for the changing-lag panel."""

import json
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from kartsim_gym import actions


@pytest.fixture
def lag(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import lag_score

    return lag_score


@pytest.fixture
def study(lag, tmp_path):
    hashes = {t: f"digest-{t}" for t in lag.BASE}
    plan = {
        "schema": "lag-rollout-v1",
        "pin": lag.KARTSIM_COMMIT,
        "seeds": [131, 132],
        "tracks": list(lag.BASE),
        "rounds": 64,
        "parent": lag.ad.PARENT,
        "hashes": hashes,
    }
    lag.freeze(tmp_path / "plan.json", plan)
    report = {}
    for name in ("131-clean", "131-delay", "132-clean", "132-delay"):
        folder = tmp_path / name
        folder.mkdir()
        totals = {"decisions_by_track": dict.fromkeys(lag.BASE, 65536), "decisions": 524288}
        if name.endswith("delay"):
            totals["delayed_training"] = {
                "seed": int(name[:3]),
                "maximum": 5,
                "period": 256,
                "decisions": 524288,
                "ages": [524283, 1, 1, 1, 1, 1],
                "changed": 4,
                "switches": 1,
            }
        lag.freeze(folder / "summary.json", totals)
        for filename in ("actor.pt", "last.pt"):
            (folder / filename).write_text(name + filename)
        report[name] = {
            "actor_sha256": lag.file_sha256(folder / "actor.pt"),
            "sha256": lag.file_sha256(folder / "last.pt"),
            "decisions": 524288,
            "rollout": totals.get("delayed_training"),
        }
    lag.freeze(tmp_path / "summary.json", report)
    return tmp_path, hashes


def test_budget_and_inventory(lag, study):
    folder, hashes = study
    plan, report = lag.audit(folder, hashes)
    assert set(report) == set(lag.ARMS)
    assert plan["hashes"] == hashes
    with pytest.raises(ValueError, match="plan"):
        lag.audit(folder, {**hashes, lag.BASE[0]: "other"})
    path = folder / "131-delay" / "summary.json"
    totals = json.loads(path.read_text())
    totals["decisions_by_track"][lag.BASE[0]] -= 1
    totals["decisions_by_track"][lag.BASE[1]] += 1
    path.write_text(json.dumps(totals))
    with pytest.raises(ValueError, match="budget"):
        lag.audit(folder, hashes)


@pytest.mark.parametrize("filename", ["actor.pt", "last.pt"])
def test_reject_changed_weights(lag, study, filename):
    folder, hashes = study
    (folder / "132-clean" / filename).write_bytes(b"changed")
    with pytest.raises(ValueError, match="checkpoint"):
        lag.audit(folder, hashes)


def test_reject_missing_exposure_or_arm(lag, study):
    folder, hashes = study
    path = folder / "summary.json"
    report = json.loads(path.read_text())
    report["132-delay"]["rollout"] = None
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="rollout"):
        lag.audit(folder, hashes)
    del report["132-delay"]
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="incomplete"):
        lag.audit(folder, hashes)


class FakeEnv:
    def __init__(self, lag, *, corrupt=False):
        self.lag = lag
        self.corrupt = corrupt
        self.played = []

    def reset(self, *, seed):
        assert seed == 20700
        self.obs = np.zeros(82, dtype=np.float32)
        return self.obs, {}

    def step(self, command):
        self.played.append(command)
        i = len(self.played)
        self.obs = self.lag.dr.forecast(self.obs, [command])
        self.obs[self.lag.ad.rf.WALL] = i in (2, 4)
        terminal = i == 8
        if self.corrupt and terminal:
            self.obs[self.lag.dr.PREV] = 99
        info = {"progress": i * 25, "race_time": 0.032 * i}
        if terminal:
            info["outcome"] = "noProgress"
        return self.obs, 0, False, terminal, info


def test_race_holds_skips_contact_and_terminal_echo(lag, monkeypatch):
    monkeypatch.setattr(lag.ld, "cpu_seconds", lambda: 10000)
    monkeypatch.setattr(lag.ad.rf, "HORIZON", 4)
    env = FakeEnv(lag)
    commands = [actions.decode(i) for i in range(8)]
    profile = ((0, 2), (4, 4), (6, 0))

    def policy(batch):
        assert batch.shape == (1, 82)
        np.testing.assert_array_equal(batch[0], env.obs)
        return [commands[len(env.played)]]

    row = lag.race(env, policy, profile)
    assert env.played == [commands[j] for j in (0, 0, 0, 1, 1, 1, 6, 7)]
    assert (row["holds"], row["skips"], row["verified_steps"]) == (4, 4, 8)
    assert row["finish_s"] is None and row["outcome"] == "noProgress"
    assert row["first_slow_contact"] == {
        "decision": 2,
        "progress_m": 50,
        "forward_kmh": 0,
        "peak_gain_12s_m": 100,
        "local_100m": True,
        "outcome": "noProgress",
    }
    assert lag.counts([row])["after_contact"] == {"noProgress": 1}
    env = FakeEnv(lag, corrupt=True)
    with pytest.raises(RuntimeError, match="echo"):
        lag.race(env, policy, profile)


def test_adaptive_projects_before_contact_from_past_echo_only(lag):
    env = FakeEnv(lag)
    seen = []

    def policy(batch):
        seen.append(batch[0, lag.ad.ECHO].copy())
        return [actions.decode(len(seen))]

    lag.race(env, policy, ((0, 1),), adaptive=True)
    assert env.played == [actions.decode(i) for i in (1, 1, 2, 3, 4, 5, 6, 7)]
    expected = lag.dr.forecast(np.zeros(82), [actions.decode(3)])
    np.testing.assert_array_equal(seen[3], expected[lag.ad.ECHO])


def test_full_offline_panel_uses_only_final_tensors(lag, study, monkeypatch):
    from kartsim_gym.baselines.ppo import Policy

    folder, _ = study
    init = folder / "parent.pt"
    weights = Policy().state_dict()
    lag.torch.save({"policy": weights}, init)
    monkeypatch.setattr(lag.ad, "PARENT", lag.file_sha256(init))
    plan_path = folder / "plan.json"
    plan = json.loads(plan_path.read_text())
    plan["parent"] = lag.ad.PARENT
    for track in {*lag.BASE, *(t for t, _ in lag.ad.PAIRS)}:
        (folder / track).write_text(track)
    plan["hashes"] = {t: lag.file_sha256(folder / t) for t in lag.BASE}
    plan_path.write_text(json.dumps(plan))
    path = folder / "summary.json"
    report = json.loads(path.read_text())
    for name, row in report.items():
        actor = folder / name / "actor.pt"
        lag.torch.save(weights, actor)
        row["actor_sha256"] = lag.file_sha256(actor)
    path.write_text(json.dumps(report))
    ws = SimpleNamespace(
        upstream=SimpleNamespace(commit=lag.KARTSIM_COMMIT), track_file=folder.joinpath
    )
    loads = []
    load = lag.torch.load

    def checked_load(*args, **kwargs):
        assert kwargs["weights_only"] is True and kwargs["map_location"] == "cpu"
        loads.append(1)
        return load(*args, **kwargs)

    def native(track, **kwargs):
        assert (track, kwargs["config"].kart) in lag.ad.PAIRS
        assert kwargs["engine"] == "native" and kwargs["engine_fallback"] is False
        assert kwargs["mode"] == "eval" and kwargs["auto_setup"] is False
        return nullcontext(FakeEnv(lag))

    monkeypatch.setattr(lag.torch, "load", checked_load)
    monkeypatch.setattr(lag.torch, "set_num_threads", lambda _: None)
    monkeypatch.setattr(lag.runtime, "workspace", lambda *args, **kwargs: ws)
    monkeypatch.setattr(lag, "KartSimEnv", native)
    out = folder / "scores"
    lag.run(folder, out, init)
    assert len(loads) == 5
    summary = json.loads((out / "summary.json").read_text())
    assert len(summary["rows"]) == 150 and summary["gate"] == "fail"
    assert all(row["verified_steps"] == 8 for row in summary["rows"])


def test_score_requires_both_seeds_both_blocks_and_no_clean_loss(lag):
    rows = [
        {
            "track": t,
            "kart": k,
            "profile": p,
            "mode": m,
            "outcome": "finished" if m.endswith("delay") or p == "clean" else "timeout",
            "finish_s": 123 if m.endswith("delay") else 120,
            "trace_sha256": "same",
            "first_slow_contact": None,
        }
        for t, k in lag.ad.PAIRS
        for p in lag.PROFILES
        for m in lag.MODES
    ]
    assert len(rows) == 150
    summary = lag.score(rows)
    assert summary["gate"] == "pass"
    assert summary["profiles"]["step"]["raw"]["dnfs"] == {"timeout": 5}
    clean = summary["paired"]["132-delay"]["132-clean"]["clean"]
    assert [pair[-1] for pair in clean["shared_finish_delta_s"]] == [3] * 5
    for broken in (rows[:-1], [*rows, rows[0]], [*rows[:-1], rows[0]]):
        with pytest.raises(ValueError, match="incomplete"):
            lag.score(broken)
    for block in lag.BLOCKS.values():
        changed = [
            {**row, "outcome": "timeout", "finish_s": None}
            if row["mode"] == "132-delay" and row["profile"] in block
            else row
            for row in rows
        ]
        assert lag.score(changed)["gate"] == "fail"
    rows[0]["trace_sha256"] = "changed"
    with pytest.raises(RuntimeError, match="diverged"):
        lag.score(rows)
