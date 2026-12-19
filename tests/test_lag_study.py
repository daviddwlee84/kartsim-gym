import numpy as np
import pytest


def test_fifo_and_episode_isolation():
    pytest.importorskip("torch")
    from kartsim_gym.baselines.ppo import _DelayedRollout

    queues = [[], [], []]
    rollout = _DelayedRollout(131)
    rollout.reset(3)

    class Env:
        def step(self, actual):
            for j, queue in enumerate(queues):
                queue.append(proposed[j].copy())
                while len(queue) > rollout.lag[j] + 1:
                    queue.pop(0)
                np.testing.assert_array_equal(actual[j], queue[0])
            for j in np.flatnonzero(term | trunc):
                queues[j].clear()
            return None, None, term, trunc, None

    rng = np.random.default_rng(3)
    for i in range(800):
        proposed = rng.integers(0, 2, (3, 5))
        original = proposed.copy()
        term = np.array([i % 7 == 2, False, False])
        trunc = np.array([False, i % 258 == 257, False])
        rollout.step(Env(), proposed)
        np.testing.assert_array_equal(proposed, original)
    report = rollout.report()
    assert sum(report["ages"]) == report["decisions"] == 2400
    assert report["changed"] > 0 and report["switches"] > 0
    assert report["applied_sha256"] != report["proposal_sha256"]


def test_only_one_training_actuator():
    pytest.importorskip("torch")
    from kartsim_gym.baselines import ppo

    with pytest.raises(ValueError, match="one training actuator"):
        ppo.train(ppo.Args(), sticky_p=0.2, delay_rollout=True)


@pytest.fixture
def runners(monkeypatch):
    pytest.importorskip("torch")
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import fresh_driver
    import lag_study
    from road_diversity import BASE, PARENT

    from kartsim_gym.baselines import ppo

    calls = []

    def fake(args, **options):
        calls.append((args, options))
        if options.get("delay_rollout"):
            return {"delayed_training": {"ages": [524288], "changed": 1, "switches": 1}}
        return {}

    for runner in (fresh_driver, lag_study):
        monkeypatch.setattr(runner, "training_inputs", lambda tracks: dict.fromkeys(tracks, "hash"))
        monkeypatch.setattr(runner, "export", lambda *args: {})
    monkeypatch.setattr(lag_study, "file_sha256", lambda path: PARENT)
    monkeypatch.setattr(ppo, "train", fake)
    return fresh_driver, lag_study, calls, BASE


def test_scratch_never_loads_a_parent(runners, tmp_path):
    fresh, _, calls, roads = runners
    fresh.run(tmp_path / "study")
    assert len(calls) == 2
    for (args, options), tracks in zip(calls, (roads[:1], roads), strict=True):
        assert args.init is None and (args.track, *args.extra_tracks) == tracks
        assert args.rounds * args.rollout * args.envs_per_worker * args.num_workers == 5242880
        assert options == {"transfer_controls": True}


def test_only_delay_changes_per_seed(runners, tmp_path):
    from dataclasses import asdict

    _, lag, calls, roads = runners
    lag.run(tmp_path / "initial.pt", tmp_path / "study")
    assert len(calls) == 4
    for seed in lag.SEEDS:
        (a, x), (b, y) = [c for c in calls if c[0].seed == seed]
        assert asdict(a) | {"out": b.out} == asdict(b)
        assert (a.track, *a.extra_tracks) == roads
        assert x["transfer_controls"] and y["transfer_controls"]
        assert x["delay_rollout"] != y["delay_rollout"]
        assert a.rounds * a.rollout * a.envs_per_worker * a.num_workers == 524288


def test_contact_denominators(runners):
    from lag_forks import ARMS, totals

    def cell(trigger):
        return {
            name: {"triggered": trigger, "finish": True, "local": True if trigger else None}
            for name in ARMS
        }

    rows = [{"autonomous": cell(False)} for _ in range(2)] + [
        {"autonomous": cell(True), "fork": cell(True)} for _ in range(7)
    ]
    summary = totals(rows)[ARMS[0]]
    assert summary["autonomous"]["finishes"] == 9
    assert summary["autonomous"]["contact_finishes"] == summary["fork"]["starts"] == 7
    with pytest.raises(ValueError, match="missing"):
        totals(rows[:-1])


def test_stale_copies_and_releases(runners):
    from lag_forks import stale

    act = stale(lambda batch: batch, width=2)
    x = np.array([1])
    assert act(x)[0] == 1
    x[0] = 2
    assert act(x)[0] == 1 and act(x)[0] == 2
