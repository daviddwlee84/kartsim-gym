"""Offline state intervention checks. No checkpoint or simulator required."""

from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def panel(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import driving_panel

    return driving_panel


def test_home_subset_is_not_the_full_study(panel):
    assert panel.scope(True) == (("village_R01",), (0,))
    tracks, karts = panel.scope(False)
    assert len(set(tracks)) == 5 and set(karts) == {0, 83, 1398}


def test_stress_contract(panel):
    suite = panel.stress_suite("china_R07", 83)
    assert sum(t.episodes for t in suite.tasks) == 97
    assert all(t.config().kart == 83 and t.seed >= 20_000 for t in suite.tasks)
    assert all(t.track_for(suite.home_track) == "china_R07" for t in suite.tasks)
    assert all(t.seed < 20_000 for t in panel.benchmark.suite_v1().tasks)


def test_stress_counts_only_real_changes(panel):
    import gymnasium as gym

    class Fixed(gym.Env):
        action_space = gym.spaces.MultiDiscrete([4, 3, 2, 2, 2])

        def reset(self, **kwargs):
            self.steps = 0
            return np.ones(82), {}

        def step(self, action):
            self.steps += 1
            return np.ones(82), 0, self.steps == 8, False, {"outcome": "stuck"}

    rows = panel.stress_races(
        panel.stress_suite("wkc_R04", 0), lambda obs: np.zeros((1, 5)), lambda task, home: Fixed()
    )
    assert len(rows) == 97
    assert sum(r["changed"] for r in rows if r["condition"] != "action-noise") == 0
    assert sum(r["changed"] for r in rows if r["condition"] == "action-noise") > 0


class Env:
    def __init__(self, end=20, outcome="stuck"):
        self.end = end
        self.outcome = outcome
        self.runs = []

    def reset(self, seed):
        assert seed == 999
        self.runs.append([])
        return np.ones(82, dtype=np.float32), {}

    def progress(self, i):
        return 300 + i

    def step(self, action):
        run = self.runs[-1]
        run.append(action.tolist())
        i = len(run)
        obs = np.ones(82, dtype=np.float32)
        obs[0] = action[0]
        info = {"progress": self.progress(i)}
        if i == self.end:
            info.update(
                outcome=self.outcome, finished=self.outcome == "finished", race_time=i * 0.032
            )
        return obs, 0, False, i == self.end, info


def follow(obs):
    return np.array([[int(obs[0, 0]), 1, 0, 1, 0]])


def test_live_steering_only_and_regression(panel):
    env = Env(end=250)
    clean, *rows = panel.evaluate(env, follow, panel.STARTS)
    assert clean["status"] == "clean" and not clean["finished"]
    assert len(env.runs) == 11
    assert [(r["start"], r["direction"]) for r in rows] == [
        (i, d) for i in (32, 64, 100, 160, 240) for d in ("left", "right")
    ]
    assert all(r["prefix_matched"] and r["forced"] == 8 for r in rows)
    assert all(r["status"] == "no_op" and r["changed"] == 0 for r in rows[::2])
    assert all(r["status"] == "effective" and r["changed"] == 1 for r in rows[1::2])
    assert env.runs[2][31:34] == [[1, 1, 0, 1, 0], [2, 1, 0, 1, 0], [2, 1, 0, 1, 0]]


@pytest.mark.parametrize(("end", "status", "forced"), [(4, "unreachable", 0), (6, "partial", 2)])
def test_early_terminal_is_not_dropped(panel, end, status, forced):
    env = Env(end)
    _, left, right = panel.evaluate(env, follow, (4,), 3)
    assert len(env.runs) == 3
    for row in (left, right):
        assert row["status"] == status and row["forced"] == forced
        assert row["progress_m"] == 300 + end and row["local_100m"] is None
    assert right["changed"] == int(forced > 0)


@pytest.mark.parametrize("mismatch", ["action", "obs", "progress"])
def test_check_prefix_including_intervention_state(panel, mismatch):
    env = Env()
    step = env.step

    def altered(action):
        obs, *rest = step(action)
        if len(env.runs) == 2 and len(env.runs[-1]) == 3:
            if mismatch == "obs":
                obs[-1] = 0
            if mismatch == "progress":
                rest[-1]["progress"] += 1
        return obs, *rest

    def policy(obs):
        choice = follow(obs)
        if mismatch == "action" and len(env.runs) == 2 and len(env.runs[-1]) == 3:
            choice[0, 0] = 2
        return choice

    env.step = altered
    with pytest.raises(RuntimeError, match="prefix mismatch at decision 3"):
        panel.evaluate(env, policy, (3,))


def test_trial_can_stop_inside_a_reachable_window(panel):
    env = Env()
    step = env.step

    def early_stop(action):
        if action[0] == 2:
            env.end = 5
        return step(action)

    env.step = early_stop
    clean, _, right = panel.evaluate(env, follow, (4,), 3)
    assert clean["decisions"] == 20
    assert right["status"] == "partial" and right["changed"] == right["forced"] == 1
    assert right["release_m"] is None and right["local_100m"] is None


@pytest.mark.parametrize(
    ("peak", "outcome", "local"), [(380, "stuck", True), (381, "finished", False)]
)
def test_gain_after_release_is_not_finish(panel, peak, outcome, local):
    env = Env(end=382, outcome=outcome)
    env.progress = lambda i: (0 if i < 5 else 200) + 100 * (i == peak)
    _, _, right = panel.evaluate(env, follow, (2,), 3)
    assert right["release_m"] == 200
    assert right["peak_gain_12s_m"] == (100 if local else 0)
    assert right["local_100m"] is local
    assert right["finished"] is not local


def test_paired_over_all_and_jointly_effective_only(panel):
    rows = []
    for name, outcome in (("expert", "stuck"), ("generalist", "finished")):
        for row in panel.evaluate(Env(20, outcome), follow, (0, 5)):
            rows.append({"model": name, "track": "home", "kart": 0, **row})
    rows[-1].update(status="no_op", changed=0)
    result = panel.paired(rows[::-1])
    assert result["finish"] == {"generalist_only": 5}
    assert result["both_effective"] == 1 and result["local_100m"] == {"neither": 1}
    assert result["mean_generalist_minus_expert_s"] is None
    rows[0].update(finished=True, finish_s=0.5)
    assert panel.paired(rows)["mean_generalist_minus_expert_s"] == pytest.approx(0.14)
    with pytest.raises(ValueError, match="missing or duplicate"):
        panel.paired(rows[1:])


def test_refuse_overwrite_and_bad_windows(panel, tmp_path):
    with pytest.raises(FileExistsError):
        panel.panel(tmp_path, tmp_path, tmp_path)
    for starts, width in [((), 1), ((-1,), 1), ((0, 0), 1), ((0,), 0)]:
        with pytest.raises(ValueError, match="starts"):
            panel.panel(tmp_path, tmp_path, tmp_path / "new", starts, width)
