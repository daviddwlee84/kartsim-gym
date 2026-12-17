"""The benchmark suite, its scoring and the disturbance wrappers, on a fake env (no simulator)."""

from __future__ import annotations

import itertools
import json
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import pytest

from kartsim_gym import benchmark, observation, spaces, wrappers
from kartsim_gym.benchmark import Episode, Task

KM = observation.index("km_to_finish")


class FakeEnv(gym.Env):
    """A straight 'track': each decision with accel=forward covers 10 m of a 100 m route.

    It records the actions it receives; ``stall_after`` ends the episode unfinished.
    """

    def __init__(self, length_m: float = 100.0, stall_after: int | None = None):
        self.observation_space = spaces.observation_space()
        self.action_space = spaces.action_space("multidiscrete")
        self.length, self.stall_after = length_m, stall_after
        self.received: list[list[int]] = []
        self.seeds: list[int | None] = []
        self.closed = False

    def _obs(self) -> np.ndarray:
        obs = np.zeros(observation.OBS_DIM, dtype=np.float32)
        obs[KM] = max(0.0, self.length - self.progress) / 1000
        obs[0] = self.steps  # forward_speed slot: lets tests see which obs came back
        return obs

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        super().reset(seed=seed)
        self.seeds.append(seed)
        self.progress, self.steps = 0.0, 0
        return self._obs(), {}

    def step(self, action: Any):
        action = np.asarray(action).reshape(-1)
        self.received.append([int(x) for x in action])
        self.steps += 1
        self.progress += 10.0 if action[1] == 1 else 0.0
        info: dict[str, Any] = {"progress": self.progress, "race_time": self.steps * 0.032}
        finished = self.progress >= self.length
        stalled = self.stall_after is not None and self.steps >= self.stall_after
        if finished or stalled:
            info |= {"outcome": "finished" if finished else "stuck", "finished": finished}
            return self._obs(), 0.0, True, False, info
        return self._obs(), 0.0, False, False, info

    def close(self) -> None:
        self.closed = True


FORWARD = np.array([0, 1, 0, 0, 0])
IDLE = np.array([0, 0, 0, 0, 0])


def forward_policy(obs: np.ndarray) -> np.ndarray:
    return np.tile(FORWARD, (len(obs), 1))


# ---- wrappers ----------------------------------------------------------------------------------
def _drive(env: gym.Env, actions: list[np.ndarray], seed: int = 0) -> list[list[int]]:
    env.reset(seed=seed)
    for a in actions:
        _, _, terminated, _, _ = env.step(a)
        if terminated:
            break
    return env.unwrapped.received  # type: ignore[attr-defined]


def test_sticky_actions_repeat_previous_and_are_seeded() -> None:
    sequence = [np.array([i % 3, 1, 0, 0, 0]) for i in range(9)]
    always = _drive(wrappers.StickyActions(FakeEnv(length_m=1e9), p=1.0), sequence)
    assert all(a == always[0] for a in always)  # p=1 keeps the first action forever
    never = _drive(wrappers.StickyActions(FakeEnv(length_m=1e9), p=0.0), sequence)
    assert never == [list(a) for a in sequence]
    a = _drive(wrappers.StickyActions(FakeEnv(length_m=1e9), p=0.5), sequence, seed=7)
    b = _drive(wrappers.StickyActions(FakeEnv(length_m=1e9), p=0.5), sequence, seed=7)
    assert a == b


def test_action_noise_replaces_with_valid_actions() -> None:
    env = wrappers.ActionNoise(FakeEnv(length_m=1e9), p=1.0)
    got = _drive(env, [IDLE] * 50, seed=3)
    assert env.replaced == 50
    assert any(a != list(IDLE) for a in got)
    assert all(0 <= x < n for a in got for x, n in zip(a, (4, 3, 2, 2, 2), strict=True))
    assert (
        _drive(wrappers.ActionNoise(FakeEnv(length_m=1e9), p=0.0), [IDLE] * 5) == [list(IDLE)] * 5
    )


def test_random_action_discrete_space() -> None:
    rng = np.random.default_rng(0)
    draws = {int(wrappers.random_action(gym.spaces.Discrete(96), rng)) for _ in range(500)}
    assert draws <= set(range(96)) and len(draws) > 50
    with pytest.raises(TypeError):
        wrappers.random_action(gym.spaces.Box(0, 1, (2,)), rng)


def test_delayed_actions_shift_by_delay() -> None:
    sequence = [np.array([i % 4, 1, 0, 0, 0]) for i in range(6)]
    got = _drive(wrappers.DelayedActions(FakeEnv(length_m=1e9), delay=2), sequence)
    expected = [sequence[0], sequence[0], *sequence[:4]]
    assert got == [list(a) for a in expected]
    assert _drive(wrappers.DelayedActions(FakeEnv(length_m=1e9), delay=0), sequence) == [
        list(a) for a in sequence
    ]
    with pytest.raises(ValueError):
        wrappers.DelayedActions(FakeEnv(), delay=-1)


def test_observation_noise_only_touches_chosen_features() -> None:
    env = wrappers.ObservationNoise(FakeEnv(), sigma=0.5)
    obs, _ = env.reset(seed=1)
    clean = env.unwrapped._obs()  # type: ignore[attr-defined]
    changed = np.flatnonzero(obs != clean)
    sensors = {observation.index(n) for n in wrappers.SENSOR_FEATURES}
    assert set(changed) <= sensors and len(changed) > 40
    assert obs[KM] == clean[KM]  # finish context stays exact
    again, _ = wrappers.ObservationNoise(FakeEnv(), sigma=0.5).reset(seed=1)
    np.testing.assert_array_equal(obs, again)
    assert len(wrappers.SENSOR_FEATURES) == 54


def test_disturb_rejects_unknown_and_bad_levels() -> None:
    with pytest.raises(ValueError, match="unknown disturbance"):
        wrappers.disturb(FakeEnv(), "wind")
    with pytest.raises(ValueError):
        wrappers.StickyActions(FakeEnv(), p=1.5)
    with pytest.raises(ValueError):
        wrappers.ObservationNoise(FakeEnv(), sigma=-1)
    with pytest.raises(RuntimeError):
        wrappers.ActionNoise(FakeEnv()).step(IDLE)


# ---- suite definition --------------------------------------------------------------------------
def test_suite_v1_is_fixed_and_seeds_do_not_overlap() -> None:
    suite = benchmark.suite("v1")
    names = [t.name for t in suite.tasks]
    assert names[:7] == [
        "official",
        "random-start",
        "flying-start",
        "sticky-actions",
        "action-noise",
        "obs-noise",
        "action-delay",
    ]
    assert {t.group for t in suite.tasks} == set(benchmark.GROUPS)
    assert "track-village_R01_rvs" in names and "kart-1398" in names
    ranges = sorted((t.seed, t.seed + t.episodes - 1) for t in suite.tasks)
    assert all(a[1] < b[0] for a, b in itertools.pairwise(ranges))
    # The definition hash is stable: changing any task changes it.
    assert suite.definition()["sha256"] == benchmark.suite("v1").definition()["sha256"]
    assert benchmark.suite_v1("wkc_R04").definition()["sha256"] != suite.definition()["sha256"]
    assert "track-wkc_R04" not in {t.name for t in benchmark.suite_v1("wkc_R04").tasks}
    with pytest.raises(ValueError):
        benchmark.suite("v0")


def test_task_configs_map_onto_the_env_server() -> None:
    by_name = {t.name: t for t in benchmark.suite("v1").tasks}
    official = by_name["official"]
    assert official.mode == "eval" and official.config() == benchmark.EnvConfig()
    standing, flying = by_name["random-start"].config(), by_name["flying-start"].config()
    assert by_name["random-start"].mode == "train"
    assert (standing.official, standing.laps, standing.flying_start) == (0.0, 1, False)
    assert flying.flying_start and flying.episode_steps == flying.eval_steps()
    assert by_name["kart-83"].config().kart == 83
    argv = by_name["kart-83"].config().argv("t-track.1s", 1, 5, "eval", 2)
    assert argv[13] == "83"  # env-server's kart slot
    assert by_name["track-china_R07"].track_for("village_R01") == "china_R07"


def test_select_by_name_and_group() -> None:
    suite = benchmark.suite("v1")
    assert [t.name for t in suite.select(["official"])] == ["official"]
    assert {t.group for t in suite.select(["disturbance"])} == {"disturbance"}
    assert len(suite.select([])) == len(suite.tasks)
    with pytest.raises(ValueError, match="unknown tasks"):
        suite.select(["nope"])


# ---- scoring -----------------------------------------------------------------------------------
def _ep(i: int, finished: bool, seconds: float | None, completion: float, **kw: Any) -> Episode:
    return Episode(
        index=i,
        seed=i,
        policy=kw.get("policy", "deterministic" if i == 0 else "sampled"),
        outcome="finished" if finished else "stuck",
        finished=finished,
        seconds=seconds,
        progress_m=kw.get("progress", 0.0),
        completion=completion,
        decisions=10,
    )


def test_completion() -> None:
    assert benchmark.completion(True, 1.0, 0.5) == 1.0
    assert benchmark.completion(False, 2.0, 0.5) == 0.75
    assert benchmark.completion(False, 2.0, 3.0) == 0.0  # drove backwards
    assert benchmark.completion(False, 0.0, 0.0) == 0.0


def test_task_stats() -> None:
    eps = [_ep(i, True, float(100 + i), 1.0) for i in range(4)] + [
        _ep(4, False, None, 0.5, progress=300.0)
    ]
    s = benchmark.task_stats(eps)
    assert s["finish_rate"] == 0.8
    assert (s["best_s"], s["mean_s"], s["p50_s"], s["p95_s"]) == (100.0, 101.5, 101.5, 103.0)
    assert s["deterministic_s"] == 100.0
    assert s["unfinished_progress_m"] == 300.0 and s["unfinished_completion"] == 0.5
    assert s["score"] == 90.0
    assert s["outcomes"] == {"finished": 4, "stuck": 1}
    many = benchmark.task_stats(
        [_ep(i, True, 50.0 + i, 1.0, policy="deterministic") for i in (0, 1)]
    )
    assert many["deterministic_s"] is None  # no single noise-free race to name
    empty = benchmark.task_stats([_ep(0, False, None, 0.1)])
    assert empty["best_s"] is None and empty["score"] == 10.0


def test_pace_retention() -> None:
    eps = [_ep(0, True, 100.0, 1.0), _ep(1, True, 200.0, 1.0), _ep(2, False, None, 0.9)]
    assert benchmark.pace_retention(100.0, eps) == 50.0
    assert benchmark.pace_retention(100.0, [_ep(0, True, 90.0, 1.0)]) == 100.0  # capped
    assert benchmark.pace_retention(None, eps) is None


def _fake_results(suite: benchmark.Suite, completion: float = 1.0):
    results = {}
    for t in suite.tasks:
        done = completion == 1.0
        results[t.name] = [
            _ep(i, done, 100.0 if done else None, completion) for i in range(t.episodes)
        ]
    return results


def test_summary_score_is_mean_of_group_means() -> None:
    suite = benchmark.suite("v1")
    results = _fake_results(suite)
    results["track-village_R12"] = [_ep(0, False, None, 0.0)]
    stats = {n: benchmark.task_stats(e) for n, e in results.items()}
    summary = benchmark.summarize(suite, results, stats)
    tracks = [t for t in suite.tasks if t.group == "track"]
    track_group = 100 * (len(tracks) - 1) / len(tracks)
    assert summary["complete"]
    assert summary["groups"]["track"] == round(track_group, 2)
    assert summary["score"] == round((4 * 100 + track_group) / 5, 2)
    assert summary["pace_retention"] == 100.0
    assert summary["multi_track"]["tracks"][0] == "village_R01"
    partial = {"official": results["official"]}
    summary = benchmark.summarize(suite, partial, {"official": stats["official"]})
    assert not summary["complete"] and summary["score"] is None
    assert summary["partial_score"] == 100.0


# ---- running on a fake env -------------------------------------------------------------------
def test_run_report_and_files(tmp_path: Path) -> None:
    suite = benchmark.Suite(
        "test",
        "home",
        (
            Task("official", "official", 10, sampled=2),
            Task("sticky", "disturbance", 20, disturbance="sticky", params={"p": 0.5}),
            Task("stall", "track", 30, track="other", start="standing", deterministic=2),
        ),
    )
    made: list[tuple[str, str, FakeEnv]] = []
    seeded: list[int] = []

    def make(task: Task, home: str) -> gym.Env:
        env = FakeEnv(stall_after=3 if task.name == "stall" else None)
        made.append((task.name, task.track_for(home), env))
        return env

    runs = benchmark.run(suite, forward_policy, forward_policy, make, seed_policy=seeded.append)
    assert [name for name, _, _ in made] == ["official", "sticky", "stall"]
    assert made[2][1] == "other" and all(env.closed for _, _, env in made)
    assert made[0][2].seeds == [10, 11, 12] and seeded == [11, 12]  # only sampled episodes
    official = runs[0].episodes
    assert [e.policy for e in official] == ["deterministic", "sampled", "sampled"]
    assert official[0].finished and official[0].seconds == pytest.approx(0.32)
    stall = runs[2].episodes[0]
    assert not stall.finished and stall.completion == pytest.approx(0.3)

    doc = benchmark.report(suite, runs, policy={"spec": "fake"}, engine="js", wall_clock_s=1.0)
    assert benchmark.validate(doc) == []
    assert doc["summary"]["groups"]["track"] == 30.0
    json_path, md_path = benchmark.write(tmp_path, doc)
    assert json.loads(json_path.read_text("utf-8"))["schema"] == benchmark.SCHEMA
    table = md_path.read_text("utf-8")
    assert "| official | official | 3 | 100% |" in table and "30.0" in table

    broken = dict(doc, schema="x")
    broken["tasks"] = {"official": {"stats": {}, "episodes": []}}
    problems = benchmark.validate(broken)
    assert any("schema" in p for p in problems) and any("stats.p50_s" in p for p in problems)


def test_run_needs_a_sampled_policy_when_a_task_samples() -> None:
    suite = benchmark.Suite("t", "home", (Task("official", "official", 1, sampled=1),))
    with pytest.raises(ValueError, match="sampled policy"):
        benchmark.run(suite, forward_policy, None, lambda t, h: FakeEnv())


def test_benchmark_list_tasks(capsys: pytest.CaptureFixture[str]) -> None:
    from kartsim_gym.cli import main

    assert main(["benchmark", "--list-tasks"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["name"] == "kartsim-gym-benchmark-v1"
    assert len(payload["tasks"]) == len(benchmark.suite("v1").tasks)
