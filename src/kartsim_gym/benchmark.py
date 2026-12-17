"""``kartsim-gym-benchmark-v1``: a fixed, seeded evaluation suite for driving policies.

``kartsim-gym evaluate`` reports one deterministic race from the official start. This suite
asks how *robust* and how *general* a policy is, with tasks the simulator really supports:

=================  ==========================================================================
group              tasks
=================  ==========================================================================
``official``       ``official``: 1 deterministic + 16 sampled races from the official start
``start``          ``random-start``: 32 standing starts at server-drawn sections (+-2.5 m
                   sideways, +-0.15 rad heading), on the final lap, driven to the finish;
                   ``flying-start``: the same at 120-220 km/h with random gauge and boosters
``disturbance``    ``sticky-actions`` (p 0.25), ``action-noise`` (p 0.1), ``obs-noise``
                   (sigma 0.1 on the 54 sensor features), ``action-delay`` (2 decisions =
                   64 ms); official start, deterministic policy (:mod:`kartsim_gym.wrappers`)
``kart``           ``kart-1398`` (same engine grade as the practice kart), ``kart-83``
                   (grade 1): 1 deterministic + 8 sampled races each
``track``          zero-shot ``track-<id>`` for 4 held-out tracks: 1 deterministic + 8 sampled
=================  ==========================================================================

Every episode is defined by ``(task, index)`` alone: its seed is ``task.seed + index``, used for
the env-server process (which draws practice starts), the disturbance wrapper's generator and,
for sampled policies, the policy's RNG. Rerunning any subset gives the same episodes.

Scoring (all 0-100):

* episode *completion* = 1 when finished, else ``1 - remaining / remaining_at_start`` (route
  metres to the finish, from the ``km_to_finish`` observation), clipped to [0, 1];
* task score = 100 x mean completion; group score = mean task score;
  ``score`` = mean group score over the five groups (only when every task ran);
* ``pace_retention`` = mean over disturbance episodes of ``T_clean / T`` (0 when unfinished,
  at most 1), with ``T_clean`` the deterministic ``official`` race time: how much speed survives;
* ``multi_track`` (reported, not scored again): mean completion over the home and zero-shot tracks.

Finish times: race clock for official starts; decisions x 32 ms for mid-track starts (the race
clock is not reset by a practice start).
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import logging
import statistics
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import gymnasium as gym
import numpy as np
from numpy.typing import NDArray

from kartsim_gym import observation, wrappers
from kartsim_gym.backend import Engine
from kartsim_gym.config import EnvConfig

log = logging.getLogger(__name__)

SCHEMA = "kartsim-gym-benchmark-result/1"
SUITES = ("v1",)
GROUPS = ("official", "start", "disturbance", "kart", "track")
HOME_TRACK = "village_R01"
ZERO_SHOT_TRACKS = ("village_R01_rvs", "village_R12", "china_R07", "wkc_R04")
UNSEEN_KARTS = (1398, 83)
_KM_TO_FINISH = observation.index("km_to_finish")

Start = Literal["official", "standing", "flying"]
Policy = Callable[[NDArray[np.float32]], NDArray[np.int64]]


@dataclass(frozen=True)
class Task:
    """One benchmark task: where the races start, on what, under which disturbance."""

    name: str
    group: str
    seed: int
    track: str | None = None
    """None = the suite's home track."""
    kart: int = 0
    start: Start = "official"
    disturbance: str | None = None
    params: Mapping[str, float] = field(default_factory=dict)
    deterministic: int = 1
    """Episodes driven by the deterministic (argmax) policy; they come first."""
    sampled: int = 0
    """Episodes driven by the sampled (stochastic) policy."""
    description: str = ""

    @property
    def episodes(self) -> int:
        return self.deterministic + self.sampled

    def track_for(self, home: str) -> str:
        return self.track or home

    def config(self) -> EnvConfig:
        """The env settings of this task's races (``mode`` from :meth:`mode`)."""
        base = EnvConfig(kart=self.kart)
        if self.start == "official":
            return base
        # Practice starts only: final lap (laps=1), never official, the 300 s race budget.
        return base.replace(
            official=0.0,
            laps=1,
            flying_start=self.start == "flying",
            episode_steps=base.eval_steps(),
        )

    @property
    def mode(self) -> Literal["train", "eval"]:
        return "eval" if self.start == "official" else "train"

    def definition(self, home: str) -> dict[str, Any]:
        return {
            "name": self.name,
            "group": self.group,
            "track": self.track_for(home),
            "kart": self.kart,
            "start": self.start,
            "mode": self.mode,
            "disturbance": self.disturbance,
            "params": dict(self.params),
            "deterministic": self.deterministic,
            "sampled": self.sampled,
            "seeds": [self.seed, self.seed + self.episodes - 1],
            "description": self.description,
        }


@dataclass(frozen=True)
class Suite:
    name: str
    home_track: str
    tasks: tuple[Task, ...]

    def definition(self) -> dict[str, Any]:
        tasks = [t.definition(self.home_track) for t in self.tasks]
        canonical = json.dumps(
            {"name": self.name, "home_track": self.home_track, "tasks": tasks}, sort_keys=True
        )
        return {
            "name": self.name,
            "home_track": self.home_track,
            "groups": list(GROUPS),
            "sha256": hashlib.sha256(canonical.encode()).hexdigest(),
            "tasks": tasks,
        }

    def select(self, names: Iterable[str] = ()) -> tuple[Task, ...]:
        """Tasks by name or group name; all of them when ``names`` is empty."""
        wanted = list(names)
        if not wanted:
            return self.tasks
        known = {t.name for t in self.tasks} | set(GROUPS)
        unknown = [n for n in wanted if n not in known]
        if unknown:
            raise ValueError(f"unknown tasks {unknown}; choose from {sorted(known)}")
        return tuple(t for t in self.tasks if t.name in wanted or t.group in wanted)

    @property
    def tracks(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(t.track_for(self.home_track) for t in self.tasks))

    @property
    def karts(self) -> tuple[int, ...]:
        return tuple(sorted({t.kart for t in self.tasks}))


def suite_v1(home_track: str = HOME_TRACK) -> Suite:
    """The ``kartsim-gym-benchmark-v1`` tasks for a policy trained on ``home_track``."""
    tasks = [
        Task(
            "official",
            "official",
            100,
            sampled=16,
            description="official start: 1 deterministic + 16 sampled races",
        ),
        Task(
            "random-start",
            "start",
            200,
            start="standing",
            deterministic=32,
            description="standing starts at random sections, final lap, to the finish",
        ),
        Task(
            "flying-start",
            "start",
            300,
            start="flying",
            deterministic=32,
            description="random sections at 120-220 km/h with random gauge and boosters",
        ),
        Task(
            "sticky-actions",
            "disturbance",
            400,
            disturbance="sticky",
            params={"p": 0.25},
            deterministic=16,
            description="previous action repeated with probability 0.25",
        ),
        Task(
            "action-noise",
            "disturbance",
            500,
            disturbance="action_noise",
            params={"p": 0.1},
            deterministic=16,
            description="uniformly random action with probability 0.1",
        ),
        Task(
            "obs-noise",
            "disturbance",
            600,
            disturbance="obs_noise",
            params={"sigma": 0.1},
            deterministic=16,
            description="Gaussian noise sigma 0.1 on the 54 sensor features",
        ),
        Task(
            "action-delay",
            "disturbance",
            700,
            disturbance="delay",
            params={"delay": 2},
            deterministic=1,
            description="every action applied 2 decisions (64 ms) late; deterministic",
        ),
    ]
    tasks += [
        Task(
            f"kart-{kart}",
            "kart",
            800 + 100 * i,
            kart=kart,
            sampled=8,
            description=f"kart item {kart} instead of the practice kart",
        )
        for i, kart in enumerate(UNSEEN_KARTS)
    ]
    held_out = [t for t in ZERO_SHOT_TRACKS if t != home_track]
    tasks += [
        Task(
            f"track-{track}",
            "track",
            1000 + 100 * i,
            track=track,
            sampled=8,
            description=f"zero-shot track {track}",
        )
        for i, track in enumerate(held_out)
    ]
    return Suite("kartsim-gym-benchmark-v1", home_track, tuple(tasks))


def suite(name: str = "v1", home_track: str = HOME_TRACK) -> Suite:
    if name not in SUITES:
        raise ValueError(f"unknown suite {name!r}; choose from {list(SUITES)}")
    return suite_v1(home_track)


# ---- episodes -------------------------------------------------------------------------------
@dataclass
class Episode:
    index: int
    seed: int
    policy: Literal["deterministic", "sampled"]
    outcome: str
    finished: bool
    seconds: float | None
    """Finish time (race clock from the official start; decisions x tick otherwise)."""
    progress_m: float
    completion: float
    decisions: int
    engine: str = "unknown"

    def to_json(self) -> dict[str, Any]:
        return {
            k: (round(v, 4) if isinstance(v, float) else v)
            for k, v in dataclasses.asdict(self).items()
        }


def completion(finished: bool, remaining_start_km: float, remaining_end_km: float) -> float:
    """Share of the route to the finish covered: 1 when finished, else clipped to [0, 1)."""
    if finished:
        return 1.0
    if not remaining_start_km > 0:
        return 0.0
    return float(min(max(1.0 - remaining_end_km / remaining_start_km, 0.0), 1.0))


class _Recorder(gym.Wrapper):
    """Innermost wrapper: the simulator's own (undisturbed) first and last observation."""

    def reset(self, **kwargs: Any):
        obs, info = self.env.reset(**kwargs)
        self.first = self.last = np.asarray(obs)
        return obs, info

    def step(self, action: Any):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self.last = np.asarray(obs)
        return obs, reward, terminated, truncated, info


EnvFactory = Callable[[Task, str], gym.Env]
SeedFn = Callable[[int], None]


def run_episode(
    env: gym.Env,
    recorder: _Recorder,
    task: Task,
    index: int,
    policy: Policy,
    *,
    seed_policy: SeedFn | None = None,
    decision_s: float = EnvConfig().decision_seconds(),
) -> Episode:
    """Drive one episode of ``task`` (``env`` already wrapped, ``recorder`` innermost)."""
    seed = task.seed + index
    kind: Literal["deterministic", "sampled"] = (
        "deterministic" if index < task.deterministic else "sampled"
    )
    if kind == "sampled" and seed_policy is not None:
        seed_policy(seed)
    obs, _ = env.reset(seed=seed)
    decisions, info = 0, {}
    while True:
        choice = np.asarray(policy(np.asarray(obs, dtype=np.float32).reshape(1, -1)))
        obs, _, terminated, truncated, info = env.step(choice.reshape(-1))
        decisions += 1
        if terminated or truncated:
            break
    finished = bool(info.get("finished", False))
    if not finished:
        seconds = None
    elif task.start == "official":
        seconds = float(info.get("race_time", decisions * decision_s))
    else:
        seconds = decisions * decision_s
    km = _KM_TO_FINISH
    proc = getattr(env.unwrapped, "_proc", None)
    return Episode(
        index=index,
        seed=seed,
        policy=kind,
        outcome=str(info.get("outcome", "unknown")),
        finished=finished,
        seconds=seconds,
        progress_m=float(info.get("progress", 0.0)),
        completion=completion(finished, float(recorder.first[km]), float(recorder.last[km])),
        decisions=decisions,
        engine=str(getattr(proc, "engine", "unknown")),
    )


# ---- statistics and scores (pure) -----------------------------------------------------------
def _quantile(sorted_values: Sequence[float], p: float) -> float | None:
    """Nearest-rank quantile (the one :mod:`kartsim_gym.evaluate` uses)."""
    if not sorted_values:
        return None
    return sorted_values[min(len(sorted_values) - 1, int(p * len(sorted_values)))]


def task_stats(episodes: Sequence[Episode]) -> dict[str, Any]:
    times = sorted(e.seconds for e in episodes if e.finished and e.seconds is not None)
    unfinished = [e for e in episodes if not e.finished]
    dets = [e for e in episodes if e.policy == "deterministic"]
    # "The" deterministic race exists only when exactly one episode is noise-free argmax.
    det = dets[0] if len(dets) == 1 else None
    outcomes: dict[str, int] = {}
    for e in episodes:
        outcomes[e.outcome] = outcomes.get(e.outcome, 0) + 1
    r = lambda x: None if x is None else round(float(x), 3)  # noqa: E731
    mean_completion = statistics.fmean(e.completion for e in episodes) if episodes else 0.0
    return {
        "episodes": len(episodes),
        "finished": len(times),
        "finish_rate": round(len(times) / len(episodes), 4) if episodes else 0.0,
        "best_s": r(times[0]) if times else None,
        "mean_s": r(statistics.fmean(times)) if times else None,
        "p50_s": r(statistics.median(times)) if times else None,
        "p95_s": r(_quantile(times, 0.95)),
        "deterministic_s": r(det.seconds) if det else None,
        "deterministic_outcome": det.outcome if det else None,
        "unfinished_progress_m": r(statistics.fmean(e.progress_m for e in unfinished))
        if unfinished
        else None,
        "unfinished_completion": r(statistics.fmean(e.completion for e in unfinished))
        if unfinished
        else None,
        "mean_completion": round(mean_completion, 4),
        "outcomes": outcomes,
        "score": round(100 * mean_completion, 2),
    }


def pace_retention(clean_s: float | None, episodes: Iterable[Episode]) -> float | None:
    """100 x mean of ``clean_s / T`` (capped at 1; 0 when unfinished); None without a clean time."""
    episodes = list(episodes)
    if clean_s is None or not episodes:
        return None
    ratios = [min(1.0, clean_s / e.seconds) if e.finished and e.seconds else 0.0 for e in episodes]
    return round(100 * statistics.fmean(ratios), 2)


def summarize(
    suite_: Suite, results: Mapping[str, Sequence[Episode]], stats: Mapping[str, dict[str, Any]]
) -> dict[str, Any]:
    """Group scores, the suite score, pace retention and the multi-track average."""
    by_name = {t.name: t for t in suite_.tasks}
    ran = [by_name[n] for n in results if n in by_name]
    groups: dict[str, float | None] = {}
    for group in GROUPS:
        scores = [stats[t.name]["score"] for t in ran if t.group == group]
        groups[group] = round(statistics.fmean(scores), 2) if scores else None
    complete = {t.name for t in suite_.tasks} <= set(results)
    present = [v for v in groups.values() if v is not None]
    clean = stats.get("official", {}).get("deterministic_s")
    disturbed = [e for t in ran if t.group == "disturbance" for e in results[t.name]]
    track_tasks = [t for t in ran if t.name == "official" or t.group == "track"]
    track_eps = [e for t in track_tasks for e in results[t.name]]
    all_eps = [e for t in ran for e in results[t.name]]
    return {
        "complete": complete,
        "score": round(statistics.fmean(present), 2) if complete and present else None,
        "partial_score": round(statistics.fmean(present), 2) if present else None,
        "groups": groups,
        "pace_retention": pace_retention(clean, disturbed),
        "clean_official_s": clean,
        "slowdown_pct": {
            t.name: round(100 * (stats[t.name]["mean_s"] / clean - 1), 2)
            for t in ran
            if t.group == "disturbance" and clean and stats[t.name]["mean_s"]
        },
        "multi_track": {
            "tracks": [t.track_for(suite_.home_track) for t in track_tasks],
            "episodes": len(track_eps),
            "finish_rate": round(statistics.fmean(e.finished for e in track_eps), 4)
            if track_eps
            else None,
            "score": round(100 * statistics.fmean(e.completion for e in track_eps), 2)
            if track_eps
            else None,
        },
        "episodes": len(all_eps),
        "finish_rate": round(statistics.fmean(e.finished for e in all_eps), 4) if all_eps else None,
    }


# ---- running --------------------------------------------------------------------------------
def kartsim_env_factory(workspace: Any, engine: Engine = "js") -> EnvFactory:
    """Real environments: one :class:`~kartsim_gym.env.KartSimEnv` per task (no fallback)."""
    from kartsim_gym.env import KartSimEnv

    def make(task: Task, home: str) -> gym.Env:
        return KartSimEnv(
            task.track_for(home),
            config=task.config(),
            mode=task.mode,
            engine=engine,
            workspace=workspace,
            auto_setup=False,
        )

    return make


def seed_torch(seed: int) -> None:
    """Seed torch's global RNG (what the PPO and SB3 policies sample from), if torch is there."""
    try:
        import torch
    except ImportError:  # a numpy policy: nothing to seed here
        return
    torch.manual_seed(seed)


@dataclass
class TaskRun:
    task: Task
    episodes: list[Episode]
    wall_clock_s: float
    process: dict[str, Any] | None = None
    """Manifest record of the task's first env-server process."""


def run(
    suite_: Suite,
    deterministic: Policy,
    sampled: Policy | None,
    make_env: EnvFactory,
    *,
    tasks: Iterable[str] = (),
    seed_policy: SeedFn | None = seed_torch,
    on_task: Callable[[TaskRun], None] | None = None,
) -> list[TaskRun]:
    """Run the selected tasks; ``sampled`` may be None only if no selected task samples."""
    from kartsim_gym import manifest

    runs = []
    for task in suite_.select(tasks):
        if task.sampled and sampled is None:
            raise ValueError(f"task {task.name} needs a sampled policy")
        started = time.time()
        base = make_env(task, suite_.home_track)
        recorder = _Recorder(base)
        env: gym.Env = recorder
        if task.disturbance:
            env = wrappers.disturb(env, task.disturbance, **task.params)
        episodes, process = [], None
        try:
            for index in range(task.episodes):
                policy = deterministic if index < task.deterministic else sampled
                assert policy is not None
                episodes.append(
                    run_episode(env, recorder, task, index, policy, seed_policy=seed_policy)
                )
                proc = getattr(base.unwrapped, "_proc", None)
                if process is None and proc is not None:
                    process = manifest.describe_process(proc)
        finally:
            env.close()
        result = TaskRun(task, episodes, time.time() - started, process)
        log.info(
            "%s: %s (%.1f s)",
            task.name,
            {
                k: v
                for k, v in task_stats(episodes).items()
                if k in ("finish_rate", "p50_s", "score")
            },
            result.wall_clock_s,
        )
        runs.append(result)
        if on_task is not None:
            on_task(result)
    return runs


def report(
    suite_: Suite,
    runs: Sequence[TaskRun],
    *,
    policy: Mapping[str, Any] | None = None,
    engine: str = "js",
    wall_clock_s: float | None = None,
) -> dict[str, Any]:
    """The ``benchmark.json`` document (schema :data:`SCHEMA`)."""
    results = {r.task.name: r.episodes for r in runs}
    stats = {name: task_stats(eps) for name, eps in results.items()}
    engines = sorted({e.engine for r in runs for e in r.episodes})
    return {
        "schema": SCHEMA,
        "suite": suite_.definition(),
        "policy": dict(policy or {}),
        "engine": {"requested": engine, "used": engines},
        "summary": summarize(suite_, results, stats),
        "tasks": {
            r.task.name: {
                "definition": r.task.definition(suite_.home_track),
                "stats": stats[r.task.name],
                "wall_clock_s": round(r.wall_clock_s, 2),
                "episodes": [e.to_json() for e in r.episodes],
            }
            for r in runs
        },
        "wall_clock_s": None if wall_clock_s is None else round(wall_clock_s, 1),
    }


def validate(document: Mapping[str, Any]) -> list[str]:
    """Problems with a ``benchmark.json`` document; [] when it is well-formed."""
    problems = []
    if document.get("schema") != SCHEMA:
        problems.append(f"schema is not {SCHEMA}")
    for key in ("suite", "policy", "engine", "summary", "tasks"):
        if key not in document:
            problems.append(f"missing {key}")
    suite_def = document.get("suite") or {}
    if not suite_def.get("sha256"):
        problems.append("missing suite.sha256")
    summary = document.get("summary") or {}
    for key in ("complete", "score", "groups", "pace_retention", "multi_track"):
        if key not in summary:
            problems.append(f"missing summary.{key}")
    for name, task in (document.get("tasks") or {}).items():
        stats = task.get("stats") or {}
        for key in ("finish_rate", "best_s", "mean_s", "p50_s", "p95_s", "score"):
            if key not in stats:
                problems.append(f"task {name}: missing stats.{key}")
        if len(task.get("episodes") or []) != stats.get("episodes"):
            problems.append(f"task {name}: episode count does not match stats")
    return problems


def _fmt(value: Any, unit: str = "") -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.3f}{unit}" if unit == " s" else f"{value:.1f}{unit}"
    return f"{value}{unit}"


def markdown(document: Mapping[str, Any]) -> str:
    """A markdown table of a ``benchmark.json`` document."""
    summary = document["summary"]
    suite_def = document["suite"]
    lines = [
        f"# {suite_def['name']} (home track {suite_def['home_track']})",
        "",
        f"- policy: `{document.get('policy', {}).get('spec', '?')}`",
        f"- engine: {', '.join(document['engine']['used']) or document['engine']['requested']}",
        f"- suite sha256: `{suite_def['sha256'][:16]}`",
        f"- **score {_fmt(summary['score'] if summary['complete'] else summary['partial_score'])}**"
        + ("" if summary["complete"] else " (partial: not every task ran)")
        + f", pace retention {_fmt(summary['pace_retention'])}, "
        f"finish rate {_fmt(100 * (summary['finish_rate'] or 0))}% over {summary['episodes']} episodes",
        "- groups: "
        + ", ".join(f"{g} {_fmt(v)}" for g, v in summary["groups"].items() if v is not None),
        f"- multi-track: score {_fmt(summary['multi_track']['score'])}, finish rate "
        f"{_fmt(100 * (summary['multi_track']['finish_rate'] or 0))}% "
        f"({', '.join(summary['multi_track']['tracks'])})",
        "",
        "| task | group | episodes | finish rate | deterministic | best | mean | P50 | P95 "
        "| unfinished progress | score |",
        "|---|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|",
    ]
    for name, task in document["tasks"].items():
        s = task["stats"]
        det = (
            _fmt(s["deterministic_s"], " s")
            if s["deterministic_s"] is not None
            else (s["deterministic_outcome"] or "-")
        )
        progress = (
            f"{round(s['unfinished_progress_m']) + 0} m ({round(100 * s['unfinished_completion'])}%)"
            if s["unfinished_progress_m"] is not None
            else "-"
        )
        lines.append(
            f"| {name} | {task['definition']['group']} | {s['episodes']} "
            f"| {100 * s['finish_rate']:.0f}% | {det} | {_fmt(s['best_s'], ' s')} "
            f"| {_fmt(s['mean_s'], ' s')} | {_fmt(s['p50_s'], ' s')} | {_fmt(s['p95_s'], ' s')} "
            f"| {progress} | {s['score']:.1f} |"
        )
    if document.get("wall_clock_s") is not None:
        lines += ["", f"Wall clock: {document['wall_clock_s']:.0f} s."]
    return "\n".join(lines) + "\n"


def write(out: Path, document: Mapping[str, Any]) -> tuple[Path, Path]:
    """``benchmark.json`` and ``benchmark.md`` in ``out``."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    json_path, md_path = out / "benchmark.json", out / "benchmark.md"
    json_path.write_text(json.dumps(document, indent=2, ensure_ascii=False) + "\n", "utf-8")
    md_path.write_text(markdown(document), "utf-8")
    return json_path, md_path


def _torch_version() -> str | None:
    try:
        import torch
    except ImportError:
        return None
    return str(torch.__version__)


def run_manifest(
    command: Any,
    workspace: Any,
    checkpoint: Path,
    suite_: Suite,
    runs: Sequence[TaskRun],
    wall_clock_s: float,
    summary: Mapping[str, Any],
) -> dict[str, Any]:
    """The ``manifest.json`` of a benchmark run (:mod:`kartsim_gym.manifest`)."""
    from kartsim_gym import manifest

    throughput = manifest.Throughput()
    envs = []
    for r in runs:
        config = r.task.config()
        for e in r.episodes:
            throughput.add(e.decisions, 1, config.repeat)
        envs.append(
            manifest.env_record(
                label=r.task.name,
                track=r.task.track_for(suite_.home_track),
                config=config,
                mode=r.task.mode,
                engine_requested=getattr(command, "engine", "js"),
                engine_fallback=False,
                workers=1,
                envs_per_worker=1,
                laps=config.laps or None,
                processes=[r.process] if r.process else [],
            )
        )
    record = manifest.collect(
        "benchmark",
        workspace=workspace,
        track=suite_.home_track,
        args=command,
        seeds={
            "episodes": "task.seed + episode index (env-server seed, disturbance RNG, policy RNG)",
            "tasks": {r.task.name: [r.task.seed, r.task.seed + r.task.episodes - 1] for r in runs},
            "torch": _torch_version(),
        },
        envs=envs,
        extra={
            "checkpoint": {
                "spec": getattr(command, "checkpoint", str(checkpoint)),
                "sha256": manifest.file_sha256(checkpoint),
            },
            "suite": {"name": suite_.name, "sha256": suite_.definition()["sha256"]},
        },
    )
    record["totals"] = throughput.totals(wall_clock_s) | {
        "episodes": sum(len(r.episodes) for r in runs)
    }
    record["results"] = dict(summary)
    return record


def write_run(
    command: Any,
    workspace: Any,
    checkpoint: Path,
    suite_: Suite,
    runs: Sequence[TaskRun],
    wall_clock_s: float,
) -> dict[str, Any]:
    """Write ``benchmark.json``, ``benchmark.md`` and ``manifest.json`` into ``command.out``."""
    from kartsim_gym import manifest

    out = Path(command.out)
    document = report(
        suite_,
        runs,
        policy={
            "spec": command.checkpoint,
            "sha256": manifest.file_sha256(checkpoint),
        },
        engine=command.engine,
        wall_clock_s=wall_clock_s,
    )
    document["manifest"] = manifest.FILENAME
    manifest.write(
        out / manifest.FILENAME,
        run_manifest(
            command, workspace, checkpoint, suite_, runs, wall_clock_s, document["summary"]
        ),
    )
    write(out, manifest.redact(document))
    return document
