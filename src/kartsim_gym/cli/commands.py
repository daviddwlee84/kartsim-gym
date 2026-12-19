"""One frozen dataclass per subcommand; ``run()`` returns the exit code.

Machine-readable results go to stdout as JSON; progress goes to stderr.
"""

from __future__ import annotations

import dataclasses
import json
import platform
import shutil
import sys
import time
from pathlib import Path
from typing import Literal

import tyro

from kartsim_gym.baselines.args import PpoArgs, Sb3Args
from kartsim_gym.settings import Settings


def _emit(payload: object) -> None:
    print(json.dumps(payload, indent=2, ensure_ascii=False, default=str))


def _err(message: str) -> None:
    print(message, file=sys.stderr)


@dataclasses.dataclass(frozen=True)
class Info:
    """Print the resolved configuration as JSON."""

    def run(self) -> int:
        from kartsim_gym import KARTSIM_COMMIT, __version__

        _emit(
            {
                "version": __version__,
                "kartsim_commit": KARTSIM_COMMIT,
                "settings": Settings().model_dump(mode="json"),
            }
        )
        return 0


@dataclasses.dataclass(frozen=True)
class Doctor:
    """Check Python, Node.js, the KartSim checkout, the workspace and optional extras. Changes nothing."""

    track: str = "village_R01"

    def run(self) -> int:
        from kartsim_gym import _node, _upstream
        from kartsim_gym.build import Workspace
        from kartsim_gym.evaluate import cpu_count

        settings = Settings()
        report: dict[str, object] = {
            "python": sys.version.split()[0],
            "platform": f"{platform.system()} {platform.machine()}",
            "cpus": cpu_count(),
            "home": str(settings.home),
        }
        problems: list[str] = []
        node = shutil.which("node")
        report["node"] = {"path": node, "major": _node.node_major(node) if node else None}
        try:
            upstream = _upstream.locate(settings.home, settings.kartsim_root, allow_clone=False)
            ws = Workspace.for_upstream(upstream, settings.home)
            report["kartsim"] = {
                "root": str(upstream.root),
                "commit": upstream.commit,
                "pinned": upstream.pinned,
                "expected": _upstream.KARTSIM_COMMIT,
            }
            report["workspace"] = {
                "root": str(ws.root),
                "track_ready": ws.is_ready(self.track),
                "packs_mb": round(ws.store.downloaded_bytes() / 1e6, 1)
                if ws.store.directory.exists()
                else 0,
            }
            if not upstream.pinned:
                problems.append("KartSim is not at the pinned commit")
            if not ws.is_ready(self.track):
                problems.append(f"{self.track} is not prepared: run `kartsim-gym setup`")
        except _upstream.UpstreamError as error:
            problems.append(str(error))
        extras = {}
        for module in ("torch", "stable_baselines3", "huggingface_hub"):
            try:
                __import__(module)
                extras[module] = True
            except ImportError:
                extras[module] = False
        report["extras"] = extras
        report["compiler"] = shutil.which("clang++") or shutil.which("g++")
        if "workspace" in report:
            report["native_built"] = ws.native_binary.is_file()  # `setup --native` builds it
        report["problems"] = problems
        _emit(report)
        return 0 if not problems else 4


@dataclasses.dataclass(frozen=True)
class Setup:
    """Clone KartSim (pinned, no LFS), install its npm packages, fetch the packs the tracks need, bundle."""

    tracks: tuple[str, ...] = ("village_R01",)
    kartsim_root: Path | None = None
    """Use this KartSim checkout instead of cloning one (also: env var KARTSIM_ROOT)."""
    no_node_download: bool = False
    """Fail instead of downloading Node.js when no Node.js >= 22 is on PATH."""
    native: bool = False
    """Also build the C++ engine into the workspace (KartSim's build.sh; needs a C++ compiler), check its math against Node.js and that it runs the first track; exit code 4 if not."""

    def run(self) -> int:
        from kartsim_gym import _upstream
        from kartsim_gym.build import Workspace

        settings = Settings()
        started = time.time()
        upstream = _upstream.locate(
            settings.home,
            self.kartsim_root or settings.kartsim_root,
            strict=settings.strict_upstream,
        )
        ws = Workspace.for_upstream(upstream, settings.home)
        ws.setup(self.tracks, settings.home, allow_node_download=not self.no_node_download)
        result: dict[str, object] = {
            "kartsim": str(upstream.root),
            "commit": upstream.commit,
            "workspace": str(ws.root),
            "tracks": {t: ws.track_info(t).get("name") for t in self.tracks},
            "packs_mb": round(ws.store.downloaded_bytes() / 1e6, 1),
            "seconds": round(time.time() - started, 1),
        }
        if self.native:
            return _setup_native(ws, self.tracks[0], result)
        _emit(result)
        return 0


def _setup_native(ws, track: str, result: dict[str, object]) -> int:
    from kartsim_gym.backend import BackendError, KRL1Process
    from kartsim_gym.build import BuildError
    from kartsim_gym.config import EnvConfig

    try:
        program, math = ws.build_native()
        with KRL1Process(ws, track, 1, 1, EnvConfig(), engine="native") as proc:
            proc.reset()
        native = {"ok": True, "binary": str(program), "math_check": math.splitlines()}
    except (BuildError, BackendError) as error:
        native = {"ok": False, "error": str(error)}
    _emit(result | {"native": native})
    return 0 if native["ok"] else 4


@dataclasses.dataclass(frozen=True)
class Smoke:
    """Gymnasium check_env plus a random-action episode; proves the install works end to end."""

    track: str = "village_R01"

    def run(self) -> int:
        import gymnasium as gym
        from gymnasium.utils.env_checker import check_env

        import kartsim_gym  # noqa: F401  (registers the env)

        env = gym.make("KartSim/TimeAttack-v0", track=self.track)
        check_env(env.unwrapped, skip_render_check=True)
        env.reset(seed=0)
        steps, info = 0, {}
        while True:
            _, _, terminated, truncated, info = env.step(env.action_space.sample())
            steps += 1
            if terminated or truncated:
                break
        env.close()
        _emit(
            {
                "check_env": "ok",
                "random_episode_steps": steps,
                "outcome": info.get("outcome"),
                "progress_m": round(info.get("progress", 0.0), 1),
            }
        )
        return 0


@dataclasses.dataclass(frozen=True)
class Bench:
    """Simulation throughput with random actions, for a few worker counts."""

    track: str = "village_R01"
    workers: tuple[int, ...] = (1, 2)
    envs_per_worker: int = 32
    seconds: float = 10.0
    engine: Literal["js", "native"] = "js"
    manifest: Path | None = Path("runs/bench/manifest.json")
    """Write the run manifest (hosts, env-server argv, per-row throughput) here; None to skip."""

    def run(self) -> int:
        import numpy as np

        from kartsim_gym import KartSimVectorEnv, runtime
        from kartsim_gym import manifest as run_manifest

        bench_started = time.time()
        ws = runtime.workspace((self.track,))
        record = run_manifest.collect("bench", workspace=ws, track=self.track, args=self)
        rows, total = [], run_manifest.Throughput()
        for workers in self.workers:
            env = KartSimVectorEnv(
                self.track,
                num_workers=workers,
                envs_per_worker=self.envs_per_worker,
                engine=self.engine,
                workspace=ws,
            )
            env.reset(seed=0)
            record["envs"].append(run_manifest.describe_vector_env(env, f"workers={workers}"))
            rng = np.random.default_rng(0)
            highs = np.array([4, 3, 2, 2, 2])
            batch = [rng.integers(0, highs, size=(env.num_envs, 5)) for _ in range(64)]
            steps, started = 0, time.time()
            while time.time() - started < self.seconds:
                env.step(batch[steps % 64])
                steps += 1
            elapsed = time.time() - started
            counted = run_manifest.Throughput()
            counted.add(steps, env.num_envs, env.config.repeat)
            total.add(steps, env.num_envs, env.config.repeat)
            rows.append(
                {
                    "workers": workers,
                    "envs": env.num_envs,
                    "engines": sorted(env.engines),
                    "decisions_per_s": round(steps * env.num_envs / elapsed),
                    "x_real_time": round(
                        steps * env.num_envs / elapsed * env.config.decision_seconds()
                    ),
                }
                | counted.totals(elapsed)
            )
            env.close()
            _err(f"{rows[-1]}")
        result = {"track": self.track, "engine": self.engine, "results": rows}
        if self.manifest:
            record["totals"], record["results"] = total.totals(time.time() - bench_started), rows
            result["manifest"] = str(run_manifest.write(self.manifest, record))
        _emit(result)
        return 0


@dataclasses.dataclass
class TrainPpo(PpoArgs):
    """Train the single-file PPO (KartSim's trainer, re-implemented). Needs the torch extra."""

    def run(self) -> int:
        from kartsim_gym.baselines import ppo

        _emit(ppo.train(self))
        return 0


@dataclasses.dataclass
class TrainSb3(Sb3Args):
    """Train Stable-Baselines3 PPO. Needs the sb3 extra."""

    def run(self) -> int:
        from kartsim_gym.baselines import sb3_ppo

        _emit(sb3_ppo.train(self))
        return 0


@dataclasses.dataclass(frozen=True)
class Evaluate:
    """Timed races from the official start: one deterministic, plus sampled ones."""

    checkpoint: str = "hf://daviddwlee84/kartsim-ppo-village_R01/best.pt"
    """A best.pt / last.pt (KartSim format), an SB3 model.zip, or hf://<repo>/<file>."""
    track: str = "village_R01"
    sampled: int = 4
    """Extra races with sampled (stochastic) actions, for P50/P95 and finish rate."""
    ksv: Path | None = None
    """Also record the deterministic race as a KartSim ghost (.ksv) file."""
    actions: Path | None = None
    """Also save the deterministic race's actions as JSON (replay with `kartsim-gym replay`)."""
    out: Path | None = None
    """Write the JSON report here as well."""
    engine: Literal["js", "native"] = "js"
    """Physics engine; native never falls back to JS (and cannot record --ksv)."""
    manifest: Path | None = None
    """Write the run manifest here (default with --out: <out stem>.manifest.json next to it)."""

    kart: int = 0
    """Stock kart catalog ID; defaults to the practice kart, not the checkpoint's training kart."""

    def run(self) -> int:
        from kartsim_gym import manifest as run_manifest
        from kartsim_gym import runtime
        from kartsim_gym.config import EnvConfig
        from kartsim_gym.evaluate import Report, race, save_actions

        started = time.time()
        path = _resolve_checkpoint(self.checkpoint)
        deterministic, sampled = _policies(path)
        ws = runtime.workspace((self.track,))
        if self.kart < 0:
            raise ValueError("kart must be a non-negative catalog ID")
        if self.kart:
            ws.kart_profiles((0, self.kart))
        config = EnvConfig(kart=self.kart)
        first = race(deterministic, ws, self.track, config, engine=self.engine, ksv=self.ksv)
        races = [first] + [
            race(sampled, ws, self.track, config, engine=self.engine) for _ in range(self.sampled)
        ]
        summary = Report(self.track, races).summary() | {
            "checkpoint": str(path),
            "engine": first.engine,
            "kart": self.kart,
        }
        if self.ksv:
            summary["ksv"] = str(self.ksv)
        if self.actions:
            save_actions(first, self.actions, track=self.track, config=config)
            summary["actions"] = str(self.actions)
        target = self.manifest or (
            Path(self.out).with_name(Path(self.out).stem + ".manifest.json") if self.out else None
        )
        if target:
            summary["manifest"] = str(
                run_manifest.write(target, _eval_manifest(self, ws, path, races, summary, started))
            )
        if self.out:
            Path(self.out).write_text(json.dumps(summary, indent=2, ensure_ascii=False), "utf-8")
        _emit(summary)
        return 0


@dataclasses.dataclass(frozen=True)
class Benchmark:
    """Seeded robustness / generalisation suite (kartsim-gym-benchmark-v1): starts, disturbances, karts, tracks."""

    checkpoint: str = "hf://daviddwlee84/kartsim-ppo-village_R01/best.pt"
    """A best.pt / last.pt (KartSim format), an SB3 model.zip, or hf://<repo>/<file>."""
    suite: Literal["v1"] = "v1"
    track: str = "village_R01"
    """Home track: the one the policy was trained on."""
    tasks: tuple[str, ...] = ()
    """Run only these tasks or groups (official, start, disturbance, kart, track); default all."""
    engine: Literal["js", "native"] = "js"
    """Physics engine; native never falls back to JS."""
    out: Path = Path("runs/benchmark")
    """Folder for benchmark.json, benchmark.md and manifest.json."""
    list_tasks: bool = False
    """Print the suite definition and exit."""

    def run(self) -> int:
        from kartsim_gym import benchmark, runtime

        chosen = benchmark.suite(self.suite, self.track)
        if self.list_tasks:
            _emit(chosen.definition())
            return 0
        selected = chosen.select(self.tasks)
        started = time.time()
        path = _resolve_checkpoint(self.checkpoint)
        deterministic, sampled = _policies(path)
        ws = runtime.workspace(tuple(dict.fromkeys(t.track_for(self.track) for t in selected)))
        ws.kart_profiles(tuple(sorted({0, *(t.kart for t in selected)})))
        runs = benchmark.run(
            chosen,
            deterministic,
            sampled,
            benchmark.kartsim_env_factory(ws, self.engine),
            tasks=self.tasks,
        )
        doc = benchmark.write_run(self, ws, path, chosen, runs, time.time() - started)
        _emit({"out": str(self.out), "summary": doc["summary"]})
        return 0


@dataclasses.dataclass(frozen=True)
class Replay:
    """Re-run a saved action sequence open-loop and check it reproduces the race."""

    actions: tyro.conf.Positional[Path]
    """JSON written by `kartsim-gym evaluate --actions`."""

    def run(self) -> int:
        from kartsim_gym import runtime
        from kartsim_gym.evaluate import replay

        payload = json.loads(Path(self.actions).read_text("utf-8"))
        result = replay(self.actions, runtime.workspace((payload["track"],)))
        same = result.outcome == payload["outcome"] and result.seconds == payload["seconds"]
        _emit(
            {
                "outcome": result.outcome,
                "seconds": result.seconds,
                "recorded_seconds": payload["seconds"],
                "reproduced": same,
            }
        )
        return 0 if same else 4


@dataclasses.dataclass(frozen=True)
class Search:
    """TAS-style local search on a race's action sequence (see kartsim_gym.search); verified by replay."""

    actions: Path | None = None
    """Start from this actions file (`evaluate --actions`); else from --checkpoint's deterministic race."""
    checkpoint: str | None = None
    """Policy for the start race and the policy tail (best.pt or hf://<repo>/<file>; torch extra)."""
    track: str = "village_R01"
    budget_evals: int = 100_000
    """Stop after this many candidate races (deterministic for a seed)."""
    budget_seconds: float = 600.0
    """Stop after this much wall-clock time (in-flight candidates are dropped)."""
    engine: Literal["js", "native"] = "js"
    """Engine of the search races (native: ~3x faster, never falls back); replay checks on JS."""
    workers: int = 4
    """Env-server processes; each races --envs-per-worker candidates at a time."""
    envs_per_worker: int = 16
    seed: int = 0
    tail: Literal["auto", "open", "policy"] = "auto"
    """After the changed window: the old decisions open loop, or the policy (auto: policy with a checkpoint)."""
    margin: float = 5.0
    """Abandon a candidate this many metres behind the incumbent at the same decision."""
    grace: int = 30
    """Decisions after the changed window before a candidate may be abandoned."""
    span: int = 200
    """Decisions in the cursor segment most windows are drawn from."""
    patience: int = 1500
    """Candidates without improvement before the cursor moves half a span on."""
    out: Path = Path("runs/search")
    fingering: bool = True
    """Also export the result as a standard fingering file (AI 榜 rule), check and replay it."""

    def run(self) -> int:
        from kartsim_gym import search

        return search.cli(self)


@dataclasses.dataclass(frozen=True)
class ExportFingering:
    """Export a checkpoint's deterministic race as a standard fingering (指法) JSON for the AI 榜."""

    checkpoint: str = "hf://daviddwlee84/kartsim-ppo-village_R01/best.pt"
    """A best.pt / last.pt (KartSim format) or hf://<repo>/<file>. Needs the torch extra."""
    track: str = "village_R01"
    out: Path | None = None
    """Where to write the file (default: <track>-fingering.json)."""
    seconds: float = 300.0
    """Game-time limit of the race (at most 300)."""
    allow_unfinished: bool = False
    """Write the file even when the race does not finish."""
    check: bool = True
    """Also run KartSim's `fingering.py check` and replay the file in the simulator."""

    def run(self) -> int:
        from kartsim_gym import fingering, runtime

        path = _resolve_checkpoint(self.checkpoint)
        ws = runtime.workspace((self.track,))
        out = self.out or Path(f"{self.track}-fingering.json")
        summary = fingering.export(
            path, out, ws, self.track, seconds=self.seconds, allow_unfinished=self.allow_unfinished
        ).summary() | {"checkpoint": str(path)}
        code = 0
        if self.check:
            check_code, text, _ = fingering.check(out, ws.upstream)
            _err(text)
            summary["check"] = {"exit_code": check_code, "text": text}
            code = 0 if check_code == 0 else 4
            if summary["state"] == "finished":
                summary["replay"] = fingering.replay(out, ws)
                code = code or (0 if summary["replay"]["reproduced"] else 4)
        _emit(summary)
        return code


@dataclasses.dataclass(frozen=True)
class CheckFingering:
    """Check a fingering file with KartSim's `fingering.py check`; optionally replay it in the simulator."""

    path: tyro.conf.Positional[Path]
    """A kart-ai-live-trajectory-v1 JSON."""
    replay: bool = False
    """Also drive the file in the simulator (AI 榜 dual-boost rule) and report its race time."""

    def run(self) -> int:
        from kartsim_gym import _upstream, fingering, runtime

        settings = Settings()
        upstream = _upstream.locate(settings.home, settings.kartsim_root, allow_clone=False)
        code, text, report = fingering.check(self.path, upstream)
        _err(text)
        result: dict[str, object] = {"exit_code": code, "text": text, "report": report}
        ok = code == 0
        if self.replay and ok:
            ws = runtime.workspace((str(report["track"]),))
            try:
                replayed = fingering.replay(self.path, ws)
            except fingering.FingeringError as error:
                replayed = {"error": str(error), "reproduced": False}
            result["replay"] = replayed
            ok = bool(replayed["reproduced"])
        _emit(result)
        return 0 if ok else 4


@dataclasses.dataclass(frozen=True)
class Render:
    """Draw one race as a top-down video (MP4; GIF without ffmpeg). Needs the render extra."""

    checkpoint: str | None = None
    """Race this checkpoint (best.pt, model.zip or hf://<repo>/<file>) and draw it."""
    actions: Path | None = None
    """Replay an actions file (`kartsim-gym evaluate --actions`) and draw it; its track wins."""
    ksv: Path | None = None
    """Draw a KartSim ghost file (no key display: a ghost has no inputs)."""
    fingering: Path | None = None
    """Replay standard 8 or 16 ms player input JSON; its track wins."""
    techniques: bool = False
    """Show detected techniques on the primary kart's HUD."""
    technique_locale: Literal["zh-TW", "zh-CN", "ko", "en"] = "zh-TW"
    """Language of technique names only (requires --techniques)."""
    versus: tuple[str, ...] = ()
    """More races drawn alongside the first: .ksv, actions/fingering .json or checkpoints."""
    out: Path = Path("race.mp4")
    """.mp4 (needs ffmpeg) or .gif."""
    track: str = "village_R01"
    fps: float = 20.0
    speed: float = 1.0
    """Playback speed (2 = twice real time)."""
    height: int = 540
    """Video height in pixels; the width is 16:9."""
    start: float | None = None
    """First race second to show (default: one second before START)."""
    duration: float | None = None
    """Seconds of race to show (default: until two seconds after the finish)."""

    def run(self) -> int:
        from kartsim_gym import render, runtime

        given = [
            s for s in (self.checkpoint, self.actions, self.ksv, self.fingering) if s is not None
        ]
        if len(given) != 1:
            _err("give exactly one of --checkpoint, --actions, --fingering or --ksv")
            return 2
        track = self.track
        try:
            if self.actions is not None or self.fingering is not None:
                track = render.json_track(Path(given[0]), player=self.fingering is not None)
            info = render.render_race(
                given[0],
                self.out,
                track=track,
                versus=self.versus,
                workspace=runtime.workspace((track,)),
                fps=self.fps,
                speed=self.speed,
                height=self.height,
                start_s=self.start,
                duration_s=self.duration,
                techniques=self.techniques,
                technique_locale=self.technique_locale,
            )
        except (render.RenderError, json.JSONDecodeError) as exc:
            _err(str(exc))
            return 4
        _emit(
            {
                "out": str(info.path),
                "frames": info.frames,
                "fps": info.fps,
                "render_s": round(info.seconds, 1),
                "mb": round(info.bytes / 1e6, 2),
                "races": info.races,
            }
        )
        return 0


@dataclasses.dataclass(frozen=True)
class HubPush:
    """Upload a folder (best.pt, eval.json, ...) to the Hugging Face Hub with a generated model card."""

    folder: tyro.conf.Positional[Path]
    repo_id: str = "daviddwlee84/kartsim-ppo-village_R01"
    track: str = "village_R01"
    private: bool = False
    notes: Path | None = None
    """Markdown file inserted into the model card (training details, caveats)."""
    dry_run: bool = False

    def run(self) -> int:
        from kartsim_gym import hub

        files = sorted(p.name for p in Path(self.folder).iterdir() if p.is_file())
        if self.dry_run:
            _err(f"would upload {files} to {self.repo_id} (private={self.private})")
            if "manifest.json" in files:
                _emit({"provenance": hub.card_provenance(self.folder)})
            return 0
        _emit(
            {
                "url": hub.push(self.folder, self.repo_id, track=self.track, private=self.private),
                "files": files,
            }
        )
        return 0


def _eval_manifest(command, ws, checkpoint: Path, races, summary, started: float) -> dict:
    from kartsim_gym import manifest as run_manifest
    from kartsim_gym.config import EnvConfig

    throughput = run_manifest.Throughput()
    for result in races:
        throughput.add(result.decisions, 1, EnvConfig().repeat)
    trained = checkpoint.parent / run_manifest.FILENAME
    if not trained.is_file() and command.checkpoint.startswith("hf://"):
        repo = command.checkpoint[len("hf://") :].rpartition("/")[0]
        try:  # a Hub repo pushed with its training manifest
            from kartsim_gym import hub

            trained = hub.download(repo, run_manifest.FILENAME)
        except Exception:  # no manifest in that repo, or offline
            pass
    if not trained.is_file():  # SB3 layout: <out>/best/model.zip, manifest in <out>
        trained = checkpoint.parent.parent / run_manifest.FILENAME
    try:
        trained_under = run_manifest.provenance(run_manifest.load(trained))
    except (OSError, ValueError):
        trained_under = None
    record = run_manifest.collect(
        "evaluate",
        workspace=ws,
        track=command.track,
        args=command,
        seeds={"eval": run_manifest.EVAL_SEED, "sampled": "unseeded (torch / numpy global RNG)"},
        envs=[
            run_manifest.eval_env_record(
                ws,
                command.track,
                EnvConfig(kart=command.kart),
                engine_requested=command.engine,
                engine=races[0].engine,
            )
        ],
        extra={
            "checkpoint": {
                "spec": command.checkpoint,
                "sha256": run_manifest.file_sha256(checkpoint),
                "trained_under": trained_under,
            }
        },
    )
    record["totals"] = throughput.totals(time.time() - started) | {"races": len(races)}
    record["results"] = summary
    return record


def _resolve_checkpoint(spec: str) -> Path:
    if spec.startswith("hf://"):
        from kartsim_gym import hub

        repo, _, filename = spec[len("hf://") :].rpartition("/")
        return hub.download(repo, filename)
    return Path(spec)


def _policies(path: Path):
    """(deterministic, sampled) numpy policies from a checkpoint file."""
    if path.suffix == ".zip":
        from kartsim_gym.baselines import sb3_ppo

        model, norm = sb3_ppo.load(path)
        return sb3_ppo.sb3_policy(model, norm, True), sb3_ppo.sb3_policy(model, norm, False)
    from kartsim_gym.baselines import ppo

    policy, _ = ppo.load(path)
    return policy.as_policy(True), policy.as_policy(False)
