"""Run manifests: what a run was trained / evaluated / benchmarked under.

KartSim changes physics, rewards and the observation schema between commits, and a
checkpoint does not say which version it came from. Every ``train-ppo``, ``train-sb3``,
``evaluate`` and ``bench`` run therefore writes a ``manifest.json`` recording:

* the code: kartsim-gym version (+ git commit / dirty when run from a work tree), the
  pinned KartSim commit and the commit actually checked out;
* the simulation: per env-server process the engine requested and the one that ran, the
  exact ``env-server`` argv, the KRL1 header (obs dim, actions, lap length), tick length,
  action repeat, workers x races, the :class:`~kartsim_gym.config.EnvConfig`;
* the data, by sha256 only (never the bytes): the extracted track ``.1s``, the track
  table entry, ``kart-profiles.json``, the bundled ``env-server.mjs`` and every resource
  pack in the workspace;
* the host (Python, Node.js, OS, CPU), seeds and the command line;
* ``totals``: wall-clock, env steps, decisions, physics ticks, simulated seconds and rates.

The core (:func:`assemble`, :func:`env_record`, :class:`Throughput`, :func:`provenance`,
:func:`redact`) is pure; the ``collect_*`` helpers read the machine and the workspace.
To keep a manifest publishable, no local checkout or interpreter path is recorded (the
program is ``argv[0]``'s file name) and paths under the home directory are written as ``~``;
other absolute paths typed on the command line are kept as given.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import os
import platform
import subprocess
import sys
from collections.abc import Iterable, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from kartsim_gym._upstream import KARTSIM_COMMIT
from kartsim_gym.assets import sha256_file
from kartsim_gym.config import TICK_S, EnvConfig, Mode
from kartsim_gym.evaluate import EVAL_SEED, cpu_count

if TYPE_CHECKING:
    from kartsim_gym._upstream import Upstream
    from kartsim_gym.build import Workspace
    from kartsim_gym.vector_env import KartSimVectorEnv

log = logging.getLogger(__name__)

FORMAT = "kartsim-gym-manifest-v1"
FILENAME = "manifest.json"


# ---- pure core ---------------------------------------------------------------------------
@dataclasses.dataclass
class Throughput:
    """Counts what the simulator did, so rates are comparable across repeat / worker settings."""

    env_steps: int = 0
    """Batched ``step()`` calls (one decision for every race at once)."""
    decisions: int = 0
    """Agent decisions over all races (``env_steps * num_envs``)."""
    physics_ticks: int = 0
    """16 ms physics ticks over all races (``decisions * repeat``)."""

    def add(self, env_steps: int, num_envs: int, repeat: int) -> None:
        self.env_steps += env_steps
        self.decisions += env_steps * num_envs
        self.physics_ticks += env_steps * num_envs * repeat

    def totals(self, wall_clock_s: float) -> dict[str, float | int]:
        simulated = self.physics_ticks * TICK_S
        wall = max(wall_clock_s, 1e-9)
        return {
            "wall_clock_s": round(wall_clock_s, 3),
            "env_steps": self.env_steps,
            "decisions": self.decisions,
            "physics_ticks": self.physics_ticks,
            "simulated_s": round(simulated, 3),
            "decisions_per_s": round(self.decisions / wall, 1),
            "physics_ticks_per_s": round(self.physics_ticks / wall, 1),
            "x_real_time": round(simulated / wall, 2),
        }


def process_record(
    *,
    seed: int,
    engine: str,
    argv: list[str],
    num_envs: int,
    obs_dim: int | None = None,
    n_actions: int | None = None,
    lap_length: float | None = None,
) -> dict[str, Any]:
    """One env-server process: its seed, the engine that actually runs, argv and KRL1 header."""
    return {
        "seed": seed,
        "engine": engine,
        "num_envs": num_envs,
        "header": None
        if obs_dim is None
        else {
            "obs_dim": obs_dim,
            "n_actions": n_actions,
            "lap_length_m": None if lap_length is None else round(float(lap_length), 3),
        },
        "argv": list(argv),
    }


def env_record(
    *,
    label: str,
    track: str,
    config: EnvConfig,
    mode: Mode,
    engine_requested: str,
    engine_fallback: bool,
    workers: int,
    envs_per_worker: int,
    laps: int | None,
    processes: list[dict[str, Any]],
) -> dict[str, Any]:
    """A group of env-server processes sharing one configuration (a stage, a bench row, eval races)."""
    headers = [p["header"] for p in processes if p.get("header")]
    engines = sorted({p["engine"] for p in processes})
    return {
        "label": label,
        "track": track,
        "mode": mode,
        "engine_requested": engine_requested,
        "engine_fallback": engine_fallback,
        "engines": engines,
        "tick_ms": round(TICK_S * 1000, 3),
        "action_repeat": config.repeat,
        "decision_ms": round(config.decision_seconds() * 1000, 3),
        "workers": workers,
        "envs_per_worker": envs_per_worker,
        "num_envs": workers * envs_per_worker,
        "laps": laps,
        "header": headers[0] if headers else None,
        "headers_agree": all(h == headers[0] for h in headers) if headers else None,
        "config": dataclasses.asdict(config),
        "processes": processes,
    }


def redact(value: Any, home: str | None = None) -> Any:
    """Replace the home directory with ``~`` in every string (so a manifest can be shared)."""
    home = home if home is not None else str(Path.home())
    if isinstance(value, str):
        return value.replace(home, "~") if home and home != "/" else value
    if isinstance(value, Mapping):
        return {k: redact(v, home) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [redact(v, home) for v in value]
    if isinstance(value, Path):
        return redact(str(value), home)
    return value


def _jsonable(value: Any) -> Any:
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return _jsonable(dataclasses.asdict(value))
    if isinstance(value, Mapping):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, list | tuple | set | frozenset):
        return [_jsonable(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, str | int | float | bool) or value is None:
        return value
    if hasattr(value, "item"):  # numpy scalars
        return value.item()
    return str(value)


def assemble(
    kind: str,
    *,
    command: dict[str, Any],
    package: dict[str, Any],
    kartsim: dict[str, Any],
    host: dict[str, Any],
    track: dict[str, Any] | None = None,
    assets: dict[str, Any] | None = None,
    envs: Iterable[dict[str, Any]] = (),
    seeds: dict[str, Any] | None = None,
    totals: dict[str, Any] | None = None,
    results: Any = None,
    extra: dict[str, Any] | None = None,
    created: str | None = None,
) -> dict[str, Any]:
    """The manifest document. Pure: everything machine-specific is passed in."""
    return _jsonable(
        {
            "format": FORMAT,
            "kind": kind,
            "created": created or datetime.now(UTC).isoformat(timespec="seconds"),
            "command": command,
            "kartsim_gym": package,
            "kartsim": kartsim,
            "host": host,
            "track": track,
            "assets": assets,
            "envs": list(envs),
            "seeds": seeds or {},
            "totals": totals,
            "results": results,
            **(extra or {}),
        }
    )


def provenance(manifest: Mapping[str, Any]) -> dict[str, Any]:
    """The few fields worth showing next to a model (model card, MLflow params)."""
    package = manifest.get("kartsim_gym") or {}
    kartsim = manifest.get("kartsim") or {}
    envs = [e for e in manifest.get("envs") or [] if e.get("mode") == "train"] or list(
        manifest.get("envs") or []
    )
    first = envs[0] if envs else {}
    header = first.get("header") or {}
    totals = manifest.get("totals") or {}
    track = manifest.get("track") or {}
    commit = package.get("commit")
    return {
        "kind": manifest.get("kind"),
        "kartsim_gym_version": package.get("version"),
        "kartsim_gym_commit": (commit + ("-dirty" if package.get("dirty") else ""))
        if commit
        else None,
        "kartsim_pinned_commit": kartsim.get("pinned_commit"),
        "kartsim_checkout_commit": kartsim.get("checkout_commit"),
        "kartsim_at_pin": kartsim.get("at_pin"),
        "engines": sorted({e for env in envs for e in env.get("engines", [])}),
        "engine_requested": first.get("engine_requested"),
        "action_repeat": first.get("action_repeat"),
        "decision_ms": first.get("decision_ms"),
        "workers": first.get("workers"),
        "envs_per_worker": first.get("envs_per_worker"),
        "presets": [e.get("label") for e in envs],
        "obs_dim": header.get("obs_dim"),
        "n_actions": header.get("n_actions"),
        "lap_length_m": header.get("lap_length_m"),
        "track": track.get("id"),
        "track_1s_sha256": track.get("track_1s_sha256"),
        "decisions": totals.get("decisions"),
        "physics_ticks": totals.get("physics_ticks"),
        "simulated_s": totals.get("simulated_s"),
        "wall_clock_s": totals.get("wall_clock_s"),
        "decisions_per_s": totals.get("decisions_per_s"),
    }


# ---- collectors (read the machine / workspace) -------------------------------------------
def _run(*command: str, cwd: Path | None = None, timeout: float = 30) -> str | None:
    try:
        result = subprocess.run(
            list(command), cwd=cwd, capture_output=True, text=True, timeout=timeout
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip() if result.returncode == 0 else None


def _git_state(root: Path) -> tuple[str | None, bool | None]:
    commit = _run("git", "rev-parse", "HEAD", cwd=root)
    if commit is None:
        return None, None
    status = _run("git", "status", "--porcelain", "--untracked-files=no", cwd=root)
    return commit, None if status is None else bool(status)


def collect_package() -> dict[str, Any]:
    """kartsim-gym's version, and its git commit when imported from its own work tree."""
    from kartsim_gym import __version__

    here = Path(__file__).resolve().parent
    commit = dirty = None
    top = _run("git", "rev-parse", "--show-toplevel", cwd=here)
    # Only trust git when this file IS the work tree's package (not a site-packages copy
    # that happens to live inside some other repository).
    if (
        top
        and (Path(top) / "src" / "kartsim_gym" / "manifest.py").resolve()
        == Path(__file__).resolve()
    ):
        commit, dirty = _git_state(Path(top))
    return {"version": __version__, "commit": commit, "dirty": dirty}


def collect_kartsim(upstream: Upstream | None) -> dict[str, Any]:
    record: dict[str, Any] = {"pinned_commit": KARTSIM_COMMIT}
    if upstream is None:
        return record | {"checkout_commit": None, "at_pin": None}
    _, dirty = _git_state(upstream.root) if upstream.commit else (None, None)
    return record | {
        "checkout_commit": upstream.commit,
        "at_pin": upstream.pinned,
        "checkout_dirty": dirty,
    }


def _cpu_model() -> str | None:
    if sys.platform == "darwin":
        return _run("sysctl", "-n", "machdep.cpu.brand_string")
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        for line in cpuinfo.read_text("utf-8", errors="replace").splitlines():
            if line.lower().startswith(("model name", "hardware")):
                return line.split(":", 1)[1].strip()
    return platform.processor() or None


def collect_host(node_bin: Path | None = None) -> dict[str, Any]:
    node = str(node_bin / "node") if node_bin else "node"
    return {
        "python": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "os": platform.system(),
        "os_release": platform.release(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_model": _cpu_model(),
        "cpu_count": os.cpu_count(),
        "cpus_usable": cpu_count(),
        "node": _run(node, "--version"),
    }


def collect_command(args: Any = None) -> dict[str, Any]:
    parsed = dataclasses.asdict(args) if dataclasses.is_dataclass(args) else args  # type: ignore[arg-type]
    argv = list(sys.argv)
    if argv:
        argv[0] = Path(argv[0]).name  # the program, not where it is installed
    return {"argv": argv, "args": parsed}


_hash_cache: dict[tuple[str, int, int], str] = {}


def file_sha256(path: Path) -> str | None:
    """sha256 of a file, memoised on (path, size, mtime) so repeated manifests stay cheap."""
    try:
        stat = path.stat()
    except OSError:
        return None
    key = (str(path), stat.st_size, stat.st_mtime_ns)
    if key not in _hash_cache:
        _hash_cache[key] = sha256_file(path)
    return _hash_cache[key]


def collect_assets(client: Path, packs: Path, track: str) -> dict[str, Any]:
    """sha256 (and size) of every game-derived file the simulation reads. Never the data."""
    files = {
        "track_1s": client / f"{track}-track.1s",
        "track_json": client / f"{track}-track.json",
        "kart_profiles_json": client / "kart-profiles.json",
        "env_server_mjs": client / "env-server.mjs",
        "practice_param_xml": client / "practiceV1-param.xml",
    }
    record: dict[str, Any] = {f"{k}_sha256": file_sha256(p) for k, p in files.items()}
    record["packs"] = {
        p.name: {"size": p.stat().st_size, "sha256": file_sha256(p)}
        for p in sorted(packs.glob("*"))
        if p.is_file() and p.suffix in (".rho", ".rho5")
    }
    return record


def collect_track(workspace: Workspace, track: str) -> dict[str, Any]:
    try:
        info = workspace.track_info(track)
    except (OSError, ValueError):
        info = {}
    return {
        "id": track,
        "name": info.get("name"),
        "laps": info.get("laps"),
        "track_1s_sha256": file_sha256(workspace.track_file(track)),
    }


def describe_process(proc: Any) -> dict[str, Any]:
    """:func:`process_record` of a running :class:`~kartsim_gym.backend.KRL1Process` (or a fake)."""
    header = getattr(proc, "header", None)
    return process_record(
        seed=int(getattr(proc, "seed", -1)),
        engine=str(getattr(proc, "engine", "unknown")),
        argv=list(getattr(proc, "argv", [])),
        num_envs=int(getattr(proc, "num_envs", 0)),
        obs_dim=getattr(header, "obs_dim", None),
        n_actions=getattr(header, "n_actions", None),
        lap_length=getattr(header, "lap_length", None),
    )


def describe_vector_env(env: KartSimVectorEnv, label: str) -> dict[str, Any]:
    """:func:`env_record` of a vector env whose workers are running (call after ``reset``)."""
    return env_record(
        label=label,
        track=env.track,
        config=env.config,
        mode=env.mode,
        engine_requested=env.engine_requested,
        engine_fallback=env.engine_fallback,
        workers=env.num_workers,
        envs_per_worker=env.envs_per_worker,
        laps=env.laps or None,
        processes=[
            describe_process(w)
            | {"track": track, "laps": w.laps}
            | ({"kart": kart} if env.extra_karts else {})
            for track, kart, w in zip(env.worker_tracks, env.worker_karts, env.workers, strict=True)
        ],
    )


def eval_env_record(
    workspace: Workspace,
    track: str,
    config: EnvConfig | None = None,
    label: str = "eval",
    engine_requested: str = "js",
    engine: str = "js",
) -> dict[str, Any]:
    """The env server :func:`kartsim_gym.evaluate.race` starts, described without starting it.

    ``engine`` is the engine that actually ran (``Race.engine``).
    """
    config = config or EnvConfig()
    try:
        laps = config.laps or int(workspace.track_info(track)["laps"])
    except (OSError, KeyError, ValueError):
        laps = config.laps
    argv = config.argv(workspace.track_file(track).name, 1, EVAL_SEED, "eval", laps)
    return env_record(
        label=label,
        track=track,
        config=config,
        mode="eval",
        engine_requested=engine_requested,
        engine_fallback=False,
        workers=1,
        envs_per_worker=1,
        laps=laps,
        processes=[process_record(seed=EVAL_SEED, engine=engine, argv=argv, num_envs=1)],
    )


def collect(
    kind: str,
    *,
    workspace: Workspace | None = None,
    track: str | None = None,
    args: Any = None,
    seeds: dict[str, Any] | None = None,
    envs: Iterable[dict[str, Any]] = (),
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """A manifest for this process and ``workspace``; add ``envs`` / ``totals`` as the run goes."""
    upstream = workspace.upstream if workspace is not None else None
    assets = None
    if workspace is not None and track is not None:
        assets = collect_assets(workspace.client, workspace.site / "p3553", track)
    return assemble(
        kind,
        command=collect_command(args),
        package=collect_package(),
        kartsim=collect_kartsim(upstream),
        host=collect_host(workspace.node_bin if workspace is not None else None),
        track=collect_track(workspace, track) if workspace is not None and track else None,
        assets=assets,
        envs=envs,
        seeds=seeds,
        extra=extra,
    )


def write(path: Path, manifest: Mapping[str, Any]) -> Path:
    """Write atomically (a crashed run keeps its last complete manifest)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(
        json.dumps(redact(_jsonable(manifest)), indent=2, ensure_ascii=False) + "\n", "utf-8"
    )
    tmp.replace(path)
    return path


def load(path: Path) -> dict[str, Any]:
    data = json.loads(Path(path).read_text("utf-8"))
    if data.get("format") != FORMAT:
        raise ValueError(f"{path} is not a {FORMAT} file (format={data.get('format')!r})")
    return data


def validate(manifest: Mapping[str, Any]) -> list[str]:
    """Problems that make a manifest useless for provenance; [] when it is complete."""
    problems = []
    for key in ("format", "kind", "created", "command", "kartsim_gym", "kartsim", "host"):
        if not manifest.get(key):
            problems.append(f"missing {key}")
    if manifest.get("format") != FORMAT:
        problems.append(f"format is not {FORMAT}")
    if not (manifest.get("kartsim") or {}).get("pinned_commit"):
        problems.append("missing kartsim.pinned_commit")
    for env in manifest.get("envs") or []:
        if not env.get("processes"):
            problems.append(f"env {env.get('label')!r} has no processes")
        for proc in env.get("processes") or []:
            if not proc.get("argv"):
                problems.append(f"env {env.get('label')!r} process without argv")
    return problems
