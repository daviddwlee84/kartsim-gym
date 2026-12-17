"""Standard 指法 (fingering) files: a checkpoint's race as KartSim's ``kart-ai-live-trajectory-v1``.

A fingering file holds the key events of every 16 ms physics tick of one timed race
(``FINGERING_STANDARD.md`` in the KartSim checkout). The game's AI 榜 (AI leaderboard)
and KartSim's training panel read it. Nothing here re-implements the format: the file is
produced by the same upstream programs the training panel's "导出指法" runs, from the
user's KartSim checkout at runtime (KartSim has no license, so none of it is vendored):

1. ``kart-train/webclone/live/export_policy.py`` turns the checkpoint into the driver
   JSON the simulator-side policy reads (needs the ``torch`` extra);
2. ``kart-train/webclone/bench/race-probe.ts`` (bundled by ``build-race-probe.mjs``)
   drives one faithful solo race with it, under the AI 榜's rule (自动双喷 off, the
   environment taps the booster key for the dual boosts), and records the trajectory;
3. ``kart-train/webclone/rl/fingering.py`` checks the result against the standard.

:func:`replay` drives a fingering file back through ``bench/trajectory-to-ksv.ts`` (the
panel's "指法转 KSV") and returns its race time, so an export can be proven to drive the
same race.

Clocks: :func:`kartsim_gym.evaluate.race` reports the trainer's race clock; a fingering
file's ``race.raceMs`` and the replay use the page's clock, which reads 0 on the start
tick and is therefore one tick (16 ms) shorter for the same race.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import subprocess
import sys
import tempfile
from collections.abc import Generator, Mapping
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any

from kartsim_gym._upstream import Upstream
from kartsim_gym.build import Workspace, _copy_if_changed, _load_module
from kartsim_gym.config import TICK_S, EnvConfig

log = logging.getLogger(__name__)

FORMAT = "kart-ai-live-trajectory-v1"
TICK_MS = round(TICK_S * 1000)
MAX_SECONDS = 300.0
"""race-probe's limit, and the training panel's replay budget (``panel.JOB_REPLAY_SECONDS``)."""
PRACTICE_KART_NAME = "练习用卡丁车 V1"
"""``live.kart_name(0)``: the practice kart's name as the training panel writes it."""
DEFAULT_RACE = {"mode": "个人", "speedVersion": "国服", "speedTier": "标准"}
"""``race_options.fields(race_options.DEFAULT)``: solo race, CN server, standard speed (the AI 榜's race)."""
# Bench sources the panel copies next to the client before bundling trajectory-to-ksv.ts (panel.ksv_convert).
REPLAY_BENCH_SOURCES = (
    "trajectory-to-ksv.ts",
    "kartenv.ts",
    "ksv.ts",
    "kart-profile.ts",
    "kart-build.ts",
    "route-shortcuts.ts",
    "stationary-roads.ts",
    "rail-config.ts",
    "action-space.ts",
    "finish-context.ts",
    "obstacle-scene.ts",
    "virtual-walls.mjs",
)
REPLAY_LIVE_SOURCES = ("live-trajectory.ts",)


class FingeringError(RuntimeError):
    """The export or replay did not produce a usable standard file."""


# ---- pure helpers (no KartSim, no torch) -----------------------------------------------------


def upstream_checkpoint(checkpoint: Mapping[str, Any]) -> dict[str, Any]:
    """The part of a checkpoint ``export_policy.export`` reads, in KartSim's ``train.py`` layout.

    kartsim-gym's PPO checkpoints already use that layout, but leave ``args.repeat`` (the
    decision length) implicit and carry the optimiser and critic. The result holds only the
    actor, the observation normaliser, ``heads`` and ``args`` with ``repeat`` / ``kart``
    spelled out, so the exporter never guesses. KartSim's own checkpoints pass unchanged.
    """
    if "policy" not in checkpoint:
        raise FingeringError(
            "not a KartSim-format checkpoint (no 'policy'); SB3 model.zip files cannot be "
            "exported as fingering yet"
        )
    weights = checkpoint["policy"]
    wanted = ["obs_mean", "obs_var"] + [
        f"actor.{i}.{part}" for i in (0, 2, 4) for part in ("weight", "bias")
    ]
    missing = [key for key in wanted if key not in weights]
    if missing:
        raise FingeringError(f"checkpoint policy lacks {missing}")
    args = dict(checkpoint.get("args") or {})
    defaults = EnvConfig()
    slim_args = {
        "repeat": int(args.get("repeat", defaults.repeat)),
        "kart": int(args.get("kart", defaults.kart)),
    }
    track = (
        args.get("map") or args.get("track") or (checkpoint.get("kartsim_gym") or {}).get("track")
    )
    if track:
        slim_args["map"] = str(track)
    out: dict[str, Any] = {
        "policy": {key: weights[key] for key in wanted},
        "args": slim_args,
        "state": {"best": training_seconds(checkpoint)},
    }
    if checkpoint.get("heads"):
        out["heads"] = list(checkpoint["heads"])
    return out


def training_seconds(checkpoint: Mapping[str, Any]) -> float | None:
    """The deterministic race time the checkpoint was saved with (trainer's clock), if recorded."""
    ours = (checkpoint.get("kartsim_gym") or {}).get("race_s")
    best = ours if ours is not None else (checkpoint.get("state") or {}).get("best")
    return float(best) if best is not None else None


def driver_fields(
    *, kart: int = 0, config: EnvConfig | None = None, kart_name: str | None = None
) -> dict[str, Any]:
    """The extra fields ``panel.export_task_driver`` adds to the driver JSON, for our timed race."""
    config = config or EnvConfig()
    if config.race_version != DEFAULT_RACE["speedVersion"] or config.race_booster:
        raise FingeringError("only the default solo 国服 race can be exported as fingering")
    return {
        "kart": int(kart),
        "kartName": kart_name or (PRACTICE_KART_NAME if kart == 0 else f"车型 {kart}"),
        "finishDriftGuard": bool(config.finish_drift_guard),
        "finishAware": bool(config.finish_aware),
        "equalBranches": False,
        **DEFAULT_RACE,
        "speed": int(config.race_speed),
        "booster": int(config.race_booster),
    }


def race_probe_argv(
    bundle: Path,
    track_file: Path,
    driver: Path,
    race_out: Path,
    trajectory: Path,
    *,
    track: str,
    seconds: float = MAX_SECONDS,
) -> list[str]:
    """``race_probe.py --driver D --racers 1 --no-collisions --no-slipstream --no-catchup --faithful
    --trajectory T`` (the panel's keys_export), as the race-probe.mjs argv it builds."""
    if not 0 < seconds <= MAX_SECONDS:
        raise ValueError(f"seconds must be in (0, {MAX_SECONDS:g}]")
    return [
        "node",
        str(bundle),
        str(track_file),
        str(driver),
        str(race_out),
        str(seconds),
        "0",  # collisions
        "0",  # slipstream
        "0",  # catch-up
        "1",  # racers
        "1",  # faithful: the trainer's observation, action decoding and stop rules
        track,
        "",  # virtual walls
        str(trajectory),
    ]


def check_argv(upstream: Upstream, path: Path) -> list[str]:
    """``python webclone/rl/fingering.py check <file>``; ``-B`` keeps the checkout free of bytecode."""
    return [
        sys.executable,
        "-B",
        "-X",
        "utf8",
        str(upstream.rl / "fingering.py"),
        "check",
        str(path),
    ]


def same_ticks(a: Mapping[str, Any], b: Mapping[str, Any]) -> bool:
    """Whether two fingering files hold the same key-event timeline (what the AI 榜 compares)."""
    return [t.get("edges") for t in a.get("ticks", ())] == [
        t.get("edges") for t in b.get("ticks", ())
    ]


# ---- upstream modules ----------------------------------------------------------------------------


@contextlib.contextmanager
def _no_bytecode() -> Generator[None]:
    """Import upstream modules without writing ``__pycache__`` into the (read-only) checkout."""
    previous = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        yield
    finally:
        sys.dont_write_bytecode = previous


def standard(upstream: Upstream) -> ModuleType:
    """KartSim's ``rl/fingering.py`` (stdlib only): ``standard_problems``, ``describe``, ``core``."""
    with _no_bytecode():
        return _load_module(upstream.rl / "fingering.py", "_kartsim_fingering")


def _export_policy(upstream: Upstream) -> ModuleType:
    with _no_bytecode():
        return _load_module(
            upstream.webclone / "live" / "export_policy.py", "_kartsim_export_policy"
        )


# ---- steps -------------------------------------------------------------------------------------------


def export_driver(
    checkpoint: Path,
    out: Path,
    upstream: Upstream,
    *,
    track: str,
    track_name: str,
    laps: int,
    source: str,
    config: EnvConfig | None = None,
) -> dict[str, Any]:
    """Checkpoint -> live driver JSON via upstream ``export_policy.export`` (needs torch)."""
    import torch

    loaded = torch.load(checkpoint, map_location="cpu", weights_only=False)
    slim = upstream_checkpoint(loaded)
    config = config or EnvConfig()
    if slim["args"]["repeat"] != config.repeat:
        config = config.replace(repeat=slim["args"]["repeat"])
    with tempfile.TemporaryDirectory(prefix="kartsim-gym-ckpt-") as scratch:
        converted = Path(scratch) / "policy.pt"
        torch.save(slim, converted)
        driver = _export_policy(upstream).export(
            converted,
            out,
            track,
            track_name,
            int(laps),
            float(slim["state"]["best"] or 0.0),
            source,
            driver_fields(kart=slim["args"]["kart"], config=config),
        )
    return {key: value for key, value in driver.items() if key not in ("mean", "scale", "layers")}


def _newest(paths: list[Path]) -> float:
    return max((p.stat().st_mtime for p in paths if p.is_file()), default=0.0)


def build_race_probe(workspace: Workspace) -> Path:
    """Bundle race-probe.ts into ``<workspace>/webclone/local/race-probe`` (race_probe.py's step).

    Built outside the checkout, from the client copy the workspace already has."""
    upstream, out = workspace.upstream, workspace.root / "webclone" / "local" / "race-probe"
    bundle = out / "race-probe.mjs"
    web = upstream.webclone
    sources = [
        *web.joinpath("bench").glob("*.ts"),
        *web.joinpath("live").glob("*.ts"),
        *web.joinpath("race").glob("*.mjs"),
        web / "bench" / "build-race-probe.mjs",
        workspace.client / "kart-profiles.json",
    ]
    if not bundle.is_file() or bundle.stat().st_mtime < _newest(sources):
        log.info("bundling race-probe into %s", out)
        workspace.run(
            "node", str(web / "bench" / "build-race-probe.mjs"), str(workspace.client), str(out)
        )
    return bundle


def build_replay(workspace: Workspace) -> Path:
    """Bundle trajectory-to-ksv.ts next to the client, as the panel's KSV conversion does."""
    upstream, client = workspace.upstream, workspace.client
    names = [(upstream.bench / n, client / n) for n in REPLAY_BENCH_SOURCES]
    names += [(upstream.webclone / "live" / n, client / n) for n in REPLAY_LIVE_SOURCES]
    changed = False
    for src, dst in names:
        if not src.is_file():
            raise FingeringError(f"KartSim checkout lacks {src}")
        changed |= _copy_if_changed(src, dst)
    bundle = client / "trajectory-to-ksv.mjs"
    if changed or not bundle.is_file() or bundle.stat().st_mtime < _newest([d for _, d in names]):
        workspace.run("node", "esbuild-bench.mjs", "trajectory-to-ksv.ts", bundle.name)
    return bundle


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


@dataclass
class Export:
    path: Path
    data: dict[str, Any]

    def summary(self) -> dict[str, Any]:
        race = self.data["race"]
        tick_ms = self.data["timing"]["tickMs"]
        finished = race.get("state") == "finished"
        return {
            "fingering": str(self.path),
            "track": race["trackId"],
            "kart": race["kart"]["itemId"],
            "state": race.get("state"),
            "ticks": len(self.data["ticks"]),
            "events": sum(len(t["edges"]) for t in self.data["ticks"]),
            "dual_boost_taps": race.get("dualBoostTaps"),
            "race_ms": race.get("raceMs"),
            # The trainer's clock (what `evaluate` reports): one tick longer than the page's race.raceMs.
            "race_s": (race["raceMs"] + tick_ms) / 1000 if finished else None,
            "training_s": self.data.get("model", {}).get("trainingSeconds"),
        }


def export(
    checkpoint: Path,
    out: Path,
    workspace: Workspace,
    track: str,
    *,
    seconds: float = MAX_SECONDS,
    allow_unfinished: bool = False,
) -> Export:
    """Drive ``checkpoint``'s deterministic race once and write it as a standard fingering file."""
    checkpoint, out = Path(checkpoint), Path(out)
    info = workspace.track_info(track)
    upstream = workspace.upstream
    rules = standard(upstream)
    with tempfile.TemporaryDirectory(prefix="kartsim-gym-fingering-") as scratch:
        tmp = Path(scratch)
        driver, race_out, trajectory = tmp / "driver.json", tmp / "race.json", tmp / "keys.json"
        export_driver(
            checkpoint,
            driver,
            upstream,
            track=track,
            track_name=info.get("name") or track,
            laps=int(info.get("laps") or 2),
            source=checkpoint.parent.name or checkpoint.stem,
        )
        argv = race_probe_argv(
            build_race_probe(workspace),
            workspace.track_file(track),
            driver,
            race_out,
            trajectory,
            track=track,
            seconds=seconds,
        )
        done = subprocess.run(
            argv,
            cwd=workspace.client,
            env=workspace.env(),
            capture_output=True,
            text=True,
            errors="replace",
        )
        if done.returncode != 0 or not trajectory.is_file():
            raise FingeringError(f"race-probe failed:\n{(done.stdout + done.stderr)[-1500:]}")
        data = json.loads(trajectory.read_text("utf-8"))
    race = data.get("race") if isinstance(data, dict) else None
    if not isinstance(race, dict) or not rules.is_fingering(data):
        raise FingeringError("race-probe did not write a fingering file")
    if str(race.get("trackId", "")).lower() != track.lower():
        raise FingeringError(f"fingering names {race.get('trackId')!r}, not {track!r}")
    problems = rules.standard_problems(data)
    if problems:
        raise FingeringError("not a standard fingering file: " + "; ".join(problems))
    if race.get("state") != "finished" and not allow_unfinished:
        raise FingeringError(f"the deterministic race did not finish ({race.get('state')})")
    # The same provenance the panel's keys_export adds (extension fields; the AI 榜 ignores them).
    from kartsim_gym import __version__

    loaded_seconds = data.get("model", {}).get("trainingSeconds")
    data["model"] = {
        **(data.get("model") if isinstance(data.get("model"), dict) else {}),
        "checkpoint": checkpoint.name,
        "checkpointSha256": _sha256(checkpoint),
        "trainingSeconds": loaded_seconds or None,
        "exporter": f"kartsim-gym {__version__}",
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(rules.encode(data))
    return Export(out, data)


def check(path: Path, upstream: Upstream) -> tuple[int, str, dict[str, Any]]:
    """Run upstream ``fingering.py check``: (exit code, its text, the structured ``describe`` report)."""
    raw = Path(path).read_bytes()
    report = standard(upstream).describe(json.loads(raw.decode("utf-8-sig")), len(raw))
    done = subprocess.run(
        check_argv(upstream, path),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    return done.returncode, (done.stdout + done.stderr).strip(), report


def replay(path: Path, workspace: Workspace) -> dict[str, Any]:
    """Drive a fingering file in the simulator (trajectory-to-ksv.ts) and return its race.

    The file's own ``race.dualBoostAuto`` picks the dual-boost rule (false: the AI 榜's, only
    the file's taps arm it). ``timeMs`` is on the page's clock, like ``race.raceMs``. Raises
    :class:`FingeringError` when the file does not finish the race.
    """
    bundle = build_replay(workspace)
    data = json.loads(Path(path).read_text("utf-8-sig"))
    track = data["race"]["trackId"]
    look = workspace.client / "result_r01.ksv"
    with tempfile.TemporaryDirectory(prefix="kartsim-gym-replay-") as scratch:
        done = subprocess.run(
            [
                "node",
                bundle.name,
                str(Path(path).resolve()),
                str(look),
                workspace.track_file(track).name,
                str(Path(scratch) / "replay.ksv"),
            ],
            cwd=workspace.client,
            env=workspace.env(),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
    if done.returncode != 0:
        lines = (done.stderr or done.stdout).strip().splitlines()
        reason = next((ln for ln in lines if ln.startswith("Error:")), "\n".join(lines[-6:]))
        raise FingeringError(f"replay failed: {reason}")
    result = json.loads(done.stdout.strip().splitlines()[-1])
    events = sum(len(t.get("edges") or ()) for t in data["ticks"])
    tick_ms = data["timing"]["tickMs"]
    recorded = expected_ms(data)
    return {
        "time_ms": result["timeMs"],
        "race_s": (result["timeMs"] + tick_ms) / 1000,
        "recorded_ms": recorded,
        "consumed_events": result.get("consumedEdges"),
        "events": events,
        "dual_boost_auto": data["race"].get("dualBoostAuto"),
        "reproduced": result["timeMs"] == recorded and result.get("consumedEdges") == events,
    }


def expected_ms(data: Mapping[str, Any]) -> int:
    """The race time a file claims (page clock): ``race.raceMs``, or its last tick for a core file.

    Same rule as ``live-trajectory.ts`` ``parseTrajectory``: a file without ``race.raceMs``
    (the 精简 core version) ends on its last tick."""
    race = data.get("race") or {}
    if isinstance(race.get("raceMs"), int | float):
        return int(race["raceMs"])
    return (len(data["ticks"]) - 1) * int(data["timing"]["tickMs"])


# ---- an action sequence (kartsim-gym search / evaluate --actions) as fingering -----------------

SCRIPTED_POLICY = "kartsim-gym-scripted-policy.ts"
_PROBE_DIRS = ("bench", "live", "race")


def scripted_driver(payload: Mapping[str, Any], *, track_name: str, laps: int) -> dict[str, Any]:
    """The driver JSON race-probe reads, for a saved action sequence instead of a network."""
    config = EnvConfig(**payload["config"])
    return {
        "format": 1,
        "track": payload["track"],
        "name": track_name,
        "laps": int(laps),
        "seconds": payload.get("seconds") or 0.0,
        "source": "kartsim-gym actions",
        "repeat": int(config.repeat),
        "tickMs": TICK_MS,
        "obsDim": 82,
        **driver_fields(kart=config.kart, config=config),
        "actions": [int(a) for a in payload["actions"]],
    }


def build_scripted_probe(workspace: Workspace) -> Path:
    """race-probe bundled from a workspace copy of its sources, with ``live/live-policy.ts``
    replaced by kartsim-gym's scripted driver. Built outside the checkout; nothing else changes."""
    from importlib import resources

    upstream = workspace.upstream
    root = workspace.root / "webclone" / "local" / "kartsim-gym-scripted-probe"
    src, out = root / "src", root / "build"
    bundle = out / "race-probe.mjs"
    helper = resources.files("kartsim_gym").joinpath("_js", SCRIPTED_POLICY).read_bytes()
    sources = [p for d in _PROBE_DIRS for p in (upstream.webclone / d).rglob("*") if p.is_file()]
    changed = False
    for path in sources:
        target = src / path.relative_to(upstream.webclone)
        target.parent.mkdir(parents=True, exist_ok=True)
        changed |= _copy_if_changed(path, target)
    policy = src / "live" / "live-policy.ts"
    if policy.read_bytes() != helper:
        policy.write_bytes(helper)
        changed = True
    if changed or not bundle.is_file():
        log.info("bundling the scripted race-probe into %s", out)
        workspace.run(
            "node", str(src / "bench" / "build-race-probe.mjs"), str(workspace.client), str(out)
        )
    return bundle


def export_actions(
    actions: Path, out: Path, workspace: Workspace, *, seconds: float = MAX_SECONDS
) -> Export:
    """Drive a saved action sequence once in race-probe (AI 榜 rule) and write it as fingering.

    The race runs with 自动双喷 off and the environment's booster taps, like
    :func:`export`. Compare ``summary()["race_s"]`` with the actions file's ``seconds``: equal
    means the sequence survives the AI 榜 rule unchanged."""
    payload = json.loads(Path(actions).read_text("utf-8"))
    track = payload["track"]
    info = workspace.track_info(track)
    rules = standard(workspace.upstream)
    with tempfile.TemporaryDirectory(prefix="kartsim-gym-fingering-") as scratch:
        tmp = Path(scratch)
        driver, race_out, trajectory = tmp / "driver.json", tmp / "race.json", tmp / "keys.json"
        driver.write_text(
            json.dumps(
                scripted_driver(
                    payload,
                    track_name=info.get("name") or track,
                    laps=int(info.get("laps") or 2),
                )
            ),
            "utf-8",
        )
        argv = race_probe_argv(
            build_scripted_probe(workspace),
            workspace.track_file(track),
            driver,
            race_out,
            trajectory,
            track=track,
            seconds=seconds,
        )
        done = subprocess.run(
            argv,
            cwd=workspace.client,
            env=workspace.env(),
            capture_output=True,
            text=True,
            errors="replace",
        )
        if done.returncode != 0 or not trajectory.is_file():
            raise FingeringError(f"race-probe failed:\n{(done.stdout + done.stderr)[-1500:]}")
        data = json.loads(trajectory.read_text("utf-8"))
    problems = rules.standard_problems(data)
    if problems:
        raise FingeringError("not a standard fingering file: " + "; ".join(problems))
    from kartsim_gym import __version__

    data["model"] = {
        **(data.get("model") if isinstance(data.get("model"), dict) else {}),
        "actions": Path(actions).name,
        "actionsSha256": _sha256(Path(actions)),
        "exporter": f"kartsim-gym {__version__} (action sequence)",
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(rules.encode(data))
    return Export(out, data)
