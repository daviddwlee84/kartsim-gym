"""Turn a KartSim checkout into a workspace that can run the headless env server.

This mirrors what KartSim's own ``setup_env.py`` and ``train.prepare()`` do, with
two differences: nothing is written into the KartSim checkout (so a pinned
submodule stays clean), and only the resource packs a track needs are fetched.

Workspace layout (the same relative paths KartSim's tools expect)::

    <workspace>/webclone/KartSim-src/client/   build copy of KartSim/client + patches,
                                               node_modules, bundled *.mjs, <track>-track.1s
    <workspace>/webclone/site/__p3553/         resource index (archive-index, resources)
    <workspace>/webclone/site/p3553/           resource packs (fetched on demand)
    <workspace>/kart-native/                   build copy of KartSim/kart-native; build/ holds
                                               kart-native-env (``setup --native``)
"""

from __future__ import annotations

import ast
import contextlib
import importlib.util
import io
import json
import logging
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType

from kartsim_gym import _node, assets
from kartsim_gym._upstream import KARTSIM_COMMIT, Upstream

log = logging.getLogger(__name__)

# Bundled entry points: the env server and the tools that prepare a track.
ENTRIES = ("env-server", "rho-extract", "track-info", "kart-profiles")
# Files KartSim's setup places next to the client sources (setup_env.PLACED).
PLACED = {
    "esbuild-bench.mjs": ("bench", "esbuild-bench.mjs"),
    "practiceV1-param.xml": ("evidence", "practiceV1-param.xml"),
    "result_r01.ksv": ("evidence", "result_r01.ksv"),
}
PRACTICE_KART = 0
# A KART_NATIVE_DIR set by the user wins over the workspace's copy of kart-native.
_USER_NATIVE_DIR = os.environ.get("KART_NATIVE_DIR")


class BuildError(RuntimeError):
    pass


def _load_module(path: Path, name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise BuildError(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def bench_sources(upstream: Upstream) -> list[str]:
    """``train.SOURCES``: the bench files train.prepare() copies next to the client.

    Read with ``ast`` so the list follows upstream without importing train.py (which needs torch).
    """
    tree = ast.parse((upstream.rl / "train.py").read_text("utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "SOURCES" for t in node.targets
        ):
            return list(ast.literal_eval(node.value))
    raise BuildError("train.py no longer defines SOURCES; kartsim-gym needs an update")


def _copy_if_changed(src: Path, dst: Path) -> bool:
    if dst.is_file() and dst.read_bytes() == src.read_bytes():
        return False
    shutil.copyfile(src, dst)
    return True


@dataclass
class Workspace:
    """A build workspace for one KartSim checkout."""

    upstream: Upstream
    root: Path
    node_bin: Path | None = None
    _store: assets.PackStore | None = field(default=None, repr=False)

    @classmethod
    def for_upstream(cls, upstream: Upstream, home: Path) -> Workspace:
        tag = (upstream.commit or "local")[:12]
        return cls(upstream, home / f"work-{tag}")

    # ---- paths --------------------------------------------------------------------------
    @property
    def src(self) -> Path:
        return self.root / "webclone" / "KartSim-src"

    @property
    def client(self) -> Path:
        return self.src / "client"

    @property
    def site(self) -> Path:
        return self.root / "webclone" / "site"

    @property
    def store(self) -> assets.PackStore:
        if self._store is None:
            manifest = assets.load_manifest(self.upstream.resource_manifest)
            self._store = assets.PackStore(
                self.site / "p3553", manifest, self.upstream.commit or KARTSIM_COMMIT
            )
        return self._store

    @property
    def native_dir(self) -> Path:
        return Path(_USER_NATIVE_DIR) if _USER_NATIVE_DIR else self.root / "kart-native"

    @property
    def native_binary(self) -> Path:
        return (
            self.native_dir
            / "build"
            / ("kart-native-env.exe" if os.name == "nt" else "kart-native-env")
        )

    def env(self) -> dict[str, str]:
        if self.node_bin is None:
            raise BuildError("call Workspace.ensure_node() first")
        env = _node.env_with_node(self.node_bin)
        env["KART_RESOURCE_ROOT"] = str(self.root)
        return env

    def track_file(self, track: str) -> Path:
        return self.client / f"{track}-track.1s"

    def track_info_file(self, track: str) -> Path:
        return self.client / f"{track}-track.json"

    def track_info(self, track: str) -> dict:
        return json.loads(self.track_info_file(track).read_text("utf-8"))

    def is_ready(self, track: str) -> bool:
        return (
            (self.client / "env-server.mjs").is_file()
            and (self.client / "kart-profiles.json").is_file()
            and self.track_file(track).is_file()
            and self.track_info_file(track).is_file()
        )

    # ---- steps --------------------------------------------------------------------------
    def ensure_node(self, home: Path, *, allow_download: bool = True) -> Path:
        self.node_bin = _node.ensure_node(home, allow_download=allow_download)
        return self.node_bin

    def run(self, *command: str, cwd: Path | None = None) -> str:
        result = subprocess.run(
            list(command),
            cwd=cwd or self.client,
            env=self.env(),
            capture_output=True,
            text=True,
            errors="replace",
        )
        if result.returncode != 0:
            raise BuildError(f"{' '.join(command)} failed:\n{result.stdout}\n{result.stderr}")
        return result.stdout

    def sync_client(self) -> None:
        """Build copy of KartSim/client with KartSim's own patches (webclone/upstream/*.patch)."""
        upstream_src = _load_module(
            self.upstream.webclone / "upstream_src.py", "_kartsim_upstream_src"
        )
        self.src.mkdir(parents=True, exist_ok=True)
        if not upstream_src.present(self.src, self.upstream.client):
            _, written, removed = upstream_src.sync(self.upstream.client, self.src)
            log.info("client copy refreshed: %d files written, %d removed", written, removed)
        for patch in sorted((self.upstream.webclone / "upstream").glob("*.patch")):
            state = upstream_src.apply_patch(self.src, patch.read_text("utf-8"))
            if state not in ("applied", "done"):
                raise BuildError(f"KartSim patch {patch.name} does not apply ({state})")

    def npm_install(self) -> None:
        if (self.client / "node_modules" / "esbuild" / "package.json").exists():
            return
        log.info("installing the client's npm packages")
        npm = str(self.node_bin / "npm") if self.node_bin else "npm"
        self.run(npm, "ci", "--no-audit", "--no-fund")

    def place_files(self) -> None:
        for name, (folder, file) in PLACED.items():
            _copy_if_changed(self.upstream.webclone / folder / file, self.client / name)
        index = self.site / "__p3553"
        index.mkdir(parents=True, exist_ok=True)
        for name in ("archive-index", "resources"):
            _copy_if_changed(self.upstream.resource_index / name, index / name)
        (self.site / "p3553").mkdir(parents=True, exist_ok=True)

    def bundle(self) -> None:
        """Copy the bench sources next to the client and bundle the entry points (train.prepare)."""
        names = [*bench_sources(self.upstream), "kart-profiles.ts"]
        for name in names:
            _copy_if_changed(self.upstream.bench / name, self.client / name)
        _copy_if_changed(
            self.upstream.webclone / "race" / "race-format.mjs", self.client / "race-format.mjs"
        )
        newest = max((self.client / n).stat().st_mtime for n in [*names, "race-format.mjs"])
        for entry in ENTRIES:
            out = self.client / f"{entry}.mjs"
            if not out.exists() or out.stat().st_mtime < newest:
                self.run("node", "esbuild-bench.mjs", f"{entry}.ts", f"{entry}.mjs")

    def kart_profiles(self, karts: tuple[int, ...] = (PRACTICE_KART,)) -> None:
        """``kart-profiles.json``; only the packs the requested karts need are fetched."""
        output = self.client / "kart-profiles.json"

        def missing(_: subprocess.CompletedProcess[str] | None = None) -> str | None:
            if not output.is_file():
                return None
            errors = json.loads(output.read_text("utf-8")).get("errors", {})
            for kart in karts:
                name = assets.missing_pack(errors.get(str(kart), ""))
                if name:
                    return name
            return None

        if output.is_file() and missing() is None:
            profiles = json.loads(output.read_text("utf-8")).get("profiles", {})
            if all(str(k) in profiles for k in karts):
                return
        log.info("reading kart profiles from the game resources (karts %s)", karts)
        assets.run_fetching(
            ["node", "kart-profiles.mjs"],
            self.store,
            cwd=self.client,
            env=self.env(),
            check=missing,
        )
        profiles = json.loads(output.read_text("utf-8")).get("profiles", {})
        absent = [k for k in karts if str(k) not in profiles]
        if absent:
            errors = json.loads(output.read_text("utf-8")).get("errors", {})
            raise BuildError(
                f"kart profiles unavailable for {absent}: {[errors.get(str(k)) for k in absent]}"
            )

    def prepare_track(self, track: str) -> Path:
        """``<track>-track.json`` (name, laps, trainable) and ``<track>-track.1s``."""
        if "-vw-" in track:
            raise BuildError("virtual-wall maps are not supported yet; use the base track id")
        info = self.track_info_file(track)
        if not info.is_file():
            result = assets.run_fetching(
                ["node", "track-info.mjs", track, info.name],
                self.store,
                cwd=self.client,
                env=self.env(),
            )
            if result.returncode != 0 or not info.is_file():
                info.unlink(missing_ok=True)
                raise BuildError(f"{track} cannot be trained on as it is:\n{result.stdout}")
        if not self.track_file(track).is_file():
            result = assets.run_fetching(
                ["node", "rho-extract.mjs", track, "track.1s", self.track_file(track).name],
                self.store,
                cwd=self.client,
                env=self.env(),
            )
            if result.returncode != 0:
                raise BuildError(f"could not extract {track}:\n{result.stdout}{result.stderr}")
        return self.track_file(track)

    def warm(self, track: str) -> str:
        """Run the env server's own self-test once, fetching anything it still needs."""
        result = assets.run_fetching(
            [
                "node",
                "env-server.mjs",
                self.track_file(track).name,
                "practiceV1-param.xml",
                "4",
                "1",
                "bench",
                "2",
                "1000",
            ],
            self.store,
            cwd=self.client,
            env=self.env(),
        )
        if result.returncode != 0:
            raise BuildError(
                f"env server self-test failed on {track}:\n{result.stdout}{result.stderr}"
            )
        return result.stdout

    def setup(
        self,
        tracks: tuple[str, ...],
        home: Path,
        *,
        karts: tuple[int, ...] = (PRACTICE_KART,),
        allow_node_download: bool = True,
        warm: bool = True,
    ) -> None:
        """Every step, skipping the ones already done."""
        self.ensure_node(home, allow_download=allow_node_download)
        self.sync_client()
        self.npm_install()
        self.place_files()
        self.store.fetch_all(assets.COMMON_PACKS)
        self.bundle()
        self.kart_profiles(karts)
        for track in tracks:
            prefetch = f"track_{track}.rho"
            if prefetch in self.store.manifest:
                self.store.fetch(prefetch)
            self.prepare_track(track)
            if warm:
                self.warm(track)

    # ---- native engine ------------------------------------------------------------------
    def sync_native(self) -> Path:
        """Copy KartSim/kart-native into the workspace so its build/ never lands in the checkout."""
        if _USER_NATIVE_DIR:
            return self.native_dir
        source = self.upstream.native
        if not (source / "src" / "server.cpp").is_file():
            raise BuildError(f"{source} has no C++ engine sources (src/server.cpp)")
        for path in sorted(source.rglob("*")):
            relative = path.relative_to(source)
            if relative.parts[0] == "build" or not path.is_file():
                continue
            target = self.native_dir / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            _copy_if_changed(path, target)
        return self.native_dir

    def native_engine(self) -> ModuleType:
        """KartSim's ``rl/native_engine.py``, pointed at the workspace's copy of kart-native."""
        os.environ["KART_NATIVE_DIR"] = str(self.sync_native())
        os.environ["PATH"] = self.env()["PATH"]  # native_engine runs node and sh from os.environ
        module = _load_module(self.upstream.rl / "native_engine.py", "_kartsim_native_engine")
        module._told.clear()
        return module

    def build_native(self, *, check: bool = True) -> tuple[Path, str]:
        """Compile kart-native-env and bundle the scene dumper the way KartSim's trainer does.

        ``check`` builds with ``build.sh check`` instead, which also runs KartSim's test of the
        C++ ``Math.*`` against this machine's Node.js, bit for bit (V8 fuses multiply-adds on
        arm64 and not on x86-64). Returns the program and the math check's report.
        """
        module = self.native_engine()
        report = ""
        if check:
            report = self.run("sh", str(self.native_dir / "build.sh"), "check", cwd=self.native_dir)
        told = io.StringIO()
        with contextlib.redirect_stdout(told):
            program = module.binary(build=True)
            dumper = module.dumper(self.client) if program else None
            stale = module.changed_sources(self.client)
        if program is None or dumper is None:
            raise BuildError(f"cannot build the native engine: {told.getvalue().strip() or '?'}")
        if stale:
            raise BuildError(f"the C++ port is older than these JS sources: {stale}")
        return Path(program), report.strip()
