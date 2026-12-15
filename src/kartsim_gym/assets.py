"""Download only the game resource packs a track needs, instead of KartSim's full 4.4 GB mirror.

Every pack is listed with its size and sha256 in KartSim's resource manifest
(``kart-train/webclone/probe2/___p3553_resources.json``); a download that does
not match is deleted. Packs come from the same public sources KartSim's own
``fetch_packs.py`` uses: kartweb.app and GitHub LFS (at the pinned commit).

Which packs a step needs is discovered rather than hard-coded: :func:`run_fetching`
runs a KartSim tool and, whenever it fails with ``ENOENT .../site/p3553/<pack>``,
fetches that pack and runs it again. :data:`COMMON_PACKS` only saves a few retries.

The packs are copyrighted game data. They are downloaded on the user's machine for
offline research and must not be redistributed.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import subprocess
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

log = logging.getLogger(__name__)

# What the headless physics needs for any track with the practice kart (measured at 6c631c8):
# the shared track container, and the data packs the practice kart's parameters live in.
COMMON_PACKS = (
    "track_common.rho",
    "DataPack1_00000.rho5",
    "DataPack1_00001.rho5",
    "DataPack2_00004.rho5",
    "DataPack4_00000.rho5",
)

_MISSING = re.compile(r"site[\\/]+p3553[\\/]+([^'\"\s]+)")
_UA = "kartsim-gym (+https://github.com/daviddwlee84/kartsim-gym)"


class AssetError(RuntimeError):
    pass


@dataclass(frozen=True)
class Pack:
    name: str
    size: int
    sha256: str


def sources(commit: str) -> list[str]:
    """kartweb.app (the web game's own CDN) first; GitHub LFS, which bills KartSim's bandwidth quota, second."""
    return [
        "https://kartweb.app/p3553/",
        f"https://media.githubusercontent.com/media/kbl13350/KartSim/{commit}/mirror/p3553/",
    ]


def load_manifest(path: Path) -> dict[str, Pack]:
    files = json.loads(path.read_text("utf-8"))["files"]
    return {f["name"]: Pack(f["name"], int(f["size"]), f["sha256"].lower()) for f in files}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def missing_pack(output: str) -> str | None:
    """The pack named by a KartSim tool's ENOENT error, if any."""
    match = _MISSING.search(output)
    return match.group(1) if match else None


class PackStore:
    """The ``p3553`` pack directory of a workspace, filled on demand."""

    def __init__(self, directory: Path, manifest: dict[str, Pack], commit: str):
        self.directory = directory
        self.manifest = manifest
        self.urls = sources(commit)

    def path(self, name: str) -> Path:
        return self.directory / name

    def present(self, name: str) -> bool:
        pack, path = self.manifest.get(name), self.path(name)
        return pack is not None and path.is_file() and path.stat().st_size == pack.size

    def fetch(self, name: str) -> Path:
        pack = self.manifest.get(name)
        if pack is None:
            raise AssetError(f"{name} is not in the KartSim resource manifest")
        target = self.path(name)
        if self.present(name):
            return target
        target.parent.mkdir(parents=True, exist_ok=True)
        errors = []
        for base in self.urls:
            for attempt in range(3):
                try:
                    self._download(base + name, target, pack)
                    log.info("fetched %s (%.1f MB) from %s", name, pack.size / 1e6, base)
                    return target
                except (OSError, urllib.error.URLError, AssetError) as error:
                    errors.append(f"{base}: {error}")
                    time.sleep(min(2**attempt, 8))
        raise AssetError(f"could not download {name}: {errors[-3:]}")

    def fetch_all(self, names: Sequence[str]) -> list[Path]:
        return [self.fetch(name) for name in names]

    @staticmethod
    def _download(url: str, target: Path, pack: Pack) -> None:
        partial = target.with_name(target.name + ".part")
        request = urllib.request.Request(url, headers={"User-Agent": _UA})
        with urllib.request.urlopen(request, timeout=120) as response, partial.open("wb") as out:
            while chunk := response.read(1 << 20):
                out.write(chunk)
        if partial.stat().st_size != pack.size:
            size = partial.stat().st_size
            partial.unlink()
            raise AssetError(f"size {size} != {pack.size}")
        if sha256_file(partial) != pack.sha256:
            partial.unlink()
            raise AssetError("sha256 mismatch")
        partial.replace(target)

    def downloaded_bytes(self) -> int:
        return sum(p.stat().st_size for p in self.directory.glob("*") if p.is_file())


def run_fetching(
    command: Sequence[str],
    store: PackStore,
    *,
    cwd: Path,
    env: dict[str, str],
    check: Callable[[subprocess.CompletedProcess[str]], str | None] | None = None,
    attempts: int = 40,
) -> subprocess.CompletedProcess[str]:
    """Run ``command``; fetch each pack it reports missing and rerun, until it stops asking.

    ``check`` may inspect a finished run and name one more missing pack (for tools that
    report per-item errors in their output file instead of failing).
    """
    for _ in range(attempts):
        result = subprocess.run(
            list(command), cwd=cwd, env=env, capture_output=True, text=True, errors="replace"
        )
        output = result.stdout + result.stderr
        name = missing_pack(output) if result.returncode != 0 else None
        if name is None and check is not None:
            name = check(result)
        if name is None:
            return result
        if store.present(name):
            raise AssetError(
                f"{name} is present but {command[1:2]} still cannot read it:\n{output}"
            )
        store.fetch(name)
    raise AssetError(f"{' '.join(command)} kept asking for packs after {attempts} downloads")
