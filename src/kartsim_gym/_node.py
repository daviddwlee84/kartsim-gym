"""Find a Node.js >= 22 (KartSim's requirement), or download one into the cache on Linux/macOS.

Colab images ship an older Node, and asking users to fiddle with apt is the
main way a notebook breaks, so ``ensure_node`` can fetch the official binary
tarball from nodejs.org into ``<home>/node`` and put it on ``PATH`` for the
subprocesses this package starts.
"""

from __future__ import annotations

import json
import logging
import os
import platform
import shutil
import subprocess
import tarfile
import tempfile
import urllib.request
from pathlib import Path

log = logging.getLogger(__name__)

MIN_MAJOR = 22
_INDEX = "https://nodejs.org/dist/index.json"


class NodeError(RuntimeError):
    pass


def node_major(node: str | os.PathLike[str]) -> int | None:
    try:
        out = subprocess.run([str(node), "--version"], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return None
    text = out.stdout.strip().lstrip("v")
    try:
        return int(text.split(".")[0])
    except ValueError:
        return None


def _platform_tag() -> str:
    system = {"Linux": "linux", "Darwin": "darwin"}.get(platform.system())
    machine = {"x86_64": "x64", "AMD64": "x64", "arm64": "arm64", "aarch64": "arm64"}.get(
        platform.machine()
    )
    if not system or not machine:
        raise NodeError(
            f"no automatic Node.js download for {platform.system()} {platform.machine()}; "
            f"install Node.js >= {MIN_MAJOR} yourself"
        )
    return f"{system}-{machine}"


def _latest(major: int) -> str:
    with urllib.request.urlopen(_INDEX, timeout=60) as response:
        releases = json.load(response)
    for release in releases:  # newest first
        if release["version"].startswith(f"v{major}."):
            return release["version"]
    raise NodeError(f"nodejs.org lists no v{major} release")


def download(home: Path, major: int = MIN_MAJOR) -> Path:
    """Download the latest Node.js ``major`` release into ``<home>/node``; return its bin dir."""
    version, tag = _latest(major), _platform_tag()
    target = home / "node" / f"node-{version}-{tag}"
    bin_dir = target / "bin"
    if (bin_dir / "node").exists():
        return bin_dir
    url = f"https://nodejs.org/dist/{version}/node-{version}-{tag}.tar.gz"
    log.info("downloading Node.js %s from %s", version, url)
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        archive = Path(tmp) / "node.tar.gz"
        with urllib.request.urlopen(url, timeout=300) as response, archive.open("wb") as out:
            shutil.copyfileobj(response, out)
        with tarfile.open(archive) as tar:
            tar.extractall(tmp, filter="data")
        (Path(tmp) / target.name).rename(target)
    return bin_dir


def ensure_node(home: Path, *, allow_download: bool = True) -> Path:
    """Return the directory holding a suitable ``node`` and ``npm``."""
    cached = sorted((home / "node").glob(f"node-v{MIN_MAJOR}*/bin"))
    for candidate in [*(Path(p) for p in [shutil.which("node")] if p), *cached]:
        candidate = candidate if candidate.is_dir() else candidate.parent
        major = node_major(candidate / "node")
        if major is not None and major >= MIN_MAJOR:
            return candidate
    if not allow_download:
        raise NodeError(f"Node.js >= {MIN_MAJOR} not found on PATH; install it or allow download")
    return download(home)


def env_with_node(bin_dir: Path, base: dict[str, str] | None = None) -> dict[str, str]:
    env = dict(os.environ if base is None else base)
    env["PATH"] = f"{bin_dir}{os.pathsep}{env.get('PATH', '')}"
    return env
