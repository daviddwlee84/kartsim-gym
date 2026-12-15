"""Where the KartSim sources come from, and which version this package was built against.

KartSim (https://github.com/kbl13350/KartSim) has no license, so this package never
vendors its code. It is a *runtime* dependency, found in this order:

1. ``KARTSIM_ROOT`` (or ``Settings.kartsim_root``): an existing checkout, for example
   the ``third_party/KartSim`` submodule of a superproject.
2. ``<home>/KartSim-<commit>``: a checkout made by an earlier :func:`locate` call.
3. A fresh sparse, shallow clone of :data:`KARTSIM_COMMIT` into (2). Git LFS objects
   (the 4.4 GB of game resources) are never downloaded by the clone; the few packs a
   track needs are fetched one by one by :mod:`kartsim_gym.assets`.
"""

from __future__ import annotations

import logging
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path

log = logging.getLogger(__name__)

KARTSIM_REPO = "https://github.com/kbl13350/KartSim.git"
KARTSIM_COMMIT = "6c631c8ca1c8ad5986823602b1b5da181052a9e4"
"""The upstream commit this release is tested against (KRL1 protocol, 82 observations, 96 actions)."""

# Only what headless training needs. ``mirror/__p3553`` holds the resource index (plain git,
# not LFS); the packs under ``mirror/p3553`` are LFS pointers and are left out.
SPARSE_PATHS = ("client", "kart-train", "kart-native", "mirror/__p3553")

_NO_LFS = {"GIT_LFS_SKIP_SMUDGE": "1"}


class UpstreamError(RuntimeError):
    """The KartSim checkout is missing, broken, or not the expected version."""


@dataclass(frozen=True)
class Upstream:
    """A located KartSim checkout."""

    root: Path
    commit: str | None
    """``git rev-parse HEAD``, or None when the checkout is not a git work tree."""

    @property
    def pinned(self) -> bool:
        return self.commit == KARTSIM_COMMIT

    @property
    def client(self) -> Path:
        return self.root / "client"

    @property
    def webclone(self) -> Path:
        return self.root / "kart-train" / "webclone"

    @property
    def bench(self) -> Path:
        return self.webclone / "bench"

    @property
    def rl(self) -> Path:
        return self.webclone / "rl"

    @property
    def native(self) -> Path:
        return self.root / "kart-native"

    @property
    def resource_index(self) -> Path:
        return self.root / "mirror" / "__p3553"

    @property
    def resource_manifest(self) -> Path:
        return self.webclone / "probe2" / "___p3553_resources.json"

    def check(self) -> None:
        """Raise :class:`UpstreamError` unless every path the build needs exists."""
        needed = [
            self.client / "package.json",
            self.bench / "env-server.ts",
            self.rl / "train.py",
            self.resource_index / "archive-index",
            self.resource_manifest,
        ]
        missing = [str(p.relative_to(self.root)) for p in needed if not p.exists()]
        if missing:
            raise UpstreamError(f"KartSim checkout at {self.root} is incomplete: missing {missing}")


def _git(*args: str, cwd: Path, env: dict[str, str] | None = None) -> str:
    result = subprocess.run(
        ["git", *args],
        cwd=cwd,
        capture_output=True,
        text=True,
        env={**os.environ, **_NO_LFS, **(env or {})},
    )
    if result.returncode != 0:
        raise UpstreamError(f"git {' '.join(args)} failed in {cwd}: {result.stderr.strip()}")
    return result.stdout.strip()


def head_commit(root: Path) -> str | None:
    try:
        return _git("rev-parse", "HEAD", cwd=root)
    except (UpstreamError, OSError):
        return None


def clone(target: Path, commit: str = KARTSIM_COMMIT, repo: str = KARTSIM_REPO) -> Path:
    """Sparse, shallow, LFS-free checkout of ``commit`` into ``target``."""
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".partial")
    if partial.exists():
        import shutil

        shutil.rmtree(partial)
    partial.mkdir()
    log.info("cloning %s @ %s (sparse, no LFS) into %s", repo, commit[:7], target)
    _git("init", "-q", cwd=partial)
    _git("remote", "add", "origin", repo, cwd=partial)
    _git("config", "lfs.fetchexclude", "*", cwd=partial)
    _git("sparse-checkout", "set", "--cone", *SPARSE_PATHS, cwd=partial)
    _git("fetch", "-q", "--depth", "1", "--filter=blob:none", "origin", commit, cwd=partial)
    _git("checkout", "-q", "FETCH_HEAD", cwd=partial)
    partial.rename(target)
    return target


def locate(
    home: Path,
    root: Path | None = None,
    *,
    allow_clone: bool = True,
    strict: bool = False,
) -> Upstream:
    """Find (or clone) the KartSim checkout. See the module docstring for the order."""
    env_root = os.environ.get("KARTSIM_ROOT")
    candidate = root or (Path(env_root) if env_root else None)
    if candidate is None:
        candidate = home / f"KartSim-{KARTSIM_COMMIT[:12]}"
        if not candidate.exists():
            if not allow_clone:
                raise UpstreamError(
                    f"no KartSim checkout at {candidate}; run `kartsim-gym setup` or set KARTSIM_ROOT"
                )
            clone(candidate)
    candidate = candidate.expanduser().resolve()
    if not candidate.is_dir():
        raise UpstreamError(f"KARTSIM_ROOT={candidate} is not a directory")
    upstream = Upstream(candidate, head_commit(candidate))
    upstream.check()
    if not upstream.pinned:
        message = (
            f"KartSim at {candidate} is at {upstream.commit or 'an unknown commit'}, "
            f"but kartsim-gym {KARTSIM_COMMIT[:7]} is the tested version"
        )
        if strict:
            raise UpstreamError(message)
        log.warning("%s; results may differ", message)
    return upstream
