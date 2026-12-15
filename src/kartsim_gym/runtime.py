"""Resolve a ready-to-run workspace for a track, preparing it on first use."""

from __future__ import annotations

import logging
import threading
from pathlib import Path

from kartsim_gym import _upstream
from kartsim_gym.build import Workspace
from kartsim_gym.settings import Settings

log = logging.getLogger(__name__)

_lock = threading.Lock()
_cache: dict[tuple[Path, Path | None], Workspace] = {}


def workspace(
    tracks: tuple[str, ...] = (),
    *,
    home: Path | None = None,
    kartsim_root: Path | None = None,
    auto_setup: bool = True,
    allow_node_download: bool = True,
) -> Workspace:
    """A :class:`Workspace` with ``tracks`` prepared (cloning, installing and downloading if allowed)."""
    settings = Settings()
    home = (home or settings.home).expanduser()
    root = kartsim_root or settings.kartsim_root
    with _lock:
        key = (home, root)
        ws = _cache.get(key)
        if ws is None:
            upstream = _upstream.locate(
                home, root, allow_clone=auto_setup, strict=settings.strict_upstream
            )
            ws = Workspace.for_upstream(upstream, home)
            ws.ensure_node(home, allow_download=allow_node_download and auto_setup)
            _cache[key] = ws
        missing = [t for t in tracks if not ws.is_ready(t)]
        if missing:
            if not auto_setup:
                raise RuntimeError(f"tracks {missing} are not prepared; run `kartsim-gym setup`")
            log.info("preparing %s (first use)", missing)
            ws.setup(tuple(missing), home, allow_node_download=allow_node_download, warm=False)
    return ws
