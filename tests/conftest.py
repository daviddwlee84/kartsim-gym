"""Shared fixtures. Tests marked ``kartsim`` need a prepared workspace (``kartsim-gym setup``)."""

from __future__ import annotations

import pytest

from kartsim_gym import _upstream
from kartsim_gym.build import Workspace
from kartsim_gym.settings import Settings

TRACK = "village_R01"


def _workspace() -> Workspace | None:
    settings = Settings()
    try:
        upstream = _upstream.locate(settings.home, settings.kartsim_root, allow_clone=False)
    except _upstream.UpstreamError:
        return None
    ws = Workspace.for_upstream(upstream, settings.home)
    if not ws.is_ready(TRACK):
        return None
    ws.ensure_node(settings.home, allow_download=False)
    return ws


@pytest.fixture(scope="session")
def workspace() -> Workspace:
    ws = _workspace()
    if ws is None:
        pytest.skip("no prepared KartSim workspace; run `kartsim-gym setup` (or set KARTSIM_ROOT)")
    return ws
