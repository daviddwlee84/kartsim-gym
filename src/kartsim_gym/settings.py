"""Resolved configuration: defaults < .env file < environment variables.

Every field here is printable by ``kartsim-gym info``, so a user can diff what
the program actually sees against what they edited.
"""

from __future__ import annotations

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


def _default_home() -> Path:
    return Path.home() / ".cache" / "kartsim-gym"


class Settings(BaseSettings):
    """Application settings. Keys are prefixed ``KARTSIM_GYM_`` unless noted."""

    model_config = SettingsConfigDict(
        env_prefix="KARTSIM_GYM_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )

    home: Path = Field(default_factory=_default_home)
    """Cache root: the KartSim checkout, the build workspace, resources and Node.js live here."""

    kartsim_root: Path | None = Field(default=None, validation_alias="KARTSIM_ROOT")
    """An existing KartSim checkout to use instead of cloning one (env var ``KARTSIM_ROOT``)."""

    strict_upstream: bool = False
    """Refuse to run when the KartSim checkout is not at the pinned commit."""

    log_level: str = "INFO"
    log_json: bool = False
