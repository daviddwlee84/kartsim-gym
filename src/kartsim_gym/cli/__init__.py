"""CLI entry point: ``kartsim-gym <command>``.

Exit codes:
    0  success
    1  unexpected runtime error
    2  usage error (emitted by tyro/argparse)
    4  validation error (a check failed, a replay did not reproduce)

Shell completion is built into tyro:
    kartsim-gym --tyro-write-completion zsh ~/.zfunc/_kartsim-gym
"""

from __future__ import annotations

import tyro

from kartsim_gym._log import configure
from kartsim_gym.cli.commands import (
    Bench,
    Benchmark,
    CheckFingering,
    Doctor,
    Evaluate,
    ExportFingering,
    HubPush,
    Info,
    Render,
    Replay,
    Search,
    Setup,
    Smoke,
    TrainPpo,
    TrainSb3,
)
from kartsim_gym.settings import Settings

Command = (
    Setup
    | Doctor
    | Smoke
    | Bench
    | TrainPpo
    | TrainSb3
    | Evaluate
    | Benchmark
    | Replay
    | Search
    | ExportFingering
    | CheckFingering
    | Render
    | HubPush
    | Info
)

__all__ = ["Command", "main"]


def main(argv: list[str] | None = None) -> int:
    """Parse ``argv`` and run the selected subcommand. Returns an exit code."""
    settings = Settings()
    configure(level=settings.log_level, json=settings.log_json)
    command = tyro.cli(Command, args=argv, prog="kartsim-gym")  # type: ignore[call-overload]
    return command.run()
