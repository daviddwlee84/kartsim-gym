# kartsim-gym - the canonical command surface.
#
# `just --list` is the discovery entry point for humans AND agents. If an
# operation matters, it belongs here: nobody should have to reverse-engineer a
# command out of CI config.
#
# No `just` on the machine? Every recipe below is a plain `uv run ...` line you
# can paste. See AGENTS.md for the taskipy alternative.

set shell := ["bash", "-euo", "pipefail", "-c"]

default:
    @just --list

# Create/refresh .venv exactly as uv.lock describes. Safe to re-run.
setup:
    uv sync

# Everything CI runs, ordered to fail fastest. Run before every commit.
check: fmt-check lint-check types test docs-check

fmt:
    uv run ruff format .

fmt-check:
    uv run ruff format --check .

lint:
    uv run ruff check --fix .

lint-check:
    uv run ruff check .

types:
    uv run ty check src

test *ARGS:
    uv run pytest {{ARGS}}

cov:
    uv run pytest --cov --cov-report=term-missing --cov-fail-under=80

# Assert uv.lock matches pyproject.toml without changing either.
lock-check:
    uv lock --check

# Rewrite the CLI reference block in AGENTS.md and .agents/skills/ from --help.
# Run after every change to a command, a flag, or a command docstring.
docs-sync:
    uv run python scripts/sync_agent_docs.py

# Fail if the committed CLI reference is stale. This is the gate that keeps the
# agent-facing docs honest as the package evolves.
docs-check:
    uv run python scripts/sync_agent_docs.py --check

# Write a shell completion script. tyro ships this; no shtab wiring needed.
#   just completion zsh  ~/.zfunc/_kartsim-gym
#   just completion bash "${XDG_DATA_HOME:-$HOME/.local/share}/bash-completion/completions/kartsim-gym"
completion SHELL OUT:
    uv run kartsim-gym --tyro-write-completion {{SHELL}} {{OUT}}

build:
    uv build

# Requires PyPI Trusted Publishing (OIDC) configured for this repo. Do not put
# a PyPI API token in Actions secrets.
publish: build
    uv publish
