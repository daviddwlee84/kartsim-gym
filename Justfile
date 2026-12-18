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

# Render a race locally. Add --techniques for technique names.
render *ARGS:
    uv run --extra render kartsim-gym render {{ARGS}}

# Include the optional policy loaders when drawing a checkpoint.
render-policy *ARGS:
    uv run --extra all kartsim-gym render {{ARGS}}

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

# Build the C++ engine (KartSim's build.sh, into the workspace) and prove it answers like JS,
# byte for byte. CHECKPOINT (a best.pt or hf://...) also races that policy on both engines.
parity CHECKPOINT="":
    uv run kartsim-gym setup --native
    KARTSIM_GYM_REQUIRE_NATIVE=1 KARTSIM_GYM_PARITY_CHECKPOINT="{{CHECKPOINT}}" \
        uv run pytest -m kartsim tests/test_native_parity.py -v -rs

# Gates: setup, doctor, KRL1 header, upstream parity, smoke, short bench. --dry-run prints
# the plan; --kartsim-root PATH uses a checkout already at SHA. README: "Moving the KartSim pin".
# Move the KartSim pin to SHA and run the regression gates. Never commits.
update-upstream SHA *ARGS:
    uv run python scripts/update_upstream.py {{SHA}} {{ARGS}}

build:
    uv build

# Requires PyPI Trusted Publishing (OIDC) configured for this repo. Do not put
# a PyPI API token in Actions secrets.
publish: build
    uv publish

# --- Google Colab (official CLI: https://pypi.org/project/google-colab-cli/) ---

# Install the Colab CLI, then sign in once with `colab usage`.
colab-install:
    uv tool install google-colab-cli
    @echo "now sign in: colab usage"

# Installs kartsim-gym at the pushed HEAD, short training budgets; extra flags pass
# through (--keep, --gpu T4). No OS keyring (SSH, sandbox)? add --no-keyring, which
# reads ~/.config/colab-cli/token.json. Results: runs/colab-<time>/summary.json.
# Run notebooks/colab/quickstart.ipynb cell by cell on a fresh Colab CPU runtime.
colab-test *ARGS:
    @git fetch -q origin && git branch -r --contains HEAD | grep -q . || { echo "HEAD is not pushed: Colab installs kartsim-gym from GitHub" >&2; exit 1; }
    uv run --script scripts/colab_notebook.py --ref "$(git rev-parse HEAD)" \
        --param MINUTES=5 --param FINETUNE_MINUTES=3 --param SB3_MINUTES=3 \
        --fetch runs/ppo-colab/progress.csv --fetch runs/ppo-colab/summary.json \
        --fetch pretrained.ksv --fetch pretrained-actions.json --fetch pretrained-fingering.json --fetch pretrained.mp4 {{ARGS}}

# Colab sessions still running (they bill compute units while idle).
colab-sessions:
    colab sessions

# Paired single-track vs four-track fine-tuning. Requires the native engine.
compare-tracks *ARGS:
    uv run --extra torch python scripts/compare_tracks.py {{ARGS}}

# Save post-decision telemetry for deterministic starts on prepared tracks.
diagnose *ARGS:
    uv run --extra torch --extra render python scripts/diagnose.py {{ARGS}}
