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

# Separate practice starts from externally assisted in-race rescue (research only).
recovery *ARGS:
    uv run --extra torch python scripts/recovery.py {{ARGS}}

# Matched random vs hard-section PPO pilot (the reverse track becomes training data).
section-study *ARGS:
    uv run --extra torch python scripts/section_study.py {{ARGS}}

# Compare PPO and a short gate-bearing assist after the first wall contact.
recovery-assist *ARGS:
    uv run --extra torch python scripts/recovery_assist.py {{ARGS}}

# Strict site build, Markdown exports, search, links and clipboard targets (no deployment).
docs-build:
    uv run --locked --group docs python scripts/lesson_links.py
    uv run --locked --group docs zensical build --strict
    uv run --locked --group docs python scripts/check-docs-site.py

# Preview documentation locally. Set a different port if the default is in use.
docs-serve port="8000" host="127.0.0.1":
    uv run --locked --group docs zensical serve --dev-addr "{{host}}:{{port}}"

# Verify JS pose metadata against each KRL1 observation, without a camera renderer.
camera-sync *ARGS:
    uv run python scripts/camera_sync.py {{ARGS}}

# Compare a slow ray-guided baseline and PPO using paired practice starts.
clearance-probe *ARGS:
    uv run --extra torch python scripts/clearance_probe.py {{ARGS}}

# Collect privileged state and camera frames aligned before each teacher action.
collect-teacher *ARGS:
    uv run --extra torch python scripts/collect_teacher.py {{ARGS}}

# Distil aligned state and RGB observations; evaluate every checkpoint in closed loop.
distill *ARGS:
    uv run --extra torch python scripts/distill.py {{ARGS}}

# Matched camera data expansion: extra teacher demonstrations vs three DAgger rounds.
dagger-study *ARGS:
    uv run --extra torch python scripts/dagger_study.py {{ARGS}}

# Re-render existing, verified actions at 96x54 and require identical pre-action states.
paired-camera *ARGS:
    uv run python scripts/paired_camera.py {{ARGS}}

# Audit downloaded studies and compare the last round of each seed.
summarize-dagger *ARGS:
    uv run python scripts/summarize_dagger.py {{ARGS}}

# Trace autonomous rollouts and compare with counterfactual expert advice.
diagnose-student *ARGS:
    uv run --extra torch python scripts/diagnose_student.py {{ARGS}}

# Diagnostic only: bounded teacher takeover is not autonomous driving.
assisted-pilot *ARGS:
    uv run --extra torch python scripts/assisted_pilot.py {{ARGS}}

# Compare four-frame camera, signed-speed hybrid and finite-window GRU students.
vision-ablation *ARGS:
    uv run --extra torch python scripts/vision_ablation.py {{ARGS}}

# Secondary disturbance panel; never substitute it for the original paired endpoint.
steering-panel *ARGS:
    uv run --extra torch python scripts/steering_panel.py {{ARGS}}

# Measure matched student vs teacher continuations from selected states.
recovery-audit *ARGS:
    uv run --extra torch python scripts/recovery_audit.py {{ARGS}}

# Compare uniform and verified recovery sampling on one matched dataset.
verified-dagger *ARGS:
    uv run --extra torch python scripts/verified_dagger.py {{ARGS}}

# Compare camera and speed with or without past executed controls.
action-history *ARGS:
    uv run --extra torch python scripts/action_history.py {{ARGS}}

# Test across-chunk GRU memory against explicit hidden-state resets.
long-memory *ARGS:
    uv run --extra torch python scripts/long_memory.py {{ARGS}}

# Compare PPO practice starts and wall-speed costs at fixed budgets.
recovery-ppo *ARGS:
    uv run --extra torch python scripts/recovery_ppo.py {{ARGS}}

# Compare terminal stall cost with and without a one-time recovery bonus.
stall-penalty *ARGS:
    uv run --extra torch python scripts/stall_penalty.py {{ARGS}}

# Compare per-head specialist and mixed teacher targets.
multi-teacher *ARGS:
    uv run --extra torch python scripts/multi_teacher.py {{ARGS}}

# Check bonus activation offline after controlled braking, not a new training arm.
stall-exposure:
    uv run --extra torch python -m scripts.stall_exposure

# Regenerate reverse links from the published lessons to the cited experiments.
lesson-links:
    uv run python scripts/lesson_links.py --write

# Continue an image policy with alternating student and expert blocks.
dagger-followup *ARGS:
    uv run --extra torch python scripts/dagger_followup.py {{ARGS}}

# Match the effective steering interventions across multiple DAgger studies.
replica-panel *ARGS:
    uv run --extra torch python scripts/replica_panel.py {{ARGS}}

# Check memorisation with a camera-only nearest-neighbour control.
visual-retrieval *ARGS:
    uv run --extra torch python scripts/visual_retrieval.py {{ARGS}}
