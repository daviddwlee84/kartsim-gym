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

# Preserve ordinary progress bands when sampling teacher handoff examples.
progress-matched-suffix *ARGS:
    uv run --extra torch python scripts/progress_matched_suffix.py {{ARGS}}

# Compare four-decision history with duplicate inputs and the R28 baseline.
short-road-history *ARGS:
    uv run --extra torch python scripts/short_road_history.py {{ARGS}}

# Isolate the first divergent peer-order command on live post-impact states.
peer-first-action *ARGS:
    uv run --extra torch python scripts/peer_first_action.py {{ARGS}}

# Drive the focal kart with reversed peer rows after matched impacts.
peer-order-driving *ARGS:
    uv run --extra torch python scripts/peer_order_driving.py {{ARGS}}

# Reverse the visible peer rows throughout each matched post-impact window.
peer-order-window *ARGS:
    uv run --extra torch python scripts/peer_order_window.py {{ARGS}}

# Adapt road weights without changing the R28 training draws.
adaptive-road-loss *ARGS:
    uv run --extra torch python scripts/adaptive_road_loss.py {{ARGS}}

# Audit post-impact action sensitivity to peer row order.
peer-order-audit *ARGS:
    uv run --extra torch python scripts/peer_order_audit.py {{ARGS}}

# Adjust R58 warning odds using training prevalence, not evaluation outcomes.
wall-prior-control *ARGS:
    uv run --extra torch python scripts/wall_prior_control.py {{ARGS}}

# Trigger short teacher assistance from an online wall-risk score.
live-wall-trigger *ARGS:
    uv run --extra torch python scripts/live_wall_trigger.py {{ARGS}}

# Compare bounded teacher interventions before the first recorded wall flag.
pre-wall-handoffs *ARGS:
    uv run --extra torch python scripts/pre_wall_handoffs.py {{ARGS}}

# Contrast a single teacher action with sustained takeover on the same prefix.
teacher-action-forks *ARGS:
    uv run --extra torch python scripts/teacher_action_forks.py {{ARGS}}

# Label verified student-visited source states without a teacher takeover.
student-state-labels *ARGS:
    uv run --extra torch python scripts/student_state_labels.py {{ARGS}}

# Compare ordinary rehearsal with teacher labels from each student's own visits.
student-state-rehearsal *ARGS:
    uv run --extra torch python scripts/student_state_rehearsal.py {{ARGS}}

# Train paired students on ordinary and post-release examples.
recovery-rehearsal *ARGS:
    uv run --extra torch python scripts/recovery_rehearsal.py {{ARGS}}

# Admit only verified post-hold teacher responses on training roads.
held-teachers *ARGS:
    uv run --extra torch python scripts/held_teachers.py {{ARGS}}

# Reflect half the source demonstrations in matched training.
mirror-imitation *ARGS:
    uv run --extra torch python scripts/mirror_imitation.py {{ARGS}}

# Extend matched team PPO through both starting grids without resetting Adam.
balanced-rank-exposure *ARGS:
    uv run --extra torch python scripts/balanced_rank_exposure.py {{ARGS}}

# Evaluate the frozen short rank-reward pilot against two other opponents.
team-reward-transfer *ARGS:
    uv run --extra torch python scripts/team_reward_transfer.py {{ARGS}}

# Compare team progress with and without rank credit against the Home Expert.
team-reward-pilot *ARGS:
    uv run --extra torch python scripts/team_reward_pilot.py {{ARGS}}

# Remove only the explicit teammate route gap in shared-gauge races.
team-gap-control *ARGS:
    uv run --extra torch python scripts/team_gap_control.py {{ARGS}}

# Compare the unanchored R40 students on the same R29 panel.
adapt-transfer *ARGS:
    uv run --extra torch python scripts/adapt_transfer.py {{ARGS}}

# Evaluate the frozen anchored students on the R29 development panel.
anchor-transfer *ARGS:
    uv run --extra torch python scripts/anchor_transfer.py {{ARGS}}

# Anchor the student on other training roads during target adaptation.
retention-anchor *ARGS:
    uv run --extra torch python scripts/retention_anchor.py {{ARGS}}

# Compare lead retention from matched approaches by a closing rival.
lead-defence *ARGS:
    uv run --extra torch python scripts/lead_defence.py {{ARGS}}

# Prepare a private evidence worksheet without granting review approval.
exposure-worksheet *ARGS:
    uv run --extra torch python scripts/exposure_worksheet.py {{ARGS}}

# Assemble a non-certifying inventory from historical development records.
exposure-inventory *ARGS:
    uv run --extra torch python scripts/exposure_inventory.py {{ARGS}}

# Train a residual policy after contact and test on separate traffic orders.
contact-rehearsal *ARGS:
    uv run --extra torch python scripts/contact_rehearsal.py {{ARGS}}

# Mask the focal driver's peer features only after a live impact.
contact-peer-control *ARGS:
    uv run --extra torch python scripts/contact_peer_control.py {{ARGS}}

# Record two new lineups and repeat the live contact comparison.
impact-orders *ARGS:
    uv run --extra torch python scripts/impact_orders.py {{ARGS}}

# Compare immediate and held controls after contact on a recorded live approach.
live-impact-entry *ARGS:
    uv run --extra torch python scripts/live_impact_entry.py {{ARGS}}

# Replay the same traffic after the first focal kart contact.
pack-contact-feedback *ARGS:
    uv run --extra torch python scripts/pack_contact_feedback.py {{ARGS}}

# Project conflicting auxiliary gradients in the matched six-road comparison.
conflict-projection *ARGS:
    uv run --extra torch python scripts/conflict_projection.py {{ARGS}}

# Rotate frozen drivers through every seat in a shared eight-kart race.
pack-mixed-grid *ARGS:
    uv run --extra torch python scripts/pack_mixed_grid.py {{ARGS}}

# Measure sustained motion after input holds using the frozen race archives.
recovery-settling *ARGS:
    uv run --extra torch python scripts/recovery_settling.py {{ARGS}}

# Record and verify a single shared eight-seat race offline.
pack-replay *ARGS:
    uv run --extra torch python scripts/pack_replay.py {{ARGS}}

# Watch a verified shared-world recording on loopback only.
pack-watch *ARGS:
    uv run --extra torch python scripts/pack_watch.py {{ARGS}}

# Compare finish times only on verified paired zero-rescue finishes.
recovery-time-cost *ARGS:
    uv run --extra torch python scripts/recovery_time_cost.py {{ARGS}}

# Compare 256 and 512 ms input holds on the frozen development panel.
feedback-duration *ARGS:
    uv run --extra torch python scripts/feedback_duration.py {{ARGS}}

# Test absolute following gains on training histories excluded from R35.
absolute-following *ARGS:
    uv run --extra torch python scripts/absolute_following.py {{ARGS}}

# Replicate the held-input comparison across the remaining frozen seeds.
feedback-replication *ARGS:
    uv run --extra torch python scripts/feedback_replication.py {{ARGS}}

# Measure responses to a rival speed intervention on training-only approaches.
following-response *ARGS:
    uv run --extra torch python scripts/following_response.py {{ARGS}}

# Split R77 rescue events at the earlier terminal physics tick in each pair.
ray-common-clock *ARGS:
    uv run --extra torch python scripts/ray_common_clock.py {{ARGS}}

# Compare two pulse lengths using one verified JSON record on stdin (offline).
pulse-lengths left right:
    @python3 -I -B -S scripts/pulse_lengths.py {{quote(left)}} {{quote(right)}}

# Check the frozen live ray rule against both development panels.
ray-retention *ARGS:
    uv run --extra torch python scripts/ray_retention.py {{ARGS}}

# Trigger the Back pulse from live speed and center-ray observations only.
live-approach *ARGS:
    uv run --extra torch python scripts/live_approach.py {{ARGS}}

# Compare adjacent Back pulse timings using the original 140 m control clock.
ice-approach-timing *ARGS:
    uv run --extra torch python scripts/ice_approach_timing.py {{ARGS}}

# Change only acceleration on approach to the Ice reverse stall.
ice-approach *ARGS:
    uv run --extra torch python scripts/ice_approach.py {{ARGS}}

# Compare short reverse-and-forward maneuvers after confirmed section 3 stalls.
ice-stall-escape *ARGS:
    uv run --extra torch python scripts/ice_stall_escape.py {{ARGS}}

# Compare section 3 stalls without resetting the earlier progress or rescue history.
ice-section-stall *ARGS:
    uv run --extra torch python scripts/ice_section_stall.py {{ARGS}}

# Replay all nine Ice I01 reverse starts and compare first sustained stalls.
ice-stall-trace *ARGS:
    uv run --extra torch python scripts/ice_stall_trace.py {{ARGS}}

# Locate cross-family endpoint clusters on the R69 roads with no finishes.
shared-dnf-clusters *ARGS:
    uv run --extra torch python scripts/shared_dnf_clusters.py {{ARGS}}

# Compare Left, Right and uninterrupted driving at the same first contact.
contact-direction-control *ARGS:
    uv run --extra torch python scripts/contact_direction_control.py {{ARGS}}

# Decide once at first contact using local ray clearance.
first-contact-abstention *ARGS:
    uv run --extra torch python scripts/first_contact_abstention.py {{ARGS}}

# Delay the Right pulse until two consecutive pre-action wall contacts.
steering-abstention *ARGS:
    uv run --extra torch python scripts/steering_abstention.py {{ARGS}}

# Reproduce the Right conversions and test all previously clean Student roads.
steering-retention *ARGS:
    uv run --extra torch python scripts/steering_retention.py {{ARGS}}

# Test left and right steering from the same first wall contacts.
wall-steering *ARGS:
    uv run --extra torch python scripts/wall_steering.py {{ARGS}}

# Estimate first-contact intervention advantage outside each road proxy.
wall-advantage *ARGS:
    uv run --extra torch python scripts/wall_advantage.py {{ARGS}}

# Measure paired progress and finish outcomes from first wall contact.
wall-counterfactual *ARGS:
    uv run --extra torch python scripts/wall_counterfactual.py {{ARGS}}

# Exchange first warning times between the four China starts.
warning-clock-swap *ARGS:
    uv run --extra torch python scripts/warning_clock_swap.py {{ARGS}}

# Fit a warning on other roads and trigger Back from live observations only.
rescue-warning *ARGS:
    uv run --extra torch python scripts/rescue_warning.py {{ARGS}}

# Test both sides of the assisted conversion clock.
assisted-timing *ARGS:
    uv run --extra torch python scripts/assisted_timing.py {{ARGS}}

# Search for unassisted demonstrations before known rescue events.
assisted-conversion *ARGS:
    uv run --extra torch python scripts/assisted_conversion.py {{ARGS}}

# Compare equal-sized teacher portfolios from verified development endpoints.
third-teacher-value *ARGS:
    uv run --extra torch python scripts/third_teacher_value.py {{ARGS}}

# Identify shared and family-specific gaps on all exposed development roads.
coverage-complement *ARGS:
    uv run --extra torch python scripts/coverage_complement.py {{ARGS}}

# Complete the R28 student census on the exposed development panel.
student-development-coverage *ARGS:
    uv run --extra torch python scripts/student_development_coverage.py {{ARGS}}

# Compare archived strict finishes across both frozen development panels.
panel-shift *ARGS:
    uv run --extra torch python scripts/panel_shift.py {{ARGS}}

# Replicate both wall interventions on ten other development directions.
wall-response-replication *ARGS:
    uv run --extra torch python scripts/wall_response_replication.py {{ARGS}}

# Mask only the first eight decisions of wall-contact feedback, never the controls.
wall-flag-ablation *ARGS:
    uv run --extra torch python scripts/transfer_wall_response.py --mask-wall {{ARGS}}

# Compare immediate control with holding the last command at first wall contact.
transfer-wall-response *ARGS:
    uv run --extra torch python scripts/transfer_wall_response.py {{ARGS}}

# Compare live and time-indexed controls after an input hold outside training.
transfer-feedback *ARGS:
    uv run --extra torch python scripts/transfer_feedback.py {{ARGS}}

# Compare uninterrupted contact-free following on the frozen transfer panel.
transfer-following *ARGS:
    uv run --extra torch python scripts/transfer_following.py {{ARGS}}

# Reconstruct the progress distribution of the exact R33 target draws.
suffix-coverage *ARGS:
    uv run --extra torch python scripts/suffix_coverage.py {{ARGS}}

# Compare peer-student recovery suffixes with ordinary source rehearsal.
suffix-imitation *ARGS:
    uv run --extra torch python scripts/suffix_imitation.py {{ARGS}}

# Order motion, contact and crossing events on the frozen transfer histories.
transfer-motion-timing *ARGS:
    uv run --extra torch python scripts/transfer_motion_timing.py {{ARGS}}

# Check teacher recovery from frozen student-driven prefixes on one training road.
student-recovery-coverage *ARGS:
    uv run --extra torch python scripts/student_recovery_coverage.py {{ARGS}}

# Attribute interruptions in the archived cross-rival replay.
transfer-interruptions *ARGS:
    uv run --extra torch python scripts/transfer_interruptions.py {{ARGS}}

# Compare the original mixed policy against quarter-weight auxiliary gradients.
auxiliary-weight *ARGS:
    uv run --extra torch python scripts/auxiliary_weight.py {{ARGS}}

# Reconstruct held lead and crossing on the frozen transfer panel.
transfer-lead *ARGS:
    uv run --extra torch python scripts/transfer_lead.py {{ARGS}}

# Isolate auxiliary gradients while holding target draws and their weight fixed.
matched-target-dose *ARGS:
    uv run --extra torch python scripts/matched_target_dose.py {{ARGS}}

# Measure contact sensitivity by prefix on the frozen transfer histories.
peer-contact-tail *ARGS:
    uv run --extra torch python scripts/peer_contact_tail.py {{ARGS}}

# Evaluate the frozen width pairs on a balanced development subset.
width-transfer *ARGS:
    uv run --extra torch python scripts/width_transfer.py {{ARGS}}

# Compare equal-budget single-road and mixed-source imitation.
target-only-fit *ARGS:
    uv run --extra torch python scripts/target_only_fit.py {{ARGS}}

# Test observable corrections before the first Desert reset.
desert-approach *ARGS:
    uv run --extra torch python scripts/desert_approach.py {{ARGS}}

# Separate lead retention, distance and contact in paired rival-visibility trials.
pass-spacing *ARGS:
    uv run --extra torch python scripts/pass_spacing.py {{ARGS}}

# Fit matched six-source students with 256 or 512 hidden units.
source-width *ARGS:
    uv run --extra torch python scripts/source_width.py {{ARGS}}

# Check fixed steering pulses after the first matched Desert reset.
desert-reentry *ARGS:
    uv run --extra torch python scripts/desert_reentry.py {{ARGS}}

# Locate passing failures on the frozen same-driver approach panel.
pass-slot-diagnosis *ARGS:
    uv run --extra torch python scripts/pass_slot_diagnosis.py {{ARGS}}

# Compare early and late substitution of each resource head.
button-window *ARGS:
    uv run --extra torch python scripts/button_window.py {{ARGS}}

# Cross-check the Eight 143 scratch training record without opening new layouts.
scratch-lineage *ARGS:
    uv run --extra torch python scripts/scratch_lineage.py {{ARGS}}

# Replace one live resource head at a time on six verified source controls.
button-swap *ARGS:
    uv run --extra torch python scripts/button_swap.py {{ARGS}}

# Compare two fixed teachers on six identical demonstration histories.
teacher-disagreement *ARGS:
    uv run --extra torch python scripts/teacher_disagreement.py {{ARGS}}

# Attribute the six source-road drivers' Desert rescue events.
desert-resets *ARGS:
    uv run --extra torch python scripts/desert_resets.py {{ARGS}}

# Check clean passes from a single base driver without a handoff.
same-base-opponent *ARGS:
    uv run --extra torch python scripts/same_base_opponent.py {{ARGS}}

# Measure fit on the verified target trajectory without running new races.
gap-fit *ARGS:
    uv run --extra torch python scripts/gap_fit.py {{ARGS}}

# Compare matched students with and without the additional source demonstration.
gap-student *ARGS:
    uv run --extra torch python scripts/gap_student.py {{ARGS}}

# Share the gate encoder or partition its weights across the five gate positions.
shared-gate-encoder *ARGS:
    uv run --extra torch python scripts/shared_gate_encoder.py {{ARGS}}

# Preserve all original inputs and compare two equal-sized gate appendices.
gate-appendix *ARGS:
    uv run --extra torch python scripts/gate_appendix.py {{ARGS}}

# Compare car-relative and adjacent gate directions with the same 82 inputs.
gate-turns *ARGS:
    uv run --extra torch python scripts/gate_turns.py {{ARGS}}

# Compare additional rehearsal with additional roads while keeping all R28 draws.
expanded-dose *ARGS:
    uv run --extra torch python scripts/expanded_dose.py {{ARGS}}

# Test increased student road diversity at the original six-road draw budget.
expanded-student *ARGS:
    uv run --extra torch python scripts/expanded_student.py {{ARGS}}

# Collect verified labels from the eight extra Sixteen training roads.
expanded-teachers *ARGS:
    uv run --extra torch python scripts/expanded_teachers.py {{ARGS}}

# Check independent frozen actors on missing training directions only.
teacher-gaps *ARGS:
    uv run --extra torch python scripts/teacher_gaps.py {{ARGS}}

# Compare M1 and fine-tuned clean inputs before any steering override.
camera-preservation *ARGS:
    uv run python scripts/camera_preservation.py {{ARGS}}

# Audit steering agreement and strict completion on identical teacher states.
source-agreement *ARGS:
    uv run --extra torch python scripts/source_agreement.py {{ARGS}}

# Test clean rehearsal against recovery-only updates with held-out perturbations.
camera-retention *ARGS:
    uv run --extra torch python scripts/camera_retention.py {{ARGS}}

# Check synchronized recovery demonstrations on training-only perturbations.
camera-recovery *ARGS:
    uv run --extra torch python scripts/camera_recovery.py {{ARGS}}

# Fit and test paired students using verified source-road examples only.
source-distill *ARGS:
    uv run --extra torch python scripts/source_distill.py {{ARGS}}

# Compare camera-only recovery training with the unmodified M1 reference.
camera-recovery-pilot *ARGS:
    uv run --extra torch python scripts/camera_recovery_pilot.py {{ARGS}}

# Collect verified zero-rescue demonstrations on the original eight sources.
verified-teachers *ARGS:
    uv run --extra torch python scripts/verified_teachers.py {{ARGS}}

# Compare per-head specialist and mixed teacher targets.
multi-teacher *ARGS:
    uv run --extra torch python scripts/multi_teacher.py {{ARGS}}

# Check bonus activation offline after controlled braking, not a new training arm.
stall-exposure:
    uv run --extra torch python -m scripts.stall_exposure

# Regenerate reverse links from the published lessons to the cited experiments.
lesson-links:
    uv run python scripts/lesson_links.py --write

# Repeat an unassisted camera-only run in new processes and verify the action replay.
verify-camera *ARGS:
    uv run --extra torch python scripts/verify_camera.py {{ARGS}}

# Continue an image policy with alternating student and expert blocks.
dagger-followup *ARGS:
    uv run --extra torch python scripts/dagger_followup.py {{ARGS}}

# Match the effective steering interventions across multiple DAgger studies.
replica-panel *ARGS:
    uv run --extra torch python scripts/replica_panel.py {{ARGS}}

# Check memorisation with a camera-only nearest-neighbour control.
visual-retrieval *ARGS:
    uv run --extra torch python scripts/visual_retrieval.py {{ARGS}}

# Train the state PPO baseline, optionally balancing tracks and stock karts.
train-ppo *ARGS:
    uv run --extra torch kartsim-gym train-ppo {{ARGS}}

# Replay the same control sequence and the same policy after switching stock karts.
cross-kart *ARGS:
    uv run --extra torch python scripts/cross_kart_probe.py {{ARGS}}

# Overlay inputs and inferred skills on a local recording of the same time trial.
gameplay-hud *ARGS:
    uv run --extra render python scripts/gameplay_hud.py {{ARGS}}

# Compare random and reward-guided tree search on a fixed suffix edit space.
tape-tree *ARGS:
    uv run python scripts/tape_tree.py {{ARGS}}

# Optimise an existing action recording without loading a policy.
[positional-arguments]
tape-search source *ARGS:
    uv run kartsim-gym search --actions "$1" --tail open "${@:2}"

# Measure the effect of a fixed throttle intervention before a known stall.
approach-probe *ARGS:
    uv run --extra torch python scripts/approach_probe.py {{ARGS}}

# Validate reflection on three karts with and without latency.
mirror-transfer *ARGS:
    uv run --extra torch python scripts/mirror_transfer.py {{ARGS}}

# Compare a frozen actor with left-right logit averaging on exposed layouts.
mirror-probe *ARGS:
    uv run --extra torch python scripts/mirror_probe.py {{ARGS}}

# Fit the same PPO with and without a changing command queue.
lag-study *ARGS:
    uv run --extra torch python scripts/lag_study.py {{ARGS}}

# Separate autonomous driving from controlled post-contact continuations.
lag-forks *ARGS:
    uv run --extra torch python scripts/lag_forks.py {{ARGS}}

# Compare frozen checkpoints on the changing-lag panel.
lag-score *ARGS:
    uv run --extra torch python scripts/lag_score.py {{ARGS}}

# Train from scratch on source roads only.
fresh-driver *ARGS:
    uv run --extra torch python scripts/fresh_driver.py {{ARGS}}

# Measure fixed and changing lag transfer without a runtime estimator.
scratch-lag *ARGS:
    uv run --extra torch python scripts/scratch_lag.py {{ARGS}}

# Compare parent-free PPO on eight vs sixteen sources with the same worker layout.
source-scale *ARGS:
    uv run --extra torch python scripts/source_scale.py {{ARGS}}

# Check all three drop-signal panels and compute per-seed gates.
fall-report *ARGS:
    uv run --extra torch python scripts/fall_report.py {{ARGS}}

# Recount each frozen actor's rescue-free intersection and union across karts.
kart-consistency *ARGS:
    uv run --extra torch python scripts/kart_consistency.py {{ARGS}}

# Train matched practice-only and mixed-kart continuations.
kart-diversity *ARGS:
    uv run --extra torch python scripts/kart_diversity.py {{ARGS}}

# Check held-out kart performance against exact rescue counts.
kart-diversity-score *ARGS:
    uv run --extra torch python scripts/kart_diversity_score.py {{ARGS}}

# Separate crossing and held-lead effects on fresh training-only approaches.
pass-milestones *ARGS:
    uv run --extra torch python scripts/pass_milestones.py {{ARGS}}

# Check the recurring zero-rescue changes on two different stock karts.
strict-stability *ARGS:
    uv run --extra torch python scripts/strict_stability.py {{ARGS}}

# Separate pre-cut approach conditions from post-action pass failures.
pass-gap *ARGS:
    uv run --extra torch python scripts/pass_gap.py {{ARGS}}

# Audit the repeatability of zero-rescue gains across paired seeds.
strict-retention *ARGS:
    uv run --extra torch python scripts/strict_retention.py {{ARGS}}

# Attribute interruptions on the original training-rival approaches.
pass-interruptions *ARGS:
    uv run --extra torch python scripts/pass_interruptions.py {{ARGS}}

# Compare matched continuation runs with and without the extra rescue charge.
rescue-incentive *ARGS:
    uv run --extra torch python scripts/rescue_incentive.py {{ARGS}}

# Reproduce training worker digests without loading weights or training.
incentive-rebuild *ARGS:
    uv run python scripts/incentive_rebuild.py {{ARGS}}

# Score the frozen rescue-cost pairs against both finish definitions.
incentive-score *ARGS:
    uv run --extra torch python scripts/incentive_score.py {{ARGS}}

# Compare live feedback with fixed playback following a verified wall hit.
contact-branches *ARGS:
    uv run --extra torch python scripts/contact_branches.py {{ARGS}}

# Measure the unadapted driver on the same frozen Expert approaches.
handoff-control *ARGS:
    uv run --extra torch python scripts/handoff_control.py {{ARGS}}

# Apply the frozen same-base pass test to each non-training rival.
same-base-transfer *ARGS:
    uv run --extra torch python scripts/same_base_transfer.py {{ARGS}}

# Compare peer modes on approaches generated by their own frozen base.
same-base-passes *ARGS:
    uv run --extra torch python scripts/same_base_passes.py {{ARGS}}

# Compare visible and masked adapters on the frozen training opportunity grid.
peer-substitution *ARGS:
    uv run --extra torch python scripts/peer_substitution.py {{ARGS}}

# Check pre-cut approach geometry in separate training histories.
pass-geometry *ARGS:
    uv run --extra torch python scripts/pass_geometry.py {{ARGS}}

# Verify a paired PPO update with identical rollout statistics.
rescue-smoke *ARGS:
    uv run --extra torch python scripts/rescue_smoke.py {{ARGS}}

# Check whether a training rescue signal agrees with actual simulator events.
rescue-signal *ARGS:
    uv run --extra torch python scripts/rescue_signal.py {{ARGS}}

# Check for automatic rescues under changing delay and steering interventions.
recovery-rescues *ARGS:
    uv run --extra torch python scripts/recovery_rescues.py {{ARGS}}

# Verify natural passes from training races before evaluating substitutions.
pass-demonstrations *ARGS:
    uv run --extra torch python scripts/pass_demonstrations.py {{ARGS}}

# Audit automatic rescue counts on all R15 model-held-out directions.
rescue-coverage *ARGS:
    uv run --extra torch python scripts/rescue_coverage.py {{ARGS}}

# Test passing feasibility with controls on the training rival only.
pass-feasibility *ARGS:
    uv run --extra torch python scripts/pass_feasibility.py {{ARGS}}

# Audit simulator rescues across the registered difficult-road finishes.
rescue-free *ARGS:
    uv run --extra torch python scripts/rescue_free.py {{ARGS}}

# Calibrate closing setups on training-only opponents without peeking at test races.
calibrate-passes *ARGS:
    uv run --extra torch python scripts/calibrate_passes.py {{ARGS}}

# Check whether a frozen reference driver can convert the matched gaps.
pass-positive-control *ARGS:
    uv run --extra torch python scripts/pass_positive_control.py {{ARGS}}

# Diagnose loss of a hard-road finish across two training budgets.
exposure-drift *ARGS:
    uv run --extra torch python scripts/exposure_drift.py {{ARGS}}

# Identify the simulator conditions behind the observed forced resets.
reset-cause *ARGS:
    uv run --extra torch python scripts/reset_cause.py {{ARGS}}

# Align sensor alerts with an independent simulator support measurement.
ground-loss *ARGS:
    uv run --extra torch python scripts/ground_loss.py {{ARGS}}

# Test delayed feedback on episodes with matched action interference.
recovery-transfer *ARGS:
    uv run --extra torch python scripts/recovery_transfer.py {{ARGS}}

# Recompute all recovery timing gates against identical donor histories.
recovery-report *ARGS:
    uv run --extra torch python scripts/recovery_report.py {{ARGS}}

# Double the sixteen-source exposure under the fixed scratch protocol.
exposure *ARGS:
    uv run --extra torch python scripts/exposure.py {{ARGS}}

# Verify per-road exposure and compare against both earlier budgets.
exposure-score *ARGS:
    uv run --extra torch python scripts/exposure_score.py {{ARGS}}

# Verify all three equal-exposure studies and recompute paired scores.
exposure-report *ARGS:
    uv run --extra torch python scripts/exposure_report.py {{ARGS}}

# Train short two-kart pursuit episodes with a frozen rival.
challenge-train *ARGS:
    uv run --extra torch python scripts/challenge_train.py {{ARGS}}

# Compare closing-start adapters with the exact prior matchups.
challenge-report *ARGS:
    uv run --extra torch python scripts/challenge_report.py {{ARGS}}

# Verify pre-action drop signals on the frozen difficult-road draws.
fall-warning *ARGS:
    uv run --extra torch python scripts/fall_warning.py {{ARGS}}

# Probe fixed stochastic draws on the four difficult development directions.
hard-draws *ARGS:
    uv run --extra torch python scripts/hard_draws.py {{ARGS}}

# Recompute all registered source-count comparisons from the individual rows.
scale-report *ARGS:
    uv run --extra torch python scripts/scale_report.py {{ARGS}}

# Score the source-count comparison against the frozen grouped JS panel.
scale-score *ARGS:
    uv run --extra torch python scripts/scale_score.py {{ARGS}}

# Average the logits of the three independently initialized scratch actors.
scratch-blend *ARGS:
    uv run --extra torch python scripts/scratch_blend.py {{ARGS}}

# Compare live feedback to a temporary observation freeze under changing delays.
scratch-contact *ARGS:
    uv run --extra torch python scripts/scratch_contact.py {{ARGS}}

# Test new disturbance schedules on independent scratch drivers.
scratch-recovery *ARGS:
    uv run --extra torch python scripts/scratch_recovery.py {{ARGS}}

# Train a blind and visible 1v1 adapter for each pace-matched seed.
pace-train *ARGS:
    uv run --extra torch python scripts/pace_train.py {{ARGS}}

# Evaluate the final adapters against the preregistered pace-matched rivals.
pace-score *ARGS:
    uv run --extra torch python scripts/pace_score.py {{ARGS}}

# Measure matched-pace traffic among previously frozen scratch actors.
pace-grid *ARGS:
    uv run --extra torch python scripts/pace_grid.py {{ARGS}}

# Verify and pair all six scratch runs by training seed.
paired-scratch *ARGS:
    uv run --extra torch python scripts/paired_scratch.py {{ARGS}}

# Evaluate a frozen scratch-trained driver on model-held-out groups.
fresh-score *ARGS:
    uv run --extra torch python scripts/fresh_score.py {{ARGS}}

# Compare common closing opportunities after controlled two-car start delays.
head-start *ARGS:
    uv run --extra torch python scripts/head_start.py {{ARGS}}

# Test paired 1v1 policies against separately trained opponents.
independent-duels *ARGS:
    uv run --extra torch python scripts/independent_duels.py {{ARGS}}

# Check unconfirmed development directions offline, without driving.
unlisted-roads *ARGS:
    uv run python scripts/unlisted_roads.py {{ARGS}}

# Match intermediate starting states on two persistent development failures.
section-transfer *ARGS:
    uv run --extra torch python scripts/section_transfer.py {{ARGS}}

# Measure how much an early steering intervention changes development coverage.
first-action *ARGS:
    uv run --extra torch python scripts/first_action.py {{ARGS}}

# Compare contact-penalized and standard 1v1 training.
contact-duels *ARGS:
    uv run --extra torch python scripts/contact_duels.py {{ARGS}}

# Fit a small residual actor to lead its actions without looking ahead at inference.
lead-policy *ARGS:
    uv run --extra torch python scripts/lead_policy.py {{ARGS}}

# Learn a causal lag estimator and evaluate closed-loop correction.
learned-delay *ARGS:
    uv run --extra torch python scripts/learned_delay.py {{ARGS}}

# Diagnose matched forward and reverse driving histories.
direction-gap *ARGS:
    uv run --extra torch python scripts/direction_gap.py {{ARGS}}

# Trace downstream failures after initial recovery.
long-recovery *ARGS:
    uv run --extra torch python scripts/long_recovery.py {{ARGS}}

# Attribute changes in steering agreement on successful training roads.
anchor-disagreement *ARGS:
    uv run --extra torch python scripts/anchor_disagreement.py {{ARGS}}

# Compare both directions of teammate identity rotation.
partner-rotation *ARGS:
    uv run --extra torch python scripts/partner_rotation.py {{ARGS}}

# Audit both reward arms and report outcomes over shared finishers.
relative-report *ARGS:
    uv run --extra torch python scripts/relative_report.py {{ARGS}}

# Test progress relative to a live opponent under paired duel training.
relative-duels *ARGS:
    uv run --extra torch python scripts/relative_duels.py {{ARGS}}

# Compare frozen drivers after registering the geometry-corrected split.
fold-drive *ARGS:
    uv run --extra torch python scripts/fold_drive.py {{ARGS}}

# Check geometry and JS startup before a frozen development comparison.
fold-screen *ARGS:
    uv run python scripts/fold_screen.py {{ARGS}}

# Verify a family-grouped development split against the exposed panel.
fold-audit *ARGS:
    uv run python scripts/fold_audit.py {{ARGS}}

# Test whether the Village R05 finisher recovers from changed commands.
donor-recovery *ARGS:
    uv run --extra torch python scripts/donor_recovery.py {{ARGS}}

# Fork matched 1v1 opportunities before switching peer channels.
pass-forks *ARGS:
    uv run --extra torch python scripts/pass_forks.py {{ARGS}}

# Compare matched continuation with a successful-trajectory KL anchor.
anchor-study *ARGS:
    uv run --extra torch python scripts/anchor_study.py {{ARGS}}

# Audit paired update budgets and evaluate every arm in one local JS workspace.
score-updates *ARGS:
    uv run --extra torch python scripts/score_updates.py {{ARGS}}

# Screen conservative PPO updates on the exposed road panels.
road-updates *ARGS:
    uv run --extra torch python scripts/road_updates.py {{ARGS}}

# Swap the parent and vote briefly after sustained steering disagreement.
vote-trace *ARGS:
    uv run --extra torch python scripts/vote_trace.py {{ARGS}}

# Compare a fixed multi-policy vote with its parent on development layouts.
road-vote *ARGS:
    uv run --extra torch python scripts/road_vote.py {{ARGS}}

# Compare first sustained stalls with terminal progress clusters.
stall-trace *ARGS:
    uv run --extra torch python scripts/stall_trace.py {{ARGS}}

# Locate shared terminal progress clusters, without rerunning policies.
road-clusters *ARGS:
    uv run python scripts/road_clusters.py {{ARGS}}

# Audit model selection proxies against subsequent development coverage.
selection-audit *ARGS:
    uv run python scripts/selection_audit.py {{ARGS}}

# Rank research ideas and apply dependency and capacity gates.
[positional-arguments]
research-queue *ARGS:
    uv run python scripts/research_queue.py "$@"

# Compare paired 1v1 training against the same fixed rival, then swap opponents.
matched-duels *ARGS:
    uv run --extra torch python scripts/matched_duels.py {{ARGS}}

# Test frozen drivers on first visits within development themes, not the reserve.
first-visits *ARGS:
    uv run --extra torch python scripts/first_visits.py {{ARGS}}

# Compare post-contact feedback with playback while latency stays active.
contact-response *ARGS:
    uv run --extra torch python scripts/contact_response.py {{ARGS}}

# Measure following, passing and lead retention under opponent masking.
racecraft-probe *ARGS:
    uv run --extra torch python scripts/racecraft_probe.py {{ARGS}}

# Give one driver a wrong but count-preserving teammate marker.
partner-placebo *ARGS:
    uv run --extra torch python scripts/partner_placebo.py {{ARGS}}

# Look up track and kart names in local regional catalogues, or search by label.
[positional-arguments]
names *ARGS:
    uv run python scripts/catalogue_names.py "$@"

# Compare a fixed mixture of parent and continued PPO logits on known roads.
retention-probe *ARGS:
    uv run --extra torch python scripts/retention_probe.py {{ARGS}}

# Compare an 8-road continuation with double the road diversity.
road-diversity *ARGS:
    uv run --extra torch python scripts/road_diversity.py {{ARGS}}

# Test fixed and changing latency with a causal control history.
adaptive-delay *ARGS:
    uv run --extra torch python scripts/adaptive_delay.py {{ARGS}}

# Cross opponent masking and slipstream rules with frozen historical rivals.
traffic-transfer *ARGS:
    uv run --extra torch python scripts/traffic_transfer.py {{ARGS}}

# Test frozen team policies against different partners and opponents.
team-transfer *ARGS:
    uv run --extra torch python scripts/team_transfer.py {{ARGS}}

# Audit support status without evaluating reserved roads.
support-audit *ARGS:
    uv run python scripts/support_audit.py {{ARGS}}

# Compare personal and team boost in solo time trials.
solo-boost *ARGS:
    uv run --extra torch python scripts/solo_boost.py {{ARGS}}

# Freeze or run the single-case R111 execution x observation test.
[positional-arguments]
rival-exceed-echo *ARGS:
    uv run --extra torch python scripts/rival_exceed_echo.py "$@"

# R112 stage two: one exclusive batch after independent custody.
[positional-arguments]
rival-locked-lift *ARGS:
    uv run --extra torch python -B scripts/rival_locked_lift.py "$@"

# R112 stage one only: register the Normal panel or run against its digest.
[positional-arguments]
rival-normal-lock *ARGS:
    uv run --extra torch python scripts/rival_normal_lock.py "$@"

# Freeze the independent Eight 141 panel, then require its digest before driving.
[positional-arguments]
rival-eight-coverage *ARGS:
    uv run --extra torch python scripts/rival_eight_coverage.py "$@"

# New opponent, at most 36 simulator resets including Lift continuations.
[positional-arguments]
rival-swap-replication *ARGS:
    uv run --extra torch python scripts/rival_swap_replication.py "$@"

# Fork only the first target-dependent Exceed decision and resume control.
[positional-arguments]
rival-exceed-fork *ARGS:
    uv run --extra torch python scripts/rival_exceed_fork.py "$@"

# Swap only the selected rival's row on R106 histories.
[positional-arguments]
rival-late-attribution *ARGS:
    uv run --extra torch python scripts/rival_late_attribution.py "$@"

# Screen the fixed R106 development grid and pair the first approaches.
[positional-arguments]
rival-fresh-approaches *ARGS:
    uv run --extra torch python scripts/rival_fresh_approaches.py "$@"

# Cross steering and non-steering replay on the frozen R104 approaches.
[positional-arguments]
rival-feedback-heads *ARGS:
    uv run --extra torch python scripts/rival_feedback_heads.py "$@"

# Isolate the first seven post-pulse decisions on the frozen R103 panel.
[positional-arguments]
rival-coast-feedback *ARGS:
    uv run --extra torch python scripts/rival_coast_feedback.py "$@"

# Compare one neutral decision with the verified zero- and four-step archives.
[positional-arguments]
rival-single-coast *ARGS:
    uv run --extra torch python scripts/rival_single_coast.py "$@"

# Audit tick-level pair contacts in the frozen R101 branches.
[positional-arguments]
rival-contact-pairs *ARGS:
    uv run --extra torch python scripts/rival_contact_pairs.py "$@"

# Verify the R100 windows before continuing to 96 decisions.
[positional-arguments]
rival-coast-horizon *ARGS:
    uv run --extra torch python scripts/rival_coast_horizon.py "$@"

# Cross the R93 rival lift with four decisions of focal coasting.
[positional-arguments]
rival-coast-control *ARGS:
    uv run --extra torch python scripts/rival_coast_control.py "$@"

# Re-rank frozen R96/R97 pre-impact scores without a simulator or torch.
[positional-arguments]
rival-residual-scale *ARGS:
    uv run python scripts/rival_residual_scale.py "$@"

# Decompose the factual top-two action gap into solo and residual terms.
rival-margin-source *ARGS:
    uv run --extra torch python scripts/rival_margin_source.py {{ARGS}}

# Swap rival measurements at fixed ego states before contact.
rival-lift-logits *ARGS:
    uv run --extra torch python scripts/rival_lift_logits.py {{ARGS}}

# Cross rival throttle lift with focal visibility at the first approach.
grid-rival-lift *ARGS:
    uv run --extra torch python scripts/grid_rival_lift.py {{ARGS}}

# Keep opponent presence but hide measurements from the focal adapter.
grid-presence *ARGS:
    uv run --extra torch python scripts/grid_visibility.py --presence {{ARGS}}

# Isolate opponent visibility in the same Deep Sets driver after the opening.
grid-visibility *ARGS:
    uv run --extra torch python scripts/grid_visibility.py {{ARGS}}

# Audit sustained route-order changes in the recorded R79 grids.
grid-position-change *ARGS:
    uv run --extra torch python scripts/grid_position_change.py {{ARGS}}

# Test frozen four-seat adapters at three unseen grid sizes.
set-grid-transfer *ARGS:
    uv run --extra torch python scripts/set_grid_transfer.py {{ARGS}}

# Compare permutation-invariant and slot-ordered peer encoders.
set-opponents *ARGS:
    uv run --extra torch python scripts/set_opponents.py {{ARGS}}

# Compare central and independent critics with local team observations.
team-mappo *ARGS:
    uv run --extra torch python scripts/team_mappo.py {{ARGS}}

# Diagnose identification of vehicle dynamics from past commands and state.
vehicle-memory *ARGS:
    uv run --extra torch python scripts/vehicle_memory.py {{ARGS}}

# Convert training manifests to wall time, simulated time and throughput estimates.
training-clock *ARGS:
    uv run python scripts/training_clock.py {{ARGS}}

# Audit road inventory without running a policy.
coverage-registry *ARGS:
    uv run python scripts/coverage_registry.py {{ARGS}}

# Compare equal-budget PPO continuations across actor and critic widths.
ppo-scaling *ARGS:
    uv run --extra torch python scripts/ppo_scaling.py {{ARGS}}

# Compare state-student capacity, optimizer and learning rate.
capacity-probe *ARGS:
    uv run --extra torch python scripts/capacity_probe.py {{ARGS}}

# Evaluate a single shared driver on one through eight seats.
grid-sweep *ARGS:
    uv run --extra torch python scripts/grid_sweep.py {{ARGS}}

# Check a local candidate before any interactive browser submission.
board-browser *ARGS:
    uv run python scripts/board_browser.py {{ARGS}}

# Optional visible browser. Still requires manual login and one-shot confirmation.
board-submit *ARGS:
    uv run --with playwright python scripts/board_browser.py --submit {{ARGS}}

# Register and evaluate a fresh set of roads with frozen policies.
novel-roads *ARGS:
    uv run --extra torch python scripts/novel_roads.py {{ARGS}}

# Compare recovery branches without bypassing the actuator delay.
delay-recovery *ARGS:
    uv run --extra torch python scripts/delay_recovery.py {{ARGS}}

# Keep the team channel present while replacing its content on a fixed policy.
team-placebo *ARGS:
    uv run --extra torch python scripts/team_placebo.py {{ARGS}}

# Compare teammate context in an offline four-kart proxy.
team-learning *ARGS:
    uv run --extra torch python scripts/team_learning.py {{ARGS}}

# Rescore two four-kart grids under every teammate-blind 2v2 split.
team-probe *ARGS:
    uv run --extra torch python scripts/team_probe.py {{ARGS}}

# Pair opponent visibility and swapped starting slots against a fixed rival.
pack-eval *ARGS:
    uv run --extra torch python scripts/pack_eval.py {{ARGS}}

# Train one shared driver across all live seats of an offline race.
pack-ppo *ARGS:
    uv run --extra torch python scripts/pack_ppo.py {{ARGS}}

# Compare sticky training and wall-speed penalties at equal budgets.
robust-ppo *ARGS:
    uv run --extra torch python scripts/robust_ppo.py {{ARGS}}

# Compare frozen policies on a registered scouting panel.
road-scout *ARGS:
    uv run --extra torch python scripts/road_scout.py {{ARGS}}

# Branch matched driving histories at a failure using different controllers.
recovery-forks *ARGS:
    uv run --extra torch python scripts/recovery_forks.py {{ARGS}}

# Validate an input file locally without any leaderboard submission.
board-candidate *ARGS:
    uv run --extra torch python scripts/board_candidate.py {{ARGS}}

# Compare two frozen policies in a shared world with slot swaps.
race-duel *ARGS:
    uv run --extra torch python scripts/race_duel.py {{ARGS}}

# Evaluate development tracks, karts and steering interventions together.
driving-panel *ARGS:
    uv run --extra torch python scripts/driving_panel.py {{ARGS}}

# Validate family membership and prior exposure before a transfer study.
family-audit *ARGS:
    uv run python scripts/family_audit.py {{ARGS}}

# Verify two time trials and make a map-free input comparison.
record-demo *ARGS:
    uv run --extra torch --extra render python scripts/record_demo.py {{ARGS}}

# Compare signed velocity with route progress from matched practice poses.
reverse-probe *ARGS:
    uv run python scripts/reverse_probe.py {{ARGS}}
