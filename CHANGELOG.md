# Changelog

User-visible changes and migration notes are recorded here.

## Unreleased

### Added

- `KartSim/TimeAttack-v0` (`KartSimEnv`) and `KartSimVectorEnv` over KartSim's
  KRL1 environment server, byte-identical to KartSim's own trainer.
- `kartsim-gym setup`: pinned sparse clone of KartSim (no LFS), on-demand pack
  download, bundling and track extraction; Node.js download when missing.
- Single-file PPO and Stable-Baselines3 PPO baselines; KartSim-format checkpoints.
- Evaluation with KSV ghost export and bit-exact action replay.
- Hugging Face Hub push/download (`hub-push --notes`); Colab quickstart notebook.
- Pretrained `village_R01` policy on the Hub: 102.640 s, 21/21 races finished.
- `kartsim-gym setup --native` builds KartSim's C++ engine into the workspace
  (KartSim's `build.sh`, plus its math check against Node.js) and exits 4 when
  it cannot; `evaluate --engine native`; `doctor` reports `native_built`.
- `just parity`: JS vs native byte-for-byte test (`tests/test_native_parity.py`),
  also run by CI on Linux x86-64.

### Changed

- `evaluate.race(engine="native")` raises instead of falling back to JS
  (`fallback=True` opts in); `Race.engine` records the engine that ran.
