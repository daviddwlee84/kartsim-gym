# Notice

**kartsim-gym is an unofficial research tool.** It is not affiliated with,
endorsed by, or connected to Nexon, the KartRider franchise, or the authors of
[KartSim](https://github.com/kbl13350/KartSim).

## What this repository contains

Only original adapter code (MIT, see `LICENSE`): a Gymnasium API over KartSim's
headless environment server, reinforcement-learning baselines, and tooling.

## What it does not contain

- **No KartSim source code.** KartSim is published without a license, so it is
  not copied, vendored or redistributed here. `kartsim-gym setup` clones the
  pinned upstream commit from GitHub onto your machine, where it stays.
- **No game resources.** Tracks, karts and physics data are copyrighted by
  their owners. KartSim's README asks that they not be redistributed.
  `kartsim-gym setup` downloads only the packs a chosen track needs, from the
  same public mirrors KartSim's own scripts use, into a local cache
  (`~/.cache/kartsim-gym`). Files extracted from them (`*-track.1s`,
  `kart-profiles.json`) are generated locally and must not be published.

## Trained models and recordings

Checkpoints published with this project (for example on the Hugging Face Hub)
contain neural-network weights and observation statistics only: no game data.
Ghost recordings (`.ksv`) and action files describe a race in a KartSim
simulation; share them under the same terms as KartSim's own leaderboards.

If you are a rights holder and have a concern, please open an issue.
