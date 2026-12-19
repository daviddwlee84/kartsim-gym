"""Race, reward and practice settings, and their mapping onto the env server's argv.

``env-server.ts`` takes ~38 positional arguments. :meth:`EnvConfig.argv` writes them in
exactly the order and string form ``train.Worker`` uses, so the same settings give the
same simulation (tested against upstream in ``tests/test_parity.py``).

Rewards are computed inside the simulator (``kartrl.ts``), in metre equivalents
(multiply the following by 0.05 for raw reward before PPO normalisation):
+1 per metre forward; ``gauge_reward`` per full nitro gauge; ``-wall_penalty`` per 32 ms
touching a wall; ``-wall_speed_penalty`` per km/h lost hitting a wall; -100 falling off,
-60 stuck / no progress, -2.5 per rescue.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Literal

TICK_S = 0.016
"""One physics tick (16 ms)."""

Mode = Literal["train", "eval"]

# race_options.DEFAULT = ("个人", "国服", "标准"): solo race, CN server speeds, standard tier.
DEFAULT_RACE_VERSION = "国服"
DEFAULT_SPEED = 7


@dataclass(frozen=True)
class EnvConfig:
    """Everything that shapes an episode. Defaults are KartSim ``train.py``'s defaults."""

    repeat: int = 2
    """Physics ticks (16 ms) per decision: 2 = 31.25 Hz (KartSim default), 1 = 62.5 Hz."""

    episode_steps: int | None = None
    """Decisions per practice episode before truncation (default: 1000 at repeat 2, same game time otherwise)."""

    laps: int = 0
    """Laps per race; 0 = what the game's track table says (village_R01: 2)."""

    official: float = 0.25
    """Share of training episodes that start at the real start line; the rest start mid-track."""

    flying_start: bool = False
    """Mid-track practice starts carry speed, gauge and nitro (KartSim stages 2 and 3)."""

    start_section: int = -1
    """Always start practice episodes at this track section (-1 = random)."""

    kart: int = 0
    """Kart item id; 0 is the practice kart (the only one whose packs ``setup`` fetches by default)."""

    gauge_reward: float = 0.0
    wall_penalty: float = 0.4
    wall_speed_penalty: float = 0.0
    mini_boost_reward: float = 0.0
    low_speed_exceed_reward: float = 0.0
    weak_start: float = 0.0
    """Share of practice starts placed just before the sections where time is being lost."""

    finish_aware: bool = True
    finish_drift_guard: bool = False

    race_booster: int = 0
    race_speed: int = DEFAULT_SPEED
    race_version: str = DEFAULT_RACE_VERSION

    reverse_start: bool = False
    """Face backwards at mid-track practice starts. Flying starts also launch in that direction."""

    def decision_seconds(self) -> float:
        return self.repeat * TICK_S

    def resolved_episode_steps(self) -> int:
        if self.episode_steps is not None:
            return self.episode_steps
        return max(1, round(1000 / (self.repeat / 2)))

    def eval_steps(self) -> int:
        """KartSim's timed-race budget: 300 s of game time."""
        return int(300 / (self.repeat * TICK_S))

    def replace(self, **changes: object) -> EnvConfig:
        return dataclasses.replace(self, **changes)  # type: ignore[arg-type]

    def argv(self, track_file: str, num_envs: int, seed: int, mode: Mode, laps: int) -> list[str]:
        """Arguments for ``env-server.mjs``, in ``train.Worker``'s order and formatting."""
        evaluating = mode == "eval"
        max_steps = self.eval_steps() if evaluating else self.resolved_episode_steps()
        official = 1 if evaluating else self.official
        if evaluating:
            # make_eval_env(): rewards and practice options at their Worker defaults.
            gauge, flying, wall, start = 0.0, False, 0.4, -1
            wall_speed, mini, low, weak = 0.0, 0.0, 0.0, 0.0
        else:
            gauge, flying, wall, start = (
                self.gauge_reward,
                self.flying_start,
                self.wall_penalty,
                self.start_section,
            )
            wall_speed, mini, low, weak = (
                self.wall_speed_penalty,
                self.mini_boost_reward,
                self.low_speed_exceed_reward,
                self.weak_start,
            )
        argv = [
            track_file,
            "practiceV1-param.xml",
            str(num_envs),
            str(seed),
            mode,
            str(self.repeat),
            str(max_steps),
            str(official),
            str(laps),
            str(gauge),
            str(int(flying)),
            str(wall),
            str(start),
            str(self.kart),
            str(0.0),
            str(-1),
            str(-1),  # local wall penalty, local section start / end
            str(int(False)),  # equal branch progress
            str(wall_speed),
            str(int(self.finish_aware)),
            str(int(self.finish_drift_guard)),
            str(mini),
            str(low),
            str(int(self.reverse_start and not evaluating)),
            str(0.0),
            str(0.0),
            str(0.0),
            str(int(False)),  # shortcut reward/penalty/practice/walls
            str(self.race_booster),
            str(self.race_speed),
            self.race_version,
            "",
            str(0.0),
            str(0.0),  # KSV reference file, time reward, route reward
        ]
        if weak > 0:
            # weakStart is slot 37: virtual walls, kart build and ksvStart before it read as "not set".
            argv += ["", "", "", str(weak)]
        return argv


# KartSim's three-stage learning chain (``python webclone/rl/newmap.py chain``).
PRESETS: dict[str, EnvConfig] = {
    "base": EnvConfig(gauge_reward=100.0),
    "pace": EnvConfig(wall_speed_penalty=0.3, weak_start=0.6, official=0.15, flying_start=True),
    "polish": EnvConfig(wall_speed_penalty=0.3, weak_start=0.4, official=0.3, flying_start=True),
    "default": EnvConfig(),
}
"""``base`` learns to finish and to drift-charge-boost; ``pace`` drops the gauge bonus and punishes
wall hits; ``polish`` rehearses whole races. KartSim also halves entropy and lr for ``polish``."""


def preset(name: str, **overrides: object) -> EnvConfig:
    try:
        config = PRESETS[name]
    except KeyError:
        raise ValueError(f"unknown preset {name!r}; choose from {sorted(PRESETS)}") from None
    return config.replace(**overrides) if overrides else config
