"""Names of the 82 observation features (``kartrl.ts`` ``RlEnv.observe``, KartSim 6c631c8).

The observation is local to the kart, so one policy can drive any track:
33 kart-state features, the next 5 route gates in the kart's frame, 11 road rays,
and 2 finish-context features. Values are pre-scaled by the simulator.
"""

from __future__ import annotations

from kartsim_gym.protocol import OBS_DIM

CAR = (
    "forward_speed",
    "lateral_speed",
    "vertical_speed",
    "yaw_rate",
    "pitch",
    "roll",
    "steering",
    "drifting",
    "drift_direction",
    "drift_time",
    "slip_angle",
    "boost_gauge",
    "nitro",
    "boost_time",
    "start_boost_phase",
    "wall_contact",
    "drift_boost_phase",
    "booster_phase",
    "dual_booster_phase",
    "transformed",
    "exceed_gauge",
    "exceed_active",
    "charger_enabled",
    "charger_pending",
    "charger_active",
    "charger_remaining",
    "race_start",
    "prev_steer",
    "prev_accel",
    "prev_drift",
    "prev_booster",
    "prev_exceed",
    "airborne",
)
RAY_DEGREES = (-90, -60, -40, -25, -12, 0, 12, 25, 40, 60, 90)
GATES = tuple(
    f"gate{g}_{part}"
    for g in range(5)
    for part in ("forward", "right", "up", "normal_forward", "normal_right")
)
RAYS = tuple(f"ray{d:+d}_distance" for d in RAY_DEGREES) + tuple(
    f"ray{d:+d}_drop" for d in RAY_DEGREES
)
FINISH = ("last_lap", "km_to_finish")

NAMES: tuple[str, ...] = CAR + GATES + RAYS + FINISH
assert len(NAMES) == OBS_DIM, len(NAMES)

# Every feature is clamped or bounded by the simulator to well inside this range.
LOW, HIGH = -10.0, 10.0


def index(name: str) -> int:
    return NAMES.index(name)
