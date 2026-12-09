"""HD-1910 BAM actuator config (LuwuDynamics public 1910 M6 params).

The motor JSON is ``robot/hd1910/1910_m6.json`` — see the README next to it for
provenance, and ``actuator/feetech_bam.py`` for why a Feetech model needs its own
actuator class. Everything below assumes this repo's pinned BAM
(``Rhoban/bam`` branch ``xl330m288t-mg-rl``).
"""

from __future__ import annotations

from pathlib import Path

from mjlab_microduck.actuator.feetech_bam import FeetechBamActuatorCfg

HD1910_M6_JSON = Path(__file__).resolve().parent / "hd1910" / "1910_m6.json"

# LuwuDynamics' companion gain for this JSON — NOT the Feetech P register on the
# wire (that is `policy.gain` on the robot) and not BAM's bundled kp=32.
HD1910_KP_FW = 5.0

# Datasheet working range 4.0–8.4 V, but the robot's 2S pack and robotd's battery
# map bound the usable window: empty 6.6 V, full 8.4 V open-circuit.
HD1910_VIN_RANGE = (6.6, 8.4)
# Load-dependent sag, upstream's V_drop = gain * Σ|τ| form [V/Nm]. BAM mainline
# spells the same physics as an Ohm-valued `vin_drop_resistance_range`; the two
# are NOT interchangeable and a wrong one raises TypeError at env construction.
HD1910_VIN_DROP_GAIN_RANGE = (0.0, 0.2)
HD1910_VIN_MIN = 6.0  # floor after sag; matches robotd's voltage_adapt minimum

# Servo-to-joint command latency, in simulation steps (50 Hz).
HD1910_DELAY_MIN_LAG = 3
HD1910_DELAY_MAX_LAG = 6

_HD1910_ACTUATOR_KWARGS = dict(
    json_path=str(HD1910_M6_JSON),
    target_names_expr=(r"^(?!passive_).*",),
    kp_fw=HD1910_KP_FW,
    vin_range=HD1910_VIN_RANGE,
    vin_drop_gain_range=HD1910_VIN_DROP_GAIN_RANGE,
    vin_min=HD1910_VIN_MIN,
    delay_min_lag=HD1910_DELAY_MIN_LAG,
    delay_max_lag=HD1910_DELAY_MAX_LAG,
)


def make_hd1910_actuator_cfg() -> FeetechBamActuatorCfg:
    """BAM cfg for fifteen HD-1910s on one bus, one shared battery."""
    return FeetechBamActuatorCfg(**_HD1910_ACTUATOR_KWARGS)
