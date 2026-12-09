"""HD-1910 BAM actuator config, on the model bundled with BAM.

The motor itself lives in BAM now: ``bam/params/feetech_hd1910_7_4V/m6.json``
(LuwuDynamics' identification, redistributed there with its provenance and its
caveats — ``max_velocity=100`` disables the firmware goal-slope limiter, and the
``error_gain``/``max_pwm`` pair it inherits is the STS3215's, corrected by
``error_gain_ratio``). This file only says how fifteen of them are driven.

Requires BAM branch ``feetech_hd1910``: ``main`` plus that model, plus the
metal-gear XL330 the other tasks default to. It also carries the stateful Feetech
actuator (``q_target_smooth`` outside of ``load_log``), so no subclass is needed
here.
"""

from __future__ import annotations

from mjlab_microduck.actuator.friction_dr_bam import FrictionDRBamActuatorCfg

HD1910_MOTOR_NAME = "feetech_hd1910_7_4V"
HD1910_MOTOR_MODEL = "m6"

# LuwuDynamics' companion gain for this model — NOT the Feetech P register on the
# wire (that is `policy.gain` on the robot) and not BAM's bundled kp=32.
HD1910_KP_FW = 5.0

# Datasheet working range 4.0-8.4 V, but the robot's 2S pack and robotd's battery
# map bound the usable window: empty 6.6 V, full 8.4 V open-circuit.
HD1910_VIN_RANGE = (6.6, 8.4)
# Load-dependent sag as an internal resistance [Ohm]: this BAM spells it that way
# (V_drop = R * I, I = sum|tau| / kt). 0.124752 Ohm == the Luwu 0.2 V/Nm form times
# the model's kt (0.62376). The gain form does not exist on this branch.
HD1910_VIN_DROP_RESISTANCE_RANGE = (0.0, 0.124752)
HD1910_VIN_MIN = 6.0  # floor after sag; matches robotd's voltage_adapt minimum

# Servo-to-joint command latency, in simulation steps (50 Hz).
HD1910_DELAY_MIN_LAG = 3
HD1910_DELAY_MAX_LAG = 6

_HD1910_ACTUATOR_KWARGS = dict(
    motor_name=HD1910_MOTOR_NAME,
    model=HD1910_MOTOR_MODEL,
    target_names_expr=(r"^(?!passive_).*",),
    kp_fw=HD1910_KP_FW,
    vin_range=HD1910_VIN_RANGE,
    vin_drop_resistance_range=HD1910_VIN_DROP_RESISTANCE_RANGE,
    vin_min=HD1910_VIN_MIN,
    delay_min_lag=HD1910_DELAY_MIN_LAG,
    delay_max_lag=HD1910_DELAY_MAX_LAG,
)


def make_hd1910_actuator_cfg() -> FrictionDRBamActuatorCfg:
    """BAM cfg for fifteen HD-1910s on one bus, one shared battery."""
    return FrictionDRBamActuatorCfg(**_HD1910_ACTUATOR_KWARGS)
