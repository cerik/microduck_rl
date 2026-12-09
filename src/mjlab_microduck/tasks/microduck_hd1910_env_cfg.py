"""Microduck tasks running on fifteen Feetech HD-1910 servos.

LuwuDynamics' public 1910 M6 model (bundled in BAM as ``feetech_hd1910_7_4V``)
replaces the actuator block; geometry, HOME, policy I/O, rewards and curricula
stay on the XL330 task factories of this repo. Two things do NOT stay: the firmware-gain and mass domain
randomization, both of which describe the servos rather than the robot.

The MJCF masses are left alone — the 2026-12 final CAD export already carries the
production model. Joint calibration and robotd's gain/IMU configuration are also
out of scope here; they live in the robot's own repository.
"""

from __future__ import annotations

import math
from copy import deepcopy
from dataclasses import replace

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers import EventTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

from mjlab_microduck.robot.hd1910_actuators import make_hd1910_actuator_cfg
from mjlab_microduck.tasks import mdp as microduck_mdp

from .microduck_ball_kick_env_cfg import (
    MicroduckBallKickRlCfg,
    make_microduck_ball_kick_env_cfg,
)
from .microduck_ground_pick_env_cfg import (
    MicroduckGroundPickRlCfg,
    make_microduck_ground_pick_env_cfg,
)
from .microduck_roulade_env_cfg import (
    MicroduckRouladeRlCfg,
    make_microduck_roulade_env_cfg,
)
from .microduck_sitstand_env_cfg import (
    MicroduckSitStandRlCfg,
    make_microduck_sitstand_env_cfg,
)
from .microduck_standup_env_cfg import (
    MicroduckStandUpRlCfg,
    make_microduck_standup_env_cfg,
)
from .microduck_velocity_env_cfg import (
    MicroduckRlCfg,
    make_microduck_velocity_env_cfg,
)
from .microduck_velstand_env_cfg import (
    MicroduckVelStandRlCfg,
    make_microduck_velstand_env_cfg,
)

# The robot's firmware P is `policy.gain x bus.feetech.p_scale` and has never been
# identified against BAM's `kp_fw`, so a given robot's true gain is uncertain by
# far more than the ±15% band the XL330 recipe uses.
HD1910_KP_RANDOMIZATION_RANGE = (0.5, 2.0)

# HD-1910 is 21±2 g against the XL330's 18 g: fifteen servos add 45±30 g to the
# model's 820.7 g, i.e. x1.02-x1.09 of nominal, which the stock (0.95, 1.05) does
# not cover. Scaling EVERY body (not just trunk_base, 220 g of 820.7 g) is what
# makes the range mean anything.
HD1910_MASS_INERTIA_RANDOMIZATION_RANGE = (0.98, 1.12)


def apply_hd1910_actuators(cfg: ManagerBasedRlEnvCfg) -> ManagerBasedRlEnvCfg:
    """Deep-copy the robot entity, swap in the HD-1910 actuator, adjust the DR."""
    robot = deepcopy(cfg.scene.entities["robot"])
    assert robot.articulation is not None
    robot.articulation.actuators = (make_hd1910_actuator_cfg(),)
    cfg.scene.entities["robot"] = robot

    kp_lo, kp_hi = HD1910_KP_RANDOMIZATION_RANGE
    cfg.events["randomize_motor_gains"] = EventTermCfg(
        func=microduck_mdp.randomize_delayed_actuator_gains,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "kp_range": (kp_lo, kp_hi),
            "kd_range": (1.0, 1.0),  # the STS3215 BAM model has no kd term
        },
    )

    mass = cfg.events.get("randomize_mass_inertia")
    if mass is not None:
        lo, hi = HD1910_MASS_INERTIA_RANDOMIZATION_RANGE
        mass.params["asset_cfg"] = SceneEntityCfg("robot")
        # dr.pseudo_inertia scales mass and inertia by e^(2*alpha).
        mass.params["alpha_range"] = (math.log(lo) / 2.0, math.log(hi) / 2.0)
    return cfg


def make_microduck_hd1910_velocity_env_cfg(
    play: bool = False,
    rough: bool = False,
) -> ManagerBasedRlEnvCfg:
    return apply_hd1910_actuators(
        make_microduck_velocity_env_cfg(play=play, rough=rough)
    )


def make_microduck_hd1910_velstand_env_cfg(
    play: bool = False,
    rough: bool = False,
) -> ManagerBasedRlEnvCfg:
    return apply_hd1910_actuators(
        make_microduck_velstand_env_cfg(play=play, rough=rough)
    )


def make_microduck_hd1910_standup_env_cfg(
    play: bool = False,
    rough: bool = False,
) -> ManagerBasedRlEnvCfg:
    return apply_hd1910_actuators(
        make_microduck_standup_env_cfg(play=play, rough=rough)
    )


def make_microduck_hd1910_sitstand_env_cfg(
    play: bool = False,
    rough: bool = False,
) -> ManagerBasedRlEnvCfg:
    return apply_hd1910_actuators(
        make_microduck_sitstand_env_cfg(play=play, rough=rough)
    )


def make_microduck_hd1910_ground_pick_env_cfg(
    play: bool = False,
    rough: bool = False,
) -> ManagerBasedRlEnvCfg:
    return apply_hd1910_actuators(
        make_microduck_ground_pick_env_cfg(play=play, rough=rough)
    )


def make_microduck_hd1910_ball_kick_env_cfg(
    play: bool = False,
) -> ManagerBasedRlEnvCfg:
    return apply_hd1910_actuators(make_microduck_ball_kick_env_cfg(play=play))


def make_microduck_hd1910_roulade_env_cfg(
    play: bool = False,
) -> ManagerBasedRlEnvCfg:
    return apply_hd1910_actuators(make_microduck_roulade_env_cfg(play=play))


# Distinct experiment dirs so XL330 checkpoints are never silently resumed.
MicroduckHD1910RlCfg = replace(
    deepcopy(MicroduckRlCfg),
    experiment_name="microduck_hd1910_velocity",
    run_name="hd1910_m6_luwu",
)

MicroduckHD1910VelStandRlCfg = replace(
    deepcopy(MicroduckVelStandRlCfg),
    experiment_name="microduck_hd1910_velstand",
    run_name="hd1910_m6_luwu",
)

MicroduckHD1910StandUpRlCfg = replace(
    deepcopy(MicroduckStandUpRlCfg),
    experiment_name="microduck_hd1910_stand",
    run_name="hd1910_m6_luwu",
)

MicroduckHD1910SitStandRlCfg = replace(
    deepcopy(MicroduckSitStandRlCfg),
    experiment_name="microduck_hd1910_sitstand",
    run_name="hd1910_m6_luwu",
)

MicroduckHD1910GroundPickRlCfg = replace(
    deepcopy(MicroduckGroundPickRlCfg),
    experiment_name="microduck_hd1910_ground_pick",
    run_name="hd1910_m6_luwu",
)

# Ball-kick's experiment_name already encodes left/right at import time.
MicroduckHD1910BallKickRlCfg = replace(
    deepcopy(MicroduckBallKickRlCfg),
    experiment_name=f"microduck_hd1910_{MicroduckBallKickRlCfg.experiment_name}",
    run_name="hd1910_m6_luwu",
)

MicroduckHD1910RouladeRlCfg = replace(
    deepcopy(MicroduckRouladeRlCfg),
    experiment_name="microduck_hd1910_roulade",
    run_name="hd1910_m6_luwu",
)
