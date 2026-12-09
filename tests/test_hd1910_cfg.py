"""HD-1910 cfg invariants: servo model swap + the DR that follows the servos. CPU only."""

import math

import pytest

import mjlab_microduck.tasks  # noqa: F401  (registers tasks)
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
from mjlab_microduck.actuator import FrictionDRBamActuatorCfg
from mjlab_microduck.robot import hd1910_actuators as ha
from mjlab_microduck.tasks import microduck_hd1910_env_cfg as h

HD1910_TASKS = (
    "Mjlab-Velocity-Flat-MicroDuck-HD1910",
    "Mjlab-Velocity-Rough-MicroDuck-HD1910",
    "Mjlab-VelStand-Flat-MicroDuck-HD1910",
    "Mjlab-StandUp-Flat-MicroDuck-HD1910",
    "Mjlab-SitStand-Flat-MicroDuck-HD1910",
    "Mjlab-GroundPick-Flat-MicroDuck-HD1910",
    "Mjlab-BallKick-Flat-MicroDuck-HD1910",
    "Mjlab-Roulade-Flat-MicroDuck-HD1910",
)


@pytest.mark.parametrize("task", HD1910_TASKS)
def test_every_task_runs_on_the_feetech_actuator(task):
    acts = load_env_cfg(task).scene.entities["robot"].articulation.actuators
    assert [type(a) for a in acts] == [FrictionDRBamActuatorCfg]
    assert (acts[0].motor_name, acts[0].model) == (
        ha.HD1910_MOTOR_NAME,
        ha.HD1910_MOTOR_MODEL,
    )
    assert acts[0].json_path is None  # bundled model, not a file in this repo


def test_experiment_dirs_never_collide_with_the_xl330_runs():
    for task in HD1910_TASKS:
        name = load_rl_cfg(task).experiment_name
        assert "hd1910" in name, name
        assert load_rl_cfg(task).run_name == "hd1910_m6_luwu"


def test_the_dr_follows_the_servos_not_the_xl330_recipe():
    cfg = load_env_cfg("Mjlab-Velocity-Flat-MicroDuck-HD1910")
    gains = cfg.events["randomize_motor_gains"]
    assert gains.params["kp_range"] == h.HD1910_KP_RANDOMIZATION_RANGE
    assert gains.params["kd_range"] == (1.0, 1.0)  # the STS3215 model has no kd
    mass = cfg.events["randomize_mass_inertia"].params
    assert mass["asset_cfg"].body_names is None  # every body, not just trunk_base
    lo, hi = h.HD1910_MASS_INERTIA_RANDOMIZATION_RANGE
    assert mass["alpha_range"] == pytest.approx((math.log(lo) / 2.0, math.log(hi) / 2.0))


def test_the_xl330_tasks_keep_their_own_actuator_and_dr():
    cfg = load_env_cfg("Mjlab-Velocity-Flat-MicroDuck")
    assert [type(a) for a in cfg.scene.entities["robot"].articulation.actuators] == [
        FrictionDRBamActuatorCfg
    ]
    assert "randomize_motor_gains" not in cfg.events
    assert cfg.events["randomize_mass_inertia"].params["asset_cfg"].body_names == ("trunk_base",)


def test_the_motor_resolves_to_bams_bundled_1910_model():
    from bam.model import load_model

    model = load_model(motor_name=ha.HD1910_MOTOR_NAME, model=ha.HD1910_MOTOR_MODEL)
    # "sts3215" picks BAM's Feetech control law; the parameters are the 1910's.
    assert type(model.actuator).__name__ == "STS3215Actuator"
    assert model.max_velocity.value == 100.0  # goal-slope limiter off
    assert model.actuator.stateful  # no log needed, so no subclass here
