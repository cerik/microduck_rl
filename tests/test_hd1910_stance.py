"""The home pose must be a stable equilibrium under the HD-1910 actuator.

AGENTS.md §2 says a target pose must be held for 3 s from noisy inits and judged on
TILT, not just height — a settle test that records only z reports a fallen robot as
"resting fine". This is that test for the HD-1910 baseline, and it is also the
regression that catches a bad actuator parameter: the pose is open-loop commanded
(zero action = home pose), so any drift is the plant, not a policy.

The bounds are deliberately loose (8 deg / [0.110, 0.120] m). A pose that tips over
leaves 10 deg within the first second and one that sinks sits below 0.10 m, so this
still fails on a real regression while surviving a driver or seed change.

Runs on CPU or CUDA.
"""

import copy
import math
from dataclasses import replace

import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg

TASK = "Mjlab-Velocity-Flat-MicroDuck-HD1910"

# 3 s at the 50 Hz control rate, and the window the height is read over.
HOLD_STEPS = 150
SETTLE_STEPS = 100

MAX_TILT_DEG = 8.0
TRUNK_Z_RANGE = (0.110, 0.120)

ACTION_LEN = 15
DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"

# Everything that makes the robot different between envs or steps. A stance test
# wants none of it: with DR on, a low-mass or high-friction world can hold a pose
# the nominal model cannot, and the test would pass on a broken baseline.
_RANDOMIZING_EVENTS = (
    "push_robot",
    "encoder_bias",
    "randomize_com",
    "randomize_head_com",
    "randomize_motor_gains",
    "randomize_mass_inertia",
    "randomize_joint_friction",
    "randomize_armature",
)


def _deterministic_cfg(num_envs: int = 4):
    cfg = copy.deepcopy(load_env_cfg(TASK))
    cfg.scene.num_envs = num_envs

    # Fixed 7.4 V with no sag: the datasheet's nominal column.
    robot = copy.deepcopy(cfg.scene.entities["robot"])
    actuator = robot.articulation.actuators[0]
    robot.articulation.actuators = (
        replace(actuator, vin=7.4, vin_range=None, vin_drop_resistance_range=None),
    )
    cfg.scene.entities["robot"] = robot

    for name in _RANDOMIZING_EVENTS:
        cfg.events.pop(name, None)
    cfg.events["foot_friction"].params["ranges"] = (1.0, 1.0)

    # ±0.01 rad of tilt, no translation, so a pass cannot come from a lucky pose.
    cfg.events["reset_base"].params["pose_range"] = {
        "x": (0.0, 0.0),
        "y": (0.0, 0.0),
        "z": (0.12, 0.13),
        "roll": (-0.01, 0.01),
        "pitch": (-0.01, 0.01),
        "yaw": (0.0, 0.0),
    }

    # Falling must show up as tilt, not as a reset that hides it. That includes the
    # episode time-out: this test runs longer than one episode.
    cfg.terminations.clear()

    # Curricula rewrite the ranges of the events removed above.
    cfg.curriculum.clear()
    return cfg


def _hold_home(cfg) -> tuple[float, float, float]:
    """Hold HOME with zero actions; return (worst tilt deg, lowest z, highest z)."""
    env = ManagerBasedRlEnv(cfg, device=DEVICE)
    try:
        env.reset(seed=7)
        robot = env.scene["robot"]
        zero_action = torch.zeros((cfg.scene.num_envs, ACTION_LEN), device=env.device)

        tilt = None
        heights = []
        for _ in range(HOLD_STEPS):
            env.step(zero_action)
            gravity = robot.data.projected_gravity_b
            tilt = torch.acos(torch.clamp(-gravity[:, 2], -1.0, 1.0)) * 180.0 / math.pi
            heights.append(robot.data.root_link_pos_w[:, 2].clone())

        settled = torch.stack(heights)[SETTLE_STEPS:]
        return float(tilt.max()), float(settled.min()), float(settled.max())
    finally:
        env.close()


def test_hd1910_home_pose_is_a_stable_equilibrium():
    worst_tilt, low, high = _hold_home(_deterministic_cfg())
    assert worst_tilt < MAX_TILT_DEG, (
        f"home pose is not an equilibrium: {worst_tilt:.2f} deg of tilt after "
        f"{HOLD_STEPS} steps (limit {MAX_TILT_DEG}), trunk z {low:.4f}..{high:.4f} m"
    )
    assert TRUNK_Z_RANGE[0] <= low and high <= TRUNK_Z_RANGE[1], (
        f"trunk height {low:.4f}..{high:.4f} m is outside {TRUNK_Z_RANGE}: the "
        f"robot is sinking through its legs or standing on a different pose "
        f"(tilt {worst_tilt:.2f} deg)"
    )


def test_a_derated_servo_is_visible_in_the_pose():
    """Same test, half the voltage: the pose must change.

    This is the guard against the failure we actually hit on hardware — fifteen
    servos left at `max_torque = 300` (30 %) while training assumed 100 %. If the
    plant were insensitive to the ceiling, the stance test above would say nothing
    about it, and the derating would stay invisible until the robot was on a bench.
    """
    cfg = _deterministic_cfg(num_envs=2)
    robot = copy.deepcopy(cfg.scene.entities["robot"])
    actuator = robot.articulation.actuators[0]
    # BAM derives its force limit from vin and kt/R; halving vin is the closest
    # honest stand-in for a torque ceiling without a field that models one.
    robot.articulation.actuators = (replace(actuator, vin=3.7),)
    cfg.scene.entities["robot"] = robot

    tilt, low, _ = _hold_home(cfg)
    assert tilt > 1.0, "a half-voltage servo should not hold the pose flush"
    assert low < 0.1150, f"trunk still at {low:.4f} m with a derated servo"
