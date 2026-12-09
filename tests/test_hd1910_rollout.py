"""Exercise the Feetech BAM control law's state, including episode resets.

`test_hd1910_cfg.py` only reads the config. It cannot see that the actuator's
runtime state is wrong — and that is exactly how an HD-1910 task once shipped
unbuildable: BAM's `STS3215Actuator` allocates `q_target_smooth` (the state behind
the firmware goal-slope limiter) in `load_log()` only, which mjlab never calls.
Every `ManagerBasedRlEnv(cfg)` then raised AttributeError before the first step,
and no config-only test could tell.

Runs on CPU or CUDA: MuJoCo Warp compiles a CPU backend too, just slower.
"""

import copy
from dataclasses import replace

import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg

TASK = "Mjlab-Velocity-Flat-MicroDuck-HD1910"
OBS_LEN = 65
ACTION_LEN = 15
DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"


def test_hd1910_rollout_and_partial_reset():
    cfg = copy.deepcopy(load_env_cfg(TASK))
    cfg.scene.num_envs = 4
    env = ManagerBasedRlEnv(cfg, device=DEVICE)
    try:
        out = env.reset(seed=7)
        obs = out[0] if isinstance(out, tuple) else out
        actor = obs["actor"] if isinstance(obs, dict) else obs
        assert tuple(actor.shape) == (4, OBS_LEN)
        assert env.action_manager.total_action_dim == ACTION_LEN

        robot = env.scene["robot"]
        actuator = robot.actuators[0]
        command = actuator.get_command(robot.data)

        # A stale goal history must be discarded only in the world being reset.
        # Two worlds keep theirs, so a reset that clobbered all of them (or none)
        # fails here rather than as a silently lumpy gait.
        actuator._bam_model.actuator.q_target_smooth = command.pos.clone() + 2.0
        actuator.reset(torch.tensor([0], device=env.device))
        actuator.compute(replace(command, position_target=command.pos.clone()))
        history = actuator._bam_model.actuator.q_target_smooth
        torch.testing.assert_close(history[0], command.pos[0])
        assert torch.all(history[1:] > command.pos[1:])

        # And the loop itself: 20 steps NaN-free with a live command, with one
        # world reset in the middle so the per-env goal masks are exercised while
        # the others keep running.
        env.reset(seed=7)
        for step in range(20):
            action = torch.zeros((4, ACTION_LEN), device=env.device)
            action[1, 0] = 0.1
            obs, reward, _, _, _ = env.step(action)
            actor = obs["actor"] if isinstance(obs, dict) else obs
            assert torch.isfinite(actor).all()
            assert torch.isfinite(reward).all()
            assert torch.isfinite(env.scene["robot"].data.joint_pos).all()
            if step == 9:
                env.reset(env_ids=torch.tensor([0], device=env.device))
    finally:
        env.close()
