"""Run the deployed policy headlessly against the actuator the policy was trained with.

`scripts/infer_policy.py` is the faithful rehearsal — it builds BAM M6 XL330 actuators through
`bam.mujoco.MujocoController`, which is what training's `BamActuator.edit_spec` turns the file's
position actuators into. Its own loop needs a viewer and `termios`, neither of which exists on
Windows, so this imports its construction and runs the loop itself.

    python policy_sim_bam.py <onnx> [--scale 1.0] [--vx 0.05] [--seconds 6]
"""
import argparse
import math
import sys
import types

import mujoco
import numpy as np

# infer_policy.py imports these at module scope for its keyboard reader; the reader is never
# built here, so empty stand-ins are enough to get at the actuator and policy code.
for _name in ("termios", "tty"):
    sys.modules.setdefault(_name, types.ModuleType(_name))
sys.path.insert(0, "scripts")
import infer_policy as ip  # noqa: E402

SCENE = "src/mjlab_microduck/robot/microduck/scene.xml"


def build(scale, kp_fw, vin, current_limit):
    bam = ip.load_bam_model(kp_fw, vin, current_limit)
    model, data, bam_ctrl, names = ip.load_mujoco_with_bam(
        SCENE, bam, 0.005, None, ip.BAM_VIN_MIN)
    return model, data, bam_ctrl, names


def trunk_tilt(model, data):
    body = 1
    up = data.xmat[body].reshape(3, 3).T @ np.array([0.0, 0.0, 1.0])
    return math.degrees(math.acos(max(-1.0, min(1.0, up[2]))))


def run(onnx, scale, vx, seconds, kp_fw, vin, current_limit, vyaw=0.0):
    model, data, bam_ctrl, names = build(scale, kp_fw, vin, current_limit)
    # The scene's first keyframe is INIT, which is every joint at zero — straight legs. A
    # walking policy is never handed that; STAND is the placement the training env resets to.
    kid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "STAND")
    if kid < 0:
        raise SystemExit("scene has no STAND keyframe")
    mujoco.mj_resetDataKeyframe(model, data, kid)
    policy = ip.PolicyInference(model, data, walking_onnx_path=onnx,
                               action_scale=scale, bam_ctrl=bam_ctrl,
                               new_cmd_obs=True)
    bam_ctrl.q_target[:] = data.qpos[bam_ctrl.qpos_indexes]
    mujoco.mj_forward(model, data)

    start = data.qpos[0:3].copy()
    print("start: z=%.4f tilt=%.1f deg" % (data.qpos[2], trunk_tilt(model, data)))

    tick = int(round(1.0 / (50.0 * model.opt.timestep)))
    policy.set_vel_cmd(vx, 0.0, vyaw)
    rows = []
    for i in range(int(seconds * 50)):
        action = policy.infer()
        policy.apply_action(action)
        for _ in range(tick):
            bam_ctrl.update()
            mujoco.mj_step(model, data)
        rows.append(dict(t=data.time, z=data.qpos[2], tilt=trunk_tilt(model, data),
                         pos=data.qpos[0:3].copy(),
                         q=data.qpos[7:7 + model.nu].copy()))
        if i % 25 == 0:
            print("  t=%4.1fs  z=%+.3f  tilt=%5.1f  amax=%5.3f  ctrl_max=%6.2f"
                  % (data.time, data.qpos[2], rows[-1]["tilt"], np.abs(action).max(),
                     np.abs(data.ctrl).max()))

    pos = np.array([r["pos"] for r in rows])
    tilt = np.array([r["tilt"] for r in rows])
    q = np.array([r["q"] for r in rows])
    travel = float(np.linalg.norm(pos[-1, 0:2] - start[0:2]))
    pp = np.degrees(q.max(axis=0) - q.min(axis=0))
    print("\nscale=%.2f vx=%.2f vyaw=%.2f  ->  travel %.3f m   tilt %.1f..%.1f deg  "
          "final z=%.3f  joint p-p max %.1f deg"
          % (scale, vx, vyaw, travel, tilt.min(), tilt.max(), pos[-1, 2], pp.max()))
    print("  joint p-p: " + " ".join("%.0f" % v for v in pp))
    return travel, pp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("onnx")
    ap.add_argument("--scale", type=float, nargs="+", default=[1.0])
    ap.add_argument("--vx", type=float, default=0.05)
    ap.add_argument("--vyaw", type=float, default=0.0)
    ap.add_argument("--seconds", type=float, default=6.0)
    ap.add_argument("--kp-fw", type=float, default=200.0)
    ap.add_argument("--vin", type=float, default=7.4)
    ap.add_argument("--current-limit", type=float, default=None)
    a = ap.parse_args()
    for s in a.scale:
        run(a.onnx, s, a.vx, a.seconds, a.kp_fw, a.vin, a.current_limit, a.vyaw)


if __name__ == "__main__":
    main()
