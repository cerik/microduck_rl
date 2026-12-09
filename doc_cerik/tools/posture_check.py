"""Reproduce robotd's posture verdict from a live monitor frame.

Mirrors robotd/src/posture.rs: the trunk height above the feet is the mean of the two
foot sites in the trunk frame, rotated into the world by the IMU attitude and read off
its vertical component; the ratio is against the model's standing trunk height, which
is that same quantity at HOME with an identity attitude.
"""
import json
import math
import subprocess
import sys

import mujoco
import numpy as np

XML = r"E:\Work\Microduck\microduck_rl\src\mjlab_microduck\robot\microduck\robot_walk.xml"
WIRE = ["left_hip_yaw", "left_hip_roll", "left_hip_pitch", "left_knee", "left_ankle",
        "neck_pitch", "head_pitch", "head_yaw", "head_roll", "mouth",
        "right_hip_yaw", "right_hip_roll", "right_hip_pitch", "right_knee", "right_ankle"]
HOME = dict(zip(WIRE, [0.0, -0.0873, -0.4579, -0.0049, 0.4530, 0.3491, 0.3491,
                        0.0, 0.0, 0.0, 0.0, 0.0873, 0.4579, 0.0049, -0.4530]))


def feet_in_trunk(angles):
    m = mujoco.MjModel.from_xml_path(XML)
    d = mujoco.MjData(m)
    d.qpos[:] = 0.0
    d.qpos[3] = 1.0
    d.qpos[2] = 0.3
    for j in range(m.njnt):
        nm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j)
        if nm in angles and nm != "mouth":
            d.qpos[m.jnt_qposadr[j]] = angles[nm]
    mujoco.mj_forward(m, d)
    out = []
    for site in ("left_foot", "right_foot"):
        sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, site)
        # site position in the trunk frame
        R = d.xmat[1].reshape(3, 3)
        out.append(R.T @ (d.site_xpos[sid] - d.xpos[1]))
    return np.mean(out, axis=0)


def rot(q, v):
    w, x, y, z = q
    n = math.sqrt(w * w + x * x + y * y + z * z)
    w, x, y, z = w / n, x / n, y / n, z / n
    R = np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])
    return R @ np.asarray(v)


STANDING = -rot([1, 0, 0, 0], feet_in_trunk(HOME))[2]
print("model standing trunk height: %.4f m" % STANDING)

raw = sys.argv[1] if len(sys.argv) > 1 else None
if raw is None:
    p = subprocess.run(["robotctl", "monitor", "--json"], capture_output=True, text=True)
    print("run this on the board; pass a frame from Windows instead", file=sys.stderr)
    sys.exit(1)
if raw.lstrip().startswith("{"):
    frame = json.loads(raw)
else:
    with open(raw, encoding="utf-8") as fh:
        frame = json.load(fh)
angles = dict(zip(WIRE, frame["joints"]))
feet = feet_in_trunk(angles)
q = frame["imu"]["quat"]
height = -rot(q, feet)[2]
ratio = height / STANDING
up = rot(q, [0.0, 0.0, 1.0])
tilt = math.degrees(math.acos(max(-1.0, min(1.0, up[2]))))

if tilt > 45.0:
    verdict = "Lying"
elif ratio < 0.50:
    verdict = "Seated  <-- init 会掉进坐姿"
elif ratio > 0.80:
    verdict = "Standing"
else:
    verdict = "Unsure (也会回 home)"

print("height = %.4f m   ratio = %.1f%%   tilt = %.1f deg" % (height, 100 * ratio, tilt))
print("verdict = %s" % verdict)
print()
print("需要 height_ratio >= 0.50（现在 %.1f%%，%s）" % (
    100 * ratio, "够了" if ratio >= 0.50 else "还差 %.1f 个百分点" % (50 - 100 * ratio)))
print("  提高办法：机身更竖直（倾斜越小竖直分量越大）、腿伸得更直")
