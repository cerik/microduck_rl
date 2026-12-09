"""Ask the deployed walking network directly what it does with a velocity command.

No simulator: build the documented 61-D observation for a robot standing upright at its
home pose and read the action back. If the action barely moves between vx=0 and vx=0.3,
the network is not the thing that will ever make this robot walk, whatever the scale.
"""
import sys

import numpy as np
import onnxruntime as ort

path = sys.argv[1] if len(sys.argv) > 1 else "doc_cerik/velstand.onnx"
sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
inp = sess.get_inputs()[0]
out = sess.get_outputs()[0]
print("input   %s %s" % (inp.name, inp.shape))
print("output  %s %s" % (out.name, out.shape))
print()


def observe(vx, vy=0.0, vyaw=0.0, gravity=(0.0, 0.0, -1.0), prev=None, head=(0, 0, 0, 0)):
    obs = np.zeros(61, dtype=np.float32)
    obs[0:3] = [0.0, 0.0, 0.0]          # gyro, trunk frame
    obs[3:6] = gravity                  # projected gravity
    obs[6:20] = 0.0                     # joint positions minus home
    obs[20:34] = 0.0                    # joint velocities
    obs[34:48] = 0.0 if prev is None else prev
    obs[48:51] = [vx, vy, vyaw]
    obs[51:55] = head
    return obs.reshape(1, 61)


def act(obs):
    return sess.run([out.name], {inp.name: obs})[0].reshape(-1)


print("per joint, radians, home pose + upright + no previous action")
print("%-28s %8s %8s %8s %8s" % ("command", "|a|", "max|a|", "at 0.5x", "at 0.9x"))
for label, kw in [
    ("vx=0.00 (stand)", dict(vx=0.0)),
    ("vx=0.05", dict(vx=0.05)),
    ("vx=0.15", dict(vx=0.15)),
    ("vx=0.30 (full stick)", dict(vx=0.30)),
    ("vyaw=1.5 rad/s", dict(vx=0.0, vyaw=1.5)),
    ("vx=-0.30", dict(vx=-0.30)),
]:
    a = act(observe(**kw))
    print("%-28s %8.3f %8.3f %8.3f %8.3f"
          % (label, np.linalg.norm(a), np.abs(a).max(),
             0.5 * np.abs(a).max(), 0.9 * np.abs(a).max()))

print("\naction vector, radians (policy order, mouth excluded):")
for label, kw in [("vx=0.00", dict(vx=0.0)), ("vx=0.30", dict(vx=0.30))]:
    a = act(observe(**kw))
    print("  %-8s " % label + " ".join("%+6.3f" % v for v in a))
    print("  %-8s " % "deg" + " ".join("%+6.1f" % np.degrees(v) for v in a))

print("\nfeedback: two identical actions in a row (previous action = itself)")
a0 = act(observe(vx=0.30))
a1 = act(observe(vx=0.30, prev=a0))
a2 = act(observe(vx=0.30, prev=a1))
for i, a in enumerate((a0, a1, a2)):
    print("  step %d  |a| %6.3f  max|a| %6.3f  deg %s"
          % (i, np.linalg.norm(a), np.abs(a).max(),
             " ".join("%+5.1f" % np.degrees(v) for v in a)))
