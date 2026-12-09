"""Replay robotd's own observation through the ONNX and compare with the targets it sent.

For each consecutive pair of captured frames, build the 61-D observation from the *second*
frame's sensors plus the previous action recovered from the *first* frame's targets, run the
network, and compare against `home + scale * action` — which is what the second frame's
targets should be.

Two things make this a real check rather than a restatement:

  * the previous action is not assumed, it is inverted out of the previous targets;
  * the scale used for that inversion is the one in the config, and the comparison is done
    per joint, so a single wrong block shows up as one joint disagreeing while the rest agree.

    python check_obs.py frames.json velstand.onnx --scale 0.6 --after 2.0
"""
import argparse
import json
import math

import numpy as np
import onnxruntime as ort

WIRE = ["left_hip_yaw", "left_hip_roll", "left_hip_pitch", "left_knee", "left_ankle",
        "neck_pitch", "head_pitch", "head_yaw", "head_roll", "mouth",
        "right_hip_yaw", "right_hip_roll", "right_hip_pitch", "right_knee", "right_ankle"]
MOUTH = 9
HOME = np.array([0.0, -0.0873, -0.4579, -0.0049, 0.4530, 0.3491, 0.3491,
                 0.0, 0.0, 0.0, 0.0, 0.0873, 0.4579, 0.0049, -0.4530])
POLICY_SLOTS = [j for j in range(15) if j != MOUTH]


def policy_joints(values):
    return np.array([values[j] for j in POLICY_SLOTS])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("frames")
    ap.add_argument("onnx")
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--after", type=float, default=2.0,
                    help="skip this many seconds after enable — the soft start multiplies "
                         "the scale until it finishes, and that multiplier is not observable")
    a = ap.parse_args()

    frames = json.load(open(a.frames, encoding="utf-8"))
    enabled = [i for i, f in enumerate(frames) if f["policy"] == "walk"]
    if not enabled:
        raise SystemExit("no frame reports policy=walk — the policy never drove")
    first = enabled[0]
    t0 = frames[first]["t"]
    print("frames %d, policy=walk from index %d (%d of them), t0=%.3f"
          % (len(frames), first, len(enabled), t0))

    sess = ort.InferenceSession(a.onnx, providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0].name
    outp = sess.get_outputs()[0].name

    print("frames %d, policy=walk from index %d (%d of them), t0=%.3f"
          % (len(frames), first, len(enabled), t0))
    worst = 0.0
    checked = 0
    for i in range(first + 1, len(frames)):
        prev, cur = frames[i - 1], frames[i]
        if cur["policy"] != "walk" or prev["policy"] != "walk":
            continue
        # The soft start multiplies the action scale by a factor that ramps to 1 and is not
        # observable from a frame, so only frames past it can be inverted exactly.
        if cur["t"] - t0 < a.after:
            continue
        # The previous action, inverted out of the previous targets.
        prev_action = policy_joints(np.array(prev["targets"]) - HOME) / a.scale

        obs = np.zeros(61, dtype=np.float32)
        obs[0:3] = cur["gyro"]
        obs[3:6] = cur["gravity"]
        obs[6:20] = policy_joints(np.array(cur["joints"]) - HOME)
        obs[20:34] = policy_joints(cur["velocities"])
        obs[34:48] = prev_action
        obs[48:51] = cur["applied"]
        obs[51:55] = cur["head"]
        predicted = sess.run([outp], {inp: obs.reshape(1, 61)})[0].reshape(-1)
        actual = policy_joints(np.array(cur["targets"]) - HOME) / a.scale

        err = float(np.abs(predicted - actual).max())
        worst = max(worst, err)
        checked += 1
        if checked <= 3 or err > 0.02:
            print("  frame %3d  err %.5f rad (%.2f deg)  |pred| %.3f  |actual| %.3f"
                  % (i, err, math.degrees(err),
                     np.abs(predicted).max(), np.abs(actual).max()))
            if err > 0.02:
                print("    predicted " + " ".join("%+6.3f" % v for v in predicted))
                print("    actual    " + " ".join("%+6.3f" % v for v in actual))

    if not checked:
        raise SystemExit("no consecutive policy frames to compare")
    print("\nchecked %d frame pairs, worst |predicted - actual| = %.5f rad (%.2f deg)"
          % (checked, worst, math.degrees(worst)))
    print("VERDICT: " + ("observation pipeline reproduces robotd's targets"
                         if worst < 0.02 else
                         "MISMATCH — robotd's observation is not what the network expects"))


if __name__ == "__main__":
    main()
