#!/usr/bin/env python3
"""Split the tracking shortfall into an amplitude part and a lag part, per joint.

`gap` on its own cannot say which of two things is wrong. A servo that is commanded 11 deg and
reaches 4 deg could be **too weak** (follows the target, but only a third of the way -- stiffness,
torque or saturation) or **too slow** (follows the whole target, but late -- bandwidth or bus
latency). The fix is different in each case, so the aggregate number is not actionable.

Regressing the achieved position on the *lag-corrected* target separates them: the slope is what
survives after the lag is taken out. Slope ~1 with a real lag is bandwidth; slope << 1 with no lag
is a strength problem.

    ./gap_analysis.py /tmp/frames.json --after 2.0
"""
import argparse
import json
import sys

import numpy as np

WIRE = ["left_hip_yaw", "left_hip_roll", "left_hip_pitch", "left_knee", "left_ankle",
        "neck_pitch", "head_pitch", "head_yaw", "head_roll", "mouth",
        "right_hip_yaw", "right_hip_roll", "right_hip_pitch", "right_knee", "right_ankle"]
MOUTH = 9
HOME = np.array([0.0, -0.0873, -0.4579, -0.0049, 0.4530, 0.3491, 0.3491,
                 0.0, 0.0, 0.0, 0.0, 0.0873, 0.4579, 0.0049, -0.4530])
SLOTS = [j for j in range(15) if j != MOUTH]
NAMES = [WIRE[j] for j in SLOTS]
HOME14 = HOME[SLOTS]


def pick(frames):
    return np.array([[f["joints"][j] for j in SLOTS] for f in frames]), \
           np.array([[f["targets"][j] for j in SLOTS] for f in frames]), \
           np.array([[f["currents"][j] for j in SLOTS] for f in frames])


def slope(y, x):
    x = x - x.mean()
    d = float((x * x).sum())
    return float((x * (y - y.mean())).sum()) / d if d > 1e-12 else float("nan")


def best_lag(joint, target, span=6):
    """Lag in ticks that best lines the target up with what the joint actually did."""
    n = len(joint)
    if n <= span * 2:
        return 0, float("nan")
    hi = -2.0
    best = (0, float("nan"))
    for lag in range(-span, span + 1):
        a = joint[max(0, lag):n + min(0, lag)]
        b = target[max(0, -lag):n - max(0, lag)]
        if len(a) < 8 or a.std() < 1e-9 or b.std() < 1e-9:
            continue
        r = float(np.corrcoef(a, b)[0, 1])
        if r > hi:
            hi, best = r, (lag, r)
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("frames")
    ap.add_argument("--after", type=float, default=2.0,
                    help="skip this many seconds after the first walk frame -- the soft start "
                         "shrinks the target amplitude until it finishes")
    a = ap.parse_args()

    frames = json.load(open(a.frames, encoding="utf-8"))
    walk = [i for i, f in enumerate(frames) if f["policy"] == "walk"]
    if not walk:
        raise SystemExit("no frame reports policy=walk -- the policy never drove")
    t0 = frames[walk[0]]["t"]
    kept = [frames[i] for i in walk if frames[i]["t"] - t0 >= a.after]
    if len(kept) < 12:
        raise SystemExit("only %d walk frames after %.1f s -- capture for longer"
                         % (len(kept), a.after))

    dt = float(np.median(np.diff([f["t"] for f in kept])))
    J, T, C = pick(kept)
    jd, td = J - HOME14, T - HOME14

    print("frames %d (%d walk, %d analysed), %.1f Hz, currents mean %d mA peak %d mA"
          % (len(frames), len(walk), len(kept), 1.0 / dt, C.sum(1).mean(), C.sum(1).max()))
    print()
    print("%-16s %7s %7s %7s %7s %5s %6s %6s"
          % ("joint", "tgt pp", "act pp", "gap pk", "gap rms", "lag", "slope", "lag-corr"))
    print("%-16s %7s %7s %7s %7s %5s %6s %6s"
          % ("", "deg", "deg", "deg", "deg", "ms", "", "slope"))

    rows = []
    for k, name in enumerate(NAMES):
        j, t = jd[:, k], td[:, k]
        gap = np.degrees(t - j)
        lag, _ = best_lag(j, t)
        shifted = np.roll(t, lag)
        rows.append((name, np.degrees(t.max() - t.min()), np.degrees(j.max() - j.min()),
                     np.abs(gap).max(), float(np.sqrt((gap ** 2).mean())),
                     lag * dt * 1000.0, slope(j, t), slope(j[8:-8], shifted[8:-8]) if lag else float("nan")))

    for name, tpp, app, gpk, grms, lagms, sl, slc in rows:
        print("%-16s %7.1f %7.1f %7.1f %7.1f %5.0f %6.2f %6.2f"
              % (name, tpp, app, gpk, grms, lagms, sl, slc))

    print()
    print("%-16s %7s %7s %7s %7s" % ("servo frame", "mean", "peak", "hottest", ""))
    cur = C.mean(0)
    print("%-16s %7d %7d %7s" % ("current mA", int(cur.sum()), int(C.sum(1).max()),
                                 NAMES[int(cur.argmax())]))

    moving = [r for r in rows if r[1] > 1.0]
    if not moving:
        print("\nVERDICT: no joint moved more than 1 deg -- nothing to attribute")
        return 0
    slopes = np.array([r[6] for r in moving if np.isfinite(r[6])])
    corr = np.array([r[7] for r in moving if np.isfinite(r[7])])
    print("\nVERDICT: %d moving joints, slope %.2f (median)%.1f"
          % (len(moving), float(np.median(slopes)),
             ""))
    if len(corr):
        print("         lag-corrected slope %.2f (median), best lags %s ms"
              % (float(np.median(corr)),
                 ", ".join("%.0f" % r[5] for r in moving if np.isfinite(r[5]))))
    print("         slope ~1 => the joint follows the whole target, just late (bandwidth).")
    print("         slope << 1 => it only gets part way whatever the lag (strength).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
