#!/usr/bin/env python3
"""Enable the policy for a bounded window and abort on current or attitude.

Runs ON the robot so the watchdog is not at the mercy of the SSH link. Two things
matter for it to be worth anything:

  * `stdbuf -oL` on the monitor, so frames arrive as they are produced. Piped, the
    monitor block-buffers and the watchdog reacts to a stale frame instead.
  * A sustained-current guard as well as an instant one, so a spike is allowed but
    a real overload is not.

`--push` drives a twist for part of the window. `robotd` arms a 500 ms deadman on
the twist, so it is resent at 10 Hz and always followed by zeros — a watchdog that
is killed cannot leave the robot walking.

    ./policy_watch.py [seconds] [--dry] [--push 0.05,0,0] [--push-after 1.5]
"""
import argparse
import json
import math
import socket
import subprocess
import sys
import threading
import time

I_TOTAL_TRIP = 9000      # mA across 15 joints, instant
I_SUSTAINED = 6500       # mA ...
SUSTAINED_S = 0.5        # ... held for this long
I_JOINT_TRIP = 3000      # mA on one joint, instant
TILT_TRIP = 30.0         # deg off vertical

ROBOTD = "/run/robotd.sock"
API_VERSION = 41
PUSH_HZ = 10.0           # the deadman is 500 ms; the pad sends at 10 Hz
LEGS = {0, 1, 2, 3, 4, 10, 11, 12, 13, 14}   # the wire order's leg joints


def parse_args():
    p = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("seconds", nargs="?", type=float, default=6.0,
                   help="length of the enabled window")
    p.add_argument("--dry", action="store_true",
                   help="measure the pre-roll and stop before enabling")
    p.add_argument("--instant", type=int, default=I_TOTAL_TRIP,
                   help="mA across 15 joints, immediate abort")
    p.add_argument("--joint", type=int, default=I_JOINT_TRIP,
                   help="mA on any one joint, immediate abort")
    p.add_argument("--sustained", type=int, default=I_SUSTAINED,
                   help="mA across 15 joints, abort if held")
    p.add_argument("--sustained-s", type=float, default=SUSTAINED_S)
    p.add_argument("--push", metavar="VX,VY,VYAWDEG",
                   help="twist to feed once the window is open")
    p.add_argument("--push-after", type=float, default=1.5,
                   help="seconds after enable to start pushing")
    p.add_argument("--push-for", type=float,
                   help="seconds to hold the twist; fills the window by default")
    p.add_argument("--ramp", type=float, default=0.8,
                   help="seconds to ramp the twist up and back down")
    p.add_argument("--on-abort", choices=("hold", "relax"), default="hold",
                   help="hold freezes the joints where they are, relax cuts torque and "
                        "the robot collapses — which on a table costs another lift")
    p.add_argument("--socket", default=ROBOTD,
                   help="robotd's socket — point it elsewhere to drive a simulated body")
    p.add_argument("--out", metavar="FILE",
                   help="write every captured frame here as JSON, for analysis off the robot")
    return p.parse_args()


OPT = parse_args()
DUR = OPT.seconds


def rcall(*a, timeout=30):
    return subprocess.run(("robotctl", "--robot-socket", OPT.socket) + a,
                          capture_output=True, text=True, timeout=timeout)

def rp(q):
    w, x, y, z = q
    n = math.sqrt(w * w + x * x + y * y + z * z)
    w, x, y, z = w / n, x / n, y / n, z / n
    roll = math.degrees(math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)))
    pitch = math.degrees(math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x)))))
    return roll, pitch


def twist_of(spec):
    """`vx,vy,vyaw` from the command line. Yaw is degrees per second, for the operator."""
    parts = [float(x) for x in spec.replace(",", " ").split()]
    if len(parts) != 3:
        raise SystemExit("--push wants three numbers: vx,vy,vyaw_deg")
    return [parts[0], parts[1], math.radians(parts[2])]


class Pusher:
    """Feed `robot.move` at 10 Hz on a connection of its own.

    The last thing it does on that socket is send zeros, on every path including an
    abort. The deadman would stop the robot anyway half a second later, but a `relax`
    that cuts torque under a live twist is not the same as the policy being told to
    stand still first.
    """

    def __init__(self, goal, ramp, hold, socket_path):
        self.goal = goal
        self.ramp = max(0.05, ramp)
        self.hold = max(0.0, hold)
        self.socket_path = socket_path
        self.stop = threading.Event()
        self.sent = [0.0, 0.0, 0.0]
        self.frames = 0
        self.error = None
        self.at = None

    def _connect(self):
        return open_robotd(self.socket_path)

    def _write(self, s, v):
        request = {"jsonrpc": "2.0", "method": "robot.move",
                   "params": {"vx": v[0], "vy": v[1], "vyaw": v[2]}}
        s.sendall((json.dumps(request) + "\n").encode())
        self.sent = v
        self.frames += 1

    def run(self):
        try:
            s = self._connect()
        except Exception as e:
            self.error = "could not reach robotd: %s" % e
            return
        self.at = time.monotonic()
        total = self.hold + 2.0 * self.ramp
        try:
            while not self.stop.is_set():
                t = time.monotonic() - self.at
                if t >= total:
                    break
                k = max(0.0, min(t / self.ramp, (total - t) / self.ramp, 1.0))
                self._write(s, [g * k for g in self.goal])
                self.stop.wait(1.0 / PUSH_HZ)
        except Exception as e:
            self.error = "send failed: %s" % e
        finally:
            try:
                for _ in range(5):
                    self._write(s, [0.0, 0.0, 0.0])
                    time.sleep(1.0 / PUSH_HZ)
            except Exception as e:
                if self.error is None:
                    self.error = "could not zero the twist: %s" % e
            s.close()


frames = []
stop = threading.Event()


def open_robotd(path, hello=True):
    """A connection to robotd, past the version handshake."""
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.settimeout(5.0)
    s.connect(path)
    if hello:
        request = {"jsonrpc": "2.0", "id": 0, "method": "hello",
                   "params": {"api_version": API_VERSION}}
        s.sendall((json.dumps(request) + "\n").encode())
        buf = b""
        while b"\n" not in buf:
            chunk = s.recv(65536)
            if not chunk:
                raise RuntimeError("robotd closed the socket on hello")
            buf += chunk
        reply = json.loads(buf.split(b"\n")[0])
        if "error" in reply:
            raise RuntimeError("hello refused: %s" % reply["error"])
    s.settimeout(None)
    return s


def reader():
    """Subscribe to `robot.state` at whatever rate the control loop produces.

    This used to shell out to `robotctl monitor --json`, which runs at 9-10 fps on this
    board — slow enough that a divergence doubling the current inside one frame was
    reported after it had already happened. `robot.subscribe` carries an optional `hz`
    and pushes **every tick** when it is absent, so ask for nothing.
    """
    try:
        s = open_robotd(OPT.socket)
    except Exception as e:
        print("watchdog blind: %s" % e, flush=True)
        return
    subscribe = {"jsonrpc": "2.0", "id": 1, "method": "robot.subscribe", "params": {}}
    try:
        s.sendall((json.dumps(subscribe) + "\n").encode())
        with s, s.makefile("rb") as stream:
            for line in stream:
                if stop.is_set():
                    break
                if not line.startswith(b'{"'):
                    continue
                try:
                    note = json.loads(line)
                except Exception:
                    continue
                if note.get("method") != "robot.state":
                    continue
                m = note.get("params") or {}
                try:
                    cur = m["currents_ma"]
                    roll, pitch = rp(m["imu"]["quat"])
                    g = m["safety"]["gravity"]
                    tilt = math.degrees(math.acos(max(-1.0, min(1.0, -g[2]))))
                    frames.append(dict(
                        t=time.monotonic(), policy=m["policy"],
                        limp=m["safety"]["limp"],
                        total=sum(cur), worst=max(cur), worst_i=cur.index(max(cur)),
                        roll=roll, pitch=pitch, tilt=tilt,
                        ox=m["odom"]["position"][0], oy=m["odom"]["position"][1],
                        yaw=m["odom"]["yaw"],
                        joints=list(m["joints"]),
                        targets=list(m["targets"]),
                        applied=list(m["move"]["applied"]),
                        gap=max(abs(a - b) for a, b in
                                zip(m["targets"], m["joints"])) * 57.29578,
                    ))
                except Exception:
                    continue
    except Exception as e:
        print("watchdog stopped reading: %s" % e, flush=True)


th = threading.Thread(target=reader, daemon=True)
th.start()
time.sleep(1.0)
pre = len(frames)
span = (frames[-1]["t"] - frames[0]["t"]) if len(frames) > 1 else 0.0
print("pre-roll: %d frames in %.2f s (%.1f fps)"
      % (pre, span, pre / max(0.001, span)), flush=True)

if OPT.dry:
    print("dry: %d frames, nothing was enabled" % pre, flush=True)
    stop.set()
    th.join(timeout=3)
    sys.exit(0)

pusher = None
if OPT.push:
    hold = OPT.push_for
    if hold is None:
        hold = max(0.0, DUR - OPT.push_after - 2.0 * max(0.05, OPT.ramp))
    pusher = Pusher(twist_of(OPT.push), OPT.ramp, hold, OPT.socket)
    print("push %s — full amplitude for %.1f s after a %.1f s ramp, starting %.1f s in"
          % (OPT.push, hold, max(0.05, OPT.ramp), OPT.push_after), flush=True)

enable_at = time.monotonic()
r = rcall("robot", "enable")
print("enable rc=%d out=%s" % (r.returncode, (r.stdout + r.stderr).strip()), flush=True)

push_thread = None
abort = None
joint_trip = False
trip_current = 0.0
over_since = None
deadline = enable_at + DUR
while time.monotonic() < deadline:
    time.sleep(0.02)
    if pusher and push_thread is None and time.monotonic() >= enable_at + OPT.push_after:
        push_thread = threading.Thread(target=pusher.run, daemon=True)
        push_thread.start()
    rows = [f for f in frames if f["t"] >= enable_at]
    if not rows:
        continue
    f = rows[-1]
    if f["total"] >= OPT.instant:
        abort = "total %.0f mA >= %d" % (f["total"], OPT.instant)
    elif f["worst"] >= OPT.joint:
        joint_trip = True
        abort = "joint #%d %.0f mA >= %d" % (f["worst_i"], f["worst"], OPT.joint)
    elif f["tilt"] >= TILT_TRIP:
        abort = "tilt %.1f deg >= %.0f" % (f["tilt"], TILT_TRIP)
    elif f["total"] >= OPT.sustained:
        over_since = over_since or f["t"]
        if f["t"] - over_since >= OPT.sustained_s:
            abort = "total >= %d mA for %.2f s" % (OPT.sustained, f["t"] - over_since)
    else:
        over_since = None
    if abort:
        trip_current = f["total"]
        break

stop_at = time.monotonic()
if pusher:
    pusher.stop.set()
    if push_thread:
        push_thread.join(timeout=3.0)
    print("push stopped — %d frames sent, last %s%s"
          % (pusher.frames,
             ["%.3f" % v for v in pusher.sent],
             "" if pusher.error is None else "  ERROR: " + pusher.error), flush=True)
if abort:
    if OPT.on_abort == "relax":
        print("ABORT: %s -> relax" % abort, flush=True)
        r = rcall("robot", "relax", "--yes", timeout=60)
    else:
        # Hand the pose back to position control *only* when the servos are not already
        # fighting. `enable --off` freezes every joint where it is, so on a robot that is
        # diverging it pins all fifteen at full torque — measured 57 772 mA once, against
        # 14 131 mA at the moment of the trip. Collapsing is the cheaper outcome.
        if joint_trip or trip_current >= OPT.sustained:
            print("ABORT: %s -> relax (current is already high)" % abort, flush=True)
            r = rcall("robot", "relax", "--yes", timeout=60)
        else:
            print("ABORT: %s -> enable --off (holding)" % abort, flush=True)
            r = rcall("robot", "enable", "--off", timeout=60)
            held_from = time.monotonic()
            time.sleep(0.8)
            rest = [f for f in frames if f["t"] >= held_from]
            peak = max((f["total"] for f in rest), default=0)
            if peak >= OPT.sustained:
                print("  still %d mA while holding -> relax" % peak, flush=True)
                r = rcall("robot", "relax", "--yes", timeout=60)
            else:
                print("  holding at %d mA — the pose is kept" % peak, flush=True)
else:
    print("completed %.1f s -> enable --off" % (stop_at - enable_at), flush=True)
    r = rcall("robot", "enable", "--off")
print("stop rc=%d out=%s" % (r.returncode, (r.stdout + r.stderr).strip()), flush=True)
time.sleep(0.5)
stop.set()
th.join(timeout=3)

run = [f for f in frames if enable_at <= f["t"] <= stop_at]
print("\nframes: total %d, pre-roll %d, in-run %d  (%.1f fps in run)"
      % (len(frames), pre, len(run), len(run) / max(0.001, stop_at - enable_at)), flush=True)
if not run:
    print("no frames captured during the run -- the watchdog was blind", flush=True)
    sys.exit(2)

tot = [r["total"] for r in run]
wst = [r["worst"] for r in run]
tilt = [r["tilt"] for r in run]
gap = [r["gap"] for r in run]
print("  duration   %.2f s" % (stop_at - enable_at))
print("  total      peak %6.0f mA  mean %6.0f  last %6.0f   >5A:%d  >6.5A:%d  >9A:%d"
      % (max(tot), sum(tot) / len(tot), tot[-1],
         sum(1 for x in tot if x > 5000), sum(1 for x in tot if x > 6500),
         sum(1 for x in tot if x > 9000)))
print("  one joint  peak %6.0f mA (#%d)  >3A:%d"
      % (max(wst), run[wst.index(max(wst))]["worst_i"], sum(1 for x in wst if x > 3000)))
print("  tilt       peak %6.1f deg  mean %6.1f  last %6.1f"
      % (max(tilt), sum(tilt) / len(tilt), tilt[-1]))
print("  |target-measured|  peak %5.2f deg  mean %5.2f  last %5.2f"
      % (max(gap), sum(gap) / len(gap), gap[-1]))
print("  policy labels %s   limp seen %s"
      % (sorted({r["policy"] for r in run}), any(r["limp"] for r in run)))
print("  roll/pitch  last %+.2f / %+.2f deg" % (run[-1]["roll"], run[-1]["pitch"]))
travel = math.hypot(run[-1]["ox"] - run[0]["ox"], run[-1]["oy"] - run[0]["oy"])
print("  odom        %+.3f m travelled, yaw %+.1f deg; body tilt moved %s"
      % (travel, math.degrees(run[-1]["yaw"] - run[0]["yaw"]),
         "%.2f deg p-p" % (max(tilt) - min(tilt))))
if pusher and pusher.at:
    end = pusher.at + pusher.hold + 2.0 * pusher.ramp
    for label, lo, hi in (("before push", enable_at, pusher.at),
                          ("while pushing", pusher.at, end),
                          ("after push", end, stop_at)):
        seg = [f for f in run if lo <= f["t"] < hi]
        if not seg:
            continue
        st = [f["total"] for f in seg]
        tg = [f["tilt"] for f in seg]
        d = math.hypot(seg[-1]["ox"] - seg[0]["ox"], seg[-1]["oy"] - seg[0]["oy"])
        print("  %-13s %5.2f s  mean %6.0f mA  peak %6.0f  tilt %5.1f pp  moved %5.3f m"
              % (label, seg[-1]["t"] - seg[0]["t"], sum(st) / len(st), max(st),
                 max(tg) - min(tg), d))
        n_j = len(seg[0]["joints"])
        pp = [max(f["joints"][j] for f in seg) - min(f["joints"][j] for f in seg)
              for j in range(n_j)]
        print("    joint p-p (deg): "
              + " ".join("%s%.0f" % ("*" if j in LEGS else " ", math.degrees(pp[j]))
                         for j in range(n_j)))
n = len(tot)
print("  trajectory: " + " ".join("%.0f" % tot[i] for i in range(0, n, max(1, n // 20))))

if OPT.out:
    with open(OPT.out, "w", encoding="utf-8") as fh:
        json.dump(frames, fh)
    print("  wrote %s (%d frames)" % (OPT.out, len(frames)))
