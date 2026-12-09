#!/usr/bin/env python3
"""Capture consecutive `robot.state` frames while the policy drives, for an offline replay.

Neither the robot nor the network can answer this alone: given the observation robotd believes
it is sending, does the ONNX reproduce the targets robotd actually sent? Two consecutive frames
are enough — the first supplies the "previous action" block of the second one's observation, so
nothing internal has to be assumed.

    ./_capture_state.py --seconds 3 --guard-ma 8000 --out /tmp/frames.json
"""
import argparse
import json
import socket
import subprocess
import sys
import time

API_VERSION = 41


def open_robotd(path):
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.settimeout(5.0)
    s.connect(path)
    hello = {"jsonrpc": "2.0", "id": 0, "method": "hello",
             "params": {"api_version": API_VERSION}}
    s.sendall((json.dumps(hello) + "\n").encode())
    buf = b""
    while b"\n" not in buf:
        chunk = s.recv(65536)
        if not chunk:
            raise SystemExit("robotd closed the socket on hello")
        buf += chunk
    reply = json.loads(buf.split(b"\n")[0])
    if "error" in reply:
        raise SystemExit("hello refused: %s" % reply["error"])
    s.settimeout(None)
    return s


def rcall(sock, *a, timeout=60):
    return subprocess.run(("robotctl", "--robot-socket", sock) + a,
                          capture_output=True, text=True, timeout=timeout)


def trim(m):
    return dict(
        t=m.get("t"), policy=m.get("policy"), head=m.get("head"),
        gyro=m["imu"]["gyro"], gravity=m["safety"]["gravity"],
        joints=m["joints"], targets=m["targets"],
        velocities=m.get("velocities") or [],
        applied=m["move"]["applied"],
        currents=m["currents_ma"],
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--socket", default="/run/robotd.sock")
    ap.add_argument("--seconds", type=float, default=3.0)
    ap.add_argument("--guard-ma", type=float, default=8000.0)
    ap.add_argument("--out", default="/tmp/frames.json")
    a = ap.parse_args()

    s = open_robotd(a.socket)
    subscribe = {"jsonrpc": "2.0", "id": 1, "method": "robot.subscribe", "params": {}}
    s.sendall((json.dumps(subscribe) + "\n").encode())
    stream = s.makefile("rb")

    frames = []

    def next_frame():
        while True:
            line = stream.readline()
            if not line:
                return None
            if not line.startswith(b'{"'):
                continue
            try:
                note = json.loads(line)
            except Exception:
                continue
            if note.get("method") != "robot.state":
                continue
            try:
                return trim(note["params"])
            except Exception:
                continue

    for _ in range(20):
        f = next_frame()
        if f is None:
            raise SystemExit("stream ended during the pre-roll")
        frames.append(f)
    print("pre-roll %d frames, policy=%s, total %d mA"
          % (len(frames), frames[-1]["policy"], sum(frames[-1]["currents"])), flush=True)

    r = rcall(a.socket, "robot", "enable")
    print("enable rc=%d %s" % (r.returncode, (r.stdout + r.stderr).strip()), flush=True)

    enable_at = time.monotonic()
    stop = "window"
    peak = 0
    while time.monotonic() - enable_at < a.seconds:
        f = next_frame()
        if f is None:
            stop = "stream ended"
            break
        frames.append(f)
        total = sum(f["currents"])
        peak = max(peak, total)
        if total >= a.guard_ma:
            stop = "current %d mA >= %d" % (total, a.guard_ma)
            break

    elapsed = time.monotonic() - enable_at
    r = rcall(a.socket, "robot", "enable", "--off")
    print("disable rc=%d %s" % (r.returncode, (r.stdout + r.stderr).strip()), flush=True)
    print("captured %d frames in %.2f s, stopped on %s, peak %d mA"
          % (len(frames), elapsed, stop, peak), flush=True)

    with open(a.out, "w", encoding="utf-8") as fh:
        json.dump(frames, fh)
    print("wrote %s" % a.out, flush=True)


if __name__ == "__main__":
    sys.exit(main())
