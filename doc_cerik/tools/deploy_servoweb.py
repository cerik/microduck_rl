"""Put the servo bench console on the robot and leave it running at 1 Mbps.

    python deploy_servoweb.py            # copy, then restart the server
    python deploy_servoweb.py --no-restart

Three things this script knows that a manual `scp` does not:

  * **`--baud 1000000` matches what the servos run at.** `server.py` already defaults to
    that rate, so passing it is belt and braces — but a rate mismatch is the one failure
    that looks like a wiring fault: the console reports "0 of 15 online" with no error
    that would suggest the rate.
  * **`model/` and `poses/` are subdirectories.** `server.py` joins those names onto its own
    directory, so files uploaded flat give a page that loads with an empty 3D view.
  * **`imu_bus.py` and `imu_bridge.py` are imported lazily**, inside the IMU handlers, so a
    missing one costs the IMU tab and nothing else — again with no error at startup.

The board's image has no pip. The four imports `server.py` needs come from apt:
`python3-serial python3-starlette python3-uvicorn python3-numpy`.
"""
import argparse
import os
import sys
import time

import paramiko

HOST, USER, PASS = "192.168.0.9", "user", "user"
SRC = r"E:\Work\Microduck\microduck-replica\tools\servo-web"
DEST = "/home/user/servo-web"
PORT, HTTP_PORT, BAUD = "/dev/ttyS2", 8080, 1000000

# Everything `server.py` reaches for at runtime, plus the two pose files the console offers.
FILES = [
    "server.py", "feetech.py", "imu_bus.py", "imu_bridge.py",
    "index.html", "imu_attitude.js", "directions.json",
    "model/model.json",
    "model/meshes.bin",
    "model/NOTICE.md",
    "poses/站-2026-09-20.json",
    "poses/缩-2026-09-20.json",
    # `index.html` resolves "three" through the import map; without these the module import
    # fails and the page is inert (no WebSocket, no controls) with nothing shown on screen.
    "vendor/three.module.js",
    "vendor/addons/controls/OrbitControls.js",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-restart", action="store_true")
    a = ap.parse_args()

    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    client.connect(HOST, username=USER, password=PASS, timeout=20,
                   allow_agent=False, look_for_keys=False)
    try:
        def run(cmd, timeout=120):
            _, out, err = client.exec_command(cmd, timeout=timeout)
            return (out.read().decode("utf-8", "replace")
                    + err.read().decode("utf-8", "replace")).strip()

        def spawn(cmd):
            """Start a daemon without waiting for EOF.

            `cmd &` leaves the forked subshell holding the channel's stdout open for as long
            as the daemon lives, so `out.read()` here never returns; close the channel and
            confirm liveness by polling the port afterwards instead.
            """
            _, out, _ = client.exec_command(cmd, timeout=10)
            time.sleep(2)
            out.channel.close()

        run("mkdir -p %s/model %s/poses %s/vendor/addons/controls" % (DEST, DEST, DEST))
        sftp = client.open_sftp()
        try:
            for name in FILES:
                local = os.path.join(SRC, name.replace("/", os.sep))
                remote = "%s/%s" % (DEST, name)
                if not os.path.isfile(local):
                    print("  missing locally: %s" % name)
                    continue
                sftp.put(local, remote)
                print("  %-26s %9d bytes" % (name, os.path.getsize(local)))
        finally:
            sftp.close()

        if a.no_restart:
            return 0

        # Stop by pattern, not by PID: the pid changes every restart and a stale one would
        # leave the old process holding the bus, which reads as "no servos answer".
        run("pkill -f 'server.py --port' || true")
        time.sleep(1)
        spawn("cd %s && setsid nohup python3 server.py --port %s --baud %d --http-port %d "
              "> /tmp/servo-web.log 2>&1 < /dev/null &" % (DEST, PORT, BAUD, HTTP_PORT))
        time.sleep(6)

        print("\n=== listening ===")
        print(run("ss -lptn 2>/dev/null | grep %d || echo '(nothing on %d)'"
                  % (HTTP_PORT, HTTP_PORT)))
        print("=== version + servo count ===")
        print(run("curl -s -m 8 http://127.0.0.1:%d/api/info | head -c 120" % HTTP_PORT))
        print("=== model asset ===")
        print(run("curl -s -o /dev/null -w '%%{http_code} %%{size_download}\\n' "
                  "-m 10 http://127.0.0.1:%d/model/meshes.bin" % HTTP_PORT))
        print("=== bus scan ===")
        print(run("grep -a -m1 'scan' /tmp/servo-web.log || tail -n 3 /tmp/servo-web.log"))
    finally:
        client.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
