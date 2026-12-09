"""Run commands on the robot over SSH with a password, for when the reflashed image has no key.

    python rsh.py "uname -a" "ls /dev/ttyS2"

Every reflash throws away `~/.ssh/authorized_keys`, and the USB-C serial console only exists on
an image that had `usb-console.service` installed — which a fresh flash does not. Until a key is
reinstalled, the password in the image profile is the only way in, and `ssh` cannot be handed
one without a TTY.
"""
import sys

import paramiko

HOST = "192.168.0.9"
USER = "user"
PASS = "user"


def main(argv):
    if not argv:
        sys.exit(__doc__)
    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    try:
        client.connect(HOST, username=USER, password=PASS, timeout=15,
                       allow_agent=False, look_for_keys=False)
    except paramiko.AuthenticationException:
        sys.exit("password auth refused for %s@%s" % (USER, HOST))
    try:
        for cmd in argv:
            print("===== %s" % cmd)
            _, out, err = client.exec_command(cmd, timeout=120)
            text = out.read().decode("utf-8", "replace")
            errs = err.read().decode("utf-8", "replace")
            sys.stdout.write(text)
            if errs.strip():
                sys.stdout.write("[stderr] " + errs)
    finally:
        client.close()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
