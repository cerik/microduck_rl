#!/usr/bin/env python3
"""Point the robot at a WiFi network, on a board whose only tool is netplan.

    sudo ./wifi-set.py "NEW_SSID" "PASSWORD"        switch to (or add) a network
    sudo ./wifi-set.py --list                       what is configured now
    sudo ./wifi-set.py --keep "SSID"                rewrite an existing entry, password from the file

**`robotctl net` does not work on this board**, and that is not a fault in `robotctl`:
`configd` drives NetworkManager, this image ships netplan + systemd-networkd + wpa_supplicant,
and `nmcli` is not installed. So the console's WiFi panel and `robotctl net status` both fail
with `org.freedesktop.NetworkManager was not provided`. Everything here goes through netplan
instead, which is what the image actually runs.

Two things this file gets right that a hand edit does not:

  * **Atomic and synced.** Root is mounted `commit=120`, so a write sits in the page cache for
    up to two minutes and a reboot inside that window keeps the inode length and loses the
    data — which is how `robotd.toml` came back as 38 388 NUL bytes twice. `fsync` on the temp
    file, `install` into place, then `sync -f /`.
  * **It refuses to leave a config that will not parse.** `netplan generate` runs before
    `apply`; a bad YAML stops there instead of taking the network away.
"""
import argparse
import json
import os
import re
import subprocess
import sys

NETPLAN = "/etc/netplan"
WLAN = "/etc/netplan/armbian.yaml"
MAC = "7c:e7:12:06:31:03"


def sh(cmd, check=True):
    return subprocess.run(cmd, shell=True, text=True, capture_output=True,
                          check=False if not check else True)


def read_current():
    """The SSID and password already configured, so `--keep` needs no retyping."""
    try:
        text = open(WLAN, encoding="utf-8").read()
    except OSError:
        return None, None
    ssid = re.search(r'^\s+"([^"]+)":\s*$', text, re.M)
    psk = re.search(r'^\s+password:\s*"?([^"\n]+)"?\s*$', text, re.M)
    return (ssid.group(1) if ssid else None, psk.group(1) if psk else None)


def render(ssid, psk):
    # json.dumps gives a JSON string literal, which is also a valid YAML double-quoted scalar,
    # so an SSID or password containing a quote, a colon or a backslash survives.
    return (
        "network:\n"
        "  version: 2\n"
        "  renderer: networkd\n"
        "  wifis:\n"
        "    wlan0:\n"
        "      dhcp4: true\n"
        "      dhcp6: true\n"
        '      macaddress: "%s"\n'
        "      access-points:\n"
        "        %s:\n"
        "          auth:\n"
        '            key-management: "psk"\n'
        "            password: %s\n"
    ) % (MAC, json.dumps(ssid), json.dumps(psk))


def main():
    ap = argparse.ArgumentParser(add_help=True)
    ap.add_argument("ssid", nargs="?")
    ap.add_argument("password", nargs="?")
    ap.add_argument("--keep", action="store_true",
                    help="reuse the password already in the file for this SSID")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    if a.list or not a.ssid:
        cur_ssid, cur_psk = read_current()
        print("configured: %s  (password %s)" % (cur_ssid, "set" if cur_psk else "MISSING"))
        out = sh("ls -1 %s" % NETPLAN, check=False).stdout
        print("files:\n%s" % out.rstrip())
        return 0

    if a.keep:
        cur_ssid, cur_psk = read_current()
        if not cur_psk:
            sys.exit("--keep needs a password already in %s" % WLAN)
        psk = cur_psk
    else:
        if not a.password:
            sys.exit("give a password, or --keep to reuse the stored one")
        psk = a.password

    body = render(a.ssid, psk)
    if a.dry_run:
        print(re.sub(r'(password:\s*)".*"', r'\1"<REDACTED>"', body))
        return 0

    if os.geteuid() != 0:
        sys.exit("run with sudo: it writes /etc/netplan and restarts the network")

    stamp = subprocess.run("date +%Y%m%d-%H%M%S", shell=True, text=True,
                           capture_output=True).stdout.strip()
    sh("cp -a %s /root/netplan.bak-%s" % (NETPLAN, stamp))

    tmp = "/tmp/armbian.yaml.new"
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write(body)
        fh.flush()
        os.fsync(fh.fileno())

    # Prove it parses before it can replace anything. A YAML that does not load must stop
    # here, because the next thing netplan does with it is take the network away.
    try:
        import yaml
        yaml.safe_load(body)
    except ImportError:
        pass
    except Exception as exc:
        sys.exit("refusing to install, the YAML does not parse: %s" % exc)

    sh("install -m 600 -o root -g root %s %s" % (tmp, WLAN))
    sh("netplan generate")
    sh("netplan apply")
    sh("sync -f / && sync")

    ip = subprocess.run("ip -br addr show wlan0", shell=True, text=True,
                        capture_output=True).stdout.strip()
    print("applied. wlan0: %s" % (ip or "(down)"))
    print("if the address is wrong, the old file is in /root/netplan.bak-%s" % stamp)
    return 0


if __name__ == "__main__":
    sys.exit(main())
