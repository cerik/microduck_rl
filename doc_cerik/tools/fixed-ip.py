#!/usr/bin/env python3
"""One wlan0 stanza, two networks, one fixed address per network.

    sudo ./fixed-ip.py                 rewrite /etc/netplan as one file and apply it
    sudo ./fixed-ip.py --list          show what is configured
    sudo ./fixed-ip.py --add SSID PASS add a second network (password prompted if omitted)

Why it is shaped this way: netplan cannot say "if I am on SSID A use address X, on SSID B use
address Y". `access-points` is only a map of credentials, and `wlan0` can have exactly one
stanza, so there is no per-network branch to hang an address on. What does work is to give the
interface **both** addresses and let whichever one is on-link be the live one — a /24 address
for a subnet this machine is not on is simply dormant, it is not an error. The default route
and DNS then have to come from whatever the current network's DHCP server says, because the
gateway differs per network and a static route to the absent one would blackhole traffic.

The cost of that is a second, DHCP-assigned address on the same interface. Harmless, and gone
entirely if each router is given a DHCP reservation for this MAC at the same address — which
is also what keeps our fixed address from colliding with a pool lease handed to somebody else.
"""
import argparse
import json
import os
import re
import subprocess
import sys

NETPLAN = "/etc/netplan"
FILE = "/etc/netplan/armbian.yaml"
MAC = "7c:e7:12:06:31:03"

# A fixed address cannot be set on this robot, and this is why: the router only accepts the
# address it handed out. A board configured with a static 192.168.0.182 is reachable at
# 192.168.0.9 -- its DHCP lease -- and not at .182, and even an outbound TCP connection from
# source .182 to the router itself times out. That is ARP/IP-MAC binding protection on the
# access point, and no amount of netplan defeats it.
#
# So the address is pinned on the *router* instead, as a DHCP reservation for this MAC, and the
# robot asks for one every time. Two networks, two reservations, both automatic: whichever
# access point is in range is joined by wpa_supplicant and that router hands back the address
# it was told to.
ADDRESSES = []

# Networks to join, strongest-wins is wpa_supplicant's own choice; here it is just the list.
# The password is read out of whatever is already on disk rather than passed on the command
# line, so it never lands in a shell history or in this script's output.
# `HOME-HW` is the Huawei home router the robot used to live on, where it held 192.168.3.182.
KNOWN = ["ZTE_DFF9A8", "HOME-HW"]


def run(cmd, check=True):
    r = subprocess.run(cmd, shell=True, text=True, capture_output=True)
    if check and r.returncode != 0:
        sys.exit("%s\n%s" % (cmd, (r.stderr or r.stdout).strip()))
    return r


def existing():
    """SSID -> password, from every file this image has put in /etc/netplan."""
    found = {}
    for root, _, names in os.walk(NETPLAN):
        for n in names:
            if not n.endswith(".yaml"):
                continue
            try:
                text = open(os.path.join(root, n), encoding="utf-8").read()
            except OSError:
                continue
            for m in re.finditer(
                    r'^\s*"([^"]+)":\s*\n(?:\s+auth:\s*\n)?(?:\s+key-management:[^\n]*\n)?'
                    r'\s+password:\s*"?([^"\n]+)"?\s*$', text, re.M):
                found[m.group(1)] = m.group(2).strip()
    # The two files this image left behind that the walk above cannot see: one is 0600 root
    # (read fine as root) and the other is the disabled directory we moved aside.
    for path in ("/root/netplan.disabled/30-wifis-dhcp.yaml",
                 "/root/netplan.disabled/zz-emmc-static.yaml"):
        try:
            text = open(path, encoding="utf-8").read()
        except OSError:
            continue
        for m in re.finditer(r'^\s*"([^"]+)":\s*\n\s+password:\s*"?([^"\n]+)"?\s*$', text, re.M):
            found.setdefault(m.group(1), m.group(2).strip())
    return found


def render(aps):
    lines = [
        "# One file, one wlan0 stanza. Rewritten by doc_cerik/fixed-ip.py.",
        "#",
        "# The address is assigned by DHCP and pinned on the router as a reservation for this MAC,",
        "# not here: this access point drops any address it did not hand out.",
        "network:",
        "  version: 2",
        "  renderer: networkd",
        "  wifis:",
        "    wlan0:",
        "      dhcp4: true",
        "      dhcp6: true",
        '      macaddress: "%s"' % MAC,
    ]
    if ADDRESSES:
        lines.append("      addresses:")
        for a in ADDRESSES:
            lines.append("        - %s" % a)
    lines.append("      access-points:")
    for ssid in KNOWN:
        if ssid not in aps:
            continue
        lines += [
            "        %s:" % json.dumps(ssid),
            "          auth:",
            '            key-management: "psk"',
            "            password: %s" % json.dumps(aps[ssid]),
        ]
    return "\n".join(lines) + "\n"


def apply(body):
    if os.geteuid() != 0:
        sys.exit("run with sudo")
    stamp = run("date +%Y%m%d-%H%M%S").stdout.strip()
    run("mkdir -p /root/netplan-backup && tar -czf /root/netplan-backup/%s.tgz -C /etc netplan" % stamp)

    tmp = "/tmp/armbian.yaml.new"
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write(body)
        fh.flush()
        os.fsync(fh.fileno())

    # Refuse a definition netplan will not accept. `generate` reads every file in the
    # directory, so a bad one fails here instead of taking the network away on the next boot.
    probe = "/tmp/netplan-probe"
    run("rm -rf %s && mkdir -p %s/etc/netplan" % (probe, probe))
    with open("%s/etc/netplan/t.yaml" % probe, "w", encoding="utf-8") as fh:
        fh.write(body)
    r = run("/usr/sbin/netplan generate --root-dir %s" % probe, check=False)
    run("rm -rf %s" % probe)
    if "Error in network definition" in (r.stderr or ""):
        sys.exit("netplan rejects it:\n%s" % r.stderr.strip())

    # One file from now on: the ethernet stanzas this board has no hardware for, and the stale
    # HOME-HW entry, both go. armbian.yaml is rewritten in place, so nothing else is left to
    # disagree with it.
    run("install -m 600 -o root -g root %s %s" % (tmp, FILE))
    for stale in ("10-dhcp-all-interfaces.yaml", "30-wifis-dhcp.yaml", "zz-emmc-static.yaml"):
        p = "%s/%s" % (NETPLAN, stale)
        if os.path.exists(p):
            os.unlink(p)
    run("/usr/sbin/netplan generate")
    run("/usr/sbin/netplan apply")
    run("sync -f / && sync")
    print("applied; backup in /root/netplan-backup/%s.tgz" % stamp)
    print(run("ip -br addr show wlan0", check=False).stdout.strip())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--add", nargs="+", metavar="SSID [PASSWORD]")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    aps = existing()

    if a.list:
        for ssid in KNOWN:
            print("%-16s %s" % (ssid, "password known" if ssid in aps else "NO PASSWORD"))
        for ssid, pw in aps.items():
            if ssid not in KNOWN:
                print("%-16s %s (not in the join list)" % (ssid, "password known"))
        print("\naddresses: %s" % ", ".join(ADDRESSES))
        return 0

    if a.add:
        ssid = a.add[0]
        if len(a.add) > 1:
            aps[ssid] = a.add[1]
        elif ssid not in aps:
            import getpass
            aps[ssid] = getpass.getpass("password for %s: " % ssid)
        if ssid not in KNOWN:
            KNOWN.append(ssid)
        body = render(aps)
        if a.dry_run:
            print(re.sub(r'(password:\s*)".*"', r'\1"<redacted>"', body))
            return 0
        apply(body)
        return 0

    missing = [s for s in KNOWN if s not in aps]
    if missing:
        print("warning: no password for %s - it will be left out" % ", ".join(missing))
    body = render(aps)
    if a.dry_run:
        print(re.sub(r'(password:\s*)".*"', r'\1"<redacted>"', body))
        return 0
    apply(body)
    return 0


if __name__ == "__main__":
    sys.exit(main())
