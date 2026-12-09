#!/usr/bin/env python3
"""Rebuild robotd.toml from a known-good backup, then prove it survived a cache drop."""
import os, re, subprocess, tomllib

BASE = "/etc/robot/robotd.toml.bak-gain12"
DST = "/etc/robot/robotd.toml"
TMP = "/tmp/robotd.toml.restore"

WANT = {
    "control": {"cmd_alpha": "0.03", "head_alpha": "0.05"},
    "policy": {
        "action_scale": "1.0",
        "gain": "20",
        "legs_lowpass": "1.0",
        "head_lowpass": "1.0",
        "soft_start_ms": "3000",
    },
    "pickup": {"enabled": "false"},
}

text = open(BASE, encoding="utf-8").read()
tomllib.loads(text)          # the backup itself must parse before it is trusted
lines = text.splitlines()
out, section, seen = [], None, {}
for line in lines:
    m = re.match(r"^\s*\[([A-Za-z0-9_.]+)\]\s*$", line)
    if m:
        section = m.group(1); out.append(line); continue
    live = re.match(r"^\s*([a-z_]+)\s*=", line)
    key = live.group(1) if live else None
    if section in WANT and key in WANT[section]:
        out.append("%s = %s" % (key, WANT[section][key]))
        seen.setdefault(section, set()).add(key)
    else:
        out.append(line)

for sec, kv in WANT.items():
    missing = {k: v for k, v in kv.items() if k not in seen.get(sec, set())}
    if not missing:
        continue
    idx = next((i for i, l in enumerate(out)
                if re.match(r"^\s*\[%s\]\s*$" % re.escape(sec), l)), None)
    if idx is None:
        out += ["", "[%s]" % sec]; idx = len(out) - 1
    end = idx + 1
    while end < len(out) and not re.match(r"^\s*\[", out[end]):
        end += 1
    for k, v in missing.items():
        out.insert(end, "%s = %s" % (k, v)); end += 1

body = "\n".join(out) + "\n"
d = tomllib.loads(body)
assert d["policy"]["action_scale"] == 1.0 and d["policy"]["gain"] == 20
assert d["control"]["cmd_alpha"] == 0.03 and d["pickup"]["enabled"] is False

with open(TMP, "w", encoding="utf-8") as fh:
    fh.write(body); fh.flush(); os.fsync(fh.fileno())

def sh(cmd, **kw):
    return subprocess.run(cmd, shell=True, text=True, input="user\n", **kw)

sh("sudo -S install -m 644 -o root -g root %s %s" % (TMP, DST), check=True)
# `commit=120` is on this root: an install lands in the page cache and a reboot 30 s later
# keeps the inode size and loses the blocks, which is exactly the NUL-filled file we got.
sh("sync -f / && sudo -S sync", check=True)
sh("sudo -S sh -c 'echo 3 > /proc/sys/vm/drop_caches'", check=True)

raw = open(DST, "rb").read()
tomllib.loads(raw.decode("utf-8"))
letters = sum(1 for b in raw if 65 <= b <= 90 or 97 <= b <= 122)
print("after cache drop: %d bytes, %d letters, parses ok" % (len(raw), letters))