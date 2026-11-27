#!/usr/bin/env bash
# Create a stable /dev/synglove_left inside the rlinf container.
#
# The rlinf container does not mount the host /dev, so it only has the device
# nodes that existed when it started; a glove that re-enumerates (e.g. ttyACM2
# -> ttyACM0 after a USB glitch) becomes invisible. The container is privileged
# and sees the host sysfs, so look the glove up by USB serial and (re)create the
# node with the current major:minor. Run again after re-plugging the glove.
#
# Usage: link_glove.sh [serial] [node]   (defaults: R1 left glove, /dev/synglove_left)
set -euo pipefail
SERIAL="${1:-336F345A3333}"
NODE="${2:-/dev/synglove_left}"
EXPECTED_PID="${EXPECTED_PID:-5739}"

match=""
for tty in /sys/class/tty/ttyACM*; do
  [ -e "$tty/device" ] || continue
  usb="$(readlink -f "$tty/device/..")"
  if [ "$(cat "$usb/serial" 2>/dev/null)" = "$SERIAL" ]; then
    match="$tty"
    break
  fi
done
if [ -z "$match" ]; then
  echo "glove with serial $SERIAL not found in /sys/class/tty (unplugged?)" >&2
  exit 1
fi
usb="$(readlink -f "$match/device/..")"
pid="$(cat "$usb/idProduct")"
if [ "$pid" != "$EXPECTED_PID" ]; then
  echo "$(basename "$match") has serial $SERIAL but idProduct $pid (expected $EXPECTED_PID)" >&2
  exit 1
fi
IFS=: read -r major minor < "$match/dev"
rm -f "$NODE"
mknod -m 660 "$NODE" c "$major" "$minor"
chgrp dialout "$NODE" 2>/dev/null || true
echo "$NODE -> $(basename "$match") ($major:$minor, idProduct $pid, serial $SERIAL)"
