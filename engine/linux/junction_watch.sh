#!/usr/bin/env bash
# Kill a process (and its children) if the GPU junction crosses a limit.
#
# The 5600M's junction crit is 105 C and the SMC's own clamp starts well below
# it, so a long run at a 45 W cap can be stopped here rather than left to find
# the wall by itself.
#
#   junction_watch.sh <pid> <limitC> [poll_seconds]
set -u
PID=$1
LIM=${2:-100}
POLL=${3:-2}
HWMON=""
for h in /sys/class/drm/card*/device/hwmon/hwmon*; do
  [ "$(cat "$h/name" 2>/dev/null)" = amdgpu ] && HWMON=$h && break
done
while kill -0 "$PID" 2>/dev/null; do
  jc=$(cat "$HWMON/temp2_input" 2>/dev/null)
  if [ -n "$jc" ] && [ "$jc" -gt $((LIM * 1000)) ]; then
    echo "WATCHDOG: junction ${jc} mC > ${LIM} C, killing $PID"
    pkill -TERM -P "$PID" 2>/dev/null
    kill -TERM "$PID" 2>/dev/null
    sleep 3
    pkill -KILL -P "$PID" 2>/dev/null
    kill -KILL "$PID" 2>/dev/null
    exit 1
  fi
  sleep "$POLL"
done
exit 0
