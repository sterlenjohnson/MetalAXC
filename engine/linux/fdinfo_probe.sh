#!/bin/bash
# fdinfo_probe.sh - poll per-fd DRM buffer placement (amdgpu fdinfo reports
# vram_size and gtt_size in bytes per open render fd). Run alongside a GPU
# process to see where radv placed its allocations (the GTT trap lever).
# usage: fdinfo_probe.sh [duration_s] [interval_s]
dur=${1:-120}; int=${2:-5}
end=$((SECONDS + dur))
while [ $SECONDS -lt "$end" ]; do
  for f in /sys/class/drm/card*/device/fdinfo-*; do
    [ -r "$f" ] || continue
    v=$(awk '/^vram_size:/{print $2}' "$f")
    g=$(awk '/^gtt_size:/{print $2}' "$f")
    pid=$(awk '/^pid:/{print $2}' "$f")
    [ -n "$v" ] && echo "$(date +%s) pid=${pid:-?} vram_mib=$((v / 1048576)) gtt_mib=${g:-0}"
  done
  sleep "$int"
done
