#!/usr/bin/env bash
# GPU-aware fan control for T2 MacBook Pros (replaces t2fanrd on this machine).
#
# Why: t2fanrd reads the CPU package and /sys/class/drm/card0/.../temp1_input for the GPU. On this
# MacBook Pro 16" card0 is a USB display device and the Radeon Pro 5600M is card2, so the fans only
# ever follow the CPU and the GPU soaks at 95-98 C under llama.cpp. This drives both fans from
# max(CPU package, GPU edge, GPU junction - JUNCTION_OFFSET) on a linear curve LOW_C..HIGH_C.
#
# Config: /etc/t2fan-gpu.conf (shell syntax, all optional):
#   LOW_C=55  HIGH_C=85  JUNCTION_OFFSET=10  MIN_FRAC=0  INTERVAL=2
#   DOWN_STEP=3   (max fall per loop, percent of range: up is instant, down is gradual, so
#                  one-second CPU package spikes don't make the fans surge and drop)
#   MODE=auto | full      (full = both fans at max, for benchmarking)
# The config is re-read every loop, so `sudo sed -i 's/^MODE=.*/MODE=full/' /etc/t2fan-gpu.conf`
# takes effect within INTERVAL seconds without a restart. On exit, fan control is handed back to the SMC.
set -u

FAN_DIR=${T2FAN_DIR:-$(ls -d /sys/bus/acpi/devices/APP0001:00 2>/dev/null)}   # T2FAN_DIR: test override
[ -n "$FAN_DIR" ] || { echo "t2fan-gpu: no APP0001 fan device" >&2; exit 1; }

hwmon_by_name() {  # first hwmon dir whose name matches $1
  local h; for h in /sys/class/hwmon/hwmon*; do [ "$(cat "$h/name" 2>/dev/null)" = "$1" ] && { echo "$h"; return; }; done
}
CPU_HW=$(hwmon_by_name coretemp)
GPU_HW=""
for c in /sys/class/drm/card*/device; do   # the discrete AMD GPU: vendor 0x1002 with its own VRAM
  [ "$(cat "$c/vendor" 2>/dev/null)" = "0x1002" ] && [ -e "$c/mem_info_vram_total" ] || continue
  GPU_HW=$(ls -d "$c"/hwmon/hwmon* 2>/dev/null | head -1); break
done

FANS=()
for f in "$FAN_DIR"/fan*_output; do n=${f##*/fan}; FANS+=("${n%%_*}"); done
[ ${#FANS[@]} -gt 0 ] || { echo "t2fan-gpu: no fan*_output under $FAN_DIR" >&2; exit 1; }

restore() {
  trap - EXIT INT TERM
  for n in "${FANS[@]}"; do echo 0 > "$FAN_DIR/fan${n}_manual" 2>/dev/null; done
  echo "t2fan-gpu: handed fans back to the SMC"
  exit 0
}
trap restore EXIT INT TERM

milli() { local v; v=$(cat "$1" 2>/dev/null) && echo $(( v / 1000 )) || echo 0; }

echo "t2fan-gpu: fans ${FANS[*]} at $FAN_DIR, cpu=${CPU_HW:-none} gpu=${GPU_HW:-none}"
for n in "${FANS[@]}"; do echo 1 > "$FAN_DIR/fan${n}_manual"; done

last=""; prev=0
while :; do
  LOW_C=55 HIGH_C=85 JUNCTION_OFFSET=10 MIN_FRAC=0 INTERVAL=2 DOWN_STEP=3 MODE=auto
  # shellcheck disable=SC1091
  [ -r /etc/t2fan-gpu.conf ] && . /etc/t2fan-gpu.conf

  cpu=0; gpu=0; jct=0
  [ -n "$CPU_HW" ] && cpu=$(milli "$CPU_HW/temp1_input")
  [ -n "$GPU_HW" ] && { gpu=$(milli "$GPU_HW/temp1_input"); jct=$(milli "$GPU_HW/temp2_input"); }
  t=$cpu; [ "$gpu" -gt "$t" ] && t=$gpu; [ $(( jct - JUNCTION_OFFSET )) -gt "$t" ] && t=$(( jct - JUNCTION_OFFSET ))

  # fraction of the min..max RPM range, in thousandths
  if [ "$MODE" = full ] || [ "$t" -ge "$HIGH_C" ]; then frac=1000
  elif [ "$t" -le "$LOW_C" ]; then frac=$(( MIN_FRAC * 10 ))
  else frac=$(( (t - LOW_C) * 1000 / (HIGH_C - LOW_C) )); [ "$frac" -lt $(( MIN_FRAC * 10 )) ] && frac=$(( MIN_FRAC * 10 ))
  fi

  # rise at once, fall at most DOWN_STEP% per loop
  [ "$frac" -lt $(( prev - DOWN_STEP * 10 )) ] && frac=$(( prev - DOWN_STEP * 10 ))
  prev=$frac

  out=""
  for n in "${FANS[@]}"; do
    lo=$(cat "$FAN_DIR/fan${n}_min"); hi=$(cat "$FAN_DIR/fan${n}_max")
    rpm=$(( lo + (hi - lo) * frac / 1000 ))
    echo 1 > "$FAN_DIR/fan${n}_manual"
    echo "$rpm" > "$FAN_DIR/fan${n}_output"
    out+=" fan$n=$rpm"
  done
  state="mode=$MODE t=${t}C (cpu $cpu gpu $gpu jct $jct)$out"
  # log only on a 5% step or a mode change, to keep the journal quiet
  key="$MODE $(( frac / 50 ))"; [ "$key" != "$last" ] && { echo "t2fan-gpu: $state"; last=$key; }
  sleep "$INTERVAL"
done
