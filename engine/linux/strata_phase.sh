#!/usr/bin/env bash
# strata_phase.sh - a Strata run with a profiled dGPU power cap, and a junction tap.
#
# WHY
#   The 32k Strata run dies of heat, and the heat has two phases that need different
#   knobs (engine/strata-hip/RESULTS.txt, "The 32k run: broken, with a profiled cap"):
#
#     - the LOAD phase: the engine copies its page-locked expert cache while the GPU
#       draws 44-45 W and the CPU runs at 4.6 GHz.  The shared cooler cannot take the
#       GPU and the host at once, and the junction is the sensor the watchdog watches.
#       Holding the cap at 20 W until the engine reports the cache ready moves that
#       load from 103 C to 66-71 C.  The cap is not the knob here: the load dies at
#       40 W and at 45 W alike.
#
#     - the PREFILL phase: the junction is FLAT against the cap (103, 104, 103 C at
#       45, 40 and 35 W) because the card is at its equilibrium whatever the ceiling.
#       What moves the plateau is the cap's FLOOR: at 30 W the junction settles at
#       97-98 C and the run finishes.
#
#   So the profile is: LOAD_CAP through the load, WORK_CAP for the prefill and the
#   decode.  This script makes that the default instead of a manual step, and it
#   records the junction against time so the two phases can be told apart.
#
#   --smc-follow runs the working cap from the SMC's own dGPU request instead
#   (engine/linux/smc_cap_follow.py): the SMC asks for the GPU to come down when the
#   shared pipe is hot, which is the case in a Strata run (unlike a card-only load,
#   where the pipe stays cool and the SMC never asks).
#
# USAGE
#   strata_phase.sh <tag> <prompt-tokens> [load_cap_w] [work_cap_w] [decode_cap_w] [ctx] [tokens]
#
#   prompt-tokens is a comma-separated token id list, as the engine wants it.
#
#   The engine, the pack and the ROCm tree are the ones in engine/strata-hip/RESULTS.txt.
set -u

TAG=${1:-sphase}
TOKENS=${2:-"9419,11,1814,0,2500,513,488,30"}
# a 32k prompt does not fit on a command line: the engine takes a file with
# --tokens-file, so a path is passed straight through
if [ -f "$TOKENS" ]; then
    TOKENS_ARG=(--tokens-file "$TOKENS")
    TOKENS_LABEL="$(basename "$TOKENS")"
else
    TOKENS_ARG=(--tokens "$TOKENS")
    TOKENS_LABEL="${TOKENS:0:32}..."
fi
LOAD_CAP=${3:-20}          # W, through the load
WORK_CAP=${4:-30}          # W, for the prefill
DEC_CAP=${5:-$WORK_CAP}    # W, for the decode (the prefill's plateau leaves no margin)
CTX=${6:-4096}
NEW=${7:-128}

HERE=$(cd "$(dirname "$0")" && pwd)
STRATA=${STRATA:-$HOME/strata-work/strata-build/strata}
MODEL=${MODEL:-$HOME/models/Qwen3.6-35B-A3B-MTP-UD-IQ3_XXS.gguf}
PACK=${PACK:-/tmp/qwen36-pack}
PROFILE=${PROFILE:-/tmp/qwen36-pack/expert-profile.bin}
GPU_ID=${GPU_ID:-1002:7360-106B:021E-0000:03:00.0}
JCT_MAX=${JCT_MAX:-100}    # the record's watchdog
SMC_FOLLOW=${SMC_FOLLOW:-0}
POOL_WORKERS=${POOL_WORKERS:-0}

export HSA_OVERRIDE_GFX_VERSION=10.1.2
export LD_LIBRARY_PATH=/tmp/rocm/usr/lib64:${LD_LIBRARY_PATH:-}

# ---- the GPU's sensors ---------------------------------------------------
hw() { cat "/sys/class/drm/card2/device/hwmon/hwmon6/$1" 2>/dev/null; }
jct_c()  { local v; v=$(hw temp2_input); echo $(( ${v:-0} / 1000 )); }
edge_c() { local v; v=$(hw temp1_input); echo $(( ${v:-0} / 1000 )); }
watts()  { local v; v=$(hw power1_average); echo $(( ${v:-0} / 1000000 )); }
cap_w()  { local v; v=$(hw power1_cap); echo $(( ${v:-0} / 1000000 )); }

# ---- the cap, through LACT's socket (no root) ---------------------------
# An unconfirmed LACT change reverts after five seconds to LACT's last confirmed
# value, so every write is confirmed.
lact() { echo "$1" | timeout 5 ncat -U /run/lactd.sock 2>/dev/null; }
set_cap() {
    local w=$1
    lact "{\"command\":\"set_power_cap\",\"args\":{\"id\":\"$GPU_ID\",\"cap\":$w}}" >/dev/null
    sleep 1
    lact "{\"command\":\"confirm_pending_config\",\"args\":{\"command\":\"confirm\"}}" >/dev/null
    sleep 1
    echo "   cap now $(cap_w) W (asked $w W)"
}

# ---- cool to the rule: edge <= 65 C, junction <= 68 C -------------------
cool_to() {
    for i in $(seq 1 120); do
        local e j
        e=$(edge_c); j=$(jct_c)
        if [ "$e" -le 65 ] && [ "$j" -le 68 ]; then break; fi
        sleep 5
    done
    echo "   start edge $(edge_c) C jct $(jct_c) C"
}

OUT=/tmp/opencode/strata-$TAG
mkdir -p /tmp/opencode
LOG=$OUT.log
SMP=$OUT.smp
: > "$LOG"; : > "$SMP"

# ---- the telemetry: epoch jct edge mem watts sclk cpu0..cpu15 ------------
( while :; do
    echo "$(date +%s) $(jct_c) $(edge_c) $(hw temp3_input) $(watts) $(hw freq1_input) $(awk '/cpu MHz/{printf "%s ", $4}' /proc/cpuinfo)" >> "$SMP"
    sleep 1
  done ) 2>/dev/null &
sp=$!

# ---- the watchdog: the record's own limit, so a run that would die is stopped
# by the same rule the record used ------------------------------------------
( while :; do
    sleep 2
    j=$(jct_c)
    if [ "$j" -ge "$JCT_MAX" ]; then
        echo "   watchdog: junction $j C >= $JCT_MAX C" >> "$LOG"
        pkill -f "strata-build/strata" 2>/dev/null
        break
    fi
  done ) 2>/dev/null &
wp=$!

cool_to
echo "== $TAG  load cap ${LOAD_CAP} W  work cap ${WORK_CAP} W  decode cap ${DEC_CAP} W  ctx $CTX  tokens $NEW  prompt $TOKENS_LABEL"
set_cap "$LOAD_CAP"

START=$(date +%s)
"$STRATA" \
    --native "$MODEL" \
    --pack "$PACK" \
    "${TOKENS_ARG[@]}" \
    --max-new "$NEW" --max-context "$CTX" --kv q4_0 \
    --spec 2 --suffix-draft 0 --prefill auto \
    --expert-profile "$PROFILE" --expert-cache auto \
    --mmap-experts --resident-budget-gib 8 \
    > "$LOG" 2>&1 &
bp=$!

# ---- the phase switch, in the parent: the cap rises when the engine says the load is done
# (a subshell cannot wait for the parent's child, and a follower started from one dies with it)
fp=""
phase=load
while kill -0 $bp 2>/dev/null; do
    if [ "$phase" = "load" ] && grep -aq "cache complement ready" "$LOG" 2>/dev/null; then
        if [ "$SMC_FOLLOW" = "1" ]; then
            echo "   load done at $(( $(date +%s) - START ))s - the SMC follows from here"
            python3 -u "$HERE/smc_cap_follow.py" --watch --floor "$WORK_CAP" --ceil 45 >> "$LOG" 2>&1 &
            fp=$!
        else
            echo "   load done at $(( $(date +%s) - START ))s - the cap rises to ${WORK_CAP} W"
            set_cap "$WORK_CAP"
        fi
        phase=prefill
    elif [ "$phase" = "prefill" ] && grep -aq "strata generate: prefill .* tokens in .* chunks" "$LOG" 2>/dev/null; then
        if [ "$DEC_CAP" != "$WORK_CAP" ]; then
            echo "   prefill done at $(( $(date +%s) - START ))s - the cap drops to ${DEC_CAP} W for the decode"
            set_cap "$DEC_CAP"
        fi
        phase=decode
    fi
    sleep 1
done

wait $bp; rc=$?
kill $wp 2>/dev/null; kill $sp 2>/dev/null
[ -n "$fp" ] && kill "$fp" 2>/dev/null
pkill -f "smc_cap_follow.py" 2>/dev/null
wait 2>/dev/null

# leave the card as we found it: the cap is shared with t2-zonepower, and a run that ends
# on 25 W makes the next measurement look like a slow card (it cost one A/B here)
if [ "${RESTORE_CAP:-40}" != "none" ]; then
    echo "   restoring the cap to ${RESTORE_CAP} W"
    set_cap "$RESTORE_CAP"
fi

echo "-- rc=$rc  (the log: $LOG, the telemetry: $SMP)"
grep -aE "strata generate: prefill|decode .* tokens in|experts streamed" "$LOG" | tail -4

# ---- the summary: the junction peak, and the two phases -----------------
python3 - "$SMP" <<'EOF'
import sys
rows = []
for line in open(sys.argv[1]):
    p = line.split()
    if len(p) >= 6:
        try:
            rows.append((int(p[0]), float(p[1]), float(p[2]), float(p[4])))
        except ValueError:
            pass
if not rows:
    print("   no telemetry")
    raise SystemExit
t0 = rows[0][0]
peak = max(r[1] for r in rows)
print(f"   junction peak {peak:.0f} C over {rows[-1][0]-t0} s")
for w in (30, 40, 60, 120, 300):
    sel = [r for r in rows if r[0]-t0 <= w]
    if sel:
        print(f"   first {w:3d} s: jct max {max(r[1] for r in sel):5.1f} C  "
              f"edge max {max(r[2] for r in sel):5.1f} C  watts max {max(r[3] for r in sel):5.1f} W")
EOF
