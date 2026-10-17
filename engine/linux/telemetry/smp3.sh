#!/usr/bin/env bash
# Telemetry sampler v3: one full line per second to $1, plus a 5 Hz allocation trace to $2 for the
# first ~120 s (the load window, where the transient GTT/VRAM overshoot that precedes a device-lost
# actually happens -- 1 Hz is too coarse to see it).
#
# Channels added over the v2 sampler (inner2.sh's inline one):
#   * mem_busy_percent        - memory-controller busy; ~0 while the GPU is starved for work, high while
#                               streaming experts.  Separates "GPU idle waiting on the host" from
#                               "GPU working but bandwidth-bound"
#   * mem_info_vis_vram_used  - the 1 GiB BAR window.  Non-trivial use == a buffer landed in the
#                               host-visible device-local heap (exactly what GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM blocks)
#   * pp_dpm_sclk/mclk        - the *active* DPM state.  hwmon freq1/freq2 read 0 on this card; the DPM
#                               state is the hardware's own idle indicator (sclk 0 == idle)
#   * per-thread CPU ticks    - total vs hottest thread.  hot ~= total/nthreads => the workers are
#                               computing; hot >> mean => one thread (the dispatch/sync thread) is the limit
#   * ctxt switches           - voluntary+nonvoluntary wakeups/s, a proxy for sync/handoff frequency
#   * rss                     - host RSS (GTT-mapped weights show up here)
#
# Full-line columns:
#   1 vram_MiB 2 gtt_MiB 3 vis_vram_MiB 4 edgeC 5 procs 6 gpuBusy% 7 memBusy% 8 watts
#   9 sclk_MHz 10 mclk_MHz 11 sclk_state 12 mclk_state 13 load1
#   14 cpuTicks 15 hotTicks 16 nThreads 17 ctxtSw 18 rss_MiB 19 junctionC 20 memC
# Fast-trace columns (t_seconds vram_MiB gtt_MiB vis_MiB rss_MiB), 5 Hz.
OUT=$1; FAST=${2:-}
GSS="$(dirname "$0")/../gpu_sysfs.sh"
[ -r "$GSS" ] || GSS="$HOME/Projects/intel-mac-llama/engine/linux/gpu_sysfs.sh"
source "$GSS"; find_amd_gpu
D=${GPU_DEV:-/sys/class/drm/card2/device}

dpm() { grep -F '*' "$D/$1" 2>/dev/null | head -1 | awk '{print $2}' | tr -dc '0-9'; }
hc() { awk -v m="$(cat "$D/hwmon/hwmon"*/"$1" 2>/dev/null | head -1)" 'BEGIN{printf "%.1f", m/1000}'; }

i=0
while :; do
  mc=0 tt=0 hot=0 nthr=0 csw=0 rssKB=0
  for p in $(pgrep -x llama-completion 2>/dev/null); do
    # per-thread utime+stime (fields 14/15); comm may contain spaces/parens, so cut "pid (comm) "
    while read -r a b; do
      [ -n "$a" ] || continue
      nthr=$((nthr+1)); tt=$((tt+a)); [ "$a" -gt "$hot" ] && hot=$a
    done < <(awk '{ sub(/^[0-9]+ \(.*\) /,""); split($0,b," "); print b[12]+b[13] " " b[12] }' /proc/$p/task/*/stat 2>/dev/null)
    csw=$((csw + $(awk '/^voluntary_ctxt_switches/{v+=$2} /^nonvoluntary_ctxt_switches/{v+=$2} END{print v+0}' /proc/$p/status 2>/dev/null)))
    rssKB=$((rssKB + $(awk '/^VmRSS/{print $2}' /proc/$p/status 2>/dev/null)))
  done
  vram=$(gpu_vram_mib); gtt=$(gpu_gtt_mib)
  vis=$(( $(cat "$D/mem_info_vis_vram_used" 2>/dev/null || echo 0) / 1048576 ))
  if [ -n "$FAST" ] && [ "$i" -lt 600 ]; then
    awk -v t="$(awk -v i="$i" 'BEGIN{printf "%.1f", i*0.2}')" -v v="$vram" -v g="$gtt" -v s="$vis" -v r="$((rssKB/1024))" \
      'BEGIN{print t, v, g, s, r}' >> "$FAST"
  fi
  if [ $((i % 5)) -eq 0 ]; then
    echo "$vram $gtt $vis $(gpu_edge_c) \
$(pgrep -cx 'llama-bench|llama-cli|llama-server|llama-perplexi|llama-completio|test-backend-op') \
$(gpu_busy_pct) $(cat "$D/mem_busy_percent" 2>/dev/null || echo 0) $(gpu_watts) \
$(dpm pp_dpm_sclk) $(dpm pp_dpm_mclk) $(dpm pp_dpm_sclk) $(dpm pp_dpm_mclk) \
$(cut -d' ' -f1 /proc/loadavg) $tt $hot $nthr $csw $((rssKB/1024)) $(hc temp2_input) $(hc temp3_input)" >> "$OUT"
  fi
  i=$((i+1))
  sleep 0.2
done
