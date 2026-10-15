#!/usr/bin/env bash
# Runs a command while sampling the 5600M's IOAccelerator PerformanceStatistics once a second, then prints a summary:
# GPU activity %, memory clock (the HBM2 data rate in MT/s, ~1500 at full speed), core clock, board power, temperature.
# Usage: with_gpu_stats.sh LABEL -- command args...        Samples go to $STATS_DIR/LABEL.csv (default ./gpu_stats).
set -u
label="$1"; shift; [ "${1:-}" = "--" ] && shift
dir="${STATS_DIR:-$(cd "$(dirname "$0")" && pwd)/gpu_stats}"; mkdir -p "$dir"
csv="$dir/$label.csv"
echo "t,activity_pct,mem_clock_mhz,core_clock_mhz,power_w,temp_c" > "$csv"
SP=""
trap '[ -n "$SP" ] && kill $SP 2>/dev/null' EXIT
(
  while :; do
    ioreg -r -c IOAccelerator -l -w0 2>/dev/null | awk -v t="$(date +%s)" '
      /"PerformanceStatistics"/ && /Memory Clock\(MHz\)/ {
        a=m=c=p=k=""
        if (match($0, /"GPU Activity\(%\)"=[0-9]+/))   { a=substr($0,RSTART,RLENGTH); sub(/.*=/,"",a) }
        if (match($0, /"Memory Clock\(MHz\)"=[0-9]+/)) { m=substr($0,RSTART,RLENGTH); sub(/.*=/,"",m) }
        if (match($0, /"Core Clock\(MHz\)"=[0-9]+/))   { c=substr($0,RSTART,RLENGTH); sub(/.*=/,"",c) }
        if (match($0, /"Total Power\(W\)"=[0-9]+/))    { p=substr($0,RSTART,RLENGTH); sub(/.*=/,"",p) }
        if (match($0, /"Temperature\(C\)"=[0-9]+/))    { k=substr($0,RSTART,RLENGTH); sub(/.*=/,"",k) }
        if (m != "" && m+0 > 0) { print t "," a "," m "," c "," p "," k }
      }' | tail -1 >> "$csv"
    sleep 1
  done
) & SP=$!
"$@"; rc=$?
kill $SP 2>/dev/null; wait $SP 2>/dev/null; SP=""
python3 -I - "$csv" "$label" <<'EOF'
import csv, sys, statistics as s
rows = list(csv.DictReader(open(sys.argv[1])))
def col(k):
    out = []
    for r in rows:
        try: out.append(float(r[k]))
        except Exception: pass
    return out
busy = [r for r in rows if r["activity_pct"] and float(r["activity_pct"]) >= 50]
def bm(k):
    out = []
    for r in busy:
        try: out.append(float(r[k]))
        except Exception: pass
    return out
def f(v, fmt="%.0f"): return fmt % v if v is not None else "n/a"
a, mc, cc, pw, tp = col("activity_pct"), bm("mem_clock_mhz"), bm("core_clock_mhz"), bm("power_w"), col("temp_c")
print("[gpu %s] samples=%d busy=%d  activity mean/max %s/%s %%  | while busy: mem clock %s MHz (data rate), core clock %s MHz, power %s W | max temp %s C" % (
    sys.argv[2], len(rows), len(busy), f(s.mean(a) if a else None), f(max(a) if a else None),
    f(s.mean(mc) if mc else None), f(s.mean(cc) if cc else None), f(s.mean(pw) if pw else None, "%.1f"), f(max(tp) if tp else None)), file=sys.stderr)
EOF
exit $rc
