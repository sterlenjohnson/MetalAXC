#!/bin/bash
# Sustained GPU decode at several -t values, sampling PowerGovernor telemetry; writes engine/heat_threads/*.csv and summary.csv.
# Needs pgctl on PATH (PowerGovernor). One run at a time with a cooldown between, per the repo's memory/thermal rules.
set -u
OUT="$(cd "$(dirname "$0")" && pwd)/heat_threads"
BENCH="${BENCH:-$HOME/llama.cpp/frozen-bin/llama-bench}"   # a frozen copy: never rebuild the binary mid-experiment
MODEL="${MODEL:-$HOME/llama.cpp/models/ornith-1.0-9b-Q4_K_M.gguf}"
THREADS="${THREADS:-1 8 2 4 4 2 8 1}"   # balanced order so GPU warm-up does not favour one setting
COOL_C="${COOL_C:-60}"
mkdir -p "$OUT"
sample() { python3 -I -c '
import json,subprocess,sys,time
d=json.loads(subprocess.run([sys.argv[1],"telemetry"],capture_output=True,text=True,timeout=30).stdout)
t={x["name"]:x["celsius"] for x in d.get("temperatures",[])}
g=[x for x in d.get("gpus",[]) if not x.get("integrated")]
print(",".join(str(v) for v in [int(time.time()),d.get("cpuWatts",""),d.get("gpuWatts",""),t.get("CPU",""),t.get("GPU",""),g[0].get("activityPercent","") if g else "",max((f["rpm"] for f in d.get("fans",[])),default=""),d.get("cpuSpeedLimitPercent",""),d.get("gpuThermalLevel",""),d.get("systemWatts",""),d.get("throttled","")]))' "$(command -v pgctl)"; }
echo "t,run,epoch,cpuWatts,gpuWatts,cpuC,gpuC,gpuActivity,fanRPM,cpuSpeedLimit,gpuThermalLevel,systemWatts,throttled" > "$OUT/samples.csv"
echo "t,run,tg_tok_s" > "$OUT/tokens.csv"
RUN=0
for t in $THREADS; do
  RUN=$((RUN+1))
  for i in $(seq 1 40); do g=$(python3 -I -c 'import json,subprocess;d=json.loads(subprocess.run(["pgctl","telemetry"],capture_output=True,text=True).stdout);print(int(max(x["celsius"] for x in d["temperatures"] if x["name"]=="GPU")))'); [ "$g" -le "$COOL_C" ] && break; sleep 10; done
  "$BENCH" -m "$MODEL" -ngl 99 -fa 0 -p 0 -n 384 -r 4 -t "$t" > "$OUT/bench_t${t}_r$RUN.txt" 2>&1 &
  BP=$!
  while kill -0 $BP 2>/dev/null; do echo "$t,$RUN,$(sample)" >> "$OUT/samples.csv"; sleep 3; done
  echo "$t,$RUN,$(grep tg384 "$OUT/bench_t${t}_r$RUN.txt" | sed 's/.*tg384 *| *\([0-9.]*\).*/\1/')" >> "$OUT/tokens.csv"
done
echo done > "$OUT/DONE"
