#!/usr/bin/env bash
# The 128k cap A/B, repeated: the fixed cap against the SMC's own request.
#
# The claim this has to support is the day's headline - that the fixed cap dies
# at 128k where the SMC-following cap finishes - and the record's rule is three
# reps of each arm.  One run per arm is not evidence by this box's standards:
# the run-to-run spread is 1.5 to 1.7 times.
#
# The arms are paired and interleaved (fixed, smc, fixed, smc, ...) so a change
# in the machine's state cannot favour one arm.
#
#   llama_smc_ab_reps.sh [reps] [floor_w] [ceil_w]
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
S=$HOME/lin_work/arena_ctx
REPS=${1:-3}
FLOOR=${2:-30}
CEIL=${3:-40}

for i in $(seq 1 "$REPS"); do
    bash "$HERE/llama_smc_ab.sh" "smcrep$i" "$S/prompts/p124000.txt" 131072 128 "$FLOOR" "$CEIL"
done
echo "== all $REPS reps done"
