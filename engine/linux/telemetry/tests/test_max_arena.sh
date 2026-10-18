#!/usr/bin/env bash
# plan.py --max-arena: pure arithmetic, no GPU.  usage: tests/test_max_arena.sh [path/to/plan.py]
P=${1:-$(dirname "$0")/../plan.py}
fail=0
check() { # name expected_stdout expected_rc args...
  local n=$1 want=$2 wrc=$3; shift 3
  local out rc; out=$(python3 "$P" "$@" 2>/dev/null); rc=$?
  if [ "$out" = "$want" ] && [ $rc -eq $wrc ]; then echo "ok   $n"; else echo "FAIL $n: got '$out' rc=$rc, want '$want' rc=$wrc"; fail=1; fi
}
checkv() { # name expected_rc expected_verdict_word args...   (--csv: vram gtt gtt_free verdict)
  local n=$1 wrc=$2 want=$3; shift 3
  local out rc; out=$(python3 "$P" "$@" 2>/dev/null); rc=$?
  if [ "${out##* }" = "$want" ] && [ $rc -eq $wrc ]; then echo "ok   $n ($out)"; else echo "FAIL $n: got '$out' rc=$rc, want verdict '$want' rc=$wrc"; fail=1; fi
}

# --wall-margin 0 / --ceiling is the raw arithmetic ceiling.  handoff §3 table @ n26/ub256:
# q4_0 128k = 1311 raw -> 1280 floored, q8_0 128k = 665 raw -> 640 floored, q8_0 2k = 2007 -> 1920.
check "ceiling  q4_0 128k n26 -> 1280"  1280 0 --max-arena --ceiling --ctx 131072 --kv q4_0 --ub 256 --ncm 26
check "ceiling  q8_0 128k n26 -> 640"    640 0 --max-arena --wall-margin 0 --ctx 131072 --kv q8_0 --ub 256 --ncm 26
check "ceiling  q8_0 2k n26 -> 1920"    1920 0 --max-arena --ceiling --ctx 2048 --kv q8_0 --ub 256 --ncm 26
check "ceiling  q8_0 192k n26 refuses"    "" 3 --max-arena --ctx 196608 --kv q8_0 --ub 256 --ncm 26
check "ceiling  q8_0 256k n26 refuses"    "" 3 --max-arena --ctx 262144 --kv q8_0 --ub 256 --ncm 26

# the default answers the *frontier*: the same ceiling minus WALL_MARGIN, floored (audit §3)
check "frontier q4_0 128k n26 -> 1152"  1152 0 --max-arena --ctx 131072 --kv q4_0 --ub 256 --ncm 26
check "frontier q8_0 128k n26 -> 512"    512 0 --max-arena --ctx 131072 --kv q8_0 --ub 256 --ncm 26
check "frontier q8_0 2k n26 -> 1792"    1792 0 --max-arena --ctx 2048 --kv q8_0 --ub 256 --ncm 26
# a context that only fits below the wall answers 0 (launch with no arena), not a refusal
check "frontier clamps at 0, no refuse"    0 0 --max-arena --ctx 194900 --kv q8_0 --ub 256 --ncm 26

# the GTT half of the death rule: host experts past the 7933 MiB pool device-lose at load
checkv "ncm 30 refuses (GTT)"          3 refuse --csv --ctx 2048 --kv q4_0 --ub 256 --ncm 30 --arena 0
checkv "ncm 28 refuses (GTT)"          3 refuse --csv --ctx 2048 --kv q4_0 --ub 256 --ncm 28 --arena 0
checkv "ncm 27 passes, warned"         0 warn   --csv --ctx 2048 --kv q4_0 --ub 256 --ncm 27 --arena 0
checkv "ncm 26 clean"                  0 ok     --csv --ctx 2048 --kv q4_0 --ub 256 --ncm 26 --arena 0

# the ceiling result must itself pass the gate, and +128 must not
for spec in "131072 q4_0 256 26" "131072 q8_0 256 26" "32768 q8_0 512 26" "65536 q4_0 128 24"; do
  set -- $spec; c=$(python3 "$P" --max-arena --ceiling --ctx $1 --kv $2 --ub $3 --ncm $4)
  python3 "$P" --csv --ctx $1 --kv $2 --ub $3 --ncm $4 --arena "$c" >/dev/null;           r1=$?
  python3 "$P" --csv --ctx $1 --kv $2 --ub $3 --ncm $4 --arena $((c+128)) >/dev/null;     r2=$?
  if [ $r1 -eq 0 ] && [ $r2 -eq 3 ]; then echo "ok   edge $spec ($c)"; else echo "FAIL edge $spec: $c rc=$r1/$r2"; fail=1; fi
done

# and the default (frontier) value must leave WALL_MARGIN + VRAM_RESERVE = 160 MiB of VRAM headroom
for spec in "131072 q4_0 256 26" "131072 q8_0 256 26" "2048 q8_0 256 26" "32768 q4_0 512 26"; do
  set -- $spec; a=$(python3 "$P" --max-arena --ctx $1 --kv $2 --ub $3 --ncm $4)
  res=$(python3 "$P" --csv --ctx $1 --kv $2 --ub $3 --ncm $4 --arena "$a" 2>/dev/null); r1=$?
  hr=$((8176 - ${res%% *}))
  if [ $r1 -eq 0 ] && [ "$hr" -ge 160 ]; then echo "ok   frontier $spec (arena $a, $hr MiB free)"; else echo "FAIL frontier $spec: arena $a rc=$r1 headroom $hr"; fail=1; fi
done
exit $fail
