#!/usr/bin/env bash
# plan.py --max-arena: pure arithmetic, no GPU.  usage: tests/test_max_arena.sh [path/to/plan.py]
P=${1:-$(dirname "$0")/../plan.py}
fail=0
check() { # name expected_stdout expected_rc args...
  local n=$1 want=$2 wrc=$3; shift 3
  local out rc; out=$(python3 "$P" "$@" 2>/dev/null); rc=$?
  if [ "$out" = "$want" ] && [ $rc -eq $wrc ]; then echo "ok   $n"; else echo "FAIL $n: got '$out' rc=$rc, want '$want' rc=$wrc"; fail=1; fi
}
# handoff §3 table @ n26/ub256: q4_0 128k = 1311 raw -> 1280 floored
check "q4_0 128k n26 -> 1280"   1280 0 --max-arena --ctx 131072 --kv q4_0 --ub 256 --ncm 26
check "q8_0 128k n26 -> 640"     640 0 --max-arena --ctx 131072 --kv q8_0 --ub 256 --ncm 26
check "q8_0 2k n26 -> 1920"     1920 0 --max-arena --ctx 2048   --kv q8_0 --ub 256 --ncm 26
check "q8_0 192k n26 refuses"      "" 3 --max-arena --ctx 196608 --kv q8_0 --ub 256 --ncm 26
check "q8_0 256k n26 refuses"      "" 3 --max-arena --ctx 262144 --kv q8_0 --ub 256 --ncm 26
# the floored result must itself pass the gate, and +128 must not
for spec in "131072 q4_0 256 26" "131072 q8_0 256 26" "32768 q8_0 512 26" "65536 q4_0 128 24"; do
  set -- $spec; a=$(python3 "$P" --max-arena --ctx $1 --kv $2 --ub $3 --ncm $4)
  python3 "$P" --csv --ctx $1 --kv $2 --ub $3 --ncm $4 --arena "$a" >/dev/null;           r1=$?
  python3 "$P" --csv --ctx $1 --kv $2 --ub $3 --ncm $4 --arena $((a+128)) >/dev/null;     r2=$?
  if [ $r1 -eq 0 ] && [ $r2 -eq 3 ]; then echo "ok   edge $spec ($a)"; else echo "FAIL edge $spec: $a rc=$r1/$r2"; fail=1; fi
done
exit $fail
