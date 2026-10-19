#!/bin/sh
# Runs every fixture shape for every ported kernel and reports each exit status, so a change to a
# shader or to the harness has a before/after that is one command.
#
#   sh tools/verify_all.sh
#
# Exits non-zero if any fixture fails; the harness writes its own PASS/FAIL per fixture.
set -u

cd "$(dirname "$0")/.." || exit 2
tmp="${TMPDIR:-/tmp}/strata-vulkan-verify"
mkdir -p "$tmp"
fail=0

run() {
    kind=$1
    name=$2
    shift 2
    dir="$tmp/$kind-$name"
    if ! python3 tools/gen_fixture.py --out "$dir" --type "$kind" "$@" >"$dir.gen.log" 2>&1; then
        printf '%-5s %-10s fixture generation FAILED\n' "$kind" "$name"
        fail=1
        return
    fi
    # Every rows-per-workgroup build must pass the same fixture: they are the same dot, only the
    # number of rows sharing each activation load differs.
    for rows in 1 2 4; do
        log="$dir-r$rows.log"
        if ./build/mmvq_parity "$dir" --rows "$rows" --quiet >"$log" 2>&1; then
            printf '%-5s %-10s rows=%s  exit 0   %s\n' "$kind" "$name" "$rows" \
                "$(sed -n 's/^  rows past the envelope.*->  //p' "$log")"
        else
            printf '%-5s %-10s rows=%s  exit %s   FAILED\n' "$kind" "$name" "$rows" "$?"
            fail=1
        fi
    done
}

for k in q4_k q5_k; do
    run "$k" probe --probe
    run "$k" realistic --rows 640 --cols 2560
    run "$k" big --rows 4096 --cols 4096
    run "$k" hostile --rows 640 --cols 2560 --raw
done

if [ "$fail" -eq 0 ]; then
    echo "all fixtures: PASS"
else
    echo "all fixtures: FAILED"
fi
exit "$fail"
