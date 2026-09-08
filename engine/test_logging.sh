#!/usr/bin/env bash
# Zero-dependency tests for the logging seam in run_benchmark.sh.
# Asserts that log / run_capture / report_file all funnel through redact().
set -u

SCRIPT_DIR="$(cd -- "$(dirname -- "$0")" && pwd)"
source "$SCRIPT_DIR/run_benchmark.sh"

fail=0
assert() {
    local desc="$1" cond="$2"
    if eval "$cond"; then
        echo "PASS: $desc"
    else
        echo "FAIL: $desc"
        fail=1
    fi
}

# log redacts the home path into the literal $HOME token, and removes the real path.
out=$(log "home is $HOME")
assert "log emits literal \$HOME token" 'printf "%s" "$out" | grep -q "\$HOME"'
assert "log removes the real home path" '[[ "$out" != *"$HOME"* ]]'

# log also redacts any /Users/<name> path.
out=$(log "file is /Users/someone/Models/x.gguf")
assert "log redacts /Users/ paths" 'printf "%s" "$out" | grep -q "\$HOME"'

# run_capture redacts command output.
out=$(run_capture bash -c "echo located at $HOME/foo")
assert "run_capture redacts command output" 'printf "%s" "$out" | grep -q "\$HOME"'
assert "run_capture removes the real home path" '[[ "$out" != *"$HOME"* ]]'

# report_file redacts file contents.
f=$(mktemp); echo "path $HOME/bar" >"$f"
out=$(report_file "$f")
assert "report_file redacts file contents" 'printf "%s" "$out" | grep -q "\$HOME"'
assert "report_file removes the real home path" '[[ "$out" != *"$HOME"* ]]'
rm -f "$f"

if [[ "$fail" -eq 0 ]]; then
    echo "all logging tests passed"
    exit 0
else
    echo "logging tests FAILED"
    exit 1
fi
