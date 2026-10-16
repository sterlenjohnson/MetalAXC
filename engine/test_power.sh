#!/usr/bin/env bash
# Zero-dependency tests for the power governor seam in run_benchmark.sh.
# Stubs PowerGovernor on disk and asserts the parts that would otherwise only
# be provable by heating up a real machine: temperature parsing, the bounded
# call that keeps a stale PowerGovernor build from hanging the harness, the
# cooldown gate, and the refusal to change a profile it could not put back.
set -u

SCRIPT_DIR="$(cd -- "$(dirname -- "$0")" && pwd)"

STUB_DIR=$(mktemp -d)
cat > "$STUB_DIR/llama-bench" <<'EOF'
#!/usr/bin/env bash
exit 0
EOF
chmod +x "$STUB_DIR/llama-bench"
PATH="$STUB_DIR:$PATH"

# The stub answers the two verbs the seam uses and records every call, so a
# test can assert that a verb was *not* run as well as that it was.
PG_LOG="$STUB_DIR/calls.log"
cat > "$STUB_DIR/PowerGovernor" <<'EOF'
#!/usr/bin/env bash
printf '%s\n' "$*" >> "$PG_LOG"
case "$*" in
    *--hardware-status*)
        [[ "${STUB_HANGS:-0}" == "1" ]] && sleep 60
        echo "fans=Fan 1:4007, Fan 2:4006"
        [[ "${STUB_NO_TEMPS:-0}" == "1" ]] || echo "temps=CPU:${STUB_CPU_TEMP:-56.8}, GPU:54.9, Battery:38.2"
        echo "cpuWatts=3.95 gpuWatts=6.00 gpuActivity=3.0"
        ;;
    *--status*)
        # A build older than the control surface prints nothing and launches
        # the menu-bar app instead of answering.
        [[ "${STUB_OLD_BUILD:-0}" == "1" ]] && exit 0
        echo "enabled=true"
        echo "acProfile=${STUB_PROFILE:-balanced}"
        ;;
    *--profile*)
        [[ "${STUB_PROFILE_FAILS:-0}" == "1" ]] && exit 2
        ;;
esac
exit 0
EOF
chmod +x "$STUB_DIR/PowerGovernor"
export PG_LOG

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

POWER_GOVERNOR="$STUB_DIR/PowerGovernor"
load_config

# --- discovery -------------------------------------------------------------
assert "stub PowerGovernor is available" 'pg_available'
POWER_GOVERNOR="$STUB_DIR/does-not-exist"
assert "a missing PowerGovernor is unavailable" '! pg_available'
assert "pg_cpu_temp is empty without PowerGovernor" '[[ -z "$(pg_cpu_temp)" ]]'
POWER_GOVERNOR="$STUB_DIR/PowerGovernor"

# --- temperature parsing ---------------------------------------------------
assert "CPU temperature parsed from the temps line" '[[ "$(STUB_CPU_TEMP=61.5 pg_cpu_temp)" == "61.5" ]]'
assert "no temps line reads as no temperature" '[[ -z "$(STUB_NO_TEMPS=1 pg_cpu_temp)" ]]'
assert "hotter_than compares decimals" 'pg_hotter_than 70.4 70 && ! pg_hotter_than 69.9 70'

# --- the bounded call ------------------------------------------------------
# A PowerGovernor too old for a verb does not reject it: it falls through and
# launches the GUI. Unbounded, that hangs the benchmark forever.
PG_TIMEOUT=1
STUB_HANGS=1 pg_run --hardware-status >/dev/null 2>&1; rc=$?
assert "a hanging PowerGovernor is killed and reported" '[[ $rc -eq 124 ]]'
assert "a hanging PowerGovernor yields no temperature" '[[ -z "$(STUB_HANGS=1 pg_cpu_temp)" ]]'
PG_TIMEOUT=20

# --- the cooldown gate -----------------------------------------------------
COOLDOWN_TEMP_C=0
COOLDOWN_POLL_SECONDS=1
COOLDOWN_MAX_SECONDS=0
: > "$PG_LOG"
thermal_gate "test" >/dev/null
assert "COOLDOWN_TEMP_C=0 reads no temperature at all" '[[ ! -s "$PG_LOG" ]]'

COOLDOWN_TEMP_C=70
assert "a cool machine passes the gate immediately" \
    '[[ "$(STUB_CPU_TEMP=56.8 thermal_gate test)" == *"at or below 70C"* ]]'
assert "a hot machine is reported and bounded by COOLDOWN_MAX_SECONDS" \
    '[[ "$(STUB_CPU_TEMP=88.0 thermal_gate test)" == *"starting test anyway"* ]]'
assert "an unreadable sensor never reads as a cold machine" \
    '[[ "$(STUB_NO_TEMPS=1 thermal_gate test)" == *"no CPU temperature reported"* ]]'

COOLDOWN_SECONDS=0
assert "thermal_pause with no fixed sleep still gates on temperature" \
    '[[ "$(STUB_CPU_TEMP=56.8 thermal_pause test)" == *"at or below 70C"* ]]'

# --- profile control is opt-in and reversible ------------------------------
POWER_PROFILE=""
: > "$PG_LOG"
pg_apply_profile
assert "no POWER_PROFILE changes nothing" '[[ ! -s "$PG_LOG" ]]'

POWER_PROFILE=cool
: > "$PG_LOG"
STUB_OLD_BUILD=1 pg_apply_profile 2>/dev/null; rc=$?
assert "an unreadable current profile is refused" '[[ $rc -eq 2 ]]'
assert "a refused profile change never wrote one" '! grep -q -- "--profile" "$PG_LOG"'

: > "$PG_LOG"
PG_PROFILE_RESTORE=""
STUB_PROFILE=performance pg_apply_profile >/dev/null
assert "the requested profile is applied" 'grep -q -- "--profile cool" "$PG_LOG"'
assert "the previous profile is remembered" '[[ "$PG_PROFILE_RESTORE" == "performance" ]]'
pg_restore_profile >/dev/null
assert "the previous profile is restored" 'grep -q -- "--profile performance" "$PG_LOG"'
assert "restoring twice does not fire twice" '[[ -z "$PG_PROFILE_RESTORE" ]]'

: > "$PG_LOG"
PG_PROFILE_RESTORE=""
STUB_PROFILE=cool pg_apply_profile >/dev/null
assert "a profile already in place is left alone" '! grep -q -- "--profile" "$PG_LOG"'
assert "nothing is restored when nothing changed" '[[ -z "$PG_PROFILE_RESTORE" ]]'

# --- config contract -------------------------------------------------------
POWER_PROFILE=turbo load_config; rc=$?
assert "invalid POWER_PROFILE rejected" '[[ $rc -eq 2 ]]'
POWER_PROFILE=cool POWER_GOVERNOR="$STUB_DIR/does-not-exist" load_config 2>/dev/null; rc=$?
assert "POWER_PROFILE without PowerGovernor rejected" '[[ $rc -eq 2 ]]'
COOLDOWN_TEMP_C=hot load_config 2>/dev/null; rc=$?
assert "non-integer COOLDOWN_TEMP_C rejected" '[[ $rc -eq 2 ]]'
COOLDOWN_POLL_SECONDS=0 COOLDOWN_TEMP_C=70 load_config 2>/dev/null; rc=$?
assert "a zero poll interval with gating on is rejected" '[[ $rc -eq 2 ]]'

rm -rf "$STUB_DIR"
if [[ "$fail" -eq 0 ]]; then
    echo "all power tests passed"
    exit 0
else
    echo "power tests FAILED"
    exit 1
fi
