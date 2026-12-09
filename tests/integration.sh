#!/bin/bash
set -euo pipefail
DIR="$(cd "$(dirname "$0")/.." && pwd)"
RETENT="$DIR/target/debug/retent"
LS="${RETENT_TEST_LS:-$HOME/Desktop/zword/bench_bins/ls}"
GIT="${RETENT_TEST_GIT:-$HOME/Desktop/zword/bench_bins/git}"
PASS=0; FAIL=0; CRASH=0

test_func() {
    local bin="$1" addr="$2" name="$3" min_lines="$4"
    local lines=$(timeout 15 $RETENT decompile "$bin" "$addr" 2>/dev/null | wc -l)
    if [ "$lines" -eq 0 ]; then
        echo "CRASH  $name ($addr)"
        CRASH=$((CRASH+1))
    elif [ "$lines" -lt "$min_lines" ]; then
        echo "REGR   $name ($addr): $lines < $min_lines"
        FAIL=$((FAIL+1))
    else
        echo "OK     $name ($addr): ${lines}L"
        PASS=$((PASS+1))
    fi
}

echo "=== retent integration test ==="
test_func "$LS" 0x3262 "error" 15
test_func "$LS" 0x3040 "assert" 3
test_func "$LS" 0x11790 "medium" 10
test_func "$LS" 0x8620 "8620" 30
test_func "$LS" 0xb250 "b250" 50
test_func "$LS" 0xc370 "c370_large" 50
test_func "$LS" 0xd470 "d470_large" 50
test_func "$LS" 0x184a0 "switch" 50
test_func "$LS" 0x1bda0 "huge" 30
test_func "$LS" 0x35a0 "main" 100
test_func "$GIT" 0x28a30 "git" 20

# Struct recovery regression: 0x9ef0 must produce a struct with field_a8.
# Rejects a change that suppresses all structs to hide invented fields.
struct_out=$(timeout 15 $RETENT decompile "$LS" 0x9ef0 2>/dev/null)
if echo "$struct_out" | grep -q "field_a8"; then
    echo "OK     struct_recovery (0x9ef0): field_a8 present"
    PASS=$((PASS+1))
else
    echo "REGR   struct_recovery (0x9ef0): field_a8 missing — struct suppressed?"
    FAIL=$((FAIL+1))
fi

# Two-pointer naming: two params must get distinct struct types.
# This checks naming separation, NOT the merge heuristic — both params stay
# in their original registers so strategy-3 coalescing never runs.
TWO="$DIR/tests/two_structs"
if [ ! -f "$TWO" ]; then
    echo "FAIL   two_structs: fixture binary missing at $TWO"
    FAIL=$((FAIL+1))
else
    two_out=$(timeout 15 $RETENT decompile "$TWO" 0x1170 2>/dev/null)

    # Check that arg0's declared type contains field_20 (distinctive to Alpha).
    # Extract the struct name from arg0's declaration.
    arg0_type=$(echo "$two_out" | grep -oP 'struct \S+ \* arg0' | grep -oP 'struct \S+')
    arg1_type=$(echo "$two_out" | grep -oP 'struct \S+ \* arg1' | grep -oP 'struct \S+')

    if [ -z "$arg0_type" ] || [ -z "$arg1_type" ]; then
        echo "REGR   two_structs: arg0 or arg1 not typed as struct pointer"
        FAIL=$((FAIL+1))
    elif [ "$arg0_type" = "$arg1_type" ]; then
        echo "REGR   two_structs: arg0 and arg1 share the same struct type ($arg0_type)"
        FAIL=$((FAIL+1))
    else
        # Check that field_20 is in arg0's struct definition (not arg1's).
        arg0_def=$(echo "$two_out" | sed -n "/^$arg0_type {/,/^};/p")
        arg1_def=$(echo "$two_out" | sed -n "/^$arg1_type {/,/^};/p")
        ok=true
        if ! echo "$arg0_def" | grep -q "field_20"; then
            echo "REGR   two_structs: field_20 (Alpha-only) not in $arg0_type"
            ok=false
        fi
        if ! echo "$arg1_def" | grep -q "field_38"; then
            echo "REGR   two_structs: field_38 (Beta-only) not in $arg1_type"
            ok=false
        fi
        if echo "$arg0_def" | grep -q "field_38"; then
            echo "REGR   two_structs: field_38 (Beta-only) leaked into $arg0_type"
            ok=false
        fi
        if echo "$arg1_def" | grep -q "field_20"; then
            echo "REGR   two_structs: field_20 (Alpha-only) leaked into $arg1_type"
            ok=false
        fi
        if $ok; then
            echo "OK     two_structs: $arg0_type has field_20, $arg1_type has field_38, no cross-leak"
            PASS=$((PASS+1))
        else
            FAIL=$((FAIL+1))
        fi
    fi
fi

echo ""
echo "PASS=$PASS FAIL=$FAIL CRASH=$CRASH"
if [ "$CRASH" -eq 0 ] && [ "$FAIL" -eq 0 ]; then
    echo "ALL PASS"
    exit 0
else
    echo "FAILED"
    exit 1
fi
