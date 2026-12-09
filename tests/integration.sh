#!/bin/bash
DIR="$(cd "$(dirname "$0")/.." && pwd)"
RETENT="$DIR/target/debug/retent"
LS="$HOME/Desktop/zword/bench_bins/ls"
GIT="$HOME/Desktop/zword/bench_bins/git"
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
# Rejects any change that suppresses all structs to avoid invented fields.
struct_out=$(timeout 15 $RETENT decompile "$LS" 0x9ef0 2>/dev/null)
if echo "$struct_out" | grep -q "field_a8"; then
    echo "OK     struct_recovery (0x9ef0): field_a8 present"
    PASS=$((PASS+1))
else
    echo "REGR   struct_recovery (0x9ef0): field_a8 missing — struct suppressed?"
    FAIL=$((FAIL+1))
fi

# Two-pointer regression: two independent struct params must produce separate structs.
# Rejects a merge heuristic that conflates unrelated pointers sharing an offset.
TWO="$DIR/tests/two_structs"
if [ -f "$TWO" ]; then
    two_out=$(timeout 15 $RETENT decompile "$TWO" 0x1170 2>/dev/null)
    s1=$(echo "$two_out" | grep -c "^struct ")
    has_20=$(echo "$two_out" | grep -c "field_20")
    has_38=$(echo "$two_out" | grep -c "field_38")
    if [ "$s1" -ge 2 ] && [ "$has_20" -ge 1 ] && [ "$has_38" -ge 1 ]; then
        echo "OK     two_structs: $s1 structs, field_20 and field_38 in separate defs"
        PASS=$((PASS+1))
    else
        echo "REGR   two_structs: expected 2 structs with field_20/field_38 separate (got $s1 structs)"
        FAIL=$((FAIL+1))
    fi
fi

echo ""
echo "PASS=$PASS FAIL=$FAIL CRASH=$CRASH"
[ "$CRASH" -eq 0 ] && [ "$FAIL" -eq 0 ] && echo "ALL PASS" || echo "FAILED"
