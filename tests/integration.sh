#!/bin/bash
RETENT="./target/debug/retent"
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
echo ""
echo "PASS=$PASS FAIL=$FAIL CRASH=$CRASH"
[ "$CRASH" -eq 0 ] && [ "$FAIL" -eq 0 ] && echo "ALL PASS" || echo "FAILED"
