# Architecture baseline — retent at 9994f3a

This is the original baseline. The [current parity milestones](README.md#roadmap) and the experiment below use newer evidence.

## Calibrating the correctness check

**Decision.** Use executable behavior to accept semantic fixes. Use line count and compilability as diagnostics.

**Prediction.** For an optimized ELF fixture implementing `return p[3]`, both the emitted C and a deliberately broken version that adds the offset after the dereference should compile and have the same line count. Only the emitted C should agree with a separately compiled native reference.

**Observed on 2026-12-09.** The working tree at `5abb987` with the local SSA and emitter fixes produced 19 lines for both variants. Both compiled with `cc -O2 -Wall -Werror`. With `p[0] = 1` and `p[3]` swept from 0 to 255, the emitted version had 0 mismatches and exited 0. The broken version had 255 mismatches and exited 1.

**Decision after the run.** The prediction held. Adopt native execution as the reference for this fixture class. This experiment establishes the byte-load check's ability to reject the precedence bug. The relative frequency of loader, lifter, SSA, and emission failures across projects is still open.

Revision: 9994f3a (2026-12-08). 106 commits, 22,892 lines, 10 crates.

## 1. Production target

**User:** reverse engineer reading decompiled C output from stripped x86-64 ELF binaries.
**Task:** identify which branch invokes an imported routine, which object a load belongs to, and where the evidence runs out.
**Current alternative:** Ghidra (free, slow), IDA Pro (paid, fast), zword (fast, lower quality).
**Consequence of wrong answer:** analyst follows a false call site or misattributes a field, wastes investigation time.
**Supported:** x86-64 ELF, System V ABI, GCC/Clang-compiled. No PE, no Mach-O, no 32-bit.

## 2. Component inventory

| Component | Lines | Status | Notes |
|---|---|---|---|
| types | 59 | traced | Variable enum with StackSlot |
| ir | ~103 | traced | Register-aware Effect, Block with exit_regs |
| decode | ~2900 | traced | Recursive descent, jump tables, GOT tail calls, SSE, SETcc |
| ssa | ~1950 | traced | CHK dominators, liveness, stack discovery, SSA builder |
| decompile | ~5600 | traced | Pipeline: types→calls→SCCP→structs→propagate→merge→condense |
| emit | ~3300 | traced | C emission, structurer (T1-T2 intervals), goto reduction |
| loader | ~550 | traced | ELF via object crate, .eh_frame FDE, GOT/PLT |
| store | ~475 | inspected | Content-addressed cache |
| flirt | ~510 | inspected | Trie matcher, CRC16, 3383 signatures from libc.a |
| cli | ~300 | traced | 256MB stack thread, symbol lookup, FLIRT, string resolution |

Uninspected: store invalidation behavior, FLIRT false positive rate on non-libc binaries.

## 3. Capability table

| Capability | Target | Observed | Level | Verdict | Evidence | Next check |
|---|---|---|---|---|---|---|
| Decode x86-64 instructions | All user-mode insns | iced-x86 handles decode; lift covers ~40 opcodes | 2 | pass | 11 functions across ls+git, 0 crashes | SSE-heavy function |
| Function boundary detection | .eh_frame FDEs | 323 on ls, 74K on Chromium | 2 | pass | integration.sh | Stripped binary with no .eh_frame |
| Call site recovery | Every call instruction visible | 13/13 on 0xbdb0, 2/2 on 0xaf50. 20/33 on 0xb250, 5/27 on 0x6e50 | 2 | **partial** | Per-site trace 0xbdb0 ✓, 0xaf50 ✓. Prior "76/71 vs zword" was inflated (extern decls + wrong boundaries). 0xb250 and 0x6e50 uninvestigated | Trace 0xb250 and 0x6e50 per-site |
| Struct field recovery | Correct offsets from access patterns | 7/7 on 0xbdb0, 6/6 on 0x9ef0 | 2 | pass | Ground truth via objdump, two-pointer test | Stack-local structs |
| Known function signatures | libc names, param types, return types | 100+ sigs, FLIRT 3383 patterns | 1 | open | FLIRT matches on ls; false positive rate unmeasured | Non-libc binary |
| Control flow structuring | Readable if/else/while/switch | 86% goto reduction (measured on ls) | 1 | open | Goto count; no readability study | User evaluation |
| Output compilability | gcc -fsyntax-only passes | 1/4 tested functions compile | 0 | **FAIL** | 0x3262 compiles; 0x3040, 0x9ef0, 0xbdb0 have errors | Undeclared vars, type mismatches |
| Tail call recovery | jmp to known function = return call() | GOT indirect + direct | 2 | pass | 0x9ef0 strcmp recovered | Conditional tail call |
| Canary suppression | Canary checks hidden, normal path preserved | Fixed: was taking wrong branch | 2 | pass | 0xbdb0: 13/36→36/36 blocks reachable | Other functions with canary |
| Crash resistance | No crash on 30 random functions | 29/30 (0x5fb0 crashes) | 1 | open | integration.sh (11 functions pass) | 0x5fb0 infinite recursion |
| Speed | Faster than Ghidra on same binary | <1s on ls, ~seconds on Chromium | 2 | pass | Timed runs | Formal benchmark vs Ghidra headless |

## 4. Dimension checks

**Correctness:** The integration checker has three demonstrated weaknesses: (1) it counts grep hits including extern declarations — a function with 7 extern declarations and 0 body calls scores 7; (2) the min-line threshold of 3 passes on trivial output (3 lines of boilerplate); (3) it cannot distinguish a call name on a reachable branch from one on an unreachable branch. The two-pointer test correctly rejects cross-leaked fields by checking each param's declared struct type. Compilability is the strictest gate — 3/4 functions fail.

**Coverage:** x86-64 ELF only. No PE tested. No 32-bit tested. SSE partially lifted. AVX untested.

**Scale:** ls (139KB) works. Chromium (324MB) decodes but output not validated. No memory limit testing.

**Reliability:** 1/30 random functions crashes (0x5fb0). No timeout handling beyond the 15s in integration.sh.

**Operation:** `cargo build && bash tests/integration.sh` works from a clean checkout. No CI. No merge gate.

**User utility:** No user evaluation performed. Desk review only.

## 5. Byte-level trace (8B 47 28 at ls 0xbf60)

Binary: `48 8b 7b 20` = `mov 0x20(%rbx),%rdi` at 0xbf60. RBX holds arg0 (copied from RDI at 0xbdc6).
This is a 8-byte load at displacement 0x20 from arg0.

retent output: `struct struct_bdb0 { ... uint64_t field_20; ... }`. The field appears in the struct definition. The load is consumed as an argument to a later call. Ownership attributed to arg0 through the param copy tracing (rbx→rdi via pre-SCCP edge collection).

## 6. Control-flow trace (3 calls to sub_6e50 at 0xbf87, 0xbf93, 0xbf9f)

All three appear in retent's body output at lines 79-81 with distinct global string arguments (0x30060, 0x300a0, 0x30070). Each is a direct call, not duplicated across branches. The predecessor condition (a series of `cmpb` canary checks that were previously cutting these blocks off) is now preserved.

Before the canary fix: 0/3 visible. After: 3/3 visible.

## 7. Ranked gaps

| Rank | Gap | Consequence | Exposure | Fix cost | Blocks |
|---|---|---|---|---|---|
| 1 | Output doesn't compile (3/4 fail) | Analyst can't recompile modified output | Every function | Medium — undeclared vars, type casts | Nothing |
| 2 | 0x5fb0 crash (infinite expr recursion) | Crash on some functions | ~3% of random functions | Medium — iterative substitution | Nothing |
| 3 | 0xaf50, 0x6e50 missing calls | Analyst misses behavior | Unknown % of functions | Low — likely same canary pattern | Nothing |
| 4 | No CI enforcement | Gate exists but isn't mandatory | Every merge | Low — GitHub Actions | Nothing |
| 5 | No user evaluation | Don't know if output is useful | Entire project | High — needs real users | Nothing |

## 8. Rollback

```bash
cp ~/.claude/CLAUDE.md.backup-20261208 ~/.claude/CLAUDE.md
```
