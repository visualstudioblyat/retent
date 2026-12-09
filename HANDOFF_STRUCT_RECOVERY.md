# Handoff: Struct field recovery through SSA register copies

## Promise

The user of retent, decompiling x86-64 ELF binaries, is promised struct field
recovery from binary access patterns on parameter pointers. The supported target
is x86-64 ELF (tested on coreutils `ls` and a synthetic two-pointer binary).
Excluded: stack-local struct bases, non-ELF formats, non-x86 architectures.

## Defect

`ls` function at 0xbdb0 accesses `arg0` (passed in RDI, saved to RBX in
the prologue) at offsets 0x20, 0x28, 0x30, 0x58, 0xa8, 0xb0, 0xb8.

Before the fix, retent emitted either:
- Invented fields: `field_2a8, field_2b0, field_2b8` (stack frame offsets
  contaminating struct offsets)
- No struct at all (after the param-only filter was added)

## Ground truth (per instruction)

The copy connecting the two registers:
```
0xbdc6: mov %rdi,%rbx      (arg0 saved to callee-save RBX)
```

RDI-relative accesses (arg0 before copy):
```
0xbfdb: mov  0x28(%rdi),%rdx    base=RDI  disp=0x28  width=8  read
0xbfdf: cmp  0x30(%rdi),%rdx    base=RDI  disp=0x30  width=8  read
0xbfe9: mov  %rcx,0x28(%rdi)    base=RDI  disp=0x28  width=8  write
```

RBX-relative accesses (arg0 after copy):
```
0xbe29: cmpb $0x0,0xb8(%rbx)    base=RBX  disp=0xb8  width=1  read
0xbe6b: cmpb $0x0,0xb8(%rbx)    base=RBX  disp=0xb8  width=1  read
0xbee7: mov  0xb0(%rbx),%rcx    base=RBX  disp=0xb0  width=8  read
0xbf60: mov  0x20(%rbx),%rdi    base=RBX  disp=0x20  width=8  read
0xbfb0: mov  0xa8(%rbx),%edx    base=RBX  disp=0xa8  width=4  read
0xbfb6: mov  0x30(%rbx),%esi    base=RBX  disp=0x30  width=4  read
0xbfb9: movzbl 0xb8(%rbx),%edi  base=RBX  disp=0xb8  width=1  read
0xbfff: mov  0x58(%rbx),%rdi    base=RBX  disp=0x58  width=8  read
```

Distinct offsets: 0x20(8), 0x28(8), 0x30(4), 0x58(8), 0xa8(4), 0xb0(8), 0xb8(1).
Signedness, field boundaries between adjacent fields, and the meaning of
intervening padding bytes remain unknown from the binary alone.

## Root cause (traced through the pipeline)

```
Instruction:    mov rbx, rdi        (save arg0 to callee-save register)
Decoder:        assigns rbx a new ValueId (v214)
SSA builder:    inlines the trivial v214 = v1 copy — no Statement::Assign
SCCP:           eliminates any surviving copy assignments
Struct scanner: sees v214 with NO DEF in the def map
                v214 is NOT in param_ids → rejected
                accesses at 0xa8, 0x30, 0xb8 through v214 are lost
```

## Fix (commits 77145d3, latest)

Four changes:

1. **Recursive Load scanning** (`collect_loads_recursive`): finds accesses
   inside call arguments and nested expressions, not just top-level
   Store/Load statements.

2. **Pre-SCCP copy preservation** (`collect_copy_edges`): runs before SCCP,
   saves Var→Var edges. Passed to struct recovery through the pipeline.

3. **Param coalescing**: bases with no def AND no copy edges AND only
   struct-like accesses (positive offsets < 256, > 0) are merged into the
   nearest param base's access bucket. This catches SSA-inlined copies.
   Only fires for bases NOT already in param_ids — actual params stay separate.

4. **Per-candidate struct naming**: when a function has multiple struct
   candidates, each gets a unique name (`struct_ADDR`, `struct_ADDR_2`, etc.)
   instead of sharing the same name.

## After

```c
struct struct_bdb0 {
    uint8_t _pad_0[32];
    uint64_t field_20;
    uint64_t field_28;
    uint64_t field_30;
    uint8_t _pad_38[32];
    uint64_t field_58;
    uint8_t _pad_60[72];
    uint32_t field_a8;
    uint8_t _pad_ac[4];
    uint64_t field_b0;
    uint8_t field_b8;
};
```

7 fields, all matching the binary's ground truth offsets.

## Two-pointer test (the false pass the reviewer predicted)

Synthetic binary `tests/two_structs.c`: two params (Alpha at RDI, Beta at RSI),
shared offset 0x28, distinctive offsets 0x20/0x30 (Alpha) and 0x30/0x38 (Beta).

Result: **two separate structs recovered.** Each distinctive access stays with
its own parameter. The shared offset 0x28 appears in both structs correctly.
The merge heuristic did not fire because both bases are actual params.

```c
struct struct_1170_2 {   // Alpha / arg0
    uint64_t field_20;   // distinctive ✓
    uint64_t field_28;   // shared ✓
    uint32_t field_30;   // distinctive ✓
};
struct struct_1170 {     // Beta / arg1
    uint64_t field_28;   // shared ✓
    uint64_t field_30;   // distinctive ✓
    uint32_t field_38;   // distinctive ✓
};
```

This test is in `tests/integration.sh` as check #13.

## False passes identified and status

1. **Two unrelated pointers sharing an offset** — TESTED AND REJECTED.
   The merge heuristic only fires for no-def/no-copy bases, never for
   actual params. Two-pointer test proves separation.

2. **field_0 false positive** — CORRECTED. The `offset > 0` guard in the
   merge heuristic excludes offset-0 accesses from coalescing. The
   seven-field struct in the current output has no field_0. The handoff
   previously mentioned it from a mid-development state; it no longer exists.

## Reproduction

```bash
cd ~/Desktop/retent
cargo build
# Primary case — expect 7 fields (0x20–0xb8):
./target/debug/retent decompile ~/Desktop/zword/bench_bins/ls 0xbdb0 | head -20
# Ground truth:
objdump -d ~/Desktop/zword/bench_bins/ls --start-address=0xbdb0 --stop-address=0xc050 | grep -E '\(%rbx\)|\(%rdi\)'
# Neighboring case — 6 fields, no regression:
./target/debug/retent decompile ~/Desktop/zword/bench_bins/ls 0x9ef0 | grep struct -A 10
# Two-pointer case — 2 separate structs:
./target/debug/retent decompile tests/two_structs 0x1170
# Full integration (13 checks):
bash tests/integration.sh
```

## Remaining

- **Stack-local struct recovery** still unsupported. Needs frame offset subtraction.
- **Merge heuristic scope**: the coalescing (strategy 3) is a guess for bases
  with no provenance. It works on 0xbdb0 because the binary's pattern matches
  (single param copied to callee-save). A function where an unrelated local
  pointer happens to access small positive offsets with no def could still be
  incorrectly merged. The next discriminating test: a function with a local
  malloc'd pointer (not a param) accessing offsets < 256.
