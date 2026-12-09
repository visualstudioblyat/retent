# Handoff: Struct field recovery through SSA register copies

## Promise

The user of retent, decompiling x86-64 ELF binaries, is promised struct field
recovery from binary access patterns on parameter pointers. The supported target
is x86-64 ELF (tested on coreutils `ls`). Excluded: stack-local struct bases,
non-ELF formats, non-x86 architectures.

## Defect

`ls` function at 0xbdb0 accesses `arg0` (passed in RDI, saved to RBX in
the prologue) at offsets 0x20, 0x28, 0x30, 0x58, 0xa8, 0xb0, 0xb8.

Before the fix, retent emitted either:
- Invented fields: `field_2a8, field_2b0, field_2b8` (stack frame offsets
  contaminating struct offsets)
- No struct at all (after the param-only filter was added)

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

The fundamental problem: the SSA builder eliminates Var→Var copies before
the struct scanner runs. The def map has no entry for bases that were copies
of parameters.

## Fix (commit 77145d3)

Three changes in `crates/decompile/src/structs.rs`:

1. **Recursive Load scanning**: `collect_loads_recursive` finds accesses
   inside call arguments and nested expressions, not just top-level
   Store/Load statements.

2. **Pre-SCCP copy preservation**: `collect_copy_edges` runs before SCCP,
   saves Var→Var edges. Passed to struct recovery through the pipeline.

3. **Param coalescing**: bases with no def AND no copy edges AND only
   struct-like accesses (positive offsets < 256) are merged into the
   nearest param base's access bucket. This catches the SSA-inlined
   copies that have no trace in the def map.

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

7 fields, all matching the binary's ground truth.

## Reproduction

```bash
cd ~/Desktop/retent
cargo build
# Defect case — expect 7 fields matching ground truth:
./target/debug/retent decompile ~/Desktop/zword/bench_bins/ls 0xbdb0 | head -20
# Ground truth:
objdump -d ~/Desktop/zword/bench_bins/ls --start-address=0xbdb0 --stop-address=0xc050 | grep '(%rbx)'
# Neighboring case — 6 fields, no regression:
./target/debug/retent decompile ~/Desktop/zword/bench_bins/ls 0x9ef0 | grep struct -A 10
# Ambiguous case — no struct (stack-local base):
./target/debug/retent decompile ~/Desktop/zword/bench_bins/ls 0x6e50 | grep struct
# Integration:
bash tests/integration.sh
```

## Plausible false passes identified

1. The param coalescing heuristic (offset < 256, no def) could incorrectly
   merge a truly separate pointer's accesses into arg0. Test with a function
   that takes two struct pointers with overlapping offset ranges.

2. `field_0` (uint8_t) appears as a minor false positive from a no-def base
   at offset 0. Needs access-site uniqueness: only merge a base if its offset
   set doesn't create conflicts with existing param accesses.

## Smallest remaining counterexample

Stack-local struct recovery is still unsupported. When a function allocates
a struct on the stack (`sub rsp, 0x100; lea rdi, [rsp+0x10]; call init`)
and accesses it at multiple offsets, the struct scanner rejects the base
because it's not a parameter. Fixing this requires:
- Frame analysis: subtract the frame allocation offset from stack accesses
- Distinguish stack slots from struct fields by analyzing whether the offset
  pattern matches a declared local variable or a struct layout

Discriminating test: find or construct a function with a stack-allocated
struct (3+ field accesses through rsp+offset) and verify the scanner either
recovers it correctly or honestly emits no struct (not invented fields).
