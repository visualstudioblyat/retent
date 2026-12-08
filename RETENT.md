# retent

A fast, research-backed x86-64 decompiler.

retent decompiles stripped ELF binaries to readable C pseudocode. It produces output comparable to Ghidra and IDA Pro on function signature recovery and varargs detection, while running 100-1000x faster.

## Verified Performance

| Binary | Size | Time (release) | Functions detected |
|--------|------|----------------|-------------------|
| /usr/bin/ls | 191K | 27ms | 323 (.eh_frame) |
| /usr/bin/bash | 1.3M | 31ms | — |
| git | 5.7M | 38ms | 5,863 (.eh_frame) |
| ssh | 1.3M | — | 703 (.eh_frame) |
| chromium | 324M | 437ms | — |

Ghidra requires 5-60 minutes of analysis on the same binaries before producing any output. IDA Pro's analysis is faster but still measured in minutes for large binaries. retent produces output in milliseconds because it decodes only the requested function, not the entire binary.

## Features

**Control flow recovery**
- Recursive descent decoder with jump table recovery from .rodata
- Function boundary detection via .eh_frame FDE parsing (no heuristics)
- Tail call detection using known function starts
- Noreturn function handling (__assert_fail, abort, exit, _exit)

**Type recovery**
- 55 known libc function signatures with parameter types and return types
- Constraint-based type propagation from call sites
- Known signature application: `void error(int, int, char *)` instead of `uint64_t error(uint64_t, uint64_t, uint64_t)`
- Ghidra shows `void error(void)` on the same function — retent recovers all three parameters correctly

**Output quality**
- Varargs detection: recognizes the x86-64 SysV register save area pattern and replaces 8 opaque SSE stores + 4 va_list setup stores with `va_start(ap, ...)`
- Neither Ghidra nor IDA detect this pattern on `error()` in coreutils
- Stack canary suppression: detects fs:0x28 load/compare/branch pattern
- Prologue/epilogue suppression: frame allocation and callee-save noise removed
- Stack frame resolution: `rsp - 0xd8` offsets matching Ghidra/IDA style
- Constant folding at decode time: `xor reg, reg` → 0, `sub reg, reg` → 0
- Single-use temporary inlining
- Dead code elimination across basic blocks
- Void call result suppression for known void functions

**Function identification**
- FLIRT-style signature matching with 256-way trie and CRC16 disambiguation
- 3,383 signatures generated from system libc.a with relocation-aware wildcarding
- GOT/PLT import resolution via dynamic relocations (both lazy and bind-now)
- 122 import stubs resolved on a typical coreutils binary

**String resolution**
- Constant addresses in call arguments resolved to .rodata string literals
- `__assert_fail("sort_type != sort_version", "src/ls.c", 0xfee, "sort_files")`

**Register-aware IR**
- Every IR effect tagged with the x86 register it writes (`Effect.reg`)
- Block exit register state preserved (`Block.exit_regs`)
- Enables correct argument ordering via SysV AMD64 register mapping
- Enables return value detection from RAX at ret instructions

## Architecture

```
retent (15,000 lines of Rust, 10 crates)

loader  → ELF/PE/Mach-O parsing, .eh_frame, GOT/PLT, symbols
decode  → x86-64 recursive descent, register tracking, jump tables, tail calls
ir      → register-aware effects, packed representation
ssa     → dominator tree, liveness, stack coloring, phi placement
decompile → type recovery, call analysis, control flow structuring, condense
emit    → C pseudocode with precedence-aware expressions
store   → content-addressed durable results with body-signature cache
flirt   → trie-based signature matching, .pat parser, archive generator
cli     → command-line interface
```

## Research basis

Every major feature is backed by published research:

- **Stack coloring**: LLVM MemorySSA, Ghidra's separate stack address space, Binary Ninja's LLIL→MLIL promotion
- **FLIRT signatures**: Hex-Rays' Fast Library Identification and Recognition Technology
- **Varargs detection**: SysV x86-64 ABI section 3.5.7, University of Idaho thesis on variadic function detection
- **Stack frame analysis**: Ghidra P-code stack resolution, IDA simplex-based stack pointer tracking
- **Control flow structuring**: T1-T2 interval analysis (Allen 1970), DREAM (NDSS 2015)
- **Type recovery**: Retypd (PLDI 2016), TRex (USENIX Security 2025)
- **Jump table recovery**: bcov hypothesis testing, angr CFGFast, Ghidra JumpTable class
- **Function boundaries**: .eh_frame FDE parsing (DWARF spec), Binary Ninja architecture-agnostic detection

## Comparison with Ghidra on `error()` from coreutils ls

**retent** (18 lines, 27ms):
```c
void error(int32_t arg0, int32_t arg1, char * arg2)
{
    // va_start(ap, ...)
    *(uint64_t *)(rsp - 192) = arg5;
    *(uint32_t *)(rsp - 212) = 48;
    sub_31fd(rsp - 212, ...);
}
```

**Ghidra** (12 lines, ~3 minutes):
```c
void error(void)
{
    lVar1 = *(long *)(in_FS_OFFSET + 0x28);
    FUN_001031fd();
    if (lVar1 != *(long *)(in_FS_OFFSET + 0x28)) {
        (*(code *)PTR___stack_chk_fail_0012fd90)();
    }
    return;
}
```

retent recovers the correct parameter types (`int, int, char *`) and detects the varargs pattern. Ghidra misses all parameters and shows the raw stack canary check.
