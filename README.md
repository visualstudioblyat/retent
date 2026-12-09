# retent

A native x86-64 ELF decompiler written in Rust.

retent takes a stripped binary and produces C pseudocode. It supports single-function and whole-binary decompilation with callee-first ordering.

## Install

Requires Rust (stable). No other dependencies.

```bash
git clone https://github.com/visualstudioblyat/retent.git
cd retent
cargo build --release
```

The binary is at `target/release/retent`.

## Usage

Decompile a single function by address:

```bash
retent decompile /usr/bin/ls 0x3262
```

Decompile an entire binary (callee-first order, all .eh_frame functions):

```bash
retent decompile-all /usr/bin/ls > ls_decompiled.c
```

## What it does

- Recursive-descent x86-64 decoding via iced-x86
- SSA construction with Cooper-Harvey-Kennedy dominators
- Struct recovery from memory access patterns
- FLIRT signature matching against libc
- Jump table and GOT tail call recovery
- Control flow structuring with goto reduction
- Whole-binary batch decompilation with Tarjan SCC ordering

## What it produces

```c
struct struct_bdb0 {
    uint64_t field_20;
    uint64_t field_28;
    uint64_t field_30;
    uint64_t field_58;
    uint32_t field_a8;
    uint64_t field_b0;
    uint8_t field_b8;
};

int32_t sub_bdb0(struct struct_bdb0 * arg0, uint64_t arg1, uint8_t * arg2)
{
    ...
    sub_6e50(0x30060ULL);
    sub_6e50(0x300a0ULL);
    sub_6e50(0x30070ULL);
    tmp_166 = sub_b750(tmp_163, tmp_162);
    ...
}
```

## Current state

Measured on coreutils at -O2 (6,287 functions across 92 binaries):

| Metric | retent | What it means |
|--------|--------|---------------|
| DecBench union | 0.4% | Perfect on at least one metric |
| DecBench byte_match | 0.1% | Recompiles to matching assembly |
| DecBench type_match | 0.3% | Variable types match DWARF |
| Batch success | 98% | Functions decompiled without crash |
| Batch speed | 12.8s | 323 functions from ls (release build) |

This is an early-stage tool. The output is readable but types are mostly `uint64_t`, variables are unnamed (`tmp_N`), and compilability without suppressing warnings is around 10%.

## Architecture

```
crates/
  types/       59 lines    Variable and type definitions
  ir/         119 lines    Register-aware intermediate representation
  decode/    3462 lines    x86-64 recursive descent decoder
  ssa/       1955 lines    SSA construction and stack discovery
  decompile/ 11978 lines   Pipeline: types, calls, SCCP, structs, propagation
  emit/      3328 lines    C code emission and control flow structuring
  loader/     922 lines    ELF loading, .eh_frame, GOT/PLT
  store/      474 lines    Content-addressed decompilation cache
  flirt/      511 lines    Function signature matching
  cli/        424 lines    CLI driver
```

## Tests

```bash
cargo build && bash tests/integration.sh
```

The integration script uses fixed addresses in the benchmark builds of `ls` and `git`. Set `RETENT_TEST_LS` and `RETENT_TEST_GIT` to point to those fixtures if they are outside `~/Desktop/zword/bench_bins`.

13 checks: function decompilation (crash + minimum output), struct recovery regression, two-pointer struct separation. Exit code is nonzero on any failure.

## License

[Apache 2.0](LICENSE)
