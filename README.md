# retent

A native x86-64 ELF decompiler written in Rust.

retent takes a stripped binary and produces C pseudocode. It supports single-function and whole-binary decompilation with callee-first ordering.

## Install

Requires stable Rust. From the repository root, run the release build:

```bash
cargo build --release
```

The binary is at `target/release/retent`.

## Usage

Decompile a single function by address:

```bash
./target/release/retent decompile /path/to/binary 0xFUNCTION_ADDRESS
```

Decompile discovered functions in callee-first order:

```bash
./target/release/retent decompile-all /path/to/binary > decompiled.c
```

## Implemented

- Recursive-descent x86-64 decoding via iced-x86
- SSA construction with Cooper-Harvey-Kennedy dominators
- Struct recovery from memory access patterns
- FLIRT signature matching against libc
- Jump table and GOT tail call recovery
- Control flow structuring with goto reduction
- Whole-binary batch decompilation with Tarjan SCC ordering

The current tree fixes a byte-load error in SSA and C emission and a propagation bug that could emit the same call twice. The emitted byte-load fixture matched native execution on all 256 byte values. The integration suite also checks that two independent struct pointers keep distinct field layouts.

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

Historical local measurements on coreutils at -O2 covered 6,287 functions across 92 binaries. These measurements need to be rerun on the current tree. A comparison with another decompiler requires the same binaries, function list, and scoring configuration.

| Metric | retent | What it means |
|--------|--------|---------------|
| DecBench union | 0.4% | Perfect on at least one metric |
| DecBench byte_match | 0.1% | Recompiles to matching assembly |
| DecBench type_match | 0.3% | Variable types match DWARF |
| Batch success | 98% | Functions decompiled without crash |
| Batch speed | 12.8s | 323 functions from ls (release build) |

Retent is a working prototype for x86-64 System V ELF. It has exercised function discovery, import resolution, SSA, struct recovery, and C emission on selected binaries. The historical estimate for compiling emitted C without warning suppressions is around 10%. A successful batch result records that a function produced output without crashing. Behavioral correctness remains unmeasured for the corpus.

## Roadmap

The first target is headless decompilation quality on stripped x86-64 Linux ELF from GCC and Clang. Compare against Kuna, Ghidra, and IDA's Hex-Rays decompiler on identical binaries. Broad architecture support and interactive analysis are separate product milestones.

Start with two prerequisites that can proceed in parallel. Fix virtual-address mapping for non-PIE ELF and make the DecBench adapter record one outcome per requested function. Use the reconciled results to decide whether to prioritize instruction semantics, function discovery, or later recovery passes.

| Milestone | Current evidence | Exit criteria |
|-----------|------------------|---------------|
| Load and discover functions | PIE fixtures work. A non-PIE fixture panics when the CLI indexes file bytes with a virtual address. | Both CLI entry points handle PIE and non-PIE and report unmapped addresses cleanly. Record function discovery precision and recall against a reference function list. |
| Preserve machine semantics | A byte-load regression passes all 256 inputs after the SSA and emitter fixes. Common optimized multiplication and conditional moves still produce opaque effects. Extension lowering loses signedness and source width. | Compiled fixtures agree with native execution across operand widths, flags, calls, branches, and memory side effects. Report unsupported operations per function. |
| Recover useful source-level information | Selected struct offsets and distinct pointer types pass regression checks. Corpus-level type, call, and control-flow quality is unverified on the current tree. | Score structure, types, and recompiled output separately on a pinned corpus. Include held-out projects and inspect failures by pass. |
| Demonstrate competitive quality | No matched comparison against all three reference engines has been run. | Publish per-tool results on the same function addresses, including behavior where executable, function coverage, timeouts, and latency under comparable analysis conditions. |

Use [DecBench](https://decbench.com/leaderboard/) for structure, type recovery, and normalized recompiled assembly. Its Union score counts functions that are perfect on at least one metric. Pair it with executable differential tests for return values, memory writes, and calls.

### DecBench coverage and comparison

Use the full function manifest from a pinned DecBench dataset. Publish the dataset revision, tool versions, and run configuration. Identify each result by binary and requested entry address, and verify the actual entry address before scoring. The manifest supplies the denominator even when a tool produces no output.

For each function record a terminal outcome, such as emitted, unsupported target, wrong entry, timeout, error, or empty output. For emitted functions, show Retent and the reference tools side by side with structure, type, and recompilation scores where available. Report executable behavior separately for fixtures that can be run against a native reference.

Report both full-dataset coverage and quality on the declared x86-64 System V ELF slice. Keep unsupported targets visible in the full-dataset view. Summarize quality by project and optimization level as well as across the slice, and keep per-function results available to inspect. A competitive claim needs a quality threshold and reference versions chosen before inspecting the acceptance run.

## Architecture

```
crates/
  types/      Variables, addresses, and value identifiers
  ir/         Register-aware intermediate representation
  decode/     Recursive-descent x86-64 instruction decoding and lifting
  ssa/        SSA construction and stack slot discovery
  decompile/  Type recovery, call analysis, constant propagation, and struct recovery
  emit/       Control flow structuring and C pseudocode emission
  loader/     ELF, PE, and Mach-O parsing with ELF .eh_frame and GOT/PLT recovery
  store/      Content-addressed decompilation cache
  flirt/      Function signature matching
  cli/        Single-function and whole-binary decompilation commands
```

## Tests

```bash
cargo test --workspace
cargo build && bash tests/integration.sh
```

The integration script uses fixed addresses in the benchmark builds of `ls` and `git`. Set `RETENT_TEST_LS` and `RETENT_TEST_GIT` to point to those fixtures if they are outside `~/Desktop/zword/bench_bins`.

13 checks: function decompilation (crash + minimum output), struct recovery regression, two-pointer struct separation. Exit code is nonzero on any failure.

## License

[Apache 2.0](LICENSE)
