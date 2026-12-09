# retent — x86-64 ELF decompiler

Entry point: `cargo build && ./target/debug/retent decompile <binary> <addr>`

## Verification

```bash
cargo build && bash tests/integration.sh
```

12 checks: 11 function decompilations (crash + minimum line count) across `ls` and `git`, plus 1 struct recovery regression (0x9ef0 must produce `field_a8`). The struct check rejects a change that suppresses all structs to hide invented fields.

Quality benchmark (not in CI — manual): compare output on 0xbdb0 against `objdump -d` ground truth for struct fields at 0x20, 0x28, 0x30, 0x58, 0xa8, 0xb0, 0xb8.

## Scope

- x86-64 ELF only. No PE, no Mach-O, no 32-bit.
- 101 commits, ~22K lines of Rust across 10 crates.
- Beats zword on 15/30 random functions (line count). Rivals Ghidra on known-function output at 1000x speed.
- Known gap: 40–60% of expected code visible on random medium functions (propagation removes side-effect calls).

## Research

Grimoires and cross-domain research in `~/Desktop/crux-re/`. Engineering handoff for the struct recovery fix in `HANDOFF_STRUCT_RECOVERY.md`.

## Test binaries

`~/Desktop/zword/bench_bins/ls` and `~/Desktop/zword/bench_bins/git` (stripped coreutils).
