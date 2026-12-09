# retent — x86-64 ELF decompiler

Entry point: `cargo build && ./target/debug/retent decompile <binary> <addr>`

## Verification

```bash
cargo build && bash tests/integration.sh
```

13 checks: 11 function decompilations (crash + minimum line count) across `ls` and `git`, 1 struct recovery regression (0x9ef0 must have `field_a8`), 1 two-pointer naming separation (each param's struct has only its own fields). Exit code is nonzero on any failure. Missing fixtures cause failure, not silent skip.

## Scope

- x86-64 ELF only. No PE, no Mach-O, no 32-bit.
- ~22K lines of Rust across 10 crates.
- Known gap: structurer drops blocks not reachable in its DFS from block 0, losing calls that survive all pipeline stages. This is the main quality issue.

## Open tasks

- **0xbdb0 missing calls**: 12 Call statements survive condense. 7 blocks with 10 calls are not in the structurer's region tree (visited=false). Root cause: blocks only reachable through edges the RPO DFS doesn't follow. Per-instruction trace in progress.
- **Structurer completeness**: every RPO-reachable block must appear exactly once in the region tree.

## Test binaries

`~/Desktop/zword/bench_bins/ls` and `~/Desktop/zword/bench_bins/git` (stripped coreutils). Synthetic: `tests/two_structs` (two-pointer naming).

## Research

Grimoires in `~/Desktop/crux-re/`. Engineering handoff in `HANDOFF_STRUCT_RECOVERY.md`.
