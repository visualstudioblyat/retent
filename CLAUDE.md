# retent — x86-64 ELF decompiler

Entry point: `cargo build && ./target/debug/retent decompile <binary> <addr>`

## Verification

```bash
cargo build && bash tests/integration.sh
```

13 checks: 11 function decompilations (crash + minimum line count) across `ls` and `git`, 1 struct recovery regression (0x9ef0 must have `field_a8`), 1 two-pointer naming separation (each param's struct has only its own fields). Exit code is nonzero on any failure.

Quality benchmark (not in CI — manual): compare output on 0xbdb0 against `objdump -d` ground truth for struct fields at 0x20, 0x28, 0x30, 0x58, 0xa8, 0xb0, 0xb8.

## Before marking a fix verified

- **Keep the original claim in view.** State the behavior this change is supposed to fix. Record any different bug discovered as a separate result.
- **Show the case reached that behavior.** Use a trace, counter, diagnostic, or input whose path is unambiguous. If the path never ran, mark the claim `unreached`.
- **Challenge the assertion.** Name one plausible wrong result and demonstrate that the check rejects it for the expected reason. Assert the relationship the claim depends on, such as which field belongs to which object.
- **Check the gate itself when changing it.** Run a known-bad case through the normal verification command and confirm the caller observes failure. Run a known-good case and confirm success. A missing required fixture must be visible in the verdict.
- **Close each claim separately.** Record what was verified, what failed, and what remains open. Continue with the next available in-scope check when a claim is still open.

## Scope

- x86-64 ELF only. No PE, no Mach-O, no 32-bit.
- 101 commits, ~22K lines of Rust across 10 crates.
- Beats zword on 15/30 random functions (line count). Rivals Ghidra on known-function output at 1000x speed.
- Known gap: 40–60% of expected code visible on random medium functions (propagation removes side-effect calls).

## Research

Grimoires and cross-domain research in `~/Desktop/crux-re/`. Engineering handoff for the struct recovery fix in `HANDOFF_STRUCT_RECOVERY.md`.

## Test binaries

`~/Desktop/zword/bench_bins/ls` and `~/Desktop/zword/bench_bins/git` (stripped coreutils).
