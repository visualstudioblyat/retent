# retent

A decompiler that retains what the compiler destroyed.

**retent.dev**

## What

Fast, precise binary decompilation. Stack coloring built in from day one — every stack slot is an independent SSA variable. No single Memory token aliasing everything.

## Architecture

```
crates/
  types/      — core types (Variable with StackSlot, Address, ValueId)
  ir/         — packed 16-byte effects, table-driven opcodes
  decode/     — instruction decoding (table-driven per architecture)
  ssa/        — SSA construction with stack coloring
  decompile/  — type recovery, control flow structuring
  loader/     — ELF, PE, Mach-O (zero-copy via object crate)
  store/      — content-addressed durable results with body sig cache
  emit/       — C pseudocode emission
  cli/        — command line + MCP server
```

Each crate builds independently. Incremental compile in seconds, not minutes.

## Status

Scaffolding. Research complete (6,476 lines across three grimoires). Implementation starting.
