//! Core types for retent — a decompiler that retains what the compiler destroyed.
//!
//! Every type here is shared across crates. Architecture-neutral.
//! No allocation in type definitions. No trait objects.

use serde::{Deserialize, Serialize};

/// A variable tracked through SSA. Stack slots are first-class — not hidden
/// behind a single Memory token.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Variable {
    Register { root: String },
    SegmentBase { segment: String },
    Flags,
    Nzcv,
    /// A stack slot at a known constant offset from the frame pointer.
    /// Each slot is an independent SSA variable with its own phi nodes.
    /// Two slots at different offsets PROVABLY CANNOT ALIAS.
    StackSlot { offset: i64, width_bytes: u16 },
    /// Heap and unknown memory. Only accesses that cannot be proven
    /// stack-relative go here. This is the conservative fallback.
    Memory,
    DirectionFlag,
}

/// Confidence in an inferred result.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Confidence {
    /// From debug info or symbol table.
    Observed,
    /// Inferred with high confidence (calling convention, type propagation).
    High,
    /// Heuristic guess.
    Low,
}

/// Status of a decompilation result.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Status {
    Complete,
    Partial,
    Unsupported,
    Failed,
}

/// An address in the binary.
pub type Address = u64;

/// A value identifier in the SSA graph.
pub type ValueId = u32;

/// A block identifier in the control flow graph.
pub type BlockId = u32;

/// A variable identifier (index into the variable table).
pub type VarId = u32;
