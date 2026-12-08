//! SSA construction for retent.
//!
//! Stack coloring is built in from day one, not bolted on.
//! Before SSA construction, a pre-scan discovers constant
//! rbp/rsp-relative stack accesses and creates a StackSlot
//! variable for each distinct (offset, width) pair.
//!
//! During SSA construction:
//! - Loads from a known stack slot read that slot's SSA variable
//! - Stores to a known stack slot write that slot's SSA variable
//! - Two different stack slots NEVER alias
//! - Unknown/dynamic addresses still go through Variable::Memory
//!
//! This is the LLVM SROA+mem2reg approach: promote provably
//! non-aliasing stack accesses to independent SSA variables
//! before the main analysis runs.

pub mod domtree;
pub mod liveness;
pub mod stack_discovery;
pub mod builder;

use retent_types::{Variable, VarId, BlockId};

/// A discovered stack slot — a constant offset from the frame pointer
/// that is accessed with a consistent width.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct StackSlot {
    /// Offset from frame pointer (negative = locals, positive = args).
    pub offset: i64,
    /// Access width in bytes.
    pub width: u16,
    /// The SSA variable assigned to this slot.
    pub var: Variable,
}

/// Result of stack slot discovery on a function.
#[derive(Debug, Default)]
pub struct StackLayout {
    /// Discovered slots, sorted by offset.
    pub slots: Vec<StackSlot>,
    /// Offsets that had conflicting widths (kept in Memory).
    pub rejected: Vec<i64>,
}

/// Schema version for serialized SSA. Bump on any structural change.
pub const SSA_SCHEMA_VERSION: u32 = 1;
