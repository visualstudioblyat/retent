//! SSA builder: two-pass construction with stack coloring.
//!
//! Pass 1 (Recorder): walks IR, records reads/writes per variable.
//!   - Stack slots discovered by stack_discovery are separate variables.
//!   - Loads from stack slots read the slot variable, not Memory.
//!   - Stores to stack slots write the slot variable, not Memory.
//!
//! Pass 2 (Renamer): places phis at dominance frontiers (pruned by liveness),
//!   renames variables to SSA form.

use retent_ir::FunctionIr;
use retent_types::Variable;
use super::{StackLayout, domtree::DomTree};

/// Build SSA form for a function with stack coloring.
pub fn build(ir: &FunctionIr, layout: &StackLayout) -> Result<(), String> {
    // 1. Build CFG, compute dominators
    // 2. Compute liveness (stack slots are only live where accessed)
    // 3. Place phis at iterated dominance frontiers (pruned by liveness)
    // 4. Rename: walk dominator tree, map reads to reaching definitions
    //
    // Key difference from zword: loads/stores to known stack slots
    // go through their StackSlot variable, not through Memory.
    // This means slot A's phi nodes are independent of slot B's.
    // Dead stores to a slot that's overwritten before read are eliminated.

    todo!("SSA construction — this is the core engineering work")
}
