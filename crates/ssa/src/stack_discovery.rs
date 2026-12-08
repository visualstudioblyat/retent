//! Pre-scan pass: discover constant stack-relative accesses.

use std::collections::BTreeMap;
use retent_ir::FunctionIr;
use retent_types::Variable;
use super::{StackLayout, StackSlot};

/// Scan a function's IR and discover stack slots.
pub fn discover(ir: &FunctionIr) -> StackLayout {
    let mut slots_by_offset: BTreeMap<i64, u16> = BTreeMap::new();
    let mut conflicts: Vec<i64> = Vec::new();

    // TODO: Walk all Load/Store effects in the IR.
    // For each, check if the address is frame_pointer + constant.
    // Record (offset, width). Conflicting widths → rejected.

    let mut layout = StackLayout::default();
    let rejected: Vec<i64> = conflicts.clone();
    for (offset, width) in &slots_by_offset {
        if rejected.contains(offset) {
            layout.rejected.push(*offset);
            continue;
        }
        layout.slots.push(StackSlot {
            offset: *offset,
            width: *width,
            var: Variable::StackSlot {
                offset: *offset,
                width_bytes: *width,
            },
        });
    }
    for o in conflicts {
        if !layout.rejected.contains(&o) {
            layout.rejected.push(o);
        }
    }
    layout
}
