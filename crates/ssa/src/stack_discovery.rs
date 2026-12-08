//! Pre-scan pass: discover constant stack-relative accesses.
//!
//! Walks the IR looking for loads/stores whose address is
//! frame_pointer + constant_offset. Each distinct (offset, width)
//! pair becomes a StackSlot variable.
//!
//! Overlapping accesses (e.g., 8 bytes at -16 and 4 bytes at -14)
//! are rejected and kept in Variable::Memory.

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
    // If so, record (offset, width). If the same offset is accessed
    // with different widths, mark it as conflicting.

    let mut layout = StackLayout::default();
    for (offset, width) in &slots_by_offset {
        if conflicts.contains(offset) {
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
    layout.rejected.extend(conflicts.iter().filter(|o| !layout.rejected.contains(o)));
    layout
}
