//! Pre-scan pass: discover constant stack-relative accesses.
//!
//! Walks every Load/Store effect in the function IR and checks whether
//! the address operand traces back to `frame_pointer + constant_offset`.
//! Creates a StackSlot for each unique (offset, width) pair that does
//! not overlap with another slot.
//!
//! The frame pointer is identified as an `Arg` effect whose operand[0]
//! equals `FRAME_POINTER_ARG` (convention: 0). Architecture-specific
//! lowering must ensure this encoding.

use std::collections::{BTreeMap, HashMap};

use retent_ir::{Effect, FunctionIr, Opcode};
use retent_types::{ValueId, Variable};

use super::{StackLayout, StackSlot};

/// Convention: an Arg effect with operands[0] == STACK_POINTER_ARG_INDEX
/// is the stack pointer. In SysV AMD64, the decoder emits registers as:
///   Arg(0)=RDI, Arg(1)=RSI, Arg(2)=RDX, Arg(3)=RCX,
///   Arg(4)=R8, Arg(5)=R9, Arg(6)=RSP
pub const FRAME_POINTER_ARG: u32 = 6;

/// Scan a function's IR and discover non-overlapping stack slots.
pub fn discover(ir: &FunctionIr) -> StackLayout {
    // Build an index from ValueId to the Effect that produces it.
    let effects_by_value = build_value_index(ir);

    // Collect all (offset, width) candidates from Load/Store effects.
    let mut candidates: BTreeMap<(i64, u16), u32> = BTreeMap::new();
    for block in &ir.blocks {
        for eff in &block.effects {
            match eff.opcode {
                Opcode::Load => {
                    // operands[0] = address
                    if let Some((offset, width)) =
                        trace_to_frame_offset(&effects_by_value, eff.operands[0], eff.width)
                    {
                        *candidates.entry((offset, width)).or_default() += 1;
                    }
                }
                Opcode::Store => {
                    // operands[0] = address, operands[1] = value
                    if let Some((offset, width)) =
                        trace_to_frame_offset(&effects_by_value, eff.operands[0], eff.width)
                    {
                        *candidates.entry((offset, width)).or_default() += 1;
                    }
                }
                _ => {}
            }
        }
    }

    // Reject overlapping byte ranges.
    let (accepted, rejected) = resolve_overlaps(&candidates);

    let mut layout = StackLayout::default();
    layout.rejected = rejected;
    for (offset, width) in accepted {
        layout.slots.push(StackSlot {
            offset,
            width,
            var: Variable::StackSlot {
                offset,
                width_bytes: width,
            },
        });
    }
    layout
}

/// Build a map from ValueId to the Effect that produces it.
fn build_value_index(ir: &FunctionIr) -> HashMap<ValueId, Effect> {
    let mut map = HashMap::new();
    for block in &ir.blocks {
        for eff in &block.effects {
            map.insert(eff.result, *eff);
        }
    }
    map
}

/// Try to resolve an address ValueId to a constant frame-pointer offset.
///
/// Recursively traces through Add/Sub chains looking for:
///   - Arg(FRAME_POINTER)                           => offset 0
///   - Arg(FRAME_POINTER) +/- Const                 => one-step offset
///   - (fp-relative expr) +/- Const                 => multi-step offset
///
/// Returns None if the address is not a constant frame-pointer offset.
fn trace_to_frame_offset(
    index: &HashMap<ValueId, Effect>,
    addr: ValueId,
    access_width: u16,
) -> Option<(i64, u16)> {
    let width_bytes = access_width / 8;
    if !matches!(width_bytes, 1 | 2 | 4 | 8 | 16) {
        return None;
    }
    trace_fp_offset(index, addr, 0).map(|off| (off, width_bytes))
}

/// Recursively trace a value to a frame-pointer-relative constant offset.
/// `depth` limits recursion to prevent infinite loops.
fn trace_fp_offset(
    index: &HashMap<ValueId, Effect>,
    val: ValueId,
    depth: u8,
) -> Option<i64> {
    if depth > 8 {
        return None;
    }
    let eff = index.get(&val)?;

    match eff.opcode {
        Opcode::Arg if eff.operands[0] == FRAME_POINTER_ARG => Some(0),

        Opcode::Add => {
            let left_eff = index.get(&eff.operands[0]);
            let right_eff = index.get(&eff.operands[1]);

            // (fp-relative) + Const
            if let Some(re) = right_eff {
                if re.opcode == Opcode::Const {
                    if let Some(base) = trace_fp_offset(index, eff.operands[0], depth + 1) {
                        return Some(base + const_value(re));
                    }
                }
            }
            // Const + (fp-relative)
            if let Some(le) = left_eff {
                if le.opcode == Opcode::Const {
                    if let Some(base) = trace_fp_offset(index, eff.operands[1], depth + 1) {
                        return Some(const_value(le) + base);
                    }
                }
            }
            None
        }

        Opcode::Sub => {
            let right_eff = index.get(&eff.operands[1]);
            // (fp-relative) - Const
            if let Some(re) = right_eff {
                if re.opcode == Opcode::Const {
                    if let Some(base) = trace_fp_offset(index, eff.operands[0], depth + 1) {
                        return Some(base - const_value(re));
                    }
                }
            }
            None
        }

        _ => None,
    }
}

/// Check whether an effect is the frame pointer Arg.
fn is_frame_pointer(eff: &Effect) -> bool {
    eff.opcode == Opcode::Arg && eff.operands[0] == FRAME_POINTER_ARG
}

/// Extract a signed 64-bit constant from a Const effect.
///
/// Encoding: operands[0] = low 32 bits, operands[1] = high 32 bits.
/// For small constants, operands[1] is 0 (or sign-extension bits).
fn const_value(eff: &Effect) -> i64 {
    debug_assert_eq!(eff.opcode, Opcode::Const);
    let low = eff.operands[0] as u64;
    let high = eff.operands[1] as u64;
    (high << 32 | low) as i64
}

/// Partition candidates into accepted (non-overlapping) and rejected offsets.
///
/// Two slots overlap when their byte ranges [offset, offset+width) intersect.
/// If any slot overlaps with another, BOTH are rejected.
fn resolve_overlaps(
    candidates: &BTreeMap<(i64, u16), u32>,
) -> (Vec<(i64, u16)>, Vec<i64>) {
    // Sort by start offset.
    let sorted: Vec<(i64, u16)> = candidates.keys().copied().collect();
    if sorted.is_empty() {
        return (Vec::new(), Vec::new());
    }

    // Mark each slot as overlapping or not.
    let mut overlapping = vec![false; sorted.len()];
    for i in 0..sorted.len() {
        let (offset_a, width_a) = sorted[i];
        let end_a = offset_a + width_a as i64;
        for j in (i + 1)..sorted.len() {
            let (offset_b, _width_b) = sorted[j];
            if offset_b >= end_a {
                break; // sorted, no more overlaps
            }
            // Overlap detected.
            overlapping[i] = true;
            overlapping[j] = true;
        }
    }

    let mut accepted = Vec::new();
    let mut rejected = Vec::new();
    for (i, &(offset, width)) in sorted.iter().enumerate() {
        if overlapping[i] {
            if !rejected.contains(&offset) {
                rejected.push(offset);
            }
        } else {
            accepted.push((offset, width));
        }
    }
    (accepted, rejected)
}

#[cfg(test)]
mod tests {
    use super::*;
    use retent_ir::{Block, Effect, FunctionIr, Opcode};

    fn make_const(id: ValueId, value: i64) -> Effect {
        Effect {
            opcode: Opcode::Const,
            width: 64,
            result: id,
            operands: [value as u32, (value >> 32) as u32],
            origin: 0,
            ..Default::default()
        }
    }

    fn make_arg(id: ValueId, which: u32) -> Effect {
        Effect {
            opcode: Opcode::Arg,
            width: 64,
            result: id,
            operands: [which, 0],
            origin: 0,
            ..Default::default()
        }
    }

    fn make_add(id: ValueId, left: ValueId, right: ValueId) -> Effect {
        Effect {
            opcode: Opcode::Add,
            width: 64,
            result: id,
            operands: [left, right],
            origin: 0,
            ..Default::default()
        }
    }

    fn make_sub(id: ValueId, left: ValueId, right: ValueId) -> Effect {
        Effect {
            opcode: Opcode::Sub,
            width: 64,
            result: id,
            operands: [left, right],
            origin: 0,
            ..Default::default()
        }
    }

    fn make_load(id: ValueId, addr: ValueId, width: u16) -> Effect {
        Effect {
            opcode: Opcode::Load,
            width,
            result: id,
            operands: [addr, 0],
            origin: 0,
            ..Default::default()
        }
    }

    fn make_store(id: ValueId, addr: ValueId, val: ValueId, width: u16) -> Effect {
        Effect {
            opcode: Opcode::Store,
            width,
            result: id,
            operands: [addr, val],
            origin: 0,
            ..Default::default()
        }
    }

    #[test]
    fn discovers_simple_stack_slot() {
        // fp = Arg(0), offset = Const(-16), addr = fp + offset, load [addr]
        let ir = FunctionIr {
            entry: 0x1000,
            blocks: vec![Block {
                id: 0,
                address: 0x1000,
                effects: vec![
                    make_arg(0, FRAME_POINTER_ARG),
                    make_const(1, -16),
                    make_add(2, 0, 1),
                    make_load(3, 2, 64),
                ],
                successors: vec![],
                ..Default::default()
            }],
            jump_tables: vec![],
        };
        let layout = discover(&ir);
        assert_eq!(layout.slots.len(), 1);
        assert_eq!(layout.slots[0].offset, -16);
        assert_eq!(layout.slots[0].width, 8);
    }

    #[test]
    fn rejects_overlapping_slots() {
        // slot at [-16, -8) width=8 and slot at [-14, -10) width=4 overlap
        let ir = FunctionIr {
            entry: 0x1000,
            blocks: vec![Block {
                id: 0,
                address: 0x1000,
                effects: vec![
                    make_arg(0, FRAME_POINTER_ARG),
                    make_const(1, -16),
                    make_add(2, 0, 1),
                    make_load(3, 2, 64), // 8 bytes at -16
                    make_const(4, -14),
                    make_add(5, 0, 4),
                    make_load(6, 5, 32), // 4 bytes at -14
                ],
                successors: vec![],
                ..Default::default()
            }],
            jump_tables: vec![],
        };
        let layout = discover(&ir);
        assert!(layout.slots.is_empty());
        assert!(!layout.rejected.is_empty());
    }

    #[test]
    fn discovers_sub_pattern() {
        // addr = fp - 32
        let ir = FunctionIr {
            entry: 0x1000,
            blocks: vec![Block {
                id: 0,
                address: 0x1000,
                effects: vec![
                    make_arg(0, FRAME_POINTER_ARG),
                    make_const(1, 32),
                    make_sub(2, 0, 1),
                    make_store(3, 2, 0, 32), // 4 bytes at fp-32
                ],
                successors: vec![],
                ..Default::default()
            }],
            jump_tables: vec![],
        };
        let layout = discover(&ir);
        assert_eq!(layout.slots.len(), 1);
        assert_eq!(layout.slots[0].offset, -32);
        assert_eq!(layout.slots[0].width, 4);
    }

    #[test]
    fn non_frame_arg_ignored() {
        // Arg(1) is NOT the frame pointer
        let ir = FunctionIr {
            entry: 0x1000,
            blocks: vec![Block {
                id: 0,
                address: 0x1000,
                effects: vec![
                    make_arg(0, 1), // not frame pointer
                    make_const(1, -8),
                    make_add(2, 0, 1),
                    make_load(3, 2, 64),
                ],
                successors: vec![],
                ..Default::default()
            }],
            jump_tables: vec![],
        };
        let layout = discover(&ir);
        assert!(layout.slots.is_empty());
    }
}
