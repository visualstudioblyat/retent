//! Architecture-neutral IR for retent.
//!
//! Packed representation: each effect is 16 bytes (cranelift-inspired).
//! No heap pointers in the hot path. Operands are indices, not boxes.

use retent_types::{Address, BlockId, ValueId};
use serde::{Deserialize, Serialize};

/// An opcode in the IR. Table-driven — each architecture maps its
/// native instructions to these opcodes via a generated table.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u8)]
pub enum Opcode {
    // Arithmetic
    Add, Sub, Mul, DivU, DivS, RemU, RemS,
    // Bitwise
    And, Or, Xor, Shl, ShrU, ShrS, Rol, Ror,
    // Comparison
    CmpEq, CmpNe, CmpLtU, CmpLtS, CmpLeU, CmpLeS,
    // Memory
    Load, Store,
    // Control
    Branch, CondBranch, Call, Return, Unreachable,
    // Conversion
    Extend, Truncate, ZeroExtend, SignExtend,
    // Special
    Phi, Const, Arg, Undefined, Opaque,
}

/// A single IR effect. Packed to 16 bytes.
/// Operands reference other values by index, not by pointer.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct Effect {
    pub opcode: Opcode,
    pub width: u16,
    pub result: ValueId,
    pub operands: [ValueId; 2],
    /// Source address in the original binary.
    pub origin: u32,
}

/// A basic block in the CFG.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Block {
    pub id: BlockId,
    pub address: Address,
    pub effects: Vec<Effect>,
    pub successors: Vec<BlockId>,
}

/// A function's IR — the full control flow graph.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FunctionIr {
    pub entry: Address,
    pub blocks: Vec<Block>,
}

impl FunctionIr {
    pub fn block_count(&self) -> usize {
        self.blocks.len()
    }

    pub fn effect_count(&self) -> usize {
        self.blocks.iter().map(|b| b.effects.len()).sum()
    }
}
