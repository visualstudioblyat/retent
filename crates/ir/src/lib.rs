//! Architecture-neutral IR for retent.
//!
//! Packed representation: each effect is 16 bytes (cranelift-inspired).
//! No heap pointers in the hot path. Operands are indices, not boxes.

use retent_types::{Address, BlockId, ValueId};
use serde::{Deserialize, Serialize};

/// An opcode in the IR. Table-driven — each architecture maps its
/// native instructions to these opcodes via a generated table.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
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
    Phi, Const, Arg,
    #[default]
    Undefined,
    Opaque,
}

/// A single IR effect.
/// Operands reference other values by index, not by pointer.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct Effect {
    pub opcode: Opcode,
    pub width: u16,
    pub result: ValueId,
    pub operands: [ValueId; 2],
    /// Source address in the original binary.
    pub origin: u32,
    /// Which register this effect writes to, if any.
    /// 0=RAX, 1=RCX, 2=RDX, 3=RBX, 4=RSP, 5=RBP, 6=RSI, 7=RDI, 8-15=R8-R15. 255=none.
    pub reg: u8,
}

impl Default for Effect {
    fn default() -> Self {
        Self {
            opcode: Opcode::Undefined,
            width: 0,
            result: 0,
            operands: [0, 0],
            origin: 0,
            reg: reg::NONE,
        }
    }
}

/// x86-64 register indices for Effect.reg
pub mod reg {
    pub const RAX: u8 = 0;
    pub const RCX: u8 = 1;
    pub const RDX: u8 = 2;
    pub const RBX: u8 = 3;
    pub const RSP: u8 = 4;
    pub const RBP: u8 = 5;
    pub const RSI: u8 = 6;
    pub const RDI: u8 = 7;
    pub const R8: u8 = 8;
    pub const R9: u8 = 9;
    pub const NONE: u8 = 255;
}

/// A basic block in the CFG.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Block {
    pub id: BlockId,
    pub address: Address,
    pub effects: Vec<Effect>,
    pub successors: Vec<BlockId>,
    /// Register state at block exit: register index → ValueId.
    /// Only populated for registers that were written in this block.
    pub exit_regs: Vec<(u8, ValueId)>,
}

/// A recovered jump table from an indirect branch.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JumpTable {
    /// The block that contains the indirect jmp instruction.
    pub dispatch_block: BlockId,
    /// The variable used as the switch index (before the table lookup).
    pub index_var: ValueId,
    /// Case target block IDs, in table order (index 0 = case 0, etc.).
    pub targets: Vec<BlockId>,
    /// Address of the jump table in .rodata.
    pub table_address: u64,
}

/// A function's IR — the full control flow graph.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FunctionIr {
    pub entry: Address,
    pub blocks: Vec<Block>,
    /// Jump tables recovered from indirect branches.
    #[serde(default)]
    pub jump_tables: Vec<JumpTable>,
}

impl FunctionIr {
    pub fn block_count(&self) -> usize {
        self.blocks.len()
    }

    pub fn effect_count(&self) -> usize {
        self.blocks.iter().map(|b| b.effects.len()).sum()
    }
}
