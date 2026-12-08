//! FunctionBuilder — accumulates IR effects during instruction lifting.
//!
//! Pre-SSA: tracks register-to-ValueId mappings, flag state, block structure.
//! The SSA crate converts this into proper SSA form afterward.

use iced_x86::{Instruction, MemorySize, OpKind, Register};
use retent_ir::{Block, Effect, FunctionIr, Opcode};
use retent_types::{Address, BlockId, ValueId};
use std::collections::HashMap;

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

/// Number of tracked GPRs (RAX..R15).
const NUM_GPRS: usize = 16;
/// Slot index for the pseudo-"flags" register.
const FLAGS_SLOT: usize = 16;
/// Total register slots (16 GPR + flags).
const NUM_SLOTS: usize = 17;
/// Sentinel: "no value assigned yet."
pub const NO_VALUE: ValueId = 0;

// ---------------------------------------------------------------------------
// Flag tracking
// ---------------------------------------------------------------------------

/// What operation last set the flags register.
#[derive(Debug, Clone, Copy)]
pub enum FlagOp {
    Sub,
    Add,
    And,
    Or,
    Xor,
    Shl,
    Shr,
    Sar,
    Inc,
    Dec,
}

/// Snapshot of the flag-producing operation for lazy condition resolution.
#[derive(Debug, Clone, Copy)]
pub struct FlagState {
    pub kind: FlagOp,
    pub left: ValueId,
    pub right: ValueId,
    /// Result of the flag-producing operation (needed for E/NE after ADD, etc.).
    pub result: ValueId,
    pub width: u16,
}

/// Architecture-neutral condition code.  Mapped from x86 Jcc/SETcc/CMOVcc
/// mnemonics by the handler layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CondCode {
    O,
    NO,
    B,
    AE,
    E,
    NE,
    BE,
    A,
    S,
    NS,
    P,
    NP,
    L,
    GE,
    LE,
    G,
}

// ---------------------------------------------------------------------------
// FunctionBuilder
// ---------------------------------------------------------------------------

pub struct FunctionBuilder {
    entry: Address,
    blocks: Vec<Block>,
    next_value: ValueId,
    next_block: BlockId,
    /// Index into `blocks` for the block we are currently emitting into.
    current_block: Option<usize>,
    current_addr: Address,

    /// Current value of each register slot (pre-SSA).
    reg_values: [ValueId; NUM_SLOTS],

    /// Last flag-producing operation (lazy flag model).
    flags: Option<FlagState>,

    /// Map from instruction address to block id — filled during the
    /// block-discovery pass so that branch targets can be resolved.
    pub addr_to_block: HashMap<Address, BlockId>,
}

impl FunctionBuilder {
    pub fn new(entry: Address) -> Self {
        Self {
            entry,
            blocks: Vec::with_capacity(64),
            next_value: 1, // 0 is NO_VALUE
            next_block: 0,
            current_block: None,
            current_addr: entry,
            reg_values: [NO_VALUE; NUM_SLOTS],
            flags: None,
            addr_to_block: HashMap::with_capacity(64),
        }
    }

    // ----- value allocation ------------------------------------------------

    pub fn alloc_value(&mut self) -> ValueId {
        let v = self.next_value;
        self.next_value += 1;
        v
    }

    // ----- effect emission -------------------------------------------------

    /// Emit an effect with a fresh result value.  Returns the result `ValueId`.
    pub fn emit(&mut self, opcode: Opcode, width: u16, operands: [ValueId; 2]) -> ValueId {
        let result = self.alloc_value();
        let effect = Effect {
            opcode,
            width,
            result,
            operands,
            origin: self.current_addr as u32,
        };
        if let Some(idx) = self.current_block {
            self.blocks[idx].effects.push(effect);
        }
        result
    }

    /// Emit an effect that produces no meaningful result (e.g. Store, Branch).
    pub fn emit_void(&mut self, opcode: Opcode, width: u16, operands: [ValueId; 2]) {
        let effect = Effect {
            opcode,
            width,
            result: NO_VALUE,
            operands,
            origin: self.current_addr as u32,
        };
        if let Some(idx) = self.current_block {
            self.blocks[idx].effects.push(effect);
        }
    }

    // ----- constants -------------------------------------------------------

    /// Emit a constant.  The 64-bit value is packed into the two u32 operand
    /// slots (lo, hi).
    pub fn emit_const(&mut self, value: u64, width: u16) -> ValueId {
        let lo = value as u32;
        let hi = (value >> 32) as u32;
        self.emit(Opcode::Const, width, [lo, hi])
    }

    // ----- block management ------------------------------------------------

    /// Start (or switch to) a block at `address`.  Creates the block if it
    /// does not exist yet.
    pub fn start_block(&mut self, address: Address) {
        let id = self.block_id_for_addr(address);
        // If the block struct already exists, just switch to it.
        if let Some(pos) = self.blocks.iter().position(|b| b.id == id) {
            self.current_block = Some(pos);
            return;
        }
        self.blocks.push(Block {
            id,
            address,
            effects: Vec::new(),
            successors: Vec::new(),
            ..Default::default()
        });
        self.current_block = Some(self.blocks.len() - 1);
    }

    /// Register a successor edge from the current block to `target`.
    pub fn add_successor(&mut self, target: BlockId) {
        if let Some(idx) = self.current_block {
            let succs = &mut self.blocks[idx].successors;
            if !succs.contains(&target) {
                succs.push(target);
            }
        }
    }

    /// Like `add_successor` but takes an address and resolves the block id.
    pub fn add_successor_addr(&mut self, addr: Address) {
        let id = self.block_id_for_addr(addr);
        self.add_successor(id);
    }

    /// Mark the current block as terminated (no more effects will be added
    /// until `start_block` is called again).
    pub fn terminate_block(&mut self) {
        self.current_block = None;
    }

    /// Get-or-create a block id for a given address.
    pub fn block_id_for_addr(&mut self, addr: Address) -> BlockId {
        if let Some(&id) = self.addr_to_block.get(&addr) {
            return id;
        }
        let id = self.next_block;
        self.next_block += 1;
        self.addr_to_block.insert(addr, id);
        id
    }

    pub fn set_current_addr(&mut self, addr: Address) {
        self.current_addr = addr;
    }

    /// Finalise and return the completed `FunctionIr`.
    pub fn finish(self) -> FunctionIr {
        FunctionIr {
            entry: self.entry,
            blocks: self.blocks,
            jump_tables: vec![],
        }
    }

    // ----- register read / write -------------------------------------------

    /// Read the full 64-bit value of a GPR slot.
    fn read_reg_full(&mut self, slot: usize) -> ValueId {
        let v = self.reg_values[slot];
        if v == NO_VALUE {
            // First use — emit an Arg to represent the incoming value.
            let a = self.emit(Opcode::Arg, 64, [slot as u32, 0]);
            self.reg_values[slot] = a;
            a
        } else {
            v
        }
    }

    /// Read a register operand, returning a `ValueId` at the register's
    /// native width.
    pub fn read_reg(&mut self, reg: Register) -> ValueId {
        if reg == Register::None {
            return self.emit_const(0, 64);
        }
        // High-byte registers (AH, BH, CH, DH)
        if is_high_byte(reg) {
            let slot = canonical_gpr_index(reg).unwrap_or(0);
            let full = self.read_reg_full(slot);
            let eight = self.emit_const(8, 64);
            let shifted = self.emit(Opcode::ShrU, 64, [full, eight]);
            return self.emit(Opcode::Truncate, 8, [shifted, 0]);
        }
        let (slot, width) = match gpr_slot_and_width(reg) {
            Some(x) => x,
            None => return self.emit(Opcode::Undefined, 64, [0, 0]),
        };
        let full = self.read_reg_full(slot);
        if width < 64 {
            self.emit(Opcode::Truncate, width, [full, 0])
        } else {
            full
        }
    }

    /// Read a register and zero-extend to 64-bit (useful for address calc).
    pub fn read_reg_as_64(&mut self, reg: Register) -> ValueId {
        if reg == Register::None {
            return self.emit_const(0, 64);
        }
        let (slot, width) = match gpr_slot_and_width(reg) {
            Some(x) => x,
            None => return self.emit(Opcode::Undefined, 64, [0, 0]),
        };
        let full = self.read_reg_full(slot);
        if width < 64 {
            self.emit(Opcode::Truncate, width, [full, 0]);
            self.emit(Opcode::ZeroExtend, 64, [full, 0])
        } else {
            full
        }
    }

    /// Write a value into a register, respecting x86-64 partial-write rules.
    pub fn write_reg(&mut self, reg: Register, value: ValueId) {
        if reg == Register::None {
            return;
        }
        if is_high_byte(reg) {
            self.write_high_byte(reg, value);
            return;
        }
        let (slot, width) = match gpr_slot_and_width(reg) {
            Some(x) => x,
            None => return,
        };
        match width {
            64 => {
                self.reg_values[slot] = value;
            }
            32 => {
                // x86-64: 32-bit write zero-extends to 64 bits.
                let ext = self.emit(Opcode::ZeroExtend, 64, [value, 0]);
                self.reg_values[slot] = ext;
            }
            16 => {
                // 16-bit write preserves top 48 bits.
                let old = self.read_reg_full(slot);
                let mask = self.emit_const(0xFFFF_FFFF_FFFF_0000, 64);
                let cleared = self.emit(Opcode::And, 64, [old, mask]);
                let ext = self.emit(Opcode::ZeroExtend, 64, [value, 0]);
                let merged = self.emit(Opcode::Or, 64, [cleared, ext]);
                self.reg_values[slot] = merged;
            }
            8 => {
                // 8-bit low-byte write preserves top 56 bits.
                let old = self.read_reg_full(slot);
                let mask = self.emit_const(0xFFFF_FFFF_FFFF_FF00, 64);
                let cleared = self.emit(Opcode::And, 64, [old, mask]);
                let ext = self.emit(Opcode::ZeroExtend, 64, [value, 0]);
                let merged = self.emit(Opcode::Or, 64, [cleared, ext]);
                self.reg_values[slot] = merged;
            }
            _ => {
                self.reg_values[slot] = value;
            }
        }
    }

    /// Write a value into a high-byte register (AH, BH, CH, DH).
    fn write_high_byte(&mut self, reg: Register, value: ValueId) {
        let slot = canonical_gpr_index(reg).unwrap_or(0);
        let old = self.read_reg_full(slot);
        let mask = self.emit_const(!0xFF00_u64, 64);
        let cleared = self.emit(Opcode::And, 64, [old, mask]);
        let ext = self.emit(Opcode::ZeroExtend, 64, [value, 0]);
        let eight = self.emit_const(8, 64);
        let shifted = self.emit(Opcode::Shl, 64, [ext, eight]);
        let merged = self.emit(Opcode::Or, 64, [cleared, shifted]);
        self.reg_values[slot] = merged;
    }

    // ----- memory address computation --------------------------------------

    /// Compute the effective address for a memory operand and return the
    /// resulting `ValueId` (always 64-bit).
    pub fn compute_memory_addr(&mut self, inst: &Instruction) -> ValueId {
        let base_reg = inst.memory_base();
        let index_reg = inst.memory_index();
        let scale = inst.memory_index_scale() as u64;
        let disp = inst.memory_displacement64();

        // RIP-relative: iced-x86 resolves the absolute address for us.
        if base_reg == Register::RIP {
            return self.emit_const(disp, 64);
        }

        let mut result: Option<ValueId> = None;

        // Base register
        if base_reg != Register::None {
            result = Some(self.read_reg_as_64(base_reg));
        }

        // Index * scale
        if index_reg != Register::None {
            let idx = self.read_reg_as_64(index_reg);
            let scaled = if scale > 1 {
                let s = self.emit_const(scale, 64);
                self.emit(Opcode::Mul, 64, [idx, s])
            } else {
                idx
            };
            result = Some(match result {
                Some(r) => self.emit(Opcode::Add, 64, [r, scaled]),
                None => scaled,
            });
        }

        // Displacement
        if disp != 0 {
            let d = self.emit_const(disp, 64);
            result = Some(match result {
                Some(r) => self.emit(Opcode::Add, 64, [r, d]),
                None => d,
            });
        }

        result.unwrap_or_else(|| self.emit_const(0, 64))
    }

    // ----- generic operand read/write --------------------------------------

    /// Read an instruction operand (by index) and return a `ValueId`.
    pub fn read_operand(&mut self, inst: &Instruction, op: u32) -> ValueId {
        match inst.op_kind(op) {
            OpKind::Register => self.read_reg(inst.op_register(op)),

            OpKind::Memory | OpKind::MemorySegSI | OpKind::MemorySegESI
            | OpKind::MemorySegRSI | OpKind::MemorySegDI | OpKind::MemorySegEDI
            | OpKind::MemorySegRDI | OpKind::MemoryESDI | OpKind::MemoryESEDI
            | OpKind::MemoryESRDI => {
                let addr = self.compute_memory_addr(inst);
                let w = mem_width(inst.memory_size());
                self.emit(Opcode::Load, w, [addr, 0])
            }

            OpKind::Immediate8 | OpKind::Immediate8_2nd | OpKind::Immediate16
            | OpKind::Immediate32 | OpKind::Immediate64 | OpKind::Immediate8to16
            | OpKind::Immediate8to32 | OpKind::Immediate8to64
            | OpKind::Immediate32to64 => {
                let val = inst.immediate(op);
                let w = imm_width(inst, op);
                self.emit_const(val, w)
            }

            OpKind::NearBranch16 | OpKind::NearBranch32 | OpKind::NearBranch64 => {
                self.emit_const(inst.near_branch_target(), 64)
            }

            OpKind::FarBranch16 | OpKind::FarBranch32 => {
                self.emit_const(inst.far_branch32() as u64, 32)
            }

            _ => self.emit(Opcode::Undefined, 64, [0, 0]),
        }
    }

    /// Write `value` into the destination described by operand `op`.
    pub fn write_operand(&mut self, inst: &Instruction, op: u32, value: ValueId) {
        match inst.op_kind(op) {
            OpKind::Register => self.write_reg(inst.op_register(op), value),
            OpKind::Memory | OpKind::MemorySegSI | OpKind::MemorySegESI
            | OpKind::MemorySegRSI | OpKind::MemorySegDI | OpKind::MemorySegEDI
            | OpKind::MemorySegRDI | OpKind::MemoryESDI | OpKind::MemoryESEDI
            | OpKind::MemoryESRDI => {
                let addr = self.compute_memory_addr(inst);
                let w = mem_width(inst.memory_size());
                self.emit_void(Opcode::Store, w, [addr, value]);
            }
            _ => {} // cannot write to an immediate
        }
    }

    // ----- flag management -------------------------------------------------

    /// Record the flag state after a flag-producing instruction.
    pub fn set_flags(&mut self, kind: FlagOp, left: ValueId, right: ValueId,
                     result: ValueId, width: u16) {
        self.flags = Some(FlagState { kind, left, right, result, width });
    }

    /// Resolve a condition code against the current flag state, returning a
    /// 1-bit `ValueId` (1 = true, 0 = false).  Falls back to `Opaque` for
    /// conditions we cannot model yet (overflow, parity).
    pub fn resolve_cc(&mut self, cc: CondCode) -> ValueId {
        let flags = match self.flags {
            Some(f) => f,
            None => return self.emit(Opcode::Opaque, 1, [0, 0]),
        };
        let FlagState { kind, left, right, result, width } = flags;

        match kind {
            FlagOp::Sub | FlagOp::Dec => {
                // CMP / SUB / DEC: compare left vs right directly.
                match cc {
                    CondCode::E  => self.emit(Opcode::CmpEq,  width, [left, right]),
                    CondCode::NE => self.emit(Opcode::CmpNe,  width, [left, right]),
                    CondCode::B  => self.emit(Opcode::CmpLtU, width, [left, right]),
                    CondCode::AE => self.emit(Opcode::CmpLeU, width, [right, left]),
                    CondCode::BE => self.emit(Opcode::CmpLeU, width, [left, right]),
                    CondCode::A  => self.emit(Opcode::CmpLtU, width, [right, left]),
                    CondCode::L  => self.emit(Opcode::CmpLtS, width, [left, right]),
                    CondCode::GE => self.emit(Opcode::CmpLeS, width, [right, left]),
                    CondCode::LE => self.emit(Opcode::CmpLeS, width, [left, right]),
                    CondCode::G  => self.emit(Opcode::CmpLtS, width, [right, left]),
                    CondCode::S  => {
                        let zero = self.emit_const(0, width);
                        self.emit(Opcode::CmpLtS, width, [result, zero])
                    }
                    CondCode::NS => {
                        let zero = self.emit_const(0, width);
                        self.emit(Opcode::CmpLeS, width, [zero, result])
                    }
                    _ => self.emit(Opcode::Opaque, 1, [0, 0]),
                }
            }
            FlagOp::And => {
                // TEST / AND: conditions are on the bitwise result.
                let zero = self.emit_const(0, width);
                match cc {
                    CondCode::E  => self.emit(Opcode::CmpEq,  width, [result, zero]),
                    CondCode::NE => self.emit(Opcode::CmpNe,  width, [result, zero]),
                    CondCode::S  => self.emit(Opcode::CmpLtS, width, [result, zero]),
                    CondCode::NS => self.emit(Opcode::CmpLeS, width, [zero, result]),
                    _ => self.emit(Opcode::Opaque, 1, [0, 0]),
                }
            }
            FlagOp::Add | FlagOp::Inc | FlagOp::Or | FlagOp::Xor
            | FlagOp::Shl | FlagOp::Shr | FlagOp::Sar => {
                // Result-based conditions (zero / sign).
                let zero = self.emit_const(0, width);
                match cc {
                    CondCode::E  => self.emit(Opcode::CmpEq,  width, [result, zero]),
                    CondCode::NE => self.emit(Opcode::CmpNe,  width, [result, zero]),
                    CondCode::S  => self.emit(Opcode::CmpLtS, width, [result, zero]),
                    CondCode::NS => self.emit(Opcode::CmpLeS, width, [zero, result]),
                    _ => self.emit(Opcode::Opaque, 1, [0, 0]),
                }
            }
        }
    }

    // ----- RSP helpers (for PUSH/POP) --------------------------------------

    /// Read RSP's current value.
    pub fn read_rsp(&mut self) -> ValueId {
        self.read_reg_full(4) // slot 4 = RSP
    }

    /// Write a new value into RSP.
    pub fn write_rsp(&mut self, v: ValueId) {
        self.reg_values[4] = v;
    }
}

// ===========================================================================
// Free helper functions
// ===========================================================================

/// Map a register to its GPR slot index (0..15) and native width in bits.
pub fn gpr_slot_and_width(reg: Register) -> Option<(usize, u16)> {
    use Register::*;
    let (slot, w) = match reg {
        AL  | AX  | EAX  | RAX  => (0,  reg_width(reg)),
        CL  | CX  | ECX  | RCX  => (1,  reg_width(reg)),
        DL  | DX  | EDX  | RDX  => (2,  reg_width(reg)),
        BL  | BX  | EBX  | RBX  => (3,  reg_width(reg)),
        SPL | SP  | ESP  | RSP  => (4,  reg_width(reg)),
        BPL | BP  | EBP  | RBP  => (5,  reg_width(reg)),
        SIL | SI  | ESI  | RSI  => (6,  reg_width(reg)),
        DIL | DI  | EDI  | RDI  => (7,  reg_width(reg)),
        R8L | R8W | R8D  | R8   => (8,  reg_width(reg)),
        R9L | R9W | R9D  | R9   => (9,  reg_width(reg)),
        R10L| R10W| R10D | R10  => (10, reg_width(reg)),
        R11L| R11W| R11D | R11  => (11, reg_width(reg)),
        R12L| R12W| R12D | R12  => (12, reg_width(reg)),
        R13L| R13W| R13D | R13  => (13, reg_width(reg)),
        R14L| R14W| R14D | R14  => (14, reg_width(reg)),
        R15L| R15W| R15D | R15  => (15, reg_width(reg)),
        AH  | BH  | CH   | DH   => {
            // High-byte — handled separately; map to parent slot.
            (canonical_gpr_index(reg).unwrap_or(0), 8)
        }
        _ => return None,
    };
    Some((slot, w))
}

/// Canonical GPR slot for high-byte registers.
pub fn canonical_gpr_index(reg: Register) -> Option<usize> {
    use Register::*;
    match reg {
        AH => Some(0),
        CH => Some(1),
        DH => Some(2),
        BH => Some(3),
        _ => gpr_slot_and_width(reg).map(|(s, _)| s),
    }
}

pub fn is_high_byte(reg: Register) -> bool {
    matches!(reg, Register::AH | Register::BH | Register::CH | Register::DH)
}

/// Width of a register in bits.
pub fn reg_width(reg: Register) -> u16 {
    use Register::*;
    match reg {
        AL | CL | DL | BL | AH | CH | DH | BH |
        SPL | BPL | SIL | DIL |
        R8L | R9L | R10L | R11L | R12L | R13L | R14L | R15L => 8,

        AX | CX | DX | BX | SP | BP | SI | DI |
        R8W | R9W | R10W | R11W | R12W | R13W | R14W | R15W => 16,

        EAX | ECX | EDX | EBX | ESP | EBP | ESI | EDI |
        R8D | R9D | R10D | R11D | R12D | R13D | R14D | R15D | EIP => 32,

        RAX | RCX | RDX | RBX | RSP | RBP | RSI | RDI |
        R8 | R9 | R10 | R11 | R12 | R13 | R14 | R15 | RIP => 64,

        // XMM/YMM/ZMM — treat as opaque widths.
        _ => 64,
    }
}

/// Width in bits for a `MemorySize`.
pub fn mem_width(ms: MemorySize) -> u16 {
    let bytes = ms.size();
    if bytes == 0 { 64 } else { (bytes as u16) * 8 }
}

/// Determine the effective width of an immediate operand.
/// Falls back to the instruction's first-operand width.
fn imm_width(inst: &Instruction, _op: u32) -> u16 {
    // The immediate width in the encoding is *not* the semantic width;
    // the semantic width matches the other operand.
    if inst.op_count() >= 1 {
        match inst.op_kind(0) {
            OpKind::Register => reg_width(inst.op_register(0)),
            OpKind::Memory => mem_width(inst.memory_size()),
            _ => 64,
        }
    } else {
        64
    }
}

/// Determine the operation width of an instruction from its first operand.
pub fn op_width(inst: &Instruction) -> u16 {
    match inst.op_kind(0) {
        OpKind::Register => reg_width(inst.op_register(0)),
        OpKind::Memory => mem_width(inst.memory_size()),
        _ => {
            // Try second operand.
            if inst.op_count() > 1 {
                match inst.op_kind(1) {
                    OpKind::Register => reg_width(inst.op_register(1)),
                    OpKind::Memory => mem_width(inst.memory_size()),
                    _ => 64,
                }
            } else {
                64
            }
        }
    }
}
