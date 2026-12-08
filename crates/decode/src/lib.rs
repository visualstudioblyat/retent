//! x86-64 instruction decoding and IR lifting for retent.
//!
//! Uses iced-x86 for decoding, then lifts each instruction into
//! retent's architecture-neutral IR. Table-driven for common opcodes,
//! Opaque for unimplemented ones.

use std::collections::{BTreeMap, HashMap, VecDeque};
use retent_ir::{Block, Effect, FunctionIr, Opcode};
use retent_types::{BlockId, ValueId};

/// Decode and lift a function starting at `entry` from `code` bytes
/// loaded at `base_address`.
pub fn decode_function(code: &[u8], base_address: u64, entry: u64) -> FunctionIr {
    let mut builder = FunctionBuilder::new(code, base_address, entry);
    builder.build();
    builder.finish()
}

struct FunctionBuilder {
    code: Vec<u8>,
    base: u64,
    entry: u64,
    blocks: BTreeMap<u64, BlockBuilder>,
    next_value: ValueId,
    queue: VecDeque<u64>,
    visited: std::collections::HashSet<u64>,
}

struct BlockBuilder {
    address: u64,
    effects: Vec<Effect>,
    successors: Vec<u64>,
}

/// What lifting a single instruction produces — collected first, applied after.
struct LiftResult {
    effects: Vec<Effect>,
    successors: Vec<u64>,
    queue: Vec<u64>,
    terminated: bool,
}

impl LiftResult {
    fn new() -> Self {
        Self { effects: Vec::new(), successors: Vec::new(), queue: Vec::new(), terminated: false }
    }

    fn effect(&mut self, opcode: Opcode, width: u16, result: ValueId, operands: [ValueId; 2], origin: u32) {
        self.effects.push(Effect { opcode, width, result, operands, origin });
    }
}

impl FunctionBuilder {
    fn new(code: &[u8], base: u64, entry: u64) -> Self {
        Self {
            code: code.to_vec(),
            base,
            entry,
            blocks: BTreeMap::new(),
            next_value: 0,
            queue: VecDeque::from([entry]),
            visited: std::collections::HashSet::new(),
        }
    }

    fn alloc_value(&mut self) -> ValueId {
        let v = self.next_value;
        self.next_value += 1;
        v
    }

    fn build(&mut self) {
        while let Some(addr) = self.queue.pop_front() {
            if self.visited.contains(&addr) {
                continue;
            }
            self.visited.insert(addr);
            self.decode_block(addr);
        }
    }

    fn decode_block(&mut self, start: u64) {
        let offset = match (start).checked_sub(self.base) {
            Some(o) if (o as usize) < self.code.len() => o as usize,
            _ => return,
        };

        self.blocks.entry(start).or_insert_with(|| BlockBuilder {
            address: start,
            effects: Vec::new(),
            successors: Vec::new(),
        });

        // Collect all instructions first to avoid borrow conflicts.
        let decoder = iced_x86::Decoder::with_ip(64, &self.code[offset..], start, 0);
        let instructions: Vec<iced_x86::Instruction> = decoder.into_iter().collect();

        let mut current_addr = start;
        for insn in &instructions {
            if insn.is_invalid() {
                break;
            }

            // If this address starts a different block (branch target), add fall-through and stop.
            if current_addr != start && self.blocks.contains_key(&current_addr) {
                self.blocks.get_mut(&start).unwrap().successors.push(current_addr);
                break;
            }

            let result = self.lift_instruction(insn);

            // Apply the result to the block.
            let block = self.blocks.get_mut(&start).unwrap();
            block.effects.extend(result.effects);
            block.successors.extend(result.successors);
            for target in result.queue {
                self.queue.push_back(target);
            }

            current_addr = insn.next_ip();

            if result.terminated {
                break;
            }
        }
    }

    fn lift_instruction(&mut self, insn: &iced_x86::Instruction) -> LiftResult {
        use iced_x86::Mnemonic;
        let addr = insn.ip();
        let origin = (addr - self.base) as u32;
        let mut r = LiftResult::new();

        match insn.mnemonic() {
            // === NOP ===
            Mnemonic::Nop | Mnemonic::Fnop | Mnemonic::Int3
            | Mnemonic::Endbr64 | Mnemonic::Endbr32 => {}

            // === MOV variants ===
            Mnemonic::Mov | Mnemonic::Movzx | Mnemonic::Movsx | Mnemonic::Movsxd => {
                let src = self.alloc_value();
                let _dst = self.alloc_value();
                let result = self.alloc_value();
                let width = operand_width(insn, 0);
                let opcode = match insn.mnemonic() {
                    Mnemonic::Movzx => Opcode::ZeroExtend,
                    Mnemonic::Movsx | Mnemonic::Movsxd => Opcode::SignExtend,
                    _ => Opcode::Add,
                };
                r.effect(opcode, width, result, [src, 0], origin);
            }

            // === Arithmetic ===
            Mnemonic::Add  => { self.emit_binop(&mut r, insn, Opcode::Add); }
            Mnemonic::Sub | Mnemonic::Cmp  => { self.emit_binop(&mut r, insn, Opcode::Sub); }
            Mnemonic::And | Mnemonic::Test => { self.emit_binop(&mut r, insn, Opcode::And); }
            Mnemonic::Or   => { self.emit_binop(&mut r, insn, Opcode::Or); }
            Mnemonic::Xor  => { self.emit_binop(&mut r, insn, Opcode::Xor); }
            Mnemonic::Shl  => { self.emit_binop(&mut r, insn, Opcode::Shl); }
            Mnemonic::Shr  => { self.emit_binop(&mut r, insn, Opcode::ShrU); }
            Mnemonic::Sar  => { self.emit_binop(&mut r, insn, Opcode::ShrS); }
            Mnemonic::Imul => { self.emit_binop(&mut r, insn, Opcode::Mul); }

            Mnemonic::Inc => {
                let v = self.alloc_value();
                let one = self.alloc_value();
                let res = self.alloc_value();
                let w = operand_width(insn, 0);
                r.effect(Opcode::Const, w, one, [1, 0], origin);
                r.effect(Opcode::Add, w, res, [v, one], origin);
            }
            Mnemonic::Dec => {
                let v = self.alloc_value();
                let one = self.alloc_value();
                let res = self.alloc_value();
                let w = operand_width(insn, 0);
                r.effect(Opcode::Const, w, one, [1, 0], origin);
                r.effect(Opcode::Sub, w, res, [v, one], origin);
            }
            Mnemonic::Neg => {
                let v = self.alloc_value();
                let zero = self.alloc_value();
                let res = self.alloc_value();
                let w = operand_width(insn, 0);
                r.effect(Opcode::Const, w, zero, [0, 0], origin);
                r.effect(Opcode::Sub, w, res, [zero, v], origin);
            }
            Mnemonic::Not => {
                let v = self.alloc_value();
                let mask = self.alloc_value();
                let res = self.alloc_value();
                let w = operand_width(insn, 0);
                r.effect(Opcode::Const, w, mask, [u32::MAX, u32::MAX], origin);
                r.effect(Opcode::Xor, w, res, [v, mask], origin);
            }

            // === LEA ===
            Mnemonic::Lea => {
                let res = self.alloc_value();
                r.effect(Opcode::Add, 64, res, [0, 0], origin);
            }

            // === Stack ===
            Mnemonic::Push => {
                let v = self.alloc_value();
                let res = self.alloc_value();
                r.effect(Opcode::Store, 64, res, [v, 0], origin);
            }
            Mnemonic::Pop => {
                let res = self.alloc_value();
                r.effect(Opcode::Load, 64, res, [0, 0], origin);
            }

            // === Control flow terminators ===
            Mnemonic::Ret | Mnemonic::Retf => {
                let res = self.alloc_value();
                r.effect(Opcode::Return, 64, res, [0, 0], origin);
                r.terminated = true;
            }
            Mnemonic::Jmp => {
                if let Some(target) = branch_target(insn) {
                    r.successors.push(target);
                    r.queue.push(target);
                    let res = self.alloc_value();
                    r.effect(Opcode::Branch, 0, res, [target as u32, (target >> 32) as u32], origin);
                } else {
                    let res = self.alloc_value();
                    r.effect(Opcode::Opaque, 0, res, [0, 0], origin);
                }
                r.terminated = true;
            }
            Mnemonic::Call => {
                let res = self.alloc_value();
                if let Some(target) = branch_target(insn) {
                    r.effect(Opcode::Call, 64, res, [target as u32, (target >> 32) as u32], origin);
                } else {
                    r.effect(Opcode::Call, 64, res, [0, 0], origin);
                }
            }

            // === Conditional branches ===
            m if is_jcc(m) => {
                let next = insn.next_ip();
                if let Some(target) = branch_target(insn) {
                    r.successors.push(target);
                    r.successors.push(next);
                    r.queue.push(target);
                    r.queue.push(next);
                    let res = self.alloc_value();
                    r.effect(Opcode::CondBranch, 0, res, [target as u32, next as u32], origin);
                }
                r.terminated = true;
            }

            // === CMOVcc ===
            m if is_cmov(m) => {
                let res = self.alloc_value();
                r.effect(Opcode::Add, operand_width(insn, 0), res, [0, 0], origin);
            }

            // === SETcc ===
            m if is_setcc(m) => {
                let res = self.alloc_value();
                r.effect(Opcode::CmpEq, 8, res, [0, 0], origin);
            }

            // === Everything else → Opaque ===
            _ => {
                let res = self.alloc_value();
                r.effect(Opcode::Opaque, 0, res, [0, 0], origin);
            }
        }

        r
    }

    fn emit_binop(&mut self, r: &mut LiftResult, insn: &iced_x86::Instruction, opcode: Opcode) {
        let left = self.alloc_value();
        let right = self.alloc_value();
        let result = self.alloc_value();
        let width = operand_width(insn, 0);
        let origin = (insn.ip() - self.base) as u32;
        r.effect(opcode, width, result, [left, right], origin);
    }

    fn finish(self) -> FunctionIr {
        let addr_to_id: HashMap<u64, BlockId> = self.blocks.keys()
            .enumerate()
            .map(|(i, &addr)| (addr, i as BlockId))
            .collect();

        let blocks: Vec<Block> = self.blocks.into_iter().map(|(addr, bb)| {
            let id = addr_to_id[&addr];
            let successors = bb.successors.iter()
                .filter_map(|&a| addr_to_id.get(&a).copied())
                .collect();
            Block { id, address: addr, effects: bb.effects, successors }
        }).collect();

        FunctionIr { entry: self.entry, blocks }
    }
}

fn operand_width(insn: &iced_x86::Instruction, op: u32) -> u16 {
    use iced_x86::OpKind;
    match insn.op_kind(op) {
        OpKind::Register => register_width(insn.op_register(op)),
        OpKind::Memory => insn.memory_size().size() as u16 * 8,
        OpKind::Immediate8 | OpKind::Immediate8_2nd => 8,
        OpKind::Immediate16 => 16,
        OpKind::Immediate32 | OpKind::Immediate32to64 => 32,
        OpKind::Immediate64 => 64,
        _ => 64,
    }
}

fn register_width(reg: iced_x86::Register) -> u16 {
    use iced_x86::Register;
    match reg {
        Register::AL | Register::BL | Register::CL | Register::DL
        | Register::AH | Register::BH | Register::CH | Register::DH
        | Register::SIL | Register::DIL | Register::SPL | Register::BPL
        | Register::R8L | Register::R9L | Register::R10L | Register::R11L
        | Register::R12L | Register::R13L | Register::R14L | Register::R15L => 8,
        Register::AX | Register::BX | Register::CX | Register::DX
        | Register::SI | Register::DI | Register::SP | Register::BP
        | Register::R8W | Register::R9W | Register::R10W | Register::R11W
        | Register::R12W | Register::R13W | Register::R14W | Register::R15W => 16,
        Register::EAX | Register::EBX | Register::ECX | Register::EDX
        | Register::ESI | Register::EDI | Register::ESP | Register::EBP
        | Register::R8D | Register::R9D | Register::R10D | Register::R11D
        | Register::R12D | Register::R13D | Register::R14D | Register::R15D => 32,
        _ => 64,
    }
}

fn branch_target(insn: &iced_x86::Instruction) -> Option<u64> {
    use iced_x86::OpKind;
    if insn.op_count() >= 1 {
        match insn.op_kind(0) {
            OpKind::NearBranch16 => Some(insn.near_branch16() as u64),
            OpKind::NearBranch32 => Some(insn.near_branch32() as u64),
            OpKind::NearBranch64 => Some(insn.near_branch64()),
            OpKind::FarBranch16 => Some(insn.far_branch16() as u64),
            OpKind::FarBranch32 => Some(insn.far_branch32() as u64),
            _ => None,
        }
    } else {
        None
    }
}

fn is_jcc(m: iced_x86::Mnemonic) -> bool {
    use iced_x86::Mnemonic::*;
    matches!(m,
        Ja | Jae | Jb | Jbe | Je | Jg | Jge | Jl | Jle | Jne
        | Jo | Jno | Jp | Jnp | Js | Jns | Jecxz | Jrcxz | Loop | Loope | Loopne
    )
}

fn is_cmov(m: iced_x86::Mnemonic) -> bool {
    use iced_x86::Mnemonic::*;
    matches!(m,
        Cmova | Cmovae | Cmovb | Cmovbe | Cmove | Cmovg | Cmovge
        | Cmovl | Cmovle | Cmovne | Cmovo | Cmovno | Cmovp | Cmovnp
        | Cmovs | Cmovns
    )
}

fn is_setcc(m: iced_x86::Mnemonic) -> bool {
    use iced_x86::Mnemonic::*;
    matches!(m,
        Seta | Setae | Setb | Setbe | Sete | Setg | Setge
        | Setl | Setle | Setne | Seto | Setno | Setp | Setnp
        | Sets | Setns
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decode_ret_only() {
        let code = [0xC3u8];
        let ir = decode_function(&code, 0x1000, 0x1000);
        assert_eq!(ir.blocks.len(), 1);
        assert!(ir.blocks[0].effects.iter().any(|e| e.opcode == Opcode::Return));
    }

    #[test]
    fn decode_nop_ret() {
        let code = [0x90u8, 0x90, 0xC3];
        let ir = decode_function(&code, 0x1000, 0x1000);
        assert_eq!(ir.blocks.len(), 1);
        assert!(ir.blocks[0].effects.iter().any(|e| e.opcode == Opcode::Return));
    }

    #[test]
    fn decode_add_ret() {
        // 48 01 f7 = add rdi, rsi;  C3 = ret
        let code = [0x48u8, 0x01, 0xf7, 0xC3];
        let ir = decode_function(&code, 0x1000, 0x1000);
        assert_eq!(ir.blocks.len(), 1);
        assert!(ir.blocks[0].effects.iter().any(|e| e.opcode == Opcode::Add));
        assert!(ir.blocks[0].effects.iter().any(|e| e.opcode == Opcode::Return));
    }

    #[test]
    fn decode_conditional_branch() {
        // 48 85 ff = test rdi,rdi; 74 02 = je +2; 31 c0 = xor eax,eax; C3 = ret
        let code = [0x48u8, 0x85, 0xff, 0x74, 0x02, 0x31, 0xc0, 0xC3];
        let ir = decode_function(&code, 0x1000, 0x1000);
        assert!(ir.blocks.len() >= 2, "should have >=2 blocks; got {}", ir.blocks.len());
    }
}
