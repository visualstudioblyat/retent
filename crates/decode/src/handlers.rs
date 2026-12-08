//! Lifting handlers — one function per instruction (or instruction family).
//!
//! Every handler has signature `fn(&Instruction, &mut FunctionBuilder)`.
//! They are registered into the global `LIFT_TABLE` by `register_all`.

use iced_x86::{Instruction, Mnemonic, OpKind};
use retent_ir::Opcode;
use std::collections::HashMap;

use crate::builder::{op_width, CondCode, FlagOp, FunctionBuilder};

pub type LiftHandler = fn(&Instruction, &mut FunctionBuilder);

// ===========================================================================
// Table registration
// ===========================================================================

macro_rules! reg {
    ($map:expr, $($mnemonic:ident => $handler:expr),* $(,)?) => {
        $( $map.insert(Mnemonic::$mnemonic, $handler as LiftHandler); )*
    };
}

pub fn register_all(m: &mut HashMap<Mnemonic, LiftHandler>) {
    register_data_movement(m);
    register_arithmetic(m);
    register_bitwise(m);
    register_comparison(m);
    register_control_flow(m);
    register_stack(m);
    register_setcc(m);
    register_string(m);
    register_misc(m);
}

// ===========================================================================
// Data movement — MOV, MOVZX, MOVSX, MOVSXD, LEA, XCHG, CMOVcc
// ===========================================================================

fn register_data_movement(m: &mut HashMap<Mnemonic, LiftHandler>) {
    reg!(m,
        Mov     => lift_mov,
        Movzx   => lift_movzx,
        Movsx   => lift_movsx,
        Movsxd  => lift_movsxd,
        Lea     => lift_lea,
        Xchg    => lift_xchg,
        // CMOVcc — all 16 conditions
        Cmovo   => lift_cmovcc,
        Cmovno  => lift_cmovcc,
        Cmovb   => lift_cmovcc,
        Cmovae  => lift_cmovcc,
        Cmove   => lift_cmovcc,
        Cmovne  => lift_cmovcc,
        Cmovbe  => lift_cmovcc,
        Cmova   => lift_cmovcc,
        Cmovs   => lift_cmovcc,
        Cmovns  => lift_cmovcc,
        Cmovp   => lift_cmovcc,
        Cmovnp  => lift_cmovcc,
        Cmovl   => lift_cmovcc,
        Cmovge  => lift_cmovcc,
        Cmovle  => lift_cmovcc,
        Cmovg   => lift_cmovcc,
    );
}

fn lift_mov(inst: &Instruction, b: &mut FunctionBuilder) {
    let src = b.read_operand(inst, 1);
    b.write_operand(inst, 0, src);
}

fn lift_movzx(inst: &Instruction, b: &mut FunctionBuilder) {
    let src = b.read_operand(inst, 1);
    let dst_w = op_width(inst);
    let ext = b.emit(Opcode::ZeroExtend, dst_w, [src, 0]);
    b.write_operand(inst, 0, ext);
}

fn lift_movsx(inst: &Instruction, b: &mut FunctionBuilder) {
    let src = b.read_operand(inst, 1);
    let dst_w = op_width(inst);
    let ext = b.emit(Opcode::SignExtend, dst_w, [src, 0]);
    b.write_operand(inst, 0, ext);
}

fn lift_movsxd(inst: &Instruction, b: &mut FunctionBuilder) {
    // MOVSXD: sign-extend 32→64 (or other widths in theory).
    lift_movsx(inst, b);
}

fn lift_lea(inst: &Instruction, b: &mut FunctionBuilder) {
    // LEA computes the address but does NOT load from memory.
    let addr = b.compute_memory_addr(inst);
    let dst_w = op_width(inst);
    let val = if dst_w < 64 {
        b.emit(Opcode::Truncate, dst_w, [addr, 0])
    } else {
        addr
    };
    b.write_operand(inst, 0, val);
}

fn lift_xchg(inst: &Instruction, b: &mut FunctionBuilder) {
    let a = b.read_operand(inst, 0);
    let v = b.read_operand(inst, 1);
    b.write_operand(inst, 0, v);
    b.write_operand(inst, 1, a);
}

fn lift_cmovcc(inst: &Instruction, b: &mut FunctionBuilder) {
    let cc = mnemonic_to_cc(inst.mnemonic());
    let cond = b.resolve_cc(cc);
    let src = b.read_operand(inst, 1);
    let dst = b.read_operand(inst, 0);
    // Model as: result = cond ? src : dst
    // We use CondBranch-free encoding: Opaque select.  A later pass may
    // lower this, but for now we emit both sides and a select-opaque.
    // Store the condition and both operands.
    let sel = b.emit(Opcode::Opaque, op_width(inst), [cond, src]);
    // The opaque carries (cond, src); if the select is NOT taken, the
    // original dst is kept.  Downstream passes should recognise this
    // pattern.  For now, write the opaque result.
    let _ = dst; // kept alive for future select lowering
    b.write_operand(inst, 0, sel);
}

// ===========================================================================
// Arithmetic — ADD, SUB, IMUL, MUL, DIV, IDIV, INC, DEC, NEG, CDQ/CQO, etc.
// ===========================================================================

fn register_arithmetic(m: &mut HashMap<Mnemonic, LiftHandler>) {
    reg!(m,
        Add   => lift_add,
        Adc   => lift_adc,
        Sub   => lift_sub,
        Sbb   => lift_sbb,
        Imul  => lift_imul,
        Mul   => lift_mul,
        Div   => lift_div,
        Idiv  => lift_idiv,
        Inc   => lift_inc,
        Dec   => lift_dec,
        Neg   => lift_neg,
        Cdq   => lift_cdq,
        Cqo   => lift_cqo,
        Cbw   => lift_cbw,
        Cwde  => lift_cwde,
        Cdqe  => lift_cdqe,
        Cwd   => lift_cwd,
    );
}

fn lift_add(inst: &Instruction, b: &mut FunctionBuilder) {
    let w = op_width(inst);
    let lhs = b.read_operand(inst, 0);
    let rhs = b.read_operand(inst, 1);
    let res = b.emit(Opcode::Add, w, [lhs, rhs]);
    b.write_operand(inst, 0, res);
    b.set_flags(FlagOp::Add, lhs, rhs, res, w);
}

fn lift_adc(inst: &Instruction, b: &mut FunctionBuilder) {
    // ADC: dst = dst + src + CF.  Emit as Opaque for now (carry tracking
    // is complex); preserve the flag state.
    let w = op_width(inst);
    let lhs = b.read_operand(inst, 0);
    let rhs = b.read_operand(inst, 1);
    let res = b.emit(Opcode::Opaque, w, [lhs, rhs]);
    b.write_operand(inst, 0, res);
    b.set_flags(FlagOp::Add, lhs, rhs, res, w);
}

fn lift_sub(inst: &Instruction, b: &mut FunctionBuilder) {
    let w = op_width(inst);
    let lhs = b.read_operand(inst, 0);
    let rhs = b.read_operand(inst, 1);
    let res = b.emit(Opcode::Sub, w, [lhs, rhs]);
    b.write_operand(inst, 0, res);
    b.set_flags(FlagOp::Sub, lhs, rhs, res, w);
}

fn lift_sbb(inst: &Instruction, b: &mut FunctionBuilder) {
    let w = op_width(inst);
    let lhs = b.read_operand(inst, 0);
    let rhs = b.read_operand(inst, 1);
    let res = b.emit(Opcode::Opaque, w, [lhs, rhs]);
    b.write_operand(inst, 0, res);
    b.set_flags(FlagOp::Sub, lhs, rhs, res, w);
}

fn lift_imul(inst: &Instruction, b: &mut FunctionBuilder) {
    let count = inst.op_count();
    match count {
        1 => {
            // One-operand form: RDX:RAX = RAX * src (signed).
            let w = op_width(inst);
            let src = b.read_operand(inst, 0);
            let rax = b.read_reg(iced_x86::Register::RAX);
            let res = b.emit(Opcode::Mul, w, [rax, src]);
            // Low half → RAX, high half → RDX (approximation: Opaque for high).
            b.write_reg(iced_x86::Register::RAX, res);
            let hi = b.emit(Opcode::Opaque, w, [rax, src]);
            b.write_reg(iced_x86::Register::RDX, hi);
            b.set_flags(FlagOp::Add, rax, src, res, w); // flags approximate
        }
        2 => {
            // Two-operand form: dst = dst * src.
            let w = op_width(inst);
            let lhs = b.read_operand(inst, 0);
            let rhs = b.read_operand(inst, 1);
            let res = b.emit(Opcode::Mul, w, [lhs, rhs]);
            b.write_operand(inst, 0, res);
            b.set_flags(FlagOp::Add, lhs, rhs, res, w);
        }
        3 => {
            // Three-operand form: dst = src1 * imm.
            let w = op_width(inst);
            let src = b.read_operand(inst, 1);
            let imm = b.read_operand(inst, 2);
            let res = b.emit(Opcode::Mul, w, [src, imm]);
            b.write_operand(inst, 0, res);
            b.set_flags(FlagOp::Add, src, imm, res, w);
        }
        _ => lift_opaque(inst, b),
    }
}

fn lift_mul(inst: &Instruction, b: &mut FunctionBuilder) {
    // Unsigned MUL: RDX:RAX = RAX * src.
    let w = op_width(inst);
    let src = b.read_operand(inst, 0);
    let rax = b.read_reg(iced_x86::Register::RAX);
    let res = b.emit(Opcode::Mul, w, [rax, src]);
    b.write_reg(iced_x86::Register::RAX, res);
    let hi = b.emit(Opcode::Opaque, w, [rax, src]);
    b.write_reg(iced_x86::Register::RDX, hi);
    b.set_flags(FlagOp::Add, rax, src, res, w);
}

fn lift_div(inst: &Instruction, b: &mut FunctionBuilder) {
    // Unsigned DIV: RAX = RDX:RAX / src, RDX = RDX:RAX % src.
    let w = op_width(inst);
    let src = b.read_operand(inst, 0);
    let rax = b.read_reg(iced_x86::Register::RAX);
    let rdx = b.read_reg(iced_x86::Register::RDX);
    let quot = b.emit(Opcode::DivU, w, [rax, src]);
    let rem  = b.emit(Opcode::RemU, w, [rax, src]);
    let _ = rdx; // dividend high half — consumed implicitly
    b.write_reg(iced_x86::Register::RAX, quot);
    b.write_reg(iced_x86::Register::RDX, rem);
}

fn lift_idiv(inst: &Instruction, b: &mut FunctionBuilder) {
    let w = op_width(inst);
    let src = b.read_operand(inst, 0);
    let rax = b.read_reg(iced_x86::Register::RAX);
    let rdx = b.read_reg(iced_x86::Register::RDX);
    let quot = b.emit(Opcode::DivS, w, [rax, src]);
    let rem  = b.emit(Opcode::RemS, w, [rax, src]);
    let _ = rdx;
    b.write_reg(iced_x86::Register::RAX, quot);
    b.write_reg(iced_x86::Register::RDX, rem);
}

fn lift_inc(inst: &Instruction, b: &mut FunctionBuilder) {
    let w = op_width(inst);
    let src = b.read_operand(inst, 0);
    let one = b.emit_const(1, w);
    let res = b.emit(Opcode::Add, w, [src, one]);
    b.write_operand(inst, 0, res);
    b.set_flags(FlagOp::Inc, src, one, res, w);
}

fn lift_dec(inst: &Instruction, b: &mut FunctionBuilder) {
    let w = op_width(inst);
    let src = b.read_operand(inst, 0);
    let one = b.emit_const(1, w);
    let res = b.emit(Opcode::Sub, w, [src, one]);
    b.write_operand(inst, 0, res);
    b.set_flags(FlagOp::Dec, src, one, res, w);
}

fn lift_neg(inst: &Instruction, b: &mut FunctionBuilder) {
    let w = op_width(inst);
    let src = b.read_operand(inst, 0);
    let zero = b.emit_const(0, w);
    let res = b.emit(Opcode::Sub, w, [zero, src]);
    b.write_operand(inst, 0, res);
    b.set_flags(FlagOp::Sub, zero, src, res, w);
}

/// CDQ: sign-extend EAX into EDX:EAX.
fn lift_cdq(_inst: &Instruction, b: &mut FunctionBuilder) {
    let eax = b.read_reg(iced_x86::Register::EAX);
    let ext = b.emit(Opcode::SignExtend, 64, [eax, 0]);
    let thirty_two = b.emit_const(32, 64);
    let hi = b.emit(Opcode::ShrS, 64, [ext, thirty_two]);
    let trunc = b.emit(Opcode::Truncate, 32, [hi, 0]);
    b.write_reg(iced_x86::Register::EDX, trunc);
}

/// CQO: sign-extend RAX into RDX:RAX.
fn lift_cqo(_inst: &Instruction, b: &mut FunctionBuilder) {
    let rax = b.read_reg(iced_x86::Register::RAX);
    let sixty_three = b.emit_const(63, 64);
    let hi = b.emit(Opcode::ShrS, 64, [rax, sixty_three]);
    b.write_reg(iced_x86::Register::RDX, hi);
}

/// CBW: sign-extend AL into AX.
fn lift_cbw(_inst: &Instruction, b: &mut FunctionBuilder) {
    let al = b.read_reg(iced_x86::Register::AL);
    let ext = b.emit(Opcode::SignExtend, 16, [al, 0]);
    b.write_reg(iced_x86::Register::AX, ext);
}

/// CWDE: sign-extend AX into EAX.
fn lift_cwde(_inst: &Instruction, b: &mut FunctionBuilder) {
    let ax = b.read_reg(iced_x86::Register::AX);
    let ext = b.emit(Opcode::SignExtend, 32, [ax, 0]);
    b.write_reg(iced_x86::Register::EAX, ext);
}

/// CDQE: sign-extend EAX into RAX.
fn lift_cdqe(_inst: &Instruction, b: &mut FunctionBuilder) {
    let eax = b.read_reg(iced_x86::Register::EAX);
    let ext = b.emit(Opcode::SignExtend, 64, [eax, 0]);
    b.write_reg(iced_x86::Register::RAX, ext);
}

/// CWD: sign-extend AX into DX:AX.
fn lift_cwd(_inst: &Instruction, b: &mut FunctionBuilder) {
    let ax = b.read_reg(iced_x86::Register::AX);
    let ext = b.emit(Opcode::SignExtend, 32, [ax, 0]);
    let sixteen = b.emit_const(16, 32);
    let hi = b.emit(Opcode::ShrS, 32, [ext, sixteen]);
    let trunc = b.emit(Opcode::Truncate, 16, [hi, 0]);
    b.write_reg(iced_x86::Register::DX, trunc);
}

// ===========================================================================
// Bitwise — AND, OR, XOR, NOT, SHL, SHR, SAR, ROL, ROR, BT*, BSF, BSR
// ===========================================================================

fn register_bitwise(m: &mut HashMap<Mnemonic, LiftHandler>) {
    reg!(m,
        And  => lift_and,
        Or   => lift_or,
        Xor  => lift_xor,
        Not  => lift_not,
        Shl  => lift_shl,
        Shr  => lift_shr,
        Sar  => lift_sar,
        Rol  => lift_rol,
        Ror  => lift_ror,
        Bt   => lift_bt,
        Bts  => lift_bts,
        Btr  => lift_btr,
        Btc  => lift_btc,
        Bsf  => lift_bsf,
        Bsr  => lift_bsr,
        // Also SHLD / SHRD — double-precision shifts
        Shld => lift_shld,
        Shrd => lift_shrd,
        // ANDN (BMI1)
        Andn => lift_andn,
    );
}

fn lift_and(inst: &Instruction, b: &mut FunctionBuilder) {
    let w = op_width(inst);
    let lhs = b.read_operand(inst, 0);
    let rhs = b.read_operand(inst, 1);
    let res = b.emit(Opcode::And, w, [lhs, rhs]);
    b.write_operand(inst, 0, res);
    b.set_flags(FlagOp::And, lhs, rhs, res, w);
}

fn lift_or(inst: &Instruction, b: &mut FunctionBuilder) {
    let w = op_width(inst);
    let lhs = b.read_operand(inst, 0);
    let rhs = b.read_operand(inst, 1);
    let res = b.emit(Opcode::Or, w, [lhs, rhs]);
    b.write_operand(inst, 0, res);
    b.set_flags(FlagOp::Or, lhs, rhs, res, w);
}

fn lift_xor(inst: &Instruction, b: &mut FunctionBuilder) {
    let w = op_width(inst);
    let lhs = b.read_operand(inst, 0);
    let rhs = b.read_operand(inst, 1);
    let res = b.emit(Opcode::Xor, w, [lhs, rhs]);
    b.write_operand(inst, 0, res);
    b.set_flags(FlagOp::Xor, lhs, rhs, res, w);
}

fn lift_not(inst: &Instruction, b: &mut FunctionBuilder) {
    let w = op_width(inst);
    let src = b.read_operand(inst, 0);
    let mask = b.emit_const(u64::MAX, w);
    let res = b.emit(Opcode::Xor, w, [src, mask]);
    b.write_operand(inst, 0, res);
    // NOT does not affect flags.
}

fn lift_shl(inst: &Instruction, b: &mut FunctionBuilder) {
    let w = op_width(inst);
    let lhs = b.read_operand(inst, 0);
    let rhs = b.read_operand(inst, 1);
    let res = b.emit(Opcode::Shl, w, [lhs, rhs]);
    b.write_operand(inst, 0, res);
    b.set_flags(FlagOp::Shl, lhs, rhs, res, w);
}

fn lift_shr(inst: &Instruction, b: &mut FunctionBuilder) {
    let w = op_width(inst);
    let lhs = b.read_operand(inst, 0);
    let rhs = b.read_operand(inst, 1);
    let res = b.emit(Opcode::ShrU, w, [lhs, rhs]);
    b.write_operand(inst, 0, res);
    b.set_flags(FlagOp::Shr, lhs, rhs, res, w);
}

fn lift_sar(inst: &Instruction, b: &mut FunctionBuilder) {
    let w = op_width(inst);
    let lhs = b.read_operand(inst, 0);
    let rhs = b.read_operand(inst, 1);
    let res = b.emit(Opcode::ShrS, w, [lhs, rhs]);
    b.write_operand(inst, 0, res);
    b.set_flags(FlagOp::Sar, lhs, rhs, res, w);
}

fn lift_rol(inst: &Instruction, b: &mut FunctionBuilder) {
    let w = op_width(inst);
    let lhs = b.read_operand(inst, 0);
    let rhs = b.read_operand(inst, 1);
    let res = b.emit(Opcode::Rol, w, [lhs, rhs]);
    b.write_operand(inst, 0, res);
    // ROL affects CF and OF only; we approximate.
    b.set_flags(FlagOp::Shl, lhs, rhs, res, w);
}

fn lift_ror(inst: &Instruction, b: &mut FunctionBuilder) {
    let w = op_width(inst);
    let lhs = b.read_operand(inst, 0);
    let rhs = b.read_operand(inst, 1);
    let res = b.emit(Opcode::Ror, w, [lhs, rhs]);
    b.write_operand(inst, 0, res);
    b.set_flags(FlagOp::Shr, lhs, rhs, res, w);
}

/// BT: test bit `src[idx]`, set CF accordingly.
fn lift_bt(inst: &Instruction, b: &mut FunctionBuilder) {
    let w = op_width(inst);
    let src = b.read_operand(inst, 0);
    let idx = b.read_operand(inst, 1);
    let shifted = b.emit(Opcode::ShrU, w, [src, idx]);
    let one = b.emit_const(1, w);
    let bit = b.emit(Opcode::And, w, [shifted, one]);
    // CF = bit.  Model as flags(Sub) where bit-1 carries the info.
    let zero = b.emit_const(0, w);
    b.set_flags(FlagOp::Sub, bit, zero, bit, w);
}

/// BTS: test and SET bit.
fn lift_bts(inst: &Instruction, b: &mut FunctionBuilder) {
    let w = op_width(inst);
    let src = b.read_operand(inst, 0);
    let idx = b.read_operand(inst, 1);
    // Test the bit first (for flags).
    let shifted = b.emit(Opcode::ShrU, w, [src, idx]);
    let one = b.emit_const(1, w);
    let bit = b.emit(Opcode::And, w, [shifted, one]);
    let zero = b.emit_const(0, w);
    b.set_flags(FlagOp::Sub, bit, zero, bit, w);
    // Set the bit.
    let mask = b.emit(Opcode::Shl, w, [one, idx]);
    let res = b.emit(Opcode::Or, w, [src, mask]);
    b.write_operand(inst, 0, res);
}

/// BTR: test and RESET bit.
fn lift_btr(inst: &Instruction, b: &mut FunctionBuilder) {
    let w = op_width(inst);
    let src = b.read_operand(inst, 0);
    let idx = b.read_operand(inst, 1);
    let shifted = b.emit(Opcode::ShrU, w, [src, idx]);
    let one = b.emit_const(1, w);
    let bit = b.emit(Opcode::And, w, [shifted, one]);
    let zero = b.emit_const(0, w);
    b.set_flags(FlagOp::Sub, bit, zero, bit, w);
    // Clear the bit.
    let mask = b.emit(Opcode::Shl, w, [one, idx]);
    let all_ones = b.emit_const(u64::MAX, w);
    let inv_mask = b.emit(Opcode::Xor, w, [mask, all_ones]);
    let res = b.emit(Opcode::And, w, [src, inv_mask]);
    b.write_operand(inst, 0, res);
}

/// BTC: test and COMPLEMENT bit.
fn lift_btc(inst: &Instruction, b: &mut FunctionBuilder) {
    let w = op_width(inst);
    let src = b.read_operand(inst, 0);
    let idx = b.read_operand(inst, 1);
    let shifted = b.emit(Opcode::ShrU, w, [src, idx]);
    let one = b.emit_const(1, w);
    let bit = b.emit(Opcode::And, w, [shifted, one]);
    let zero = b.emit_const(0, w);
    b.set_flags(FlagOp::Sub, bit, zero, bit, w);
    let mask = b.emit(Opcode::Shl, w, [one, idx]);
    let res = b.emit(Opcode::Xor, w, [src, mask]);
    b.write_operand(inst, 0, res);
}

/// BSF: bit scan forward — Opaque for now (complex semantics).
fn lift_bsf(inst: &Instruction, b: &mut FunctionBuilder) {
    let w = op_width(inst);
    let src = b.read_operand(inst, 1);
    let res = b.emit(Opcode::Opaque, w, [src, 0]);
    b.write_operand(inst, 0, res);
    let zero = b.emit_const(0, w);
    b.set_flags(FlagOp::Sub, src, zero, src, w);
}

/// BSR: bit scan reverse — Opaque for now.
fn lift_bsr(inst: &Instruction, b: &mut FunctionBuilder) {
    let w = op_width(inst);
    let src = b.read_operand(inst, 1);
    let res = b.emit(Opcode::Opaque, w, [src, 0]);
    b.write_operand(inst, 0, res);
    let zero = b.emit_const(0, w);
    b.set_flags(FlagOp::Sub, src, zero, src, w);
}

/// SHLD: double-precision left shift — Opaque.
fn lift_shld(inst: &Instruction, b: &mut FunctionBuilder) {
    let w = op_width(inst);
    let dst = b.read_operand(inst, 0);
    let src = b.read_operand(inst, 1);
    let res = b.emit(Opcode::Opaque, w, [dst, src]);
    b.write_operand(inst, 0, res);
    b.set_flags(FlagOp::Shl, dst, src, res, w);
}

/// SHRD: double-precision right shift — Opaque.
fn lift_shrd(inst: &Instruction, b: &mut FunctionBuilder) {
    let w = op_width(inst);
    let dst = b.read_operand(inst, 0);
    let src = b.read_operand(inst, 1);
    let res = b.emit(Opcode::Opaque, w, [dst, src]);
    b.write_operand(inst, 0, res);
    b.set_flags(FlagOp::Shr, dst, src, res, w);
}

/// ANDN (BMI1): dst = ~src1 & src2.
fn lift_andn(inst: &Instruction, b: &mut FunctionBuilder) {
    let w = op_width(inst);
    let src1 = b.read_operand(inst, 1);
    let src2 = b.read_operand(inst, 2);
    let all_ones = b.emit_const(u64::MAX, w);
    let not_src1 = b.emit(Opcode::Xor, w, [src1, all_ones]);
    let res = b.emit(Opcode::And, w, [not_src1, src2]);
    b.write_operand(inst, 0, res);
    b.set_flags(FlagOp::And, not_src1, src2, res, w);
}

// ===========================================================================
// Comparison — CMP, TEST
// ===========================================================================

fn register_comparison(m: &mut HashMap<Mnemonic, LiftHandler>) {
    reg!(m,
        Cmp  => lift_cmp,
        Test => lift_test,
    );
}

fn lift_cmp(inst: &Instruction, b: &mut FunctionBuilder) {
    let w = op_width(inst);
    let lhs = b.read_operand(inst, 0);
    let rhs = b.read_operand(inst, 1);
    let res = b.emit(Opcode::Sub, w, [lhs, rhs]);
    // CMP = SUB that discards the result — only sets flags.
    b.set_flags(FlagOp::Sub, lhs, rhs, res, w);
}

fn lift_test(inst: &Instruction, b: &mut FunctionBuilder) {
    let w = op_width(inst);
    let lhs = b.read_operand(inst, 0);
    let rhs = b.read_operand(inst, 1);
    let res = b.emit(Opcode::And, w, [lhs, rhs]);
    b.set_flags(FlagOp::And, lhs, rhs, res, w);
}

// ===========================================================================
// Control flow — JMP, Jcc, CALL, RET, NOP, INT3
// ===========================================================================

fn register_control_flow(m: &mut HashMap<Mnemonic, LiftHandler>) {
    reg!(m,
        Jmp   => lift_jmp,
        Call  => lift_call,
        Ret   => lift_ret,
        Retnw => lift_ret,
        Retnd => lift_ret,
        Retnq => lift_ret,
        Nop   => lift_nop,
        Int3  => lift_int3,
        Int   => lift_int,
        Ud0   => lift_ud,
        Ud1   => lift_ud,
        Ud2   => lift_ud,
        Hlt   => lift_hlt,
        // Jcc — all 16 canonical condition codes
        Jo    => lift_jcc,
        Jno   => lift_jcc,
        Jb    => lift_jcc,
        Jae   => lift_jcc,
        Je    => lift_jcc,
        Jne   => lift_jcc,
        Jbe   => lift_jcc,
        Ja    => lift_jcc,
        Js    => lift_jcc,
        Jns   => lift_jcc,
        Jp    => lift_jcc,
        Jnp   => lift_jcc,
        Jl    => lift_jcc,
        Jge   => lift_jcc,
        Jle   => lift_jcc,
        Jg    => lift_jcc,
        // LOOP variants
        Loop  => lift_loop,
        Loope => lift_loop,
        Loopne=> lift_loop,
        // JCXZ / JECXZ / JRCXZ
        Jrcxz => lift_jrcxz,
        Jecxz => lift_jrcxz,
    );
}

fn lift_jmp(inst: &Instruction, b: &mut FunctionBuilder) {
    if is_near_branch(inst) {
        let target = inst.near_branch_target();
        b.add_successor_addr(target);
    }
    // For indirect jumps the target is not statically known.
    b.emit_void(Opcode::Branch, 0, [0, 0]);
    b.terminate_block();
}

fn lift_jcc(inst: &Instruction, b: &mut FunctionBuilder) {
    let cc = mnemonic_to_cc(inst.mnemonic());
    let cond = b.resolve_cc(cc);
    if is_near_branch(inst) {
        let target = inst.near_branch_target();
        let fallthrough = inst.next_ip();
        b.add_successor_addr(target);
        b.add_successor_addr(fallthrough);
    }
    b.emit_void(Opcode::CondBranch, 0, [cond, 0]);
    b.terminate_block();
}

fn lift_call(inst: &Instruction, b: &mut FunctionBuilder) {
    let target = if is_near_branch(inst) {
        b.emit_const(inst.near_branch_target(), 64)
    } else {
        b.read_operand(inst, 0)
    };
    // Model CALL as pushing return address + a Call effect.
    // The calling convention analysis will reconstruct arguments later.
    let _ret_val = b.emit(Opcode::Call, 64, [target, 0]);
    // Write a fresh value for RAX (return value placeholder).
    let rv = b.alloc_value();
    b.write_reg(iced_x86::Register::RAX, rv);
}

fn lift_ret(_inst: &Instruction, b: &mut FunctionBuilder) {
    let rax = b.read_reg(iced_x86::Register::RAX);
    b.emit_void(Opcode::Return, 64, [rax, 0]);
    b.terminate_block();
}

fn lift_nop(_inst: &Instruction, _b: &mut FunctionBuilder) {
    // Nothing to emit.
}

fn lift_int3(_inst: &Instruction, b: &mut FunctionBuilder) {
    b.emit_void(Opcode::Unreachable, 0, [0, 0]);
    b.terminate_block();
}

fn lift_int(inst: &Instruction, b: &mut FunctionBuilder) {
    let vec = b.read_operand(inst, 0);
    b.emit(Opcode::Opaque, 0, [vec, 0]);
}

fn lift_ud(_inst: &Instruction, b: &mut FunctionBuilder) {
    b.emit_void(Opcode::Unreachable, 0, [0, 0]);
    b.terminate_block();
}

fn lift_hlt(_inst: &Instruction, b: &mut FunctionBuilder) {
    b.emit_void(Opcode::Unreachable, 0, [0, 0]);
    b.terminate_block();
}

/// LOOP / LOOPE / LOOPNE: decrement RCX, branch if nonzero (± condition).
fn lift_loop(inst: &Instruction, b: &mut FunctionBuilder) {
    let rcx = b.read_reg(iced_x86::Register::RCX);
    let one = b.emit_const(1, 64);
    let new_rcx = b.emit(Opcode::Sub, 64, [rcx, one]);
    b.write_reg(iced_x86::Register::RCX, new_rcx);
    let zero = b.emit_const(0, 64);
    let cond = b.emit(Opcode::CmpNe, 64, [new_rcx, zero]);
    // For LOOPE/LOOPNE we would AND/OR with ZF — approximate as plain LOOP.
    if is_near_branch(inst) {
        let target = inst.near_branch_target();
        let fallthrough = inst.next_ip();
        b.add_successor_addr(target);
        b.add_successor_addr(fallthrough);
    }
    b.emit_void(Opcode::CondBranch, 0, [cond, 0]);
    b.terminate_block();
}

/// JRCXZ / JECXZ: jump if RCX/ECX is zero.
fn lift_jrcxz(inst: &Instruction, b: &mut FunctionBuilder) {
    let rcx = b.read_reg(iced_x86::Register::RCX);
    let zero = b.emit_const(0, 64);
    let cond = b.emit(Opcode::CmpEq, 64, [rcx, zero]);
    if is_near_branch(inst) {
        let target = inst.near_branch_target();
        let fallthrough = inst.next_ip();
        b.add_successor_addr(target);
        b.add_successor_addr(fallthrough);
    }
    b.emit_void(Opcode::CondBranch, 0, [cond, 0]);
    b.terminate_block();
}

// ===========================================================================
// Stack — PUSH, POP, ENTER, LEAVE
// ===========================================================================

fn register_stack(m: &mut HashMap<Mnemonic, LiftHandler>) {
    reg!(m,
        Push    => lift_push,
        Pop     => lift_pop,
        Pushd   => lift_push,
        Popd    => lift_pop,
        Pushq   => lift_push,
        Popq    => lift_pop,
        Enter   => lift_enter,
        Leave   => lift_leave,
        Pushfq  => lift_pushf,
        Pushfd  => lift_pushf,
        Popfq   => lift_popf,
        Popfd   => lift_popf,
    );
}

fn lift_push(inst: &Instruction, b: &mut FunctionBuilder) {
    let w = op_width(inst);
    let val = b.read_operand(inst, 0);
    let bytes = (w / 8) as u64;
    // RSP -= width_in_bytes
    let rsp = b.read_rsp();
    let size = b.emit_const(bytes, 64);
    let new_rsp = b.emit(Opcode::Sub, 64, [rsp, size]);
    b.write_rsp(new_rsp);
    // Store value at [RSP]
    b.emit_void(Opcode::Store, w, [new_rsp, val]);
}

fn lift_pop(inst: &Instruction, b: &mut FunctionBuilder) {
    let w = op_width(inst);
    let bytes = (w / 8) as u64;
    // Load from [RSP]
    let rsp = b.read_rsp();
    let val = b.emit(Opcode::Load, w, [rsp, 0]);
    // RSP += width_in_bytes
    let size = b.emit_const(bytes, 64);
    let new_rsp = b.emit(Opcode::Add, 64, [rsp, size]);
    b.write_rsp(new_rsp);
    b.write_operand(inst, 0, val);
}

/// ENTER: create a stack frame.  `ENTER imm16, nesting`
fn lift_enter(inst: &Instruction, b: &mut FunctionBuilder) {
    let alloc_size = inst.immediate(0);
    // push RBP
    let rbp = b.read_reg(iced_x86::Register::RBP);
    let rsp = b.read_rsp();
    let eight = b.emit_const(8, 64);
    let new_rsp = b.emit(Opcode::Sub, 64, [rsp, eight]);
    b.emit_void(Opcode::Store, 64, [new_rsp, rbp]);
    // RBP = RSP (after push)
    b.write_reg(iced_x86::Register::RBP, new_rsp);
    // RSP -= alloc_size
    if alloc_size > 0 {
        let sz = b.emit_const(alloc_size, 64);
        let final_rsp = b.emit(Opcode::Sub, 64, [new_rsp, sz]);
        b.write_rsp(final_rsp);
    } else {
        b.write_rsp(new_rsp);
    }
}

/// LEAVE: destroy a stack frame.  `RSP = RBP; POP RBP`
fn lift_leave(_inst: &Instruction, b: &mut FunctionBuilder) {
    let rbp = b.read_reg(iced_x86::Register::RBP);
    // RSP = RBP
    b.write_rsp(rbp);
    // POP RBP
    let rsp = b.read_rsp();
    let val = b.emit(Opcode::Load, 64, [rsp, 0]);
    let eight = b.emit_const(8, 64);
    let new_rsp = b.emit(Opcode::Add, 64, [rsp, eight]);
    b.write_rsp(new_rsp);
    b.write_reg(iced_x86::Register::RBP, val);
}

/// PUSHF: push flags onto stack.
fn lift_pushf(_inst: &Instruction, b: &mut FunctionBuilder) {
    let flags = b.emit(Opcode::Opaque, 64, [0, 0]); // flags as opaque value
    let rsp = b.read_rsp();
    let eight = b.emit_const(8, 64);
    let new_rsp = b.emit(Opcode::Sub, 64, [rsp, eight]);
    b.write_rsp(new_rsp);
    b.emit_void(Opcode::Store, 64, [new_rsp, flags]);
}

/// POPF: pop flags from stack.
fn lift_popf(_inst: &Instruction, b: &mut FunctionBuilder) {
    let rsp = b.read_rsp();
    let _val = b.emit(Opcode::Load, 64, [rsp, 0]);
    let eight = b.emit_const(8, 64);
    let new_rsp = b.emit(Opcode::Add, 64, [rsp, eight]);
    b.write_rsp(new_rsp);
    // Flags are restored — we can't model this precisely, so just clear
    // our flag state.  Future reads will fall back to Opaque.
}

// ===========================================================================
// SETcc — all 16 conditions
// ===========================================================================

fn register_setcc(m: &mut HashMap<Mnemonic, LiftHandler>) {
    reg!(m,
        Seto   => lift_setcc,
        Setno  => lift_setcc,
        Setb   => lift_setcc,
        Setae  => lift_setcc,
        Sete   => lift_setcc,
        Setne  => lift_setcc,
        Setbe  => lift_setcc,
        Seta   => lift_setcc,
        Sets   => lift_setcc,
        Setns  => lift_setcc,
        Setp   => lift_setcc,
        Setnp  => lift_setcc,
        Setl   => lift_setcc,
        Setge  => lift_setcc,
        Setle  => lift_setcc,
        Setg   => lift_setcc,
    );
}

fn lift_setcc(inst: &Instruction, b: &mut FunctionBuilder) {
    let cc = mnemonic_to_cc(inst.mnemonic());
    let cond = b.resolve_cc(cc);
    // SETcc writes a byte: 1 if condition true, 0 if false.
    // The condition is already a 1-bit value.  Zero-extend to 8 bits.
    let byte = b.emit(Opcode::ZeroExtend, 8, [cond, 0]);
    b.write_operand(inst, 0, byte);
}

// ===========================================================================
// String instructions — REP MOVS, REP STOS, REP CMPS, etc. (opaque for v1)
// ===========================================================================

fn register_string(m: &mut HashMap<Mnemonic, LiftHandler>) {
    reg!(m,
        Movsb  => lift_string_opaque,
        Movsw  => lift_string_opaque,
        Movsd  => lift_string_opaque, // note: also SSE2 — Mnemonic::Movsd is MOVS DWORD
        Movsq  => lift_string_opaque,
        Stosb  => lift_string_opaque,
        Stosw  => lift_string_opaque,
        Stosd  => lift_string_opaque,
        Stosq  => lift_string_opaque,
        Scasb  => lift_string_opaque,
        Scasw  => lift_string_opaque,
        Scasd  => lift_string_opaque,
        Scasq  => lift_string_opaque,
        Cmpsb  => lift_string_opaque,
        Cmpsw  => lift_string_opaque,
        Cmpsd  => lift_string_opaque,
        Cmpsq  => lift_string_opaque,
        Lodsb  => lift_string_opaque,
        Lodsw  => lift_string_opaque,
        Lodsd  => lift_string_opaque,
        Lodsq  => lift_string_opaque,
    );
}

fn lift_string_opaque(inst: &Instruction, b: &mut FunctionBuilder) {
    // String operations (especially with REP prefix) have complex semantics.
    // Model as opaque for v1 — the RSI/RDI/RCX side-effects are approximated.
    let rsi = b.read_reg(iced_x86::Register::RSI);
    let rdi = b.read_reg(iced_x86::Register::RDI);
    let _res = b.emit(Opcode::Opaque, 0, [rsi, rdi]);
    // Invalidate RSI, RDI, RCX (REP prefix modifies all three).
    let new_rsi = b.emit(Opcode::Opaque, 64, [rsi, 0]);
    let new_rdi = b.emit(Opcode::Opaque, 64, [rdi, 0]);
    b.write_reg(iced_x86::Register::RSI, new_rsi);
    b.write_reg(iced_x86::Register::RDI, new_rdi);
    if inst.has_rep_prefix() || inst.has_repe_prefix() || inst.has_repne_prefix() {
        let rcx = b.read_reg(iced_x86::Register::RCX);
        let new_rcx = b.emit(Opcode::Opaque, 64, [rcx, 0]);
        b.write_reg(iced_x86::Register::RCX, new_rcx);
    }
}

// ===========================================================================
// Miscellaneous — BSWAP, CPUID, RDTSC, SYSCALL, CLD, STD, XGETBV, etc.
// ===========================================================================

fn register_misc(m: &mut HashMap<Mnemonic, LiftHandler>) {
    reg!(m,
        Bswap   => lift_bswap,
        Cpuid   => lift_cpuid,
        Rdtsc   => lift_rdtsc,
        Rdtscp  => lift_rdtsc,
        Syscall => lift_syscall,
        Cld     => lift_nop_flag,
        Std     => lift_nop_flag,
        Clc     => lift_nop_flag,
        Stc     => lift_nop_flag,
        Cmc     => lift_nop_flag,
        Xgetbv  => lift_xgetbv,
        Mfence  => lift_fence,
        Sfence  => lift_fence,
        Lfence  => lift_fence,
        Pause   => lift_fence,
        Endbr64 => lift_nop,
        Endbr32 => lift_nop,
        // Prefetch hints — no semantic effect.
        Prefetchnta => lift_nop,
        Prefetcht0  => lift_nop,
        Prefetcht1  => lift_nop,
        Prefetcht2  => lift_nop,
        // CMPXCHG family
        Cmpxchg  => lift_cmpxchg,
        Cmpxchg8b  => lift_cmpxchg_wide,
        Cmpxchg16b => lift_cmpxchg_wide,
        // XADD
        Xadd => lift_xadd,
        // Bit manipulation (BMI1/BMI2)
        Lzcnt  => lift_lzcnt,
        Tzcnt  => lift_tzcnt,
        Popcnt => lift_popcnt,
        // MOVBE (byte-swap load/store)
        Movbe  => lift_movbe,
    );
}

fn lift_bswap(inst: &Instruction, b: &mut FunctionBuilder) {
    let w = op_width(inst);
    let src = b.read_operand(inst, 0);
    let res = b.emit(Opcode::Opaque, w, [src, 0]);
    b.write_operand(inst, 0, res);
}

fn lift_cpuid(_inst: &Instruction, b: &mut FunctionBuilder) {
    // CPUID: reads EAX (and sometimes ECX), writes EAX/EBX/ECX/EDX.
    let eax = b.read_reg(iced_x86::Register::EAX);
    b.emit(Opcode::Opaque, 0, [eax, 0]);
    let new_eax = b.emit(Opcode::Opaque, 32, [eax, 0]);
    let new_ebx = b.emit(Opcode::Opaque, 32, [eax, 0]);
    let new_ecx = b.emit(Opcode::Opaque, 32, [eax, 0]);
    let new_edx = b.emit(Opcode::Opaque, 32, [eax, 0]);
    b.write_reg(iced_x86::Register::EAX, new_eax);
    b.write_reg(iced_x86::Register::EBX, new_ebx);
    b.write_reg(iced_x86::Register::ECX, new_ecx);
    b.write_reg(iced_x86::Register::EDX, new_edx);
}

fn lift_rdtsc(_inst: &Instruction, b: &mut FunctionBuilder) {
    // RDTSC: reads timestamp counter into EDX:EAX.
    let lo = b.emit(Opcode::Opaque, 32, [0, 0]);
    let hi = b.emit(Opcode::Opaque, 32, [0, 0]);
    b.write_reg(iced_x86::Register::EAX, lo);
    b.write_reg(iced_x86::Register::EDX, hi);
}

fn lift_syscall(_inst: &Instruction, b: &mut FunctionBuilder) {
    // SYSCALL: opaque call with RAX as the syscall number.
    let rax = b.read_reg(iced_x86::Register::RAX);
    let res = b.emit(Opcode::Call, 64, [rax, 0]);
    b.write_reg(iced_x86::Register::RAX, res);
    // SYSCALL clobbers RCX, R11 (used for return address and RFLAGS).
    let clobber1 = b.emit(Opcode::Opaque, 64, [0, 0]);
    let clobber2 = b.emit(Opcode::Opaque, 64, [0, 0]);
    b.write_reg(iced_x86::Register::RCX, clobber1);
    b.write_reg(iced_x86::Register::R11, clobber2);
}

fn lift_nop_flag(_inst: &Instruction, _b: &mut FunctionBuilder) {
    // CLD/STD/CLC/STC/CMC: direction and carry flag manipulation.
    // Modelled as no-op for now; DF tracking is handled at a higher level.
}

fn lift_xgetbv(_inst: &Instruction, b: &mut FunctionBuilder) {
    let ecx = b.read_reg(iced_x86::Register::ECX);
    let lo = b.emit(Opcode::Opaque, 32, [ecx, 0]);
    let hi = b.emit(Opcode::Opaque, 32, [ecx, 0]);
    b.write_reg(iced_x86::Register::EAX, lo);
    b.write_reg(iced_x86::Register::EDX, hi);
}

fn lift_fence(_inst: &Instruction, _b: &mut FunctionBuilder) {
    // Memory fences have no effect on the dataflow graph.
}

fn lift_cmpxchg(inst: &Instruction, b: &mut FunctionBuilder) {
    // CMPXCHG dst, src: compare RAX with dst; if equal, store src to dst,
    // else load dst into RAX.  Model as opaque read-modify-write.
    let w = op_width(inst);
    let dst_val = b.read_operand(inst, 0);
    let src_val = b.read_operand(inst, 1);
    let rax = b.read_reg(iced_x86::Register::RAX);
    let new_dst = b.emit(Opcode::Opaque, w, [dst_val, src_val]);
    let new_rax = b.emit(Opcode::Opaque, w, [rax, dst_val]);
    b.write_operand(inst, 0, new_dst);
    b.write_reg(iced_x86::Register::RAX, new_rax);
    b.set_flags(FlagOp::Sub, rax, dst_val, new_rax, w);
}

fn lift_cmpxchg_wide(_inst: &Instruction, b: &mut FunctionBuilder) {
    // CMPXCHG8B/16B: complex multi-register atomic CAS — fully opaque.
    let rax = b.read_reg(iced_x86::Register::RAX);
    let rdx = b.read_reg(iced_x86::Register::RDX);
    let new_rax = b.emit(Opcode::Opaque, 64, [rax, rdx]);
    let new_rdx = b.emit(Opcode::Opaque, 64, [rax, rdx]);
    b.write_reg(iced_x86::Register::RAX, new_rax);
    b.write_reg(iced_x86::Register::RDX, new_rdx);
}

fn lift_xadd(inst: &Instruction, b: &mut FunctionBuilder) {
    // XADD dst, src: temp = dst + src; src = dst; dst = temp.
    let w = op_width(inst);
    let dst = b.read_operand(inst, 0);
    let src = b.read_operand(inst, 1);
    let sum = b.emit(Opcode::Add, w, [dst, src]);
    b.write_operand(inst, 0, sum);
    b.write_operand(inst, 1, dst);
    b.set_flags(FlagOp::Add, dst, src, sum, w);
}

fn lift_lzcnt(inst: &Instruction, b: &mut FunctionBuilder) {
    let w = op_width(inst);
    let src = b.read_operand(inst, 1);
    let res = b.emit(Opcode::Opaque, w, [src, 0]);
    b.write_operand(inst, 0, res);
    let zero = b.emit_const(0, w);
    b.set_flags(FlagOp::Sub, src, zero, src, w);
}

fn lift_tzcnt(inst: &Instruction, b: &mut FunctionBuilder) {
    let w = op_width(inst);
    let src = b.read_operand(inst, 1);
    let res = b.emit(Opcode::Opaque, w, [src, 0]);
    b.write_operand(inst, 0, res);
    let zero = b.emit_const(0, w);
    b.set_flags(FlagOp::Sub, src, zero, src, w);
}

fn lift_popcnt(inst: &Instruction, b: &mut FunctionBuilder) {
    let w = op_width(inst);
    let src = b.read_operand(inst, 1);
    let res = b.emit(Opcode::Opaque, w, [src, 0]);
    b.write_operand(inst, 0, res);
    let zero = b.emit_const(0, w);
    b.set_flags(FlagOp::Sub, src, zero, src, w);
}

fn lift_movbe(inst: &Instruction, b: &mut FunctionBuilder) {
    // MOVBE: load-and-byteswap or store-and-byteswap.
    let w = op_width(inst);
    let src = b.read_operand(inst, 1);
    let swapped = b.emit(Opcode::Opaque, w, [src, 0]);
    b.write_operand(inst, 0, swapped);
}

// ===========================================================================
// Fallback — Opaque
// ===========================================================================

/// Catch-all for unregistered or complex instructions (SSE, AVX, etc.).
/// Emits a single Opaque effect.
pub fn lift_opaque(inst: &Instruction, b: &mut FunctionBuilder) {
    let w = if inst.op_count() > 0 { op_width(inst) } else { 0 };
    if inst.op_count() >= 2 {
        let a = b.read_operand(inst, 0);
        let v = b.read_operand(inst, 1);
        let res = b.emit(Opcode::Opaque, w, [a, v]);
        // If the first operand is writable, write the opaque result back.
        if matches!(inst.op_kind(0), OpKind::Register | OpKind::Memory) {
            b.write_operand(inst, 0, res);
        }
    } else if inst.op_count() == 1 {
        let a = b.read_operand(inst, 0);
        let res = b.emit(Opcode::Opaque, w, [a, 0]);
        if matches!(inst.op_kind(0), OpKind::Register | OpKind::Memory) {
            b.write_operand(inst, 0, res);
        }
    } else {
        b.emit(Opcode::Opaque, 0, [0, 0]);
    }
}

// ===========================================================================
// Helpers
// ===========================================================================

/// Map a Jcc / CMOVcc / SETcc mnemonic to our CondCode.
pub fn mnemonic_to_cc(m: Mnemonic) -> CondCode {
    use Mnemonic::*;
    match m {
        Jo   | Cmovo  | Seto   => CondCode::O,
        Jno  | Cmovno | Setno  => CondCode::NO,
        Jb   | Cmovb  | Setb   => CondCode::B,
        Jae  | Cmovae | Setae  => CondCode::AE,
        Je   | Cmove  | Sete   => CondCode::E,
        Jne  | Cmovne | Setne  => CondCode::NE,
        Jbe  | Cmovbe | Setbe  => CondCode::BE,
        Ja   | Cmova  | Seta   => CondCode::A,
        Js   | Cmovs  | Sets   => CondCode::S,
        Jns  | Cmovns | Setns  => CondCode::NS,
        Jp   | Cmovp  | Setp   => CondCode::P,
        Jnp  | Cmovnp | Setnp  => CondCode::NP,
        Jl   | Cmovl  | Setl   => CondCode::L,
        Jge  | Cmovge | Setge  => CondCode::GE,
        Jle  | Cmovle | Setle  => CondCode::LE,
        Jg   | Cmovg  | Setg   => CondCode::G,
        _ => CondCode::E, // fallback — should not happen
    }
}

/// Is operand 0 a near-branch target?
fn is_near_branch(inst: &Instruction) -> bool {
    matches!(
        inst.op_kind(0),
        OpKind::NearBranch16 | OpKind::NearBranch32 | OpKind::NearBranch64
    )
}
