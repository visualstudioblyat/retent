//! x86-64 instruction decoder and IR lifter for retent.
//!
//! Uses `iced-x86` for decoding.  Lifts the most common instruction
//! categories -- the ones that cover ~80 % of a typical binary -- to
//! retent IR effects.  Everything else emits [`Opcode::Opaque`].
//!
//! # Supported instructions
//!
//! | Category   | Instructions                                      |
//! |------------|---------------------------------------------------|
//! | Data move  | MOV, MOVZX, MOVSX/MOVSXD, LEA, PUSH, POP         |
//! | Arithmetic | ADD, SUB, AND, OR, XOR, SHL, SHR, SAR             |
//! | Compare    | CMP, TEST                                         |
//! | Control    | JMP, Jcc (all conditions), CALL, RET               |
//! | SSE move   | MOV{APS,UPS,DQA,DQU,APD,UPD} + AVX (V-prefix)     |
//! | SSE misc   | XORPS, XORPD, PXOR + AVX (zeroing idiom)          |
//! | Misc       | NOP, ENDBR32, ENDBR64                             |

use std::collections::{BTreeMap, BTreeSet};

use iced_x86::{
    Decoder, DecoderOptions, FlowControl, Instruction, Mnemonic, OpKind, Register,
};
use retent_ir::{Block, Effect, FunctionIr, Opcode};
use retent_types::{BlockId, ValueId};

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

/// Decode x86-64 instructions from `bytes` (loaded at `base_address`) and
/// lift them into a [`FunctionIr`].
///
/// The decoder splits the byte stream into basic blocks by following
/// control flow, then emits IR effects for each block.
pub fn decode_function(bytes: &[u8], base_address: u64) -> FunctionIr {
    decode_function_with_imports(bytes, base_address, &std::collections::HashMap::new(), &BTreeSet::new())
}

pub fn decode_function_with_imports(
    bytes: &[u8],
    base_address: u64,
    got_names: &std::collections::HashMap<u64, String>,
    known_starts: &BTreeSet<u64>,
) -> FunctionIr {
    let (instructions, tail_call_sites, raw_jump_tables) = decode_all(bytes, base_address, got_names, known_starts);
    if instructions.is_empty() {
        return FunctionIr {
            entry: base_address,
            blocks: vec![],
            jump_tables: vec![],
        };
    }

    // Identify basic-block leaders.
    let mut leaders = find_leaders(&instructions, base_address);

    // Jump table targets are also leaders (they're the start of case blocks).
    for jt in &raw_jump_tables {
        for &target in &jt.targets {
            if instructions.iter().any(|i| i.ip() == target) {
                leaders.insert(target);
            }
        }
    }

    // Map instruction address -> index for fast lookup.
    let addr_to_idx: BTreeMap<u64, usize> = instructions
        .iter()
        .enumerate()
        .map(|(i, ins)| (ins.ip(), i))
        .collect();

    // Assign a contiguous BlockId to each leader.
    let leader_to_block: BTreeMap<u64, BlockId> = leaders
        .iter()
        .enumerate()
        .map(|(i, &addr)| (addr, i as BlockId))
        .collect();

    let leader_addrs: Vec<u64> = leaders.into_iter().collect();
    let mut blocks = Vec::with_capacity(leader_addrs.len());

    // Global value counter shared across all blocks — prevents ValueId collisions.
    let mut global_next_val: ValueId = 1;

    // Entry block gets Arg effects for the 6 SysV AMD64 parameter registers.
    // RSP is tracked internally but NOT emitted as a parameter.
    let mut entry_regs: BTreeMap<Register, ValueId> = BTreeMap::new();
    let mut entry_effects: Vec<Effect> = Vec::new();
    let param_regs = [
        Register::RDI, Register::RSI, Register::RDX,
        Register::RCX, Register::R8, Register::R9,
    ];
    for (i, &reg) in param_regs.iter().enumerate() {
        let v = global_next_val;
        global_next_val += 1;
        entry_regs.insert(reg, v);
        entry_effects.push(Effect {
            opcode: Opcode::Arg,
            width: 64,
            result: v,
            operands: [i as u32, 0],
            origin: 0,
            reg: iced_reg_to_idx(reg),
        });
    }
    // RSP: internal value, not an Arg effect — invisible to the decompiler as a parameter
    let rsp_val = global_next_val;
    global_next_val += 1;
    entry_regs.insert(Register::RSP, rsp_val);

    // Build a map from jmp_addr -> raw jump table for successor and JumpTable building.
    let jmp_to_jt: BTreeMap<u64, &RawJumpTable> = raw_jump_tables.iter()
        .map(|jt| (jt.jmp_addr, jt))
        .collect();

    for (bi, &leader) in leader_addrs.iter().enumerate() {
        let Some(&start) = addr_to_idx.get(&leader) else {
            continue;
        };
        let end = leader_addrs
            .get(bi + 1)
            .and_then(|a| addr_to_idx.get(a))
            .copied()
            .unwrap_or(instructions.len());

        let slice = &instructions[start..end];
        if slice.is_empty() {
            continue;
        }

        let mut ctx = LiftCtx::new_with(&mut global_next_val, &entry_regs);
        for ins in slice {
            lift_instruction(&mut ctx, ins, base_address);
        }
        // Write back the counter so the next block continues from where this one left off.
        global_next_val = ctx.next_val;

        let last = &slice[slice.len() - 1];
        let is_tail = tail_call_sites.contains(&last.ip());
        let successors = if is_tail {
            vec![] // Tail call — no successors within this function
        } else if let Some(jt) = jmp_to_jt.get(&last.ip()) {
            // Jump table dispatch: successors are all unique targets from the table.
            let mut succ = Vec::new();
            for &target_addr in &jt.targets {
                if let Some(&bid) = leader_to_block.get(&target_addr) {
                    if !succ.contains(&bid) {
                        succ.push(bid);
                    }
                }
            }
            succ
        } else {
            block_successors(last, &leader_to_block)
        };

        // For tail calls, rewrite the trailing Branch into Call + Return.
        if is_tail {
            if let Some(pos) = ctx.effects.iter().rposition(|e| e.opcode == Opcode::Branch) {
                ctx.effects[pos].opcode = Opcode::Call;
                let ret_val = ctx.alloc();
                ctx.effects.push(Effect {
                    opcode: Opcode::Return,
                    width: 64,
                    result: ret_val,
                    operands: [0, 0],
                    origin: ctx.effects[pos].origin,
                    reg: retent_ir::reg::NONE,
                });
            }
        }

        let mut effects = Vec::new();
        if bi == 0 {
            effects.extend(entry_effects.drain(..));
        }
        effects.extend(ctx.effects);

        let exit_regs: Vec<(u8, ValueId)> = ctx.regs.iter()
            .map(|(&reg, &val)| (iced_reg_to_idx(reg), val))
            .filter(|(idx, _)| *idx != retent_ir::reg::NONE)
            .collect();

        blocks.push(Block {
            id: bi as BlockId,
            address: leader,
            effects,
            successors,
            exit_regs,
        });
    }

    // Build JumpTable structs, mapping addresses to block IDs.
    let mut jump_tables = Vec::new();
    for jt in &raw_jump_tables {
        // Find the dispatch block: the block containing the jmp instruction.
        let dispatch_block = blocks.iter()
            .find(|b| {
                // The jmp instruction is the last instruction in the dispatch block.
                // The block's address range should contain the jmp_addr.
                let block_addr = b.address;
                // Check if this block's address range covers the jmp_addr.
                if let Some(next_block) = blocks.iter().find(|nb| nb.id == b.id + 1) {
                    block_addr <= jt.jmp_addr && jt.jmp_addr < next_block.address
                } else {
                    block_addr <= jt.jmp_addr
                }
            })
            .map(|b| b.id);

        if let Some(dispatch_id) = dispatch_block {
            // Map target addresses to block IDs, preserving order (index = case value).
            let target_blocks: Vec<BlockId> = jt.targets.iter()
                .filter_map(|&addr| leader_to_block.get(&addr).copied())
                .collect();

            // The index variable: for now, use 0 as placeholder.
            // The structurer will identify it from the CMP preceding the dispatch.
            jump_tables.push(retent_ir::JumpTable {
                dispatch_block: dispatch_id,
                index_var: 0,
                targets: target_blocks,
                table_address: jt.table_address,
            });
        }
    }

    FunctionIr {
        entry: base_address,
        blocks,
        jump_tables,
    }
}

// ---------------------------------------------------------------------------
// Decode + block splitting
// ---------------------------------------------------------------------------

/// Info about a recovered jump table, keyed by the indirect JMP address.
struct RawJumpTable {
    /// Address of the indirect JMP instruction (dispatch).
    jmp_addr: u64,
    /// Address of the table in .rodata.
    table_address: u64,
    /// Target addresses from the table, in order.
    targets: Vec<u64>,
}

/// Returns (instructions, tail_call_sites, jump_tables) where tail_call_sites
/// contains the IP of each JMP instruction that was identified as a tail call,
/// and jump_tables contains recovered jump table info.
fn decode_all(
    bytes: &[u8],
    ip: u64,
    got_names: &std::collections::HashMap<u64, String>,
    known_starts: &BTreeSet<u64>,
) -> (Vec<Instruction>, BTreeSet<u64>, Vec<RawJumpTable>) {
    // Recursive descent: only decode reachable instructions starting from ip.
    // Follow conditional/unconditional branches but NOT call targets.
    // Stop at ret/hlt/invalid instructions.
    use std::collections::VecDeque;

    let end_addr = ip + bytes.len() as u64;
    let mut decoded: BTreeMap<u64, Instruction> = BTreeMap::new();
    let mut queue: VecDeque<u64> = VecDeque::new();
    let mut visited: BTreeSet<u64> = BTreeSet::new();

    // Collect call targets as we decode — these are known function starts.
    let mut call_targets: BTreeSet<u64> = BTreeSet::new();
    // Track which JMP instructions are tail calls.
    let mut tail_call_sites: BTreeSet<u64> = BTreeSet::new();
    // Track recovered jump tables.
    let mut raw_jump_tables: Vec<RawJumpTable> = Vec::new();

    queue.push_back(ip);
    let mut total_insns = 0u32;
    const MAX_INSNS: u32 = 50_000;

    while let Some(addr) = queue.pop_front() {
        if visited.contains(&addr) || addr < ip || addr >= end_addr {
            continue;
        }
        visited.insert(addr);

        let offset = (addr - ip) as usize;
        let mut dec = Decoder::with_ip(64, &bytes[offset..], addr, DecoderOptions::NONE);

        while dec.can_decode() {
            if total_insns >= MAX_INSNS { break; }
            total_insns += 1;
            let ins = dec.decode();
            if ins.is_invalid() {
                break;
            }
            let ins_addr = ins.ip();
            if decoded.contains_key(&ins_addr) {
                break; // Already decoded this instruction from another path
            }
            decoded.insert(ins_addr, ins);

            match ins.flow_control() {
                FlowControl::Return => break, // Function boundary — STOP
                FlowControl::UnconditionalBranch => {
                    if let Some(t) = near_target(&ins) {
                        if is_tail_call(t, ins_addr, ip, known_starts, &call_targets, bytes, ip) {
                            tail_call_sites.insert(ins_addr);
                        } else {
                            queue.push_back(t);
                        }
                    }
                    break;
                }
                FlowControl::ConditionalBranch => {
                    if let Some(t) = near_target(&ins) {
                        queue.push_back(t); // Follow the taken branch
                    }
                    queue.push_back(ins.next_ip()); // Follow the fall-through
                    break; // Both paths are queued, stop linear decode here
                }
                FlowControl::IndirectBranch => {
                    // 1. Try jump table recovery first.
                    let (targets, table_addr) = recover_jump_table_with_addr(&ins, &decoded, bytes, ip);
                    if !targets.is_empty() {
                        for t in &targets {
                            queue.push_back(*t);
                        }
                        raw_jump_tables.push(RawJumpTable {
                            jmp_addr: ins.ip(),
                            table_address: table_addr,
                            targets: targets.clone(),
                        });
                        queue.push_back(ins.next_ip());
                    } else if is_got_indirect_jmp(&ins, got_names) {
                        // 2. jmp *[rip+GOT] → tail call to an import.
                        // GOT slots hold exactly one function pointer.
                        tail_call_sites.insert(ins_addr);
                    }
                    break;
                }
                FlowControl::Call | FlowControl::IndirectCall => {
                    // Collect direct call targets as known function starts.
                    if let Some(t) = near_target(&ins) {
                        call_targets.insert(t);
                    }
                    // DON'T follow call targets — they're different functions.
                    // But if it's a noreturn call, stop decoding (no fall-through).
                    if is_noreturn_call_with_got(&ins, got_names) {
                        break;
                    }
                }
                _ => {} // Sequential — keep going
            }
        }
    }

    (decoded.into_values().collect(), tail_call_sites, raw_jump_tables)
}

/// Determine if a jump target represents a tail call rather than internal
/// control flow.
///
/// A jump is a tail call when:
/// 1. The target is a known function start (from symbols, .eh_frame, or prior
///    CALL instructions) — but not the current function's own entry.
/// 2. Heuristic: the target is far away (>4 KiB) AND begins with `endbr64`,
///    which is a function prologue marker.
fn is_tail_call(
    target: u64,
    jmp_addr: u64,
    func_entry: u64,
    known_starts: &BTreeSet<u64>,
    call_targets: &BTreeSet<u64>,
    bytes: &[u8],
    code_base: u64,
) -> bool {
    // Don't treat a jump to our own entry as a tail call — that's a loop
    // or recursion we want to keep decoding normally.
    if target == func_entry {
        return false;
    }

    // Check 1: target is a known function start (symbols or prior call targets).
    if known_starts.contains(&target) || call_targets.contains(&target) {
        return true;
    }

    // Heuristic fallback: far jump (>4 KiB) landing on an endbr64 prologue.
    let distance = if target > jmp_addr {
        target - jmp_addr
    } else {
        jmp_addr - target
    };
    if distance > 4096 {
        if let Some(offset) = target.checked_sub(code_base) {
            let off = offset as usize;
            if off + 4 <= bytes.len() {
                // endbr64 = f3 0f 1e fa
                if bytes[off..off + 4] == [0xf3, 0x0f, 0x1e, 0xfa] {
                    return true;
                }
            }
        }
    }

    false
}

/// Collect the set of basic-block leader addresses.
fn find_leaders(instructions: &[Instruction], entry: u64) -> BTreeSet<u64> {
    let valid: BTreeSet<u64> = instructions.iter().map(|i| i.ip()).collect();
    let mut leaders = BTreeSet::new();
    leaders.insert(entry);

    for ins in instructions {
        match ins.flow_control() {
            FlowControl::ConditionalBranch => {
                if let Some(t) = near_target(ins) {
                    if valid.contains(&t) {
                        leaders.insert(t);
                    }
                }
                if valid.contains(&ins.next_ip()) {
                    leaders.insert(ins.next_ip());
                }
            }
            FlowControl::UnconditionalBranch => {
                if let Some(t) = near_target(ins) {
                    if valid.contains(&t) {
                        leaders.insert(t);
                    }
                }
                if valid.contains(&ins.next_ip()) {
                    leaders.insert(ins.next_ip());
                }
            }
            FlowControl::Return | FlowControl::IndirectBranch => {
                // DON'T create a leader after ret — that's a different function.
            }
            _ => {}
        }
    }
    leaders
}

/// Return the near-branch target if the instruction has one.
fn near_target(ins: &Instruction) -> Option<u64> {
    for i in 0..ins.op_count() {
        match ins.op_kind(i) {
            OpKind::NearBranch16 | OpKind::NearBranch32 | OpKind::NearBranch64 => {
                return Some(ins.near_branch_target());
            }
            _ => {}
        }
    }
    None
}

/// Check if a call instruction targets a known noreturn function.
/// Works for both direct calls and indirect calls through GOT.
const NORETURN_FUNCTIONS: &[&str] = &[
    "__assert_fail", "abort", "exit", "_exit", "_Exit",
    "__stack_chk_fail", "__fortify_fail", "__chk_fail",
    "err", "errx", "__assert_perror_fail", "__assert",
    "longjmp", "siglongjmp", "__longjmp_chk",
];

/// Try to recover jump table targets from an indirect branch.
/// Pattern: lea base, [rip+disp]; movsxd off, [base+idx*4]; add off, base; jmp off
fn recover_jump_table(
    jmp_insn: &Instruction,
    decoded: &BTreeMap<u64, Instruction>,
    bytes: &[u8],
    code_base: u64,
) -> Vec<u64> {
    recover_jump_table_with_addr(jmp_insn, decoded, bytes, code_base).0
}

/// Like `recover_jump_table`, but also returns the table address and preserves
/// duplicate targets (maintaining index-to-target mapping for switch/case emission).
fn recover_jump_table_with_addr(
    jmp_insn: &Instruction,
    decoded: &BTreeMap<u64, Instruction>,
    bytes: &[u8],
    code_base: u64,
) -> (Vec<u64>, u64) {
    let mut targets = Vec::new();
    let jmp_addr = jmp_insn.ip();

    // Search backward through decoded instructions for the LEA that sets up the table base.
    let mut table_base: Option<u64> = None;
    let mut bound: Option<u64> = None;

    // Collect the last ~20 instructions before the jmp.
    let preceding: Vec<&Instruction> = decoded.range(..jmp_addr)
        .rev()
        .take(20)
        .map(|(_, insn)| insn)
        .collect();

    for insn in &preceding {
        // Look for LEA with RIP-relative addressing (loads table base).
        if insn.mnemonic() == Mnemonic::Lea
            && insn.op_count() >= 2
            && insn.op_kind(1) == OpKind::Memory
            && insn.memory_base() == Register::RIP
        {
            table_base = Some(insn.memory_displacement64());
        }

        // Look for CMP or JA that bounds the index (gives us table size).
        if insn.mnemonic() == Mnemonic::Cmp && insn.op_count() >= 2 {
            if insn.op_kind(1) == OpKind::Immediate8 || insn.op_kind(1) == OpKind::Immediate32 {
                bound = Some(insn.immediate(1) as u64 + 1); // CMP val, N → N+1 entries
            }
        }
        if insn.mnemonic() == Mnemonic::Ja || insn.mnemonic() == Mnemonic::Jae {
            // The CMP before JA gives the bound.
        }
    }

    let table_addr = match table_base {
        Some(a) => a,
        None => return (targets, 0),
    };

    // Default bound if we couldn't find the CMP: read up to 256 entries.
    let max_entries = bound.unwrap_or(256) as usize;

    // Read the table: array of int32 relative offsets from table_base.
    let table_file_offset = table_addr.checked_sub(code_base)
        .map(|o| o as usize);

    let table_file_offset = match table_file_offset {
        Some(o) if o + 4 <= bytes.len() => o,
        _ => return (targets, table_addr),
    };

    // For the full target list (including duplicates for switch cases), keep all entries.
    // The dedup version is returned by recover_jump_table() for the decode queue.
    let mut all_targets = Vec::new();
    for i in 0..max_entries {
        let entry_offset = table_file_offset + i * 4;
        if entry_offset + 4 > bytes.len() { break; }

        let relative = i32::from_le_bytes([
            bytes[entry_offset],
            bytes[entry_offset + 1],
            bytes[entry_offset + 2],
            bytes[entry_offset + 3],
        ]);

        let target = (table_addr as i64 + relative as i64) as u64;

        // Validate: target should be within the code section.
        if target < code_base || target >= code_base + bytes.len() as u64 {
            break; // Out of bounds — we've read past the table.
        }

        all_targets.push(target);

        // For the decode queue: avoid duplicate targets.
        if !targets.contains(&target) {
            targets.push(target);
        }
    }

    // Return full target list (with duplicates) for switch/case mapping.
    (all_targets, table_addr)
}

fn iced_reg_to_idx(reg: Register) -> u8 {
    match reg.full_register() {
        Register::RAX => retent_ir::reg::RAX,
        Register::RCX => retent_ir::reg::RCX,
        Register::RDX => retent_ir::reg::RDX,
        Register::RBX => retent_ir::reg::RBX,
        Register::RSP => retent_ir::reg::RSP,
        Register::RBP => retent_ir::reg::RBP,
        Register::RSI => retent_ir::reg::RSI,
        Register::RDI => retent_ir::reg::RDI,
        Register::R8 => retent_ir::reg::R8,
        Register::R9 => retent_ir::reg::R9,
        _ => retent_ir::reg::NONE,
    }
}

/// Check if an instruction is an indirect jmp through a GOT slot (jmp *[rip+disp]).
/// Returns true when the GOT address resolves to a known import name.
fn is_got_indirect_jmp(ins: &Instruction, got_names: &std::collections::HashMap<u64, String>) -> bool {
    ins.op_count() >= 1
        && ins.op_kind(0) == OpKind::Memory
        && ins.memory_base() == Register::RIP
        && got_names.contains_key(&ins.memory_displacement64())
}

/// Resolve the GOT target address and name from an indirect jmp/call.
fn resolve_got_target(ins: &Instruction, got_names: &std::collections::HashMap<u64, String>) -> Option<(u64, String)> {
    if ins.op_count() >= 1
        && ins.op_kind(0) == OpKind::Memory
        && ins.memory_base() == Register::RIP
    {
        let got_addr = ins.memory_displacement64();
        if let Some(name) = got_names.get(&got_addr) {
            return Some((got_addr, name.clone()));
        }
    }
    None
}

fn is_noreturn_call_with_got(ins: &Instruction, got_names: &std::collections::HashMap<u64, String>) -> bool {
    if ins.op_count() < 1 { return false; }
    // For indirect calls via GOT: call *[rip + disp]
    // iced-x86 computes the absolute address as the memory displacement
    if ins.op_kind(0) == OpKind::Memory && ins.memory_base() == Register::RIP {
        let got_addr = ins.memory_displacement64();
        if let Some(name) = got_names.get(&got_addr) {
            return NORETURN_FUNCTIONS.iter().any(|&nr| name == nr);
        }
    }
    // For direct calls
    if let Some(target) = near_target(ins) {
        if let Some(name) = got_names.get(&target) {
            return NORETURN_FUNCTIONS.iter().any(|&nr| name == nr);
        }
    }
    false
}

/// Determine successor block IDs from the last instruction in a block.
fn block_successors(last: &Instruction, map: &BTreeMap<u64, BlockId>) -> Vec<BlockId> {
    let mut s = Vec::new();
    match last.flow_control() {
        FlowControl::ConditionalBranch => {
            // Taken target first, then fall-through.
            if let Some(t) = near_target(last) {
                if let Some(&b) = map.get(&t) {
                    s.push(b);
                }
            }
            if let Some(&b) = map.get(&last.next_ip()) {
                s.push(b);
            }
        }
        FlowControl::UnconditionalBranch => {
            if let Some(t) = near_target(last) {
                if let Some(&b) = map.get(&t) {
                    s.push(b);
                }
            }
        }
        FlowControl::Return | FlowControl::IndirectBranch => {
            // No known successors.
        }
        // Sequential / Call / IndirectCall -- fall through.
        _ => {
            if let Some(&b) = map.get(&last.next_ip()) {
                s.push(b);
            }
        }
    }
    s
}

// ---------------------------------------------------------------------------
// Lift context -- value numbering within a single basic block
// ---------------------------------------------------------------------------

/// Where a destination write goes back to.
enum Dest {
    Reg(Register),
    Mem(ValueId),
    None,
}

/// What produced the flags most recently.
#[derive(Clone, Copy)]
enum FlagOrigin {
    /// CMP or SUB -- flags compare `left` against `right`.
    Cmp { left: ValueId, right: ValueId },
    /// An ALU result -- flags compare `value` against zero.
    Result { value: ValueId },
    /// Unknown (start of block or unsupported instruction).
    Unknown,
}

struct LiftCtx {
    next_val: ValueId,
    regs: BTreeMap<Register, ValueId>,
    flags: FlagOrigin,
    effects: Vec<Effect>,
}

impl LiftCtx {
    fn new() -> Self {
        Self {
            next_val: 1,
            regs: BTreeMap::new(),
            flags: FlagOrigin::Unknown,
            effects: Vec::new(),
        }
    }

    fn new_with(global_counter: &mut ValueId, initial_regs: &BTreeMap<Register, ValueId>) -> Self {
        Self {
            next_val: *global_counter,
            regs: initial_regs.clone(),
            flags: FlagOrigin::Unknown,
            effects: Vec::new(),
        }
    }

    fn alloc(&mut self) -> ValueId {
        let v = self.next_val;
        self.next_val += 1;
        v
    }

    /// Emit an effect and return its result [`ValueId`].
    fn emit(
        &mut self,
        opcode: Opcode,
        width: u16,
        operands: [ValueId; 2],
        origin: u32,
    ) -> ValueId {
        self.emit_reg(opcode, width, operands, origin, retent_ir::reg::NONE)
    }

    fn emit_reg(
        &mut self,
        opcode: Opcode,
        width: u16,
        operands: [ValueId; 2],
        origin: u32,
        reg: u8,
    ) -> ValueId {
        let result = self.alloc();
        self.effects.push(Effect {
            opcode,
            width,
            result,
            operands,
            origin,
            reg,
        });
        result
    }

    /// Emit a constant.  The 64-bit value is split across `operands[0..1]`.
    fn emit_const(&mut self, value: u64, width: u16, origin: u32) -> ValueId {
        let lo = value as u32;
        let hi = (value >> 32) as u32;
        self.emit(Opcode::Const, width, [lo, hi], origin)
    }

    // ---- register tracking ------------------------------------------------

    fn read_reg(&mut self, reg: Register) -> ValueId {
        if reg == Register::None {
            return 0;
        }
        let full = reg.full_register();
        if let Some(&v) = self.regs.get(&full) {
            v
        } else {
            // First reference in this block -- treat as block input.
            let v = self.alloc();
            self.regs.insert(full, v);
            v
        }
    }

    fn write_reg(&mut self, reg: Register, val: ValueId) {
        if reg != Register::None {
            self.regs.insert(reg.full_register(), val);
            // Tag the effect that produced this value with the register.
            if let Some(eff) = self.effects.iter_mut().rev().find(|e| e.result == val) {
                eff.reg = iced_reg_to_idx(reg);
            }
        }
    }

    // ---- operand helpers --------------------------------------------------

    /// Read the destination operand (op 0) and return both its current
    /// value and a [`Dest`] token for later writeback.
    fn read_dst(&mut self, ins: &Instruction, width: u16, origin: u32) -> (ValueId, Dest) {
        match ins.op_kind(0) {
            OpKind::Register => {
                let r = ins.op_register(0);
                (self.read_reg(r), Dest::Reg(r))
            }
            OpKind::Memory => {
                let addr = self.compute_mem_addr(ins, origin);
                let val = self.emit(Opcode::Load, width, [addr, 0], origin);
                (val, Dest::Mem(addr))
            }
            _ => {
                let v = self.emit(Opcode::Undefined, width, [0, 0], origin);
                (v, Dest::None)
            }
        }
    }

    fn write_dst(&mut self, dest: Dest, val: ValueId, width: u16, origin: u32) {
        match dest {
            Dest::Reg(r) => self.write_reg(r, val),
            Dest::Mem(addr) => {
                self.emit(Opcode::Store, width, [addr, val], origin);
            }
            Dest::None => {}
        }
    }

    /// Read a source operand (register, memory, or immediate).
    fn read_src(&mut self, ins: &Instruction, idx: u32, width: u16, origin: u32) -> ValueId {
        match ins.op_kind(idx) {
            OpKind::Register => self.read_reg(ins.op_register(idx)),
            OpKind::Memory => {
                let addr = self.compute_mem_addr(ins, origin);
                self.emit(Opcode::Load, width, [addr, 0], origin)
            }
            OpKind::NearBranch16 | OpKind::NearBranch32 | OpKind::NearBranch64 => {
                self.emit_const(ins.near_branch_target(), width, origin)
            }
            _ => {
                let imm = read_imm(ins, idx);
                self.emit_const(imm, width, origin)
            }
        }
    }

    // ---- memory address computation ---------------------------------------

    /// Build an effective-address value: `base + index*scale + disp`.
    fn compute_mem_addr(&mut self, ins: &Instruction, origin: u32) -> ValueId {
        let base = ins.memory_base();
        let index = ins.memory_index();
        let scale = ins.memory_index_scale();
        let disp = ins.memory_displacement64();

        // fs:0x28 — stack canary load. Emit as a special constant.
        if ins.segment_prefix() == Register::FS && disp == 0x28 {
            return self.emit_const(0x28, 64, origin);
        }

        // RIP-relative: iced-x86 stores the absolute target in `disp`.
        if base == Register::RIP {
            return self.emit_const(disp, 64, origin);
        }

        let mut addr: Option<ValueId> = None;

        if base != Register::None {
            addr = Some(self.read_reg(base));
        }

        if index != Register::None {
            let mut idx = self.read_reg(index);
            if scale > 1 {
                let s = self.emit_const(scale as u64, 64, origin);
                idx = self.emit(Opcode::Mul, 64, [idx, s], origin);
            }
            addr = Some(match addr {
                Some(a) => self.emit(Opcode::Add, 64, [a, idx], origin),
                None => idx,
            });
        }

        if disp != 0 {
            let d = self.emit_const(disp, 64, origin);
            addr = Some(match addr {
                Some(a) => self.emit(Opcode::Add, 64, [a, d], origin),
                None => d,
            });
        }

        addr.unwrap_or_else(|| self.emit_const(0, 64, origin))
    }

    // ---- flag / condition helpers -----------------------------------------

    fn update_flags(
        &mut self,
        opcode: Opcode,
        left: ValueId,
        right: ValueId,
        result: ValueId,
    ) {
        self.flags = match opcode {
            // SUB (and CMP, which is SUB without writeback) --
            // flag comparisons relate the original operands.
            Opcode::Sub => FlagOrigin::Cmp { left, right },
            // Everything else -- flags relate the result to zero.
            _ => FlagOrigin::Result { value: result },
        };
    }

    /// Emit a comparison effect for a conditional-jump mnemonic.
    fn emit_condition(&mut self, mnemonic: Mnemonic, origin: u32) -> ValueId {
        let (left, right) = match self.flags {
            FlagOrigin::Cmp { left, right } => (left, right),
            FlagOrigin::Result { value } => {
                let zero = self.emit_const(0, 64, origin);
                (value, zero)
            }
            FlagOrigin::Unknown => {
                return self.emit(Opcode::Opaque, 1, [0, 0], origin);
            }
        };
        let (op, l, r) = jcc_comparison(mnemonic, left, right);
        self.emit(op, 1, [l, r], origin)
    }
}

// ---------------------------------------------------------------------------
// Instruction lifting -- the main dispatch
// ---------------------------------------------------------------------------

fn lift_instruction(ctx: &mut LiftCtx, ins: &Instruction, base: u64) {
    let origin = ins.ip().wrapping_sub(base) as u32;
    let width = op_width(ins);

    use Mnemonic::*;
    match ins.mnemonic() {
        // -- data movement --------------------------------------------------
        Mov => lift_mov(ctx, ins, width, origin),
        Movzx => lift_extend_move(ctx, ins, Opcode::ZeroExtend, width, origin),
        Movsx | Movsxd => lift_extend_move(ctx, ins, Opcode::SignExtend, width, origin),
        Lea => lift_lea(ctx, ins, origin),
        Push => lift_push(ctx, ins, origin),
        Pop => lift_pop(ctx, ins, origin),

        // -- arithmetic / logic ---------------------------------------------
        Add => lift_binop(ctx, ins, Opcode::Add, true, origin),
        Sub => lift_binop(ctx, ins, Opcode::Sub, true, origin),
        And => lift_binop(ctx, ins, Opcode::And, true, origin),
        Or => lift_binop(ctx, ins, Opcode::Or, true, origin),
        Xor => lift_binop(ctx, ins, Opcode::Xor, true, origin),
        Shl | Sal => lift_binop(ctx, ins, Opcode::Shl, true, origin),
        Shr => lift_binop(ctx, ins, Opcode::ShrU, true, origin),
        Sar => lift_binop(ctx, ins, Opcode::ShrS, true, origin),

        // -- comparison (no writeback) --------------------------------------
        Cmp => lift_binop(ctx, ins, Opcode::Sub, false, origin),
        Test => lift_binop(ctx, ins, Opcode::And, false, origin),

        // -- control flow ---------------------------------------------------
        Jmp => lift_jmp(ctx, ins, origin),
        Call => lift_call(ctx, ins, origin),
        Ret => {
            ctx.emit(Opcode::Return, 64, [0, 0], origin);
        }

        // -- conditional jumps ----------------------------------------------
        Je | Jne | Jb | Jae | Jbe | Ja | Jl | Jge | Jle | Jg | Js | Jns
        | Jo | Jno | Jp | Jnp => lift_jcc(ctx, ins, origin),

        // -- SSE/AVX data movement (128-bit) -----------------------------------
        Movaps | Movups | Movdqa | Movdqu | Movapd | Movupd
        | Vmovaps | Vmovups | Vmovdqa | Vmovdqu | Vmovapd | Vmovupd => {
            lift_sse_move(ctx, ins, 128, origin);
        }

        // -- SSE/AVX register zeroing (xorps/xorpd/pxor xmm, xmm) --------
        Xorps | Xorpd | Pxor | Vxorps | Vxorpd | Vpxor => {
            lift_sse_zero_or_xor(ctx, ins, 128, origin);
        }

        // -- SETcc -- set byte from flags ------------------------------------
        Sete | Setne | Setl | Setle | Setg | Setge | Seta | Setae
        | Setb | Setbe | Sets | Setns | Seto | Setno | Setp | Setnp => {
            lift_setcc(ctx, ins, origin);
        }

        // -- nops -----------------------------------------------------------
        Nop | Endbr64 | Endbr32 => { /* intentionally empty */ }

        // -- everything else -> opaque --------------------------------------
        _ => {
            ctx.emit(Opcode::Opaque, width, [0, 0], origin);
        }
    }
}

// ---------------------------------------------------------------------------
// Individual instruction lifters
// ---------------------------------------------------------------------------

/// MOV dst, src -- register/memory/immediate in any combination.
fn lift_mov(ctx: &mut LiftCtx, ins: &Instruction, width: u16, origin: u32) {
    if ins.op_count() < 2 {
        ctx.emit(Opcode::Opaque, width, [0, 0], origin);
        return;
    }
    let src = ctx.read_src(ins, 1, width, origin);
    match ins.op_kind(0) {
        OpKind::Register => ctx.write_reg(ins.op_register(0), src),
        OpKind::Memory => {
            let addr = ctx.compute_mem_addr(ins, origin);
            ctx.emit(Opcode::Store, width, [addr, src], origin);
        }
        _ => {
            ctx.emit(Opcode::Opaque, width, [0, 0], origin);
        }
    }
}

/// MOVZX / MOVSX / MOVSXD -- zero- or sign-extending move.
fn lift_extend_move(
    ctx: &mut LiftCtx,
    ins: &Instruction,
    ext_op: Opcode,
    dst_width: u16,
    origin: u32,
) {
    if ins.op_count() < 2 {
        ctx.emit(Opcode::Opaque, dst_width, [0, 0], origin);
        return;
    }
    let src_width = src_operand_width(ins, 1);
    let src = ctx.read_src(ins, 1, src_width, origin);
    let result = ctx.emit(ext_op, dst_width, [src, 0], origin);
    if ins.op_kind(0) == OpKind::Register {
        ctx.write_reg(ins.op_register(0), result);
    }
}

/// Two-operand ALU: ADD, SUB, AND, OR, XOR, SHL, SHR, SAR, CMP, TEST.
///
/// `writes` is `false` for CMP and TEST (flag-only, no writeback).
fn lift_binop(
    ctx: &mut LiftCtx,
    ins: &Instruction,
    opcode: Opcode,
    writes: bool,
    origin: u32,
) {
    let width = op_width(ins);
    if ins.op_count() < 2 {
        ctx.emit(Opcode::Opaque, width, [0, 0], origin);
        return;
    }

    // Detect self-operations on the same register (before reading operands)
    let same_reg = ins.op_kind(0) == OpKind::Register
        && ins.op_kind(1) == OpKind::Register
        && ins.op_register(0) == ins.op_register(1);

    if same_reg {
        match opcode {
            // XOR reg, reg → zero the register
            Opcode::Xor => {
                let zero = ctx.emit_const(0, width, origin);
                ctx.flags = FlagOrigin::Result { value: zero };
                if writes {
                    ctx.write_reg(ins.op_register(0), zero);
                }
                return;
            }
            // SUB reg, reg → zero (also used by CMP reg, reg)
            Opcode::Sub => {
                let left = ctx.read_reg(ins.op_register(0));
                if writes {
                    let zero = ctx.emit_const(0, width, origin);
                    ctx.flags = FlagOrigin::Cmp { left, right: left };
                    ctx.write_reg(ins.op_register(0), zero);
                } else {
                    // CMP reg, reg — always equal, flags say so
                    ctx.flags = FlagOrigin::Cmp { left, right: left };
                }
                return;
            }
            // AND reg, reg (also TEST reg, reg) → identity, flags on value
            Opcode::And => {
                let val = ctx.read_reg(ins.op_register(0));
                ctx.flags = FlagOrigin::Result { value: val };
                // AND reg, reg = identity, no need to write back
                // TEST reg, reg = no writeback anyway
                return;
            }
            _ => {} // fall through to normal handling
        }
    }

    let (left, dest) = ctx.read_dst(ins, width, origin);
    let right = ctx.read_src(ins, 1, width, origin);
    let result = ctx.emit(opcode, width, [left, right], origin);
    ctx.update_flags(opcode, left, right, result);
    if writes {
        ctx.write_dst(dest, result, width, origin);
    }
}

/// LEA dst, [mem] -- compute address without loading.
fn lift_lea(ctx: &mut LiftCtx, ins: &Instruction, origin: u32) {
    if ins.op_count() < 2 || ins.op_kind(0) != OpKind::Register {
        let w = op_width(ins);
        ctx.emit(Opcode::Opaque, w, [0, 0], origin);
        return;
    }
    let addr = ctx.compute_mem_addr(ins, origin);
    ctx.write_reg(ins.op_register(0), addr);
}

/// PUSH src -- callee-save pushes are suppressed (only RSP is updated).
/// Other pushes emit the full sub+store.
fn lift_push(ctx: &mut LiftCtx, ins: &Instruction, origin: u32) {
    let width = push_pop_width(ins);
    // Suppress callee-save register pushes — they're ABI noise.
    // Only update RSP tracking.
    let rsp = ctx.read_reg(Register::RSP);
    let size = ctx.emit_const(width as u64 / 8, 64, origin);
    let new_rsp = ctx.emit(Opcode::Sub, 64, [rsp, size], origin);
    if ins.op_kind(0) == OpKind::Register && is_callee_save(ins.op_register(0)) {
        // Callee-save push: just track RSP, don't emit store
        ctx.write_reg(Register::RSP, new_rsp);
        return;
    }
    let val = ctx.read_src(ins, 0, width, origin);
    ctx.emit(Opcode::Store, width, [new_rsp, val], origin);
    ctx.write_reg(Register::RSP, new_rsp);
}

/// POP dst -- callee-save pops are suppressed.
fn lift_pop(ctx: &mut LiftCtx, ins: &Instruction, origin: u32) {
    let width = push_pop_width(ins);
    let rsp = ctx.read_reg(Register::RSP);
    let size = ctx.emit_const(width as u64 / 8, 64, origin);
    let new_rsp = ctx.emit(Opcode::Add, 64, [rsp, size], origin);
    ctx.write_reg(Register::RSP, new_rsp);
    if ins.op_kind(0) == OpKind::Register {
        if is_callee_save(ins.op_register(0)) {
            // Callee-save pop: just track RSP, don't emit load
            return;
        }
        let val = ctx.emit(Opcode::Load, width, [rsp, 0], origin);
        ctx.write_reg(ins.op_register(0), val);
    }
}

fn is_callee_save(reg: Register) -> bool {
    let full = reg.full_register();
    matches!(full,
        Register::RBX | Register::RBP | Register::R12 |
        Register::R13 | Register::R14 | Register::R15
    )
}

/// JMP -- unconditional branch (direct or indirect).
fn lift_jmp(ctx: &mut LiftCtx, ins: &Instruction, origin: u32) {
    let target = resolve_branch_target(ctx, ins, origin);
    ctx.emit(Opcode::Branch, 64, [target, 0], origin);
}

/// CALL -- direct or indirect call.
fn lift_call(ctx: &mut LiftCtx, ins: &Instruction, origin: u32) {
    let target = resolve_branch_target(ctx, ins, origin);
    ctx.emit(Opcode::Call, 64, [target, 0], origin);
}

/// Jcc -- conditional jump.  Emits a comparison + CondBranch.
fn lift_jcc(ctx: &mut LiftCtx, ins: &Instruction, origin: u32) {
    let cond = ctx.emit_condition(ins.mnemonic(), origin);
    ctx.emit(Opcode::CondBranch, 1, [cond, 0], origin);
}

/// SETcc -- set byte to 0 or 1 based on flags.
fn lift_setcc(ctx: &mut LiftCtx, ins: &Instruction, origin: u32) {
    let jcc = setcc_to_jcc(ins.mnemonic());
    let cond = ctx.emit_condition(jcc, origin);
    // The condition is a 1-bit boolean; zero-extend to 8 bits for the byte result.
    let result = ctx.emit(Opcode::ZeroExtend, 8, [cond, 0], origin);
    match ins.op_kind(0) {
        OpKind::Register => ctx.write_reg(ins.op_register(0), result),
        OpKind::Memory => {
            let addr = ctx.compute_mem_addr(ins, origin);
            ctx.emit(Opcode::Store, 8, [addr, result], origin);
        }
        _ => {}
    }
}

/// Map a SETcc mnemonic to its corresponding Jcc mnemonic so we can
/// reuse the existing condition-emission logic.
fn setcc_to_jcc(m: Mnemonic) -> Mnemonic {
    use Mnemonic::*;
    match m {
        Sete => Je,
        Setne => Jne,
        Setl => Jl,
        Setle => Jle,
        Setg => Jg,
        Setge => Jge,
        Seta => Ja,
        Setae => Jae,
        Setb => Jb,
        Setbe => Jbe,
        Sets => Js,
        Setns => Jns,
        Seto => Jo,
        Setno => Jno,
        Setp => Jp,
        Setnp => Jnp,
        _ => unreachable!("setcc_to_jcc called with non-SETcc mnemonic"),
    }
}

/// SSE move: memory→register (Load), register→memory (Store), or register→register (copy).
fn lift_sse_move(ctx: &mut LiftCtx, ins: &Instruction, width: u16, origin: u32) {
    if ins.op_count() < 2 {
        ctx.emit(Opcode::Opaque, width, [0, 0], origin);
        return;
    }
    let dst_kind = ins.op_kind(0);
    let src_kind = ins.op_kind(1);

    match (dst_kind, src_kind) {
        // memory → register: Load
        (OpKind::Register, OpKind::Memory) => {
            let addr = ctx.compute_mem_addr(ins, origin);
            let val = ctx.emit(Opcode::Load, width, [addr, 0], origin);
            ctx.write_reg(ins.op_register(0), val);
        }
        // register → memory: Store
        (OpKind::Memory, OpKind::Register) => {
            let src = ctx.read_reg(ins.op_register(1));
            let addr = ctx.compute_mem_addr(ins, origin);
            ctx.emit(Opcode::Store, width, [addr, src], origin);
        }
        // register → register: copy
        (OpKind::Register, OpKind::Register) => {
            let src = ctx.read_reg(ins.op_register(1));
            ctx.write_reg(ins.op_register(0), src);
        }
        _ => {
            ctx.emit(Opcode::Opaque, width, [0, 0], origin);
        }
    }
}

/// SSE xor: `xorps`/`xorpd`/`pxor` — if both source operands are the same
/// register, emit a zero constant (register-zeroing idiom); otherwise emit Xor.
///
/// Handles both 2-operand SSE (`xorps xmm0, xmm0`) and 3-operand AVX
/// (`vxorps xmm0, xmm0, xmm0`) forms.
fn lift_sse_zero_or_xor(ctx: &mut LiftCtx, ins: &Instruction, width: u16, origin: u32) {
    let nops = ins.op_count();
    if nops < 2 {
        ctx.emit(Opcode::Opaque, width, [0, 0], origin);
        return;
    }

    // Detect zeroing idiom: for 2-op SSE, op0==op1; for 3-op AVX, op1==op2.
    let is_zeroing = if nops >= 3 {
        // 3-operand AVX: vxorps dst, src1, src2 — zeroing when src1==src2
        ins.op_kind(1) == OpKind::Register
            && ins.op_kind(2) == OpKind::Register
            && ins.op_register(1) == ins.op_register(2)
    } else {
        // 2-operand SSE: xorps dst, src — zeroing when dst==src
        ins.op_kind(0) == OpKind::Register
            && ins.op_kind(1) == OpKind::Register
            && ins.op_register(0) == ins.op_register(1)
    };

    if is_zeroing {
        let zero = ctx.emit_const(0, width, origin);
        if ins.op_kind(0) == OpKind::Register {
            ctx.write_reg(ins.op_register(0), zero);
        }
    } else if nops >= 3 {
        // 3-operand AVX: vxorps dst, src1, src2
        let left = ctx.read_src(ins, 1, width, origin);
        let right = ctx.read_src(ins, 2, width, origin);
        let result = ctx.emit(Opcode::Xor, width, [left, right], origin);
        if ins.op_kind(0) == OpKind::Register {
            ctx.write_reg(ins.op_register(0), result);
        }
    } else {
        // 2-operand SSE: xorps dst, src
        let (left, dest) = ctx.read_dst(ins, width, origin);
        let right = ctx.read_src(ins, 1, width, origin);
        let result = ctx.emit(Opcode::Xor, width, [left, right], origin);
        ctx.write_dst(dest, result, width, origin);
    }
}

/// Shared helper: resolve the target value for a branch or call.
fn resolve_branch_target(ctx: &mut LiftCtx, ins: &Instruction, origin: u32) -> ValueId {
    match ins.op_kind(0) {
        OpKind::NearBranch16 | OpKind::NearBranch32 | OpKind::NearBranch64 => {
            ctx.emit_const(ins.near_branch_target(), 64, origin)
        }
        OpKind::Register => ctx.read_reg(ins.op_register(0)),
        OpKind::Memory => {
            let addr = ctx.compute_mem_addr(ins, origin);
            ctx.emit(Opcode::Load, 64, [addr, 0], origin)
        }
        _ => ctx.emit(Opcode::Undefined, 64, [0, 0], origin),
    }
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// Map a Jcc mnemonic to an IR comparison opcode and operand order.
fn jcc_comparison(
    mnemonic: Mnemonic,
    left: ValueId,
    right: ValueId,
) -> (Opcode, ValueId, ValueId) {
    use Mnemonic::*;
    match mnemonic {
        Je => (Opcode::CmpEq, left, right),
        Jne => (Opcode::CmpNe, left, right),
        Jb => (Opcode::CmpLtU, left, right),
        Jbe => (Opcode::CmpLeU, left, right),
        Jl => (Opcode::CmpLtS, left, right),
        Jle => (Opcode::CmpLeS, left, right),
        // Inverted: a > b is b < a; a >= b is b <= a.
        Ja => (Opcode::CmpLtU, right, left),
        Jae => (Opcode::CmpLeU, right, left),
        Jg => (Opcode::CmpLtS, right, left),
        Jge => (Opcode::CmpLeS, right, left),
        // Sign / overflow / parity -- not modelled precisely yet.
        _ => (Opcode::Opaque, left, right),
    }
}

/// Extract an immediate value from operand `idx` as a u64.
fn read_imm(ins: &Instruction, idx: u32) -> u64 {
    match ins.op_kind(idx) {
        OpKind::Immediate8 => ins.immediate8() as u64,
        OpKind::Immediate8_2nd => ins.immediate8_2nd() as u64,
        OpKind::Immediate16 => ins.immediate16() as u64,
        OpKind::Immediate32 => ins.immediate32() as u64,
        OpKind::Immediate64 => ins.immediate64(),
        OpKind::Immediate8to16 => ins.immediate8to16() as i64 as u64,
        OpKind::Immediate8to32 => ins.immediate8to32() as i64 as u64,
        OpKind::Immediate8to64 => ins.immediate8to64() as u64,
        OpKind::Immediate32to64 => ins.immediate32to64() as u64,
        _ => 0,
    }
}

/// Determine the natural operation width from the instruction's operands.
fn op_width(ins: &Instruction) -> u16 {
    // Prefer the first register operand's width.
    for i in 0..ins.op_count() {
        if ins.op_kind(i) == OpKind::Register {
            let r = ins.op_register(i);
            if r != Register::None {
                let sz = r.size();
                if sz > 0 {
                    return sz as u16 * 8;
                }
            }
        }
    }
    // Fall back to the memory operand size.
    let msz = ins.memory_size().size();
    if msz > 0 {
        msz as u16 * 8
    } else {
        64
    }
}

/// Width of a specific source operand (may differ from dest for MOVZX etc.).
fn src_operand_width(ins: &Instruction, idx: u32) -> u16 {
    match ins.op_kind(idx) {
        OpKind::Register => {
            let r = ins.op_register(idx);
            if r != Register::None && r.size() > 0 {
                r.size() as u16 * 8
            } else {
                64
            }
        }
        OpKind::Memory => {
            let msz = ins.memory_size().size();
            if msz > 0 {
                msz as u16 * 8
            } else {
                64
            }
        }
        _ => 64,
    }
}

/// Width for PUSH / POP in 64-bit mode.
fn push_pop_width(ins: &Instruction) -> u16 {
    if ins.op_kind(0) == OpKind::Register {
        let sz = ins.op_register(0).size() as u16 * 8;
        // 32-bit push does not exist in long mode; treat as 64.
        if sz == 32 {
            64
        } else {
            sz
        }
    } else {
        64
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_input() {
        let ir = decode_function(&[], 0x1000);
        assert_eq!(ir.entry, 0x1000);
        assert!(ir.blocks.is_empty());
    }

    #[test]
    fn simple_ret() {
        // c3 = ret
        let ir = decode_function(&[0xc3], 0x1000);
        assert_eq!(ir.blocks.len(), 1);
        let b = &ir.blocks[0];
        assert_eq!(b.address, 0x1000);
        assert!(b.successors.is_empty(), "RET has no successors");
        assert!(
            b.effects.iter().any(|e| e.opcode == Opcode::Return),
            "expected a Return effect",
        );
    }

    #[test]
    fn mov_imm_and_ret() {
        // 48 c7 c0 2a 00 00 00 = mov rax, 0x2a
        // c3                   = ret
        let code = [0x48, 0xc7, 0xc0, 0x2a, 0x00, 0x00, 0x00, 0xc3];
        let ir = decode_function(&code, 0x1000);
        assert_eq!(ir.blocks.len(), 1);
        let effects = &ir.blocks[0].effects;
        assert!(effects.iter().any(|e| e.opcode == Opcode::Const));
        assert!(effects.iter().any(|e| e.opcode == Opcode::Return));
    }

    #[test]
    fn conditional_branch_splits_blocks() {
        // 48 85 c0       = test rax, rax
        // 74 01          = je +1   (target = 0x1006)
        // c3             = ret     (at 0x1005)
        // c3             = ret     (at 0x1006, target of je)
        let code = [0x48, 0x85, 0xc0, 0x74, 0x01, 0xc3, 0xc3];
        let ir = decode_function(&code, 0x1000);
        assert!(
            ir.blocks.len() >= 2,
            "expected at least 2 blocks, got {}",
            ir.blocks.len(),
        );
    }

    #[test]
    fn add_sub_lift() {
        // 48 01 d8    = add rax, rbx
        // 48 29 c8    = sub rax, rcx
        // c3          = ret
        let code = [0x48, 0x01, 0xd8, 0x48, 0x29, 0xc8, 0xc3];
        let ir = decode_function(&code, 0x1000);
        assert_eq!(ir.blocks.len(), 1);
        let effects = &ir.blocks[0].effects;
        assert!(effects.iter().any(|e| e.opcode == Opcode::Add));
        assert!(effects.iter().any(|e| e.opcode == Opcode::Sub));
    }

    #[test]
    fn push_pop_lift() {
        // 50       = push rax
        // 58       = pop rax
        // c3       = ret
        let code = [0x50, 0x58, 0xc3];
        let ir = decode_function(&code, 0x1000);
        assert_eq!(ir.blocks.len(), 1);
        let effects = &ir.blocks[0].effects;
        assert!(effects.iter().any(|e| e.opcode == Opcode::Store), "PUSH should emit Store");
        assert!(effects.iter().any(|e| e.opcode == Opcode::Load), "POP should emit Load");
    }

    #[test]
    fn nop_produces_no_effects() {
        // 90    = nop
        // c3    = ret
        let code = [0x90, 0xc3];
        let ir = decode_function(&code, 0x1000);
        assert_eq!(ir.blocks.len(), 1);
        // Entry block has 6 Arg effects (SysV params) + Return.
        // NOP itself emits nothing — verify Return is the last non-Arg effect.
        let non_arg: Vec<_> = ir.blocks[0].effects.iter()
            .filter(|e| e.opcode != Opcode::Arg)
            .collect();
        assert_eq!(non_arg.len(), 1, "NOP should produce no non-Arg effects");
        assert_eq!(non_arg[0].opcode, Opcode::Return);
    }

    #[test]
    fn cmp_jne_produces_comparison() {
        // 48 39 d8    = cmp rax, rbx
        // 75 00       = jne +0 (falls through)
        // c3          = ret
        let code = [0x48, 0x39, 0xd8, 0x75, 0x00, 0xc3];
        let ir = decode_function(&code, 0x1000);
        assert!(ir.blocks.len() >= 1);
        let effects = &ir.blocks[0].effects;
        // CMP emits a Sub, Jcc emits CmpNe + CondBranch.
        assert!(effects.iter().any(|e| e.opcode == Opcode::Sub));
        assert!(effects.iter().any(|e| e.opcode == Opcode::CmpNe));
        assert!(effects.iter().any(|e| e.opcode == Opcode::CondBranch));
    }

    #[test]
    fn call_produces_call_effect() {
        // e8 00 00 00 00 = call +0 (calls next instruction)
        // c3             = ret
        let code = [0xe8, 0x00, 0x00, 0x00, 0x00, 0xc3];
        let ir = decode_function(&code, 0x1000);
        assert!(ir.blocks.len() >= 1);
        assert!(
            ir.blocks[0]
                .effects
                .iter()
                .any(|e| e.opcode == Opcode::Call),
            "expected a Call effect",
        );
    }

    #[test]
    fn sse_movaps_load_store() {
        // 0f 28 07    = movaps xmm0, [rdi]   (load)
        // 0f 29 07    = movaps [rdi], xmm0    (store)
        // c3          = ret
        let code = [0x0f, 0x28, 0x07, 0x0f, 0x29, 0x07, 0xc3];
        let ir = decode_function(&code, 0x1000);
        assert_eq!(ir.blocks.len(), 1);
        let effects = &ir.blocks[0].effects;
        // movaps xmm0, [rdi] should produce a Load with width=128
        assert!(
            effects.iter().any(|e| e.opcode == Opcode::Load && e.width == 128),
            "movaps xmm0, [rdi] should emit Load(128)",
        );
        // movaps [rdi], xmm0 should produce a Store with width=128
        assert!(
            effects.iter().any(|e| e.opcode == Opcode::Store && e.width == 128),
            "movaps [rdi], xmm0 should emit Store(128)",
        );
        // No opaques should remain
        assert!(
            !effects.iter().any(|e| e.opcode == Opcode::Opaque),
            "SSE moves should not produce Opaque effects",
        );
    }

    #[test]
    fn sse_xorps_zeroing() {
        // 0f 57 c0    = xorps xmm0, xmm0 (zeroing)
        // c3          = ret
        let code = [0x0f, 0x57, 0xc0, 0xc3];
        let ir = decode_function(&code, 0x1000);
        assert_eq!(ir.blocks.len(), 1);
        let effects = &ir.blocks[0].effects;
        // xorps xmm0, xmm0 should produce Const(0) with width=128
        assert!(
            effects.iter().any(|e| e.opcode == Opcode::Const && e.width == 128),
            "xorps xmm0, xmm0 should emit Const(0) at 128-bit",
        );
        assert!(
            !effects.iter().any(|e| e.opcode == Opcode::Opaque),
            "xorps zeroing should not produce Opaque",
        );
    }

    #[test]
    fn sse_pxor_zeroing() {
        // 66 0f ef c0  = pxor xmm0, xmm0 (zeroing)
        // c3           = ret
        let code = [0x66, 0x0f, 0xef, 0xc0, 0xc3];
        let ir = decode_function(&code, 0x1000);
        assert_eq!(ir.blocks.len(), 1);
        let effects = &ir.blocks[0].effects;
        assert!(
            effects.iter().any(|e| e.opcode == Opcode::Const && e.width == 128),
            "pxor xmm0, xmm0 should emit Const(0) at 128-bit",
        );
        assert!(
            !effects.iter().any(|e| e.opcode == Opcode::Opaque),
            "pxor zeroing should not produce Opaque",
        );
    }

    #[test]
    fn avx_vmovdqa_load_store() {
        // c5 f9 6f 07  = vmovdqa xmm0, [rdi]  (load)
        // c5 f9 7f 07  = vmovdqa [rdi], xmm0   (store)
        // c3           = ret
        let code = [0xc5, 0xf9, 0x6f, 0x07, 0xc5, 0xf9, 0x7f, 0x07, 0xc3];
        let ir = decode_function(&code, 0x1000);
        assert_eq!(ir.blocks.len(), 1);
        let effects = &ir.blocks[0].effects;
        assert!(
            effects.iter().any(|e| e.opcode == Opcode::Load && e.width == 128),
            "vmovdqa xmm0, [rdi] should emit Load(128)",
        );
        assert!(
            effects.iter().any(|e| e.opcode == Opcode::Store && e.width == 128),
            "vmovdqa [rdi], xmm0 should emit Store(128)",
        );
        assert!(
            !effects.iter().any(|e| e.opcode == Opcode::Opaque),
            "AVX moves should not produce Opaque effects",
        );
    }

    #[test]
    fn avx_vxorps_zeroing() {
        // c5 f8 57 c0  = vxorps xmm0, xmm0, xmm0 (zeroing)
        // c3           = ret
        let code = [0xc5, 0xf8, 0x57, 0xc0, 0xc3];
        let ir = decode_function(&code, 0x1000);
        assert_eq!(ir.blocks.len(), 1);
        let effects = &ir.blocks[0].effects;
        assert!(
            effects.iter().any(|e| e.opcode == Opcode::Const && e.width == 128),
            "vxorps xmm0, xmm0, xmm0 should emit Const(0) at 128-bit",
        );
        assert!(
            !effects.iter().any(|e| e.opcode == Opcode::Opaque),
            "vxorps zeroing should not produce Opaque",
        );
    }

    #[test]
    fn lea_produces_address_arithmetic() {
        // 48 8d 04 d5 00 00 00 00 = lea rax, [rdx*8]
        // c3                      = ret
        let code = [0x48, 0x8d, 0x04, 0xd5, 0x00, 0x00, 0x00, 0x00, 0xc3];
        let ir = decode_function(&code, 0x1000);
        assert_eq!(ir.blocks.len(), 1);
        let effects = &ir.blocks[0].effects;
        // LEA should produce address computation (Mul for the scale).
        assert!(
            effects.iter().any(|e| e.opcode == Opcode::Mul),
            "LEA [rdx*8] should include a Mul for the scale factor",
        );
    }
}
