//! Call analysis: identify targets, calling conventions, arguments, returns.
//!
//! For each call site in the IR:
//! - Identify the target (direct call -> address, indirect -> vtable/fptr)
//! - Look up calling convention (SysV AMD64 for Linux x86-64)
//! - Map register arguments to parameters (rdi=arg0, rsi=arg1, etc.)
//! - Identify return value (rax)
//!
//! This pass runs after SSA construction and feeds into type recovery
//! (known function signatures provide type constraints) and the
//! decompiled output (clean `call(arg0, arg1)` instead of raw register
//! shuffling).

use std::collections::HashMap;

use retent_ir::{Effect, FunctionIr, Opcode};
use retent_types::{Address, ValueId};

use crate::function::{CType, Expr};

// ---------------------------------------------------------------------------
// Calling conventions
// ---------------------------------------------------------------------------

/// A calling convention description.
#[derive(Debug, Clone)]
pub struct CallingConvention {
    /// Name of the convention.
    pub name: &'static str,
    /// Integer/pointer argument registers, in order.
    pub int_arg_regs: &'static [&'static str],
    /// Floating-point argument registers, in order.
    pub fp_arg_regs: &'static [&'static str],
    /// Register used for the return value (integer/pointer).
    pub int_return_reg: &'static str,
    /// Register used for the floating-point return value.
    pub fp_return_reg: &'static str,
    /// Caller-saved (volatile) registers — clobbered by calls.
    pub caller_saved: &'static [&'static str],
    /// Callee-saved (non-volatile) registers — preserved across calls.
    pub callee_saved: &'static [&'static str],
    /// Whether the stack is used for excess arguments.
    pub stack_args: bool,
    /// Stack alignment requirement in bytes.
    pub stack_align: u32,
}

/// The System V AMD64 ABI (Linux, macOS, BSD x86-64).
pub static SYSV_AMD64: CallingConvention = CallingConvention {
    name: "sysv_amd64",
    int_arg_regs: &["rdi", "rsi", "rdx", "rcx", "r8", "r9"],
    fp_arg_regs: &["xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7"],
    int_return_reg: "rax",
    fp_return_reg: "xmm0",
    caller_saved: &["rax", "rcx", "rdx", "rsi", "rdi", "r8", "r9", "r10", "r11"],
    callee_saved: &["rbx", "rbp", "r12", "r13", "r14", "r15"],
    stack_args: true,
    stack_align: 16,
};

/// The Microsoft x64 ABI (Windows x86-64).
pub static MS_X64: CallingConvention = CallingConvention {
    name: "ms_x64",
    int_arg_regs: &["rcx", "rdx", "r8", "r9"],
    fp_arg_regs: &["xmm0", "xmm1", "xmm2", "xmm3"],
    int_return_reg: "rax",
    fp_return_reg: "xmm0",
    caller_saved: &["rax", "rcx", "rdx", "r8", "r9", "r10", "r11"],
    callee_saved: &["rbx", "rbp", "rdi", "rsi", "r12", "r13", "r14", "r15"],
    stack_args: true,
    stack_align: 16,
};

/// The ARM64 (AAPCS64) calling convention.
pub static AAPCS64: CallingConvention = CallingConvention {
    name: "aapcs64",
    int_arg_regs: &["x0", "x1", "x2", "x3", "x4", "x5", "x6", "x7"],
    fp_arg_regs: &["v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7"],
    int_return_reg: "x0",
    fp_return_reg: "v0",
    caller_saved: &["x0", "x1", "x2", "x3", "x4", "x5", "x6", "x7",
                     "x8", "x9", "x10", "x11", "x12", "x13", "x14", "x15",
                     "x16", "x17"],
    callee_saved: &["x19", "x20", "x21", "x22", "x23", "x24", "x25",
                     "x26", "x27", "x28", "x29", "x30"],
    stack_args: true,
    stack_align: 16,
};

/// Get the default calling convention for an architecture.
pub fn default_convention(arch: &str) -> &'static CallingConvention {
    match arch {
        "x86_64" | "amd64" => &SYSV_AMD64,
        "x86_64_windows" | "win64" => &MS_X64,
        "aarch64" | "arm64" => &AAPCS64,
        _ => &SYSV_AMD64,  // Default to SysV.
    }
}

// ---------------------------------------------------------------------------
// Call site analysis
// ---------------------------------------------------------------------------

/// A resolved call site with argument and return information.
#[derive(Debug, Clone)]
pub struct CallSite {
    /// The ValueId of the Call effect.
    pub call_id: ValueId,
    /// The block containing this call.
    pub block_id: u32,
    /// The resolved target.
    pub target: CallTarget,
    /// Argument values, in calling convention order.
    pub arguments: Vec<ArgumentInfo>,
    /// Return value information.
    pub return_info: Option<ReturnInfo>,
    /// The calling convention used.
    pub convention: &'static str,
}

/// The target of a function call.
#[derive(Debug, Clone)]
pub enum CallTarget {
    /// Direct call to a known address with an optional symbol name.
    Direct { address: Address, name: Option<String> },
    /// Indirect call through a computed pointer.
    Indirect { pointer: ValueId },
    /// Call target could not be resolved.
    Unknown,
}

/// Information about a single argument at a call site.
#[derive(Debug, Clone)]
pub struct ArgumentInfo {
    /// The SSA value passed as this argument.
    pub value: ValueId,
    /// Which parameter slot (0-indexed).
    pub slot: u32,
    /// The register this argument was passed in (if register-passed).
    pub register: Option<String>,
    /// The inferred type of this argument.
    pub ty: CType,
}

/// Information about the return value of a call.
#[derive(Debug, Clone)]
pub struct ReturnInfo {
    /// The SSA value where the return value is stored.
    pub value: ValueId,
    /// The register the return value is in (e.g., "rax").
    pub register: String,
    /// The inferred type of the return value.
    pub ty: CType,
}

// ---------------------------------------------------------------------------
// Call analyzer
// ---------------------------------------------------------------------------

/// Analyzes all call sites in a function.
pub struct CallAnalyzer {
    /// The calling convention to use.
    convention: &'static CallingConvention,
    /// Discovered call sites.
    call_sites: Vec<CallSite>,
    /// Map from ValueId to the effect that defines it.
    value_defs: HashMap<ValueId, Effect>,
}

impl CallAnalyzer {
    /// Create a new call analyzer with the given calling convention.
    pub fn new(convention: &'static CallingConvention) -> Self {
        Self {
            convention,
            call_sites: Vec::new(),
            value_defs: HashMap::new(),
        }
    }

    /// Analyze all call sites in the IR.
    pub fn analyze(
        &mut self,
        ir: &FunctionIr,
        symbol_lookup: &dyn Fn(Address) -> Option<String>,
    ) -> Vec<CallSite> {
        // Build value definition map.
        self.value_defs.clear();
        for block in &ir.blocks {
            for eff in &block.effects {
                self.value_defs.insert(eff.result, *eff);
            }
        }

        // Find all Call effects.
        self.call_sites.clear();
        for (block_idx, block) in ir.blocks.iter().enumerate() {
            for (eff_idx, eff) in block.effects.iter().enumerate() {
                if eff.opcode != Opcode::Call {
                    continue;
                }

                let target = self.resolve_target(eff, symbol_lookup);
                let arguments = self.resolve_arguments(block, eff_idx);
                let return_info = self.resolve_return(block, eff_idx, eff);

                self.call_sites.push(CallSite {
                    call_id: eff.result,
                    block_id: block_idx as u32,
                    target,
                    arguments,
                    return_info,
                    convention: self.convention.name,
                });
            }
        }

        self.call_sites.clone()
    }

    /// Resolve the target of a call.
    fn resolve_target(
        &self,
        call_eff: &Effect,
        symbol_lookup: &dyn Fn(Address) -> Option<String>,
    ) -> CallTarget {
        let target_value = call_eff.operands[0];

        // Try to resolve the target as a constant address (direct call).
        if let Some(def) = self.value_defs.get(&target_value) {
            if def.opcode == Opcode::Const {
                let addr = extract_const_u64(def);
                let name = symbol_lookup(addr);
                return CallTarget::Direct { address: addr, name };
            }

            // Indirect call through GOT: Load(Const(got_addr)) → call
            // Pattern: v = *(got_addr); call v → resolve got_addr to import name
            if def.opcode == Opcode::Load {
                if let Some(addr_def) = self.value_defs.get(&def.operands[0]) {
                    if addr_def.opcode == Opcode::Const {
                        let got_addr = extract_const_u64(addr_def);
                        if let Some(name) = symbol_lookup(got_addr) {
                            return CallTarget::Direct { address: got_addr, name: Some(name) };
                        }
                    }
                }
            }
        }

        // Otherwise it's an indirect call.
        CallTarget::Indirect { pointer: target_value }
    }

    /// Resolve the arguments of a call by looking at the register setup
    /// instructions preceding the call.
    ///
    /// In the current IR, arguments to a call are set up by writing to
    /// argument registers before the call instruction. We trace backward
    /// from the call to find the values placed in each argument register.
    ///
    /// For V1, we use a simplified approach: the call effect's operands
    /// encode the target (operand 0) and an argument count hint (operand 1).
    /// The actual argument values come from Arg effects that precede the call.
    fn resolve_arguments(
        &self,
        block: &retent_ir::Block,
        call_eff_idx: usize,
    ) -> Vec<ArgumentInfo> {
        let mut args = Vec::new();

        // Use Effect.reg to map each pre-call write to its argument register.
        // SysV AMD64: RDI=arg0, RSI=arg1, RDX=arg2, RCX=arg3, R8=arg4, R9=arg5
        let reg_to_slot: std::collections::HashMap<u8, u32> = [
            (retent_ir::reg::RDI, 0), (retent_ir::reg::RSI, 1),
            (retent_ir::reg::RDX, 2), (retent_ir::reg::RCX, 3),
            (retent_ir::reg::R8, 4), (retent_ir::reg::R9, 5),
        ].into_iter().collect();

        let mut arg_candidates: Vec<(ValueId, u32)> = Vec::new();
        let mut seen_slots: std::collections::HashSet<u32> = std::collections::HashSet::new();

        // Strategy 1: Use register tags for precise ordering.
        for eff in block.effects[..call_eff_idx].iter().rev() {
            if eff.opcode == Opcode::Call || eff.opcode == Opcode::Branch { break; }
            if let Some(&slot) = reg_to_slot.get(&eff.reg) {
                if !seen_slots.contains(&slot) {
                    seen_slots.insert(slot);
                    arg_candidates.push((eff.result, slot));
                }
            }
        }

        // Strategy 2: If no register-tagged args found, fall back to positional scan.
        if arg_candidates.is_empty() {
            let max_args = self.convention.int_arg_regs.len() as u32;
            for eff in block.effects[..call_eff_idx].iter().rev() {
                match eff.opcode {
                    Opcode::Branch | Opcode::CondBranch | Opcode::Return | Opcode::Call => break,
                    Opcode::Const | Opcode::Arg | Opcode::Load | Opcode::Add
                    | Opcode::Sub | Opcode::And | Opcode::Or | Opcode::Xor
                    | Opcode::Extend | Opcode::ZeroExtend | Opcode::SignExtend => {
                        if (arg_candidates.len() as u32) < max_args {
                            arg_candidates.push((eff.result, arg_candidates.len() as u32));
                        }
                    }
                    _ => {}
                }
            }
            arg_candidates.reverse();
        }

        // Sort by slot to get correct argument order.
        arg_candidates.sort_by_key(|(_, slot)| *slot);

        for (value, slot) in arg_candidates {
            let reg = self
                .convention
                .int_arg_regs
                .get(slot as usize)
                .map(|s| s.to_string());
            args.push(ArgumentInfo {
                value,
                slot,
                register: reg,
                ty: CType::Unknown(64), // Will be refined by type recovery.
            });
        }

        args
    }

    /// Resolve the return value of a call.
    fn resolve_return(
        &self,
        block: &retent_ir::Block,
        call_eff_idx: usize,
        call_eff: &Effect,
    ) -> Option<ReturnInfo> {
        // The call effect itself has a result ValueId that represents
        // the return value (if any). Check if anything uses it.
        let call_result = call_eff.result;

        // Scan forward from the call to see if the result is used.
        let mut is_used = false;
        for eff in &block.effects[call_eff_idx + 1..] {
            if eff.operands.contains(&call_result) {
                is_used = true;
                break;
            }
        }

        if is_used || call_eff.width > 0 {
            Some(ReturnInfo {
                value: call_result,
                register: self.convention.int_return_reg.to_owned(),
                ty: CType::Unknown(call_eff.width.max(64)),
            })
        } else {
            None
        }
    }

    /// Get the analyzed call sites.
    pub fn call_sites(&self) -> &[CallSite] {
        &self.call_sites
    }
}

// ---------------------------------------------------------------------------
// Call site to expression conversion
// ---------------------------------------------------------------------------

/// Convert a call site into an expression for the decompiled output.
pub fn call_site_to_expr(site: &CallSite) -> (crate::function::CallTarget, Vec<Expr>) {
    let target = match &site.target {
        CallTarget::Direct { address, name } => {
            if let Some(name) = name {
                crate::function::CallTarget::Direct(name.clone())
            } else {
                crate::function::CallTarget::Address(*address)
            }
        }
        CallTarget::Indirect { pointer } => {
            crate::function::CallTarget::Indirect(Expr::Var(*pointer))
        }
        CallTarget::Unknown => {
            crate::function::CallTarget::Address(0)
        }
    };

    let args: Vec<Expr> = site
        .arguments
        .iter()
        .map(|arg| Expr::Var(arg.value))
        .collect();

    (target, args)
}

/// Like call_site_to_expr but resolves constant arguments to their values.
/// This allows string resolution to work on call arguments.
pub fn call_site_to_expr_resolved(
    site: &CallSite,
    value_defs: &HashMap<ValueId, Effect>,
) -> (crate::function::CallTarget, Vec<Expr>) {
    let target = match &site.target {
        CallTarget::Direct { address, name } => {
            if let Some(name) = name {
                crate::function::CallTarget::Direct(name.clone())
            } else {
                crate::function::CallTarget::Address(*address)
            }
        }
        CallTarget::Indirect { pointer } => {
            crate::function::CallTarget::Indirect(Expr::Var(*pointer))
        }
        CallTarget::Unknown => {
            crate::function::CallTarget::Address(0)
        }
    };

    // Limit arg count if we know the function signature
    let known_arg_count = match &site.target {
        CallTarget::Direct { name: Some(name), .. } => {
            crate::types::known_signatures().iter()
                .find(|s| s.name == name)
                .map(|s| s.params.len())
        }
        _ => None,
    };
    let max_args = known_arg_count.unwrap_or(site.arguments.len());

    let args: Vec<Expr> = site
        .arguments
        .iter()
        .take(max_args)
        .map(|arg| {
            if let Some(addr) = resolve_to_const(arg.value, value_defs) {
                if addr > 0x1000 {
                    Expr::Const(addr, 64)
                } else {
                    Expr::Var(arg.value)
                }
            } else {
                Expr::Var(arg.value)
            }
        })
        .collect();

    // Pad with placeholder args if known signature requires more than we found.
    let mut args = args;
    if let Some(expected) = known_arg_count {
        while args.len() < expected {
            args.push(Expr::Const(0, 64));
        }
    }

    (target, args)
}

/// Resolve a ValueId to a constant if its definition is a Const effect.
/// Used for string literal resolution.
pub fn resolve_to_const(value: ValueId, value_defs: &HashMap<ValueId, Effect>) -> Option<u64> {
    let def = value_defs.get(&value)?;
    if def.opcode == Opcode::Const {
        Some(extract_const_u64(def))
    } else {
        None
    }
}

// ---------------------------------------------------------------------------
// Argument count heuristic
// ---------------------------------------------------------------------------

/// Estimate the number of arguments a function takes by analyzing
/// which argument register values are actually read (used as operands)
/// in the function body.
///
/// The decoder emits Arg effects for ALL parameter registers in the
/// entry block.  An Arg whose result ValueId never appears as an
/// operand of another effect is not a real parameter — the register
/// was overwritten before use.
///
/// Returns the highest used Arg index + 1 (contiguous from 0).
/// For noreturn wrappers (functions that only call noreturn targets),
/// returns 0 — the apparent "params" are callee-save pushes.
pub fn estimate_param_count(
    ir: &FunctionIr,
    convention: &CallingConvention,
) -> u32 {
    if ir.blocks.is_empty() {
        return 0;
    }

    let entry = &ir.blocks[0];
    let max_possible = convention.int_arg_regs.len() as u32;

    // 1. Collect Arg effects: (arg_index, result_value_id).
    let mut arg_values: Vec<(u32, ValueId)> = Vec::new();
    for eff in &entry.effects {
        if eff.opcode == Opcode::Arg {
            let arg_num = eff.operands[0];
            // Arg(0)=RDI .. Arg(5)=R9 are real params.
            if arg_num < max_possible {
                arg_values.push((arg_num, eff.result));
            }
        }
    }

    if arg_values.is_empty() {
        return 0;
    }

    // 2. Build a fast lookup from ValueId → arg index.
    let arg_id_to_index: std::collections::HashMap<ValueId, u32> =
        arg_values.iter().map(|&(idx, vid)| (vid, idx)).collect();

    // 3. Scan for operands that reference Arg values.
    //
    //    IMPORTANT: not every opcode encodes ValueIds in its operands.
    //    Const encodes a 64-bit literal as [low32, high32]; Arg encodes
    //    the register slot index; Branch encodes a target.  Only opcodes
    //    that reference other SSA values should be checked.
    //
    //    CROSS-BLOCK CAVEAT: the decoder initialises every block from
    //    entry_regs, so a non-entry block can appear to reference an
    //    Arg value even when a predecessor overwrote that register.
    //    We handle this by: (a) always trusting entry-block references,
    //    and (b) for non-entry blocks, only counting references to Arg
    //    values whose register was NOT overwritten in the entry block
    //    (i.e. the Arg value still appears in the entry block's exit_regs).
    let mut used: [bool; 8] = [false; 8]; // max 8 int arg regs

    // Determine which Arg values survive the entry block (register not overwritten).
    let live_after_entry: std::collections::HashSet<ValueId> = entry.exit_regs.iter()
        .filter_map(|&(_reg, vid)| {
            if arg_id_to_index.contains_key(&vid) { Some(vid) } else { None }
        })
        .collect();

    for (block_idx, block) in ir.blocks.iter().enumerate() {
        let is_entry = block_idx == 0;
        for eff in &block.effects {
            let n_value_ops = value_operand_count(eff.opcode);
            for i in 0..n_value_ops {
                let op = eff.operands[i];
                if op == 0 { continue; } // ValueId 0 is never assigned
                if let Some(&idx) = arg_id_to_index.get(&op) {
                    // In non-entry blocks, only count if the Arg value is
                    // still live (register wasn't overwritten in entry block).
                    if !is_entry && !live_after_entry.contains(&op) {
                        continue;
                    }
                    if (idx as usize) < used.len() {
                        used[idx as usize] = true;
                    }
                }
            }
        }
    }

    // 4. Noreturn-wrapper heuristic: if every call in the function targets
    //    a known noreturn function and the function ends with Unreachable or
    //    has no normal return paths, the "used" args are really the callee's
    //    args, not ours.
    if is_noreturn_wrapper(ir) {
        return 0;
    }

    // 5. The highest used Arg index + 1 gives the param count.
    //    (Contiguous: if Arg 0 and Arg 2 are used, count is 3.)
    let mut max_slot = 0u32;
    for (idx, _vid) in &arg_values {
        if used[*idx as usize] {
            max_slot = max_slot.max(*idx + 1);
        }
    }

    max_slot
}

/// Check if a function is a noreturn wrapper — it only calls known noreturn
/// functions and never returns normally.
fn is_noreturn_wrapper(ir: &FunctionIr) -> bool {
    const NORETURN_TARGETS: &[&str] = &[
        "__assert_fail", "abort", "exit", "_exit", "_Exit",
        "__stack_chk_fail", "__fortify_fail", "__chk_fail",
        "err", "errx", "__assert_perror_fail", "__assert",
        "longjmp", "siglongjmp", "__longjmp_chk",
    ];

    let mut has_call = false;
    let mut has_normal_return = false;

    // Build a value → effect map for resolving call targets.
    let mut val_map: std::collections::HashMap<ValueId, &Effect> =
        std::collections::HashMap::new();
    for block in &ir.blocks {
        for eff in &block.effects {
            val_map.insert(eff.result, eff);
        }
    }

    for block in &ir.blocks {
        for eff in &block.effects {
            if eff.opcode == Opcode::Return {
                has_normal_return = true;
            }
            if eff.opcode == Opcode::Call {
                has_call = true;
                // Resolve target — check if it's a known noreturn function.
                // Target is operands[0]; if it's a Const, that's a direct call address.
                // We can't resolve names here (no symbol lookup), so check if
                // the block ends with Unreachable after the call — the decoder
                // already marked it.
            }
        }
    }

    if !has_call {
        return false;
    }

    // A noreturn wrapper: has calls, no normal Return, and every block either
    // ends with Unreachable or branches to a block that does.
    if has_normal_return {
        return false;
    }

    // Check that every terminal block ends with Unreachable (not an implicit return).
    for block in &ir.blocks {
        if block.successors.is_empty() {
            let has_unreachable = block.effects.iter().any(|e| e.opcode == Opcode::Unreachable);
            let has_call = block.effects.iter().any(|e| e.opcode == Opcode::Call);
            // A block with no successors and no unreachable/call is an implicit return.
            if !has_unreachable && !has_call {
                return false;
            }
        }
    }

    true
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// How many of the two operand slots are SSA ValueId references for a given
/// opcode.  Opcodes that encode raw data (Const, Arg) or block targets
/// (Branch) return 0; unary ops return 1; binary ops return 2.
fn value_operand_count(opcode: Opcode) -> usize {
    match opcode {
        // Both operands are raw data, not ValueIds.
        Opcode::Const | Opcode::Arg | Opcode::Branch
        | Opcode::Unreachable | Opcode::Undefined => 0,

        // Only operand[0] is a ValueId.
        Opcode::Load | Opcode::CondBranch | Opcode::Call
        | Opcode::Return
        | Opcode::Extend | Opcode::Truncate
        | Opcode::ZeroExtend | Opcode::SignExtend => 1,

        // Both operands are ValueIds (arithmetic, compare, store, etc.).
        _ => 2,
    }
}

/// Extract a u64 value from a Const effect.
fn extract_const_u64(eff: &Effect) -> u64 {
    let low = eff.operands[0] as u64;
    let high = eff.operands[1] as u64;
    high << 32 | low
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use retent_ir::{Block, Effect, FunctionIr, Opcode};

    fn make_const(id: u32, value: i64) -> Effect {
        Effect {
            reg: retent_ir::reg::NONE,
            opcode: Opcode::Const,
            width: 64,
            result: id,
            operands: [value as u32, (value >> 32) as u32],
            origin: 0,
            ..Default::default()
        }
    }

    fn make_call(id: u32, target: u32) -> Effect {
        Effect {
            reg: retent_ir::reg::NONE,
            opcode: Opcode::Call,
            width: 64,
            result: id,
            operands: [target, 0],
            origin: 0,
            ..Default::default()
        }
    }

    fn make_arg(id: u32, which: u32) -> Effect {
        Effect {
            reg: retent_ir::reg::NONE,
            opcode: Opcode::Arg,
            width: 64,
            result: id,
            operands: [which, 0],
            origin: 0,
            ..Default::default()
        }
    }

    fn make_return(id: u32) -> Effect {
        Effect {
            reg: retent_ir::reg::NONE,
            opcode: Opcode::Return,
            width: 0,
            result: id,
            operands: [0, 0],
            origin: 0,
            ..Default::default()
        }
    }

    #[test]
    fn direct_call_resolution() {
        let ir = FunctionIr {
            entry: 0x1000,
            blocks: vec![Block {
                id: 0,
                address: 0x1000,
                effects: vec![
                    make_const(0, 0x401000),  // target address
                    make_call(1, 0),           // call [target]
                    make_return(2),
                ],
                successors: vec![],
                ..Default::default()
            }],
            jump_tables: vec![],
        };

        let mut analyzer = CallAnalyzer::new(&SYSV_AMD64);
        let sites = analyzer.analyze(&ir, &|addr| {
            if addr == 0x401000 {
                Some("printf".to_owned())
            } else {
                None
            }
        });

        assert_eq!(sites.len(), 1);
        match &sites[0].target {
            CallTarget::Direct { address, name } => {
                assert_eq!(*address, 0x401000);
                assert_eq!(name.as_deref(), Some("printf"));
            }
            _ => panic!("expected direct call"),
        }
    }

    #[test]
    fn indirect_call() {
        let ir = FunctionIr {
            entry: 0x1000,
            blocks: vec![Block {
                id: 0,
                address: 0x1000,
                effects: vec![
                    make_arg(0, 1),    // function pointer in first arg
                    make_call(1, 0),   // call [arg]
                    make_return(2),
                ],
                successors: vec![],
                ..Default::default()
            }],
            jump_tables: vec![],
        };

        let mut analyzer = CallAnalyzer::new(&SYSV_AMD64);
        let sites = analyzer.analyze(&ir, &|_| None);

        assert_eq!(sites.len(), 1);
        match &sites[0].target {
            CallTarget::Indirect { pointer } => {
                assert_eq!(*pointer, 0);
            }
            _ => panic!("expected indirect call"),
        }
    }

    #[test]
    fn param_count_estimation() {
        // Realistic IR: entry has all 6 Arg effects (like the real decoder),
        // but only Arg(0) and Arg(1) are actually used by the function body.
        // Arg(0)=RDI (v1), Arg(1)=RSI (v2), Arg(2..5) unused.
        let ir = FunctionIr {
            entry: 0x1000,
            blocks: vec![Block {
                id: 0,
                address: 0x1000,
                effects: vec![
                    make_arg(1, 0),   // Arg(0) = RDI → v1
                    make_arg(2, 1),   // Arg(1) = RSI → v2
                    make_arg(3, 2),   // Arg(2) = RDX → v3 (unused)
                    make_arg(4, 3),   // Arg(3) = RCX → v4 (unused)
                    make_arg(5, 4),   // Arg(4) = R8  → v5 (unused)
                    make_arg(6, 5),   // Arg(5) = R9  → v6 (unused)
                    // Load from *(arg0 + offset): uses Arg(0) value v1
                    Effect {
                        reg: retent_ir::reg::NONE,
                        opcode: Opcode::Load,
                        width: 64,
                        result: 10,
                        operands: [1, 0], // operand 0 = v1 (Arg 0)
                        origin: 0,
                        ..Default::default()
                    },
                    // Load from *(arg1 + offset): uses Arg(1) value v2
                    Effect {
                        reg: retent_ir::reg::NONE,
                        opcode: Opcode::Load,
                        width: 64,
                        result: 11,
                        operands: [2, 0], // operand 0 = v2 (Arg 1)
                        origin: 0,
                        ..Default::default()
                    },
                    make_return(20),
                ],
                successors: vec![],
                ..Default::default()
            }],
            jump_tables: vec![],
        };

        let count = estimate_param_count(&ir, &SYSV_AMD64);
        assert_eq!(count, 2); // Only Arg(0) and Arg(1) are used → 2 params
    }

    #[test]
    fn param_count_no_args_used() {
        // Noreturn wrapper: all 6 Arg effects present but none used.
        let ir = FunctionIr {
            entry: 0x1000,
            blocks: vec![Block {
                id: 0,
                address: 0x1000,
                effects: vec![
                    make_arg(1, 0),
                    make_arg(2, 1),
                    make_arg(3, 2),
                    make_arg(4, 3),
                    make_arg(5, 4),
                    make_arg(6, 5),
                    // Set up new values (overwrite regs), don't use any Arg values
                    make_const(10, 0x1234),
                    make_const(11, 42),
                    make_return(20),
                ],
                successors: vec![],
                ..Default::default()
            }],
            jump_tables: vec![],
        };

        let count = estimate_param_count(&ir, &SYSV_AMD64);
        assert_eq!(count, 0); // No Arg values used → 0 params
    }

    #[test]
    fn sysv_convention() {
        assert_eq!(SYSV_AMD64.int_arg_regs.len(), 6);
        assert_eq!(SYSV_AMD64.int_arg_regs[0], "rdi");
        assert_eq!(SYSV_AMD64.int_return_reg, "rax");
    }

    #[test]
    fn ms_x64_convention() {
        assert_eq!(MS_X64.int_arg_regs.len(), 4);
        assert_eq!(MS_X64.int_arg_regs[0], "rcx");
    }

    #[test]
    fn aapcs64_convention() {
        assert_eq!(AAPCS64.int_arg_regs.len(), 8);
        assert_eq!(AAPCS64.int_arg_regs[0], "x0");
    }

    #[test]
    fn call_to_expr_direct() {
        let site = CallSite {
            call_id: 1,
            block_id: 0,
            target: CallTarget::Direct {
                address: 0x401000,
                name: Some("printf".to_owned()),
            },
            arguments: vec![ArgumentInfo {
                value: 10,
                slot: 0,
                register: Some("rdi".to_owned()),
                ty: CType::Ptr(Box::new(CType::Char)),
            }],
            return_info: Some(ReturnInfo {
                value: 1,
                register: "rax".to_owned(),
                ty: CType::I32,
            }),
            convention: "sysv_amd64",
        };

        let (target, args) = call_site_to_expr(&site);
        match target {
            crate::function::CallTarget::Direct(name) => assert_eq!(name, "printf"),
            _ => panic!("expected Direct"),
        }
        assert_eq!(args.len(), 1);
    }
}
