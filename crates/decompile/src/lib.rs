//! Decompilation pipeline -- type recovery, structuring, call analysis.
//!
//! This crate sits between SSA construction (`retent-ssa`) and C emission
//! (`retent-emit`). It takes the raw SSA output and produces a
//! `DecompiledFunction` ready for the emitter.
//!
//! Pipeline stages:
//! 1. Call analysis: resolve call targets, map arguments via calling convention
//! 2. Type recovery: infer C types via worklist propagation
//! 3. Control flow structuring: convert flat CFG to if/else/while/for
//! 4. Function assembly: build the DecompiledFunction from the above
//!
//! Each stage is independently testable and can be run in isolation.
//! The pipeline orchestrator in this module chains them together.

pub mod calls;
pub mod condense;
pub mod function;
pub mod idioms;
pub mod merge;
pub mod propagate;
pub mod prototype;
pub mod sccp;
pub mod structure;
pub mod structs;
pub mod types;

use std::collections::HashMap;

use retent_ir::{Effect, FunctionIr, Opcode};
use retent_ssa::builder::SsaOutput;
use retent_types::{Address, ValueId, VarId, Variable};

use crate::calls::{CallAnalyzer, CallSite};
use crate::function::*;
use crate::types::{TypeRecovery, TypeRecoveryConfig, TypeRecoveryResult};

// ---------------------------------------------------------------------------
// Pipeline configuration
// ---------------------------------------------------------------------------

/// Configuration for the decompilation pipeline.
#[derive(Debug, Clone)]
pub struct DecompileConfig {
    /// Architecture name (for calling convention selection).
    pub arch: String,
    /// Whether to run type recovery.
    pub run_type_recovery: bool,
    /// Whether to run control flow structuring.
    pub run_structuring: bool,
    /// Type recovery configuration.
    pub type_config: TypeRecoveryConfig,
    /// Function name (from symbols, or generated from address).
    pub function_name: Option<String>,
}

impl Default for DecompileConfig {
    fn default() -> Self {
        Self {
            arch: "x86_64".to_owned(),
            run_type_recovery: true,
            run_structuring: true,
            type_config: TypeRecoveryConfig::default(),
            function_name: None,
        }
    }
}

// ---------------------------------------------------------------------------
// Pipeline context
// ---------------------------------------------------------------------------

/// Context for a single function's decompilation.
struct PipelineCtx<'a> {
    ir: &'a FunctionIr,
    ssa: &'a SsaOutput,
    config: &'a DecompileConfig,
    /// Map from ValueId to the effect that defines it.
    value_defs: HashMap<ValueId, Effect>,
    /// Call analysis results.
    call_sites: Vec<CallSite>,
    /// Type recovery results.
    type_result: Option<TypeRecoveryResult>,
}

// ---------------------------------------------------------------------------
// Main entry point
// ---------------------------------------------------------------------------

/// Decompile a function from IR and SSA output.
///
/// This is the main entry point for the decompile crate. It runs the
/// full pipeline and returns a `DecompiledFunction` ready for emission.
///
/// `symbol_lookup` resolves an address to a function/symbol name.
/// Pass `|_| None` if no symbol table is available.
pub fn decompile(
    ir: &FunctionIr,
    ssa: &SsaOutput,
    config: &DecompileConfig,
    symbol_lookup: &dyn Fn(Address) -> Option<String>,
) -> DecompiledFunction {
    decompile_with_strings(ir, ssa, config, symbol_lookup, &|_| None)
}

pub fn decompile_with_strings(
    ir: &FunctionIr,
    ssa: &SsaOutput,
    config: &DecompileConfig,
    symbol_lookup: &dyn Fn(Address) -> Option<String>,
    string_resolver: &dyn Fn(u64) -> Option<String>,
) -> DecompiledFunction {
    decompile_full(ir, ssa, config, symbol_lookup, string_resolver, None)
}

pub fn decompile_full(
    ir: &FunctionIr,
    ssa: &SsaOutput,
    config: &DecompileConfig,
    symbol_lookup: &dyn Fn(Address) -> Option<String>,
    string_resolver: &dyn Fn(u64) -> Option<String>,
    proto_db: Option<&prototype::PrototypeDb>,
) -> DecompiledFunction {
    let mut ctx = PipelineCtx {
        ir,
        ssa,
        config,
        value_defs: build_value_defs(ir),
        call_sites: Vec::new(),
        type_result: None,
    };

    // Stage 1: Call analysis.
    let convention = calls::default_convention(&config.arch);
    let mut call_analyzer = CallAnalyzer::new(convention);
    ctx.call_sites = call_analyzer.analyze(ir, symbol_lookup);

    // Stage 1b: Apply recovered callee prototypes from batch decompilation.
    // Use prototypes to resolve names. For param count, use the MAXIMUM
    // of the callee's self-reported count and the caller-inferred count.
    // This is caller evidence: if callers consistently pass N args, the
    // callee has at least N params even if its own analysis undercounts.
    if let Some(db) = proto_db {
        for site in &mut ctx.call_sites {
            if let calls::CallTarget::Direct { address, name } = &mut site.target {
                if let Some(proto) = db.get(*address) {
                    if name.is_none() && !proto.name.is_empty() {
                        *name = Some(proto.name.clone());
                    }
                }
            }
        }
    }

    // Stage 2: Type recovery with constraint-based propagation.
    if config.run_type_recovery {
        let mut recovery = TypeRecovery::new(ir, &config.type_config);
        // Feed call analysis results into type recovery so that known
        // signature parameter types propagate to argument values.
        recovery.apply_call_constraints(&ctx.call_sites);
        ctx.type_result = Some(recovery.solve(ir, &config.type_config, symbol_lookup));
    }

    // Stage 3: Build the function.
    let mut result = build_function(&ctx, symbol_lookup);

    // Stage 4: Detect frame allocation from IR (sub rsp, N).
    let frame_info = detect_frame_allocation(ir);

    // Stage 4b: Idiom recognition — reverse compiler transforms
    idioms::simplify(&mut result.inner);

    // Stage 4c-pre: Save copy relationships BEFORE SCCP eliminates them.
    let pre_sccp_copies = structs::collect_copy_edges(&result.inner);

    // Stage 4c: SCCP — sparse conditional constant propagation.
    sccp::propagate(&mut result.inner);

    // Stage 4d/4e: Struct recovery + expression propagation.
    if result.inner.blocks.len() <= 200 {
        structs::recover(&mut result.inner, &ssa.phis, &pre_sccp_copies);
        propagate::propagate(&mut result.inner);
    }

    // Stage 4f: Phi-congruence merging
    merge::eliminate_phis(&mut result.inner, &ssa.phis);

    // Stage 5: Condense — fold temporaries, suppress noise, resolve strings.
    condense::condense_with_strings_and_frame(&mut result.inner, string_resolver, frame_info);

    // Stage 6: Ensure every referenced variable is declared.
    // The condense pass may remove declarations while keeping references.
    // This final pass catches any orphaned references.
    ensure_all_vars_declared(&mut result.inner);

    // Final dead local removal — catches locals added by ensure_all_vars
    // that aren't actually referenced in the body after condense.
    {
        let mut used: std::collections::HashSet<u32> = std::collections::HashSet::new();
        for block in &result.inner.blocks {
            for stmt in &block.stmts {
                collect_all_vars_in_stmt(stmt, &mut used);
            }
            collect_all_vars_in_terminator(&block.terminator, &mut used);
        }
        result.inner.locals.retain(|l| used.contains(&l.id));
    }

    result
}

/// Frame allocation info detected from the IR.
#[derive(Debug, Clone, Copy)]
pub struct FrameInfo {
    pub frame_ptr: u32,
    pub frame_size: u64,
    pub entry_rsp: u32,
}

/// Final cleanup pass — ensure the output is valid C.
/// Runs AFTER condense to fix orphaned references, void variables,
/// duplicate declarations, and undefined labels.
fn ensure_all_vars_declared(func: &mut retent_emit::SsaFunction) {
    use std::collections::HashSet;

    // --- Fix C: Remove void-typed locals (void x; doesn't compile) ---
    func.locals.retain(|l| !matches!(l.ty, retent_emit::CType::Void));

    // --- Fix D: Deduplicate locals by name ---
    {
        let mut seen_names: HashSet<String> = HashSet::new();
        let mut seen_ids: HashSet<u32> = HashSet::new();
        func.locals.retain(|l| {
            if !seen_ids.insert(l.id) {
                return false; // Duplicate ID
            }
            if let Some(ref name) = l.name {
                if !seen_names.insert(name.clone()) {
                    return false; // Duplicate name
                }
            }
            true
        });
    }

    // --- Fix E: Narrow types from usage patterns (bool detection) ---
    // If a variable is only used in boolean context (if condition, comparison result),
    // narrow it from uint64_t to bool. Research: GCC boolify-compares, Mesa phi_to_bool.
    {
        let mut comparison_results: HashSet<u32> = HashSet::new();
        for block in &func.blocks {
            for stmt in &block.stmts {
                if let retent_emit::Statement::Assign { dst, expr } = stmt {
                    if matches!(expr,
                        retent_emit::Expr::BinOp { op: retent_emit::BinOp::CmpEq | retent_emit::BinOp::CmpNe
                            | retent_emit::BinOp::CmpLtU | retent_emit::BinOp::CmpLeU
                            | retent_emit::BinOp::CmpGtU | retent_emit::BinOp::CmpGeU
                            | retent_emit::BinOp::CmpLtS | retent_emit::BinOp::CmpLeS
                            | retent_emit::BinOp::CmpGtS | retent_emit::BinOp::CmpGeS, .. }
                    ) {
                        comparison_results.insert(*dst);
                    }
                }
            }
        }
        for local in &mut func.locals {
            if comparison_results.contains(&local.id) {
                local.ty = retent_emit::CType::Bool;
            }
        }
    }

    // --- Fix A/original: Ensure every referenced var is declared ---
    let declared: HashSet<u32> = func.params.iter()
        .filter_map(|p| p.var_id)
        .chain(func.locals.iter().map(|l| l.id))
        .collect();

    let mut referenced: HashSet<u32> = HashSet::new();
    for block in &func.blocks {
        for stmt in &block.stmts {
            collect_all_vars_in_stmt(stmt, &mut referenced);
        }
        collect_all_vars_in_terminator(&block.terminator, &mut referenced);
    }

    for &vid in &referenced {
        if vid != 0 && !declared.contains(&vid) {
            func.locals.push(retent_emit::Local {
                id: vid,
                name: None,
                ty: retent_emit::CType::U64,
                source: retent_emit::LocalSource::Synthetic,
                initial_value: None,
            });
        }
    }

    // Final dedup pass — catches duplicates created by any earlier stage.
    {
        let mut seen_ids: HashSet<u32> = HashSet::new();
        let mut seen_names: HashSet<String> = HashSet::new();
        func.locals.retain(|l| {
            if !seen_ids.insert(l.id) { return false; }
            if let Some(ref name) = l.name {
                if !seen_names.insert(name.clone()) { return false; }
            }
            true
        });
    }

    // --- Fix B: Remove gotos to undefined labels ---
    let valid_block_ids: HashSet<u32> = func.blocks.iter().map(|b| b.id).collect();
    for block in &mut func.blocks {
        // Remove goto statements to missing blocks
        block.stmts.retain(|stmt| {
            // No Statement::Goto in our model — gotos are in terminators
            true
        });
        // Fix terminators pointing to missing blocks
        match &block.terminator {
            retent_emit::Terminator::Branch(target) => {
                if !valid_block_ids.contains(target) {
                    block.terminator = retent_emit::Terminator::Return;
                }
            }
            retent_emit::Terminator::CondBranch { true_block, false_block, condition } => {
                let t_ok = valid_block_ids.contains(true_block);
                let f_ok = valid_block_ids.contains(false_block);
                if !t_ok && !f_ok {
                    block.terminator = retent_emit::Terminator::Return;
                } else if !t_ok {
                    block.terminator = retent_emit::Terminator::Branch(*false_block);
                } else if !f_ok {
                    block.terminator = retent_emit::Terminator::Branch(*true_block);
                }
            }
            _ => {}
        }
    }

    // --- Fix: Remove 'void' params (void arg in param list doesn't compile) ---
    // If a param has type Void and there are other params, remove it.
    if func.params.len() > 1 {
        func.params.retain(|p| !matches!(p.ty, retent_emit::CType::Void));
    }
}

fn detect_frame_allocation(ir: &FunctionIr) -> Option<FrameInfo> {
    // Strategy 1 (best): detect from epilogue Add(frame_ptr, Const(N)) tagged RSP.
    // This gives us the actual frame pointer used in the function body.
    let entry_rsp = ir.blocks.first().and_then(|b| {
        b.effects.iter().find(|e| e.reg == retent_ir::reg::RSP).map(|e| e.result)
    }).unwrap_or(0);

    for block in ir.blocks.iter().rev() {
        for eff in &block.effects {
            if eff.opcode == Opcode::Add && eff.reg == retent_ir::reg::RSP {
                if let Some(c) = block.effects.iter().find(|e| e.result == eff.operands[1] && e.opcode == Opcode::Const) {
                    let size = c.operands[0] as u64 | ((c.operands[1] as u64) << 32);
                    if size > 8 && eff.operands[0] != entry_rsp {
                        return Some(FrameInfo {
                            frame_ptr: eff.operands[0],
                            frame_size: size,
                            entry_rsp,
                        });
                    }
                }
            }
        }
    }

    // Strategy 2: Find Sub effect tagged with RSP register.
    for block in &ir.blocks {
        for eff in &block.effects {
            if eff.opcode == Opcode::Sub && eff.reg == retent_ir::reg::RSP {
                // eff.result = new rsp, eff.operands[0] = old rsp, eff.operands[1] = const
                if let Some(c) = block.effects.iter().find(|e| e.result == eff.operands[1] && e.opcode == Opcode::Const) {
                    let size = c.operands[0] as u64 | ((c.operands[1] as u64) << 32);
                    if size > 8 {
                        return Some(FrameInfo {
                            frame_ptr: eff.result,
                            frame_size: size,
                            entry_rsp: eff.operands[0],
                        });
                    }
                }
            }
        }
    }

    // Strategy 2: check exit_regs for RSP and trace backward.
    if let Some(block) = ir.blocks.first() {
        if let Some(&(_, rsp_val)) = block.exit_regs.iter().find(|(r, _)| *r == retent_ir::reg::RSP) {
            if let Some(eff) = block.effects.iter().find(|e| e.result == rsp_val && e.opcode == Opcode::Sub) {
                if let Some(c) = block.effects.iter().find(|e| e.result == eff.operands[1] && e.opcode == Opcode::Const) {
                    let size = c.operands[0] as u64 | ((c.operands[1] as u64) << 32);
                    if size > 8 {
                        return Some(FrameInfo {
                            frame_ptr: eff.result,
                            frame_size: size,
                            entry_rsp: eff.operands[0],
                        });
                    }
                }
            }
        }
    }

    // Strategy 3: detect from epilogue pattern.
    // If the last block has Add(X, Const(N)) tagged as RSP, then X = rsp - N.
    // The entry RSP is whichever value is named "rsp" or tagged reg::RSP in entry effects.
    let entry_rsp = ir.blocks.first().and_then(|b| {
        b.effects.iter().find(|e| e.reg == retent_ir::reg::RSP).map(|e| e.result)
    }).or_else(|| {
        // Find the Arg effect that's closest to RSP (index 6 in SysV, but we didn't emit it as Arg)
        // Fall back to checking exit_regs of first block.
        ir.blocks.first().and_then(|b| b.exit_regs.iter().find(|(r, _)| *r == retent_ir::reg::RSP).map(|(_, v)| *v))
    });

    // Scan ALL blocks for Add(X, Const(N)) where result is tagged RSP.
    for block in ir.blocks.iter().rev() {
        for eff in &block.effects {
            if eff.opcode == Opcode::Add && eff.reg == retent_ir::reg::RSP {
                // eff.result = rsp restored, eff.operands[0] = frame_ptr, eff.operands[1] = const
                if let Some(c) = block.effects.iter().find(|e| e.result == eff.operands[1] && e.opcode == Opcode::Const) {
                    let size = c.operands[0] as u64 | ((c.operands[1] as u64) << 32);
                    if size > 8 {
                        return Some(FrameInfo {
                            frame_ptr: eff.operands[0],
                            frame_size: size,
                            entry_rsp: entry_rsp.unwrap_or(0),
                        });
                    }
                }
            }
        }
    }

    None
}

// ---------------------------------------------------------------------------
// Function building
// ---------------------------------------------------------------------------

/// Build the DecompiledFunction from the pipeline results.
fn build_function(
    ctx: &PipelineCtx,
    symbol_lookup: &dyn Fn(Address) -> Option<String>,
) -> DecompiledFunction {
    let name = ctx
        .config
        .function_name
        .clone()
        .or_else(|| symbol_lookup(ctx.ir.entry))
        .unwrap_or_else(|| format!("sub_{:x}", ctx.ir.entry));

    // Check if we have a known signature for this function.
    let known_sig = crate::types::known_signatures().into_iter()
        .find(|s| s.name == name);

    // Build parameters: use known signature if available, otherwise infer.
    let convention = calls::default_convention(&ctx.config.arch);
    let (params, param_meta) = if let Some(ref sig) = known_sig {
        build_params_from_sig(sig, convention, ctx)
    } else {
        let param_count = calls::estimate_param_count(ctx.ir, convention);
        build_params(param_count, convention, ctx)
    };

    // Build local variables from SSA variables (stack slots + registers).
    let (mut locals, mut local_meta) = build_locals(ctx);

    // Build the return type: use known signature if available.
    let return_type = if let Some(ref sig) = known_sig {
        sig.ret.clone()
    } else {
        infer_return_type(ctx)
    };

    // Build basic blocks with high-level statements.
    let blocks = build_blocks(ctx, &return_type);

    // Collect all ValueIds from phi nodes and ensure they're declared as locals.
    let mut declared: std::collections::HashSet<u32> = locals.iter().map(|l| l.id).collect();
    let param_ids: std::collections::HashSet<u32> = params.iter()
        .filter_map(|p| p.var_id)
        .collect();
    for phis in &ctx.ssa.phis {
        for phi in phis {
            for &val in std::iter::once(&phi.result).chain(phi.operands.iter().map(|(_, v)| v)) {
                if val != 0 && !declared.contains(&val) && !param_ids.contains(&val) {
                    declared.insert(val);
                    // Consult type recovery for phi-promoted locals.
                    let ty = if let Some(ref result) = ctx.type_result {
                        result.types.get(&val)
                            .filter(|info| !matches!(info.ty, CType::Unknown(_)))
                            .map(|info| info.ty.clone())
                            .unwrap_or(CType::U64)
                    } else {
                        CType::U64
                    };
                    locals.push(Local {
                        id: val,
                        name: None,
                        ty,
                        source: LocalSource::Synthetic,
                        initial_value: None,
                    });
                    local_meta.push(crate::function::LocalMeta {
                        confidence: crate::function::TypeConfidence::Default,
                        from_phi: true,
                    });
                }
            }
        }
    }

    // Build a map from ValueId → register name for known registers.
    let mut reg_names: std::collections::HashMap<u32, &str> = std::collections::HashMap::new();
    for block in &ctx.ir.blocks {
        for eff in &block.effects {
            let name = match eff.reg {
                retent_ir::reg::RAX => Some("rax"),
                retent_ir::reg::RCX => Some("rcx"),
                retent_ir::reg::RDX => Some("rdx"),
                retent_ir::reg::RBX => Some("rbx"),
                retent_ir::reg::RSP => Some("rsp"),
                retent_ir::reg::RBP => Some("rbp"),
                retent_ir::reg::RSI => Some("rsi"),
                retent_ir::reg::RDI => Some("rdi"),
                _ => None,
            };
            if let Some(n) = name {
                reg_names.insert(eff.result, n);
            }
        }
    }

    // Declare ALL variables used in the body that aren't params or already locals.
    {
        let mut all_vars: std::collections::HashSet<u32> = std::collections::HashSet::new();
        for block in &blocks {
            for stmt in &block.stmts {
                collect_all_vars_in_stmt(stmt, &mut all_vars);
            }
            collect_all_vars_in_terminator(&block.terminator, &mut all_vars);
        }
        for &vid in &all_vars {
            if vid != 0 && !declared.contains(&vid) && !param_ids.contains(&vid) {
                declared.insert(vid);
                let name = reg_names.get(&vid).map(|s| s.to_string());
                // Consult type recovery results for the local's type.
                let ty = if let Some(ref result) = ctx.type_result {
                    result.types.get(&vid)
                        .filter(|info| !matches!(info.ty, CType::Unknown(_)))
                        .map(|info| info.ty.clone())
                        .unwrap_or(CType::U64)
                } else {
                    CType::U64
                };
                locals.push(Local {
                    id: vid,
                    name,
                    ty,
                    source: LocalSource::Synthetic,
                    initial_value: None,
                });
                local_meta.push(crate::function::LocalMeta {
                    confidence: crate::function::TypeConfidence::Default,
                    from_phi: false,
                });
            }
        }
    }

    // Build struct definitions.
    let structs = Vec::new(); // Struct recovery is a later pass.

    // Convert jump tables from IR to switch tables for the emitter.
    let switch_tables: Vec<retent_emit::SwitchTable> = ctx.ir.jump_tables.iter()
        .map(|jt| retent_emit::SwitchTable {
            dispatch_block: jt.dispatch_block,
            targets: jt.targets.clone(),
        })
        .collect();

    let inner = SsaFunction {
        name,
        entry: ctx.ir.entry,
        return_type,
        params,
        locals,
        blocks,
        structs,
        switch_tables,
    };

    DecompiledFunction {
        inner,
        param_meta,
        local_meta,
    }
}

/// Build parameters from the calling convention and argument count.
fn build_params_from_sig(
    sig: &crate::types::KnownSignature,
    convention: &calls::CallingConvention,
    ctx: &PipelineCtx,
) -> (Vec<Param>, Vec<ParamMeta>) {
    let mut params = Vec::new();
    let mut meta = Vec::new();

    for (slot, ty) in sig.params.iter().enumerate() {
        let var_id = find_arg_value(ctx.ir, slot as u32);
        let name = sig.param_names.get(slot)
            .map(|s| s.to_string())
            .unwrap_or_default();
        params.push(Param {
            name,
            ty: ty.clone(),
            var_id,
        });
        meta.push(ParamMeta {
            slot: slot as u32,
            confidence: TypeConfidence::Observed,
        });
    }

    (params, meta)
}

fn build_params(
    param_count: u32,
    convention: &calls::CallingConvention,
    ctx: &PipelineCtx,
) -> (Vec<Param>, Vec<ParamMeta>) {
    let mut params = Vec::new();
    let mut meta = Vec::new();

    for slot in 0..param_count {
        // Map slot to register name.
        let _reg = convention
            .int_arg_regs
            .get(slot as usize)
            .unwrap_or(&"?");

        // Look up the type from type recovery.
        let ty = lookup_arg_type(ctx, slot);

        // The var_id for this parameter: Arg effects encode the slot
        // in operands[0]. Find the matching Arg effect.
        let var_id = find_arg_value(ctx.ir, slot); // Arg(0)=RDI=param0, Arg(5)=R9=param5

        let param = Param {
            name: String::new(), // Auto-named as arg0, arg1, ...
            ty,
            var_id,
        };
        let pmeta = ParamMeta {
            slot,
            confidence: TypeConfidence::Convention,
        };
        params.push(param);
        meta.push(pmeta);
    }

    (params, meta)
}

/// Find the ValueId of an Arg effect with the given argument number.
fn find_arg_value(ir: &FunctionIr, arg_num: u32) -> Option<u32> {
    for block in &ir.blocks {
        for eff in &block.effects {
            if eff.opcode == Opcode::Arg && eff.operands[0] == arg_num {
                return Some(eff.result);
            }
        }
    }
    None
}

/// Look up the inferred type of an argument from type recovery.
fn lookup_arg_type(ctx: &PipelineCtx, slot: u32) -> CType {
    // Find the Arg effect for this slot.
    // Arg(0)=RDI=param0, Arg(1)=RSI=param1, ..., Arg(5)=R9=param5.
    let arg_num = slot;
    if let Some(var_id) = find_arg_value(ctx.ir, arg_num) {
        if let Some(ref result) = ctx.type_result {
            if let Some(info) = result.types.get(&var_id) {
                return info.ty.clone();
            }
        }
    }
    CType::Unknown(64) // Default for 64-bit arguments.
}

/// Build local variables from SSA variables.
fn build_locals(ctx: &PipelineCtx) -> (Vec<Local>, Vec<LocalMeta>) {
    let mut locals = Vec::new();
    let mut meta = Vec::new();

    for (var_id, var) in ctx.ssa.variables.iter().enumerate() {
        match var {
            Variable::StackSlot { offset, width_bytes } => {
                let ty = infer_local_type(ctx, var_id as u32, *width_bytes);
                let local = Local {
                    id: var_id as u32,
                    name: None,
                    ty,
                    source: LocalSource::StackSlot {
                        offset: *offset,
                        width: *width_bytes,
                    },
                    initial_value: None,
                };
                let lmeta = LocalMeta {
                    confidence: TypeConfidence::Default,
                    from_phi: false,
                };
                locals.push(local);
                meta.push(lmeta);
            }
            Variable::Register { root } => {
                // Skip the frame pointer and other ABI registers.
                let ty = CType::Unknown(64);
                let local = Local {
                    id: var_id as u32,
                    name: None,
                    ty,
                    source: LocalSource::Register { root: root.clone() },
                    initial_value: None,
                };
                let lmeta = LocalMeta {
                    confidence: TypeConfidence::Default,
                    from_phi: false,
                };
                locals.push(local);
                meta.push(lmeta);
            }
            Variable::Memory
            | Variable::Flags
            | Variable::Nzcv
            | Variable::SegmentBase { .. }
            | Variable::DirectionFlag => {
                // These are not user-visible locals.
            }
        }
    }

    (locals, meta)
}

/// Infer the type of a local variable from type recovery or width.
fn infer_local_type(ctx: &PipelineCtx, var_id: u32, width_bytes: u16) -> CType {
    // Try type recovery first.
    if let Some(ref result) = ctx.type_result {
        if let Some(info) = result.types.get(&var_id) {
            if !matches!(info.ty, CType::Unknown(_)) {
                return info.ty.clone();
            }
        }
    }
    // Fall back to width-based type.
    CType::from_width(width_bytes * 8)
}

/// Infer the return type from Return effects, exit_regs, and type recovery.
fn infer_return_type(ctx: &PipelineCtx) -> CType {
    let mut has_return_value = false;
    let mut return_value_id = None;

    for block in &ctx.ir.blocks {
        // Check if this block is a return point: either has an explicit
        // Return effect or is an implicit return (no successors).
        let has_explicit_return = block.effects.iter().any(|e| e.opcode == Opcode::Return);
        let is_implicit_return = block.successors.is_empty()
            && !has_explicit_return
            && !block.effects.iter().any(|e| e.opcode == Opcode::Unreachable);
        if !has_explicit_return && !is_implicit_return {
            continue;
        }

        // Strategy 1: Check exit_regs for RAX — the IR records which ValueId
        // is in RAX at block exit.
        if let Some(&(_, rax_val)) = block.exit_regs.iter().find(|(r, _)| *r == retent_ir::reg::RAX) {
            has_return_value = true;
            return_value_id = Some(rax_val);
            continue;
        }

        // Strategy 2: Scan for effects tagged with RAX before the Return.
        if let Some(ret_idx) = block.effects.iter().rposition(|e| e.opcode == Opcode::Return) {
            for i in (0..ret_idx).rev() {
                let eff = &block.effects[i];
                if eff.reg == retent_ir::reg::RAX {
                    has_return_value = true;
                    return_value_id = Some(eff.result);
                    break;
                }
            }
        }

        // Strategy 3: Check Return effect operands (original behaviour).
        for eff in &block.effects {
            if eff.opcode == Opcode::Return && (eff.operands[0] != 0 || eff.width > 0) {
                has_return_value = true;
                return_value_id = Some(eff.operands[0]);
            }
        }

        // Strategy 4: Tail call — if the last non-void call before the
        // return point feeds into the return, the function returns non-void.
        if !has_return_value {
            let scan_end = block.effects.iter().rposition(|e| e.opcode == Opcode::Return)
                .unwrap_or(block.effects.len());
            for i in (0..scan_end).rev() {
                if block.effects[i].opcode == Opcode::Call {
                    // Skip known void/noreturn calls.
                    if !is_void_call(ctx, block.effects[i].result) {
                        has_return_value = true;
                        return_value_id = Some(block.effects[i].result);
                    }
                    break;
                }
                // Skip non-effectful effects between call and return.
                if !matches!(block.effects[i].opcode,
                    Opcode::Const | Opcode::Undefined | Opcode::Opaque
                    | Opcode::Branch)
                {
                    break;
                }
            }
        }
    }

    if !has_return_value {
        return CType::Void;
    }

    // Try type recovery on the return value.
    if let Some(value_id) = return_value_id {
        if let Some(ref result) = ctx.type_result {
            if let Some(info) = result.types.get(&value_id) {
                // Skip Void from type recovery — it means the defining call
                // is void, not that our function is void. Also skip Unknown.
                if !matches!(info.ty, CType::Unknown(_) | CType::Void) {
                    return info.ty.clone();
                }
            }
        }
    }

    // Default: int (most common for functions that return a value).
    CType::I32
}

/// Build basic blocks with high-level statements.
fn build_blocks(ctx: &PipelineCtx, return_type: &CType) -> Vec<SsaBlock> {
    let mut blocks = Vec::new();
    let is_void = matches!(return_type, CType::Void);

    for (block_idx, block) in ctx.ir.blocks.iter().enumerate() {
        let stmts = build_block_statements(ctx, block, block_idx);
        let mut terminator = build_terminator(ctx, block);

        // Fold constant conditions in terminators.
        terminator = fold_terminator(terminator, &stmts);

        // Add return value for Return terminators.
        let mut stmts = stmts;
        if matches!(terminator, Terminator::Return) && !is_void {
            if let Some(ret_val) = find_return_value(ctx, block, &mut stmts) {
                stmts.push(Statement::Return(Some(ret_val)));
            }
        }

        blocks.push(SsaBlock {
            id: block.id,
            stmts,
            terminator,
        });
    }

    blocks
}

/// If a CondBranch's condition is a constant, simplify to an unconditional Branch.
fn fold_terminator(term: Terminator, stmts: &[Statement]) -> Terminator {
    if let Terminator::CondBranch { ref condition, true_block, false_block } = term {
        let resolved = resolve_to_const(condition, stmts);
        match resolved {
            Some(0) => return Terminator::Branch(false_block),
            Some(_) => return Terminator::Branch(true_block),
            None => {}
        }
    }
    term
}

/// If `expr` is a Var whose value was assigned to a Const in the stmts, return the const value.
fn resolve_to_const(expr: &Expr, stmts: &[Statement]) -> Option<u64> {
    match expr {
        Expr::Const(val, _) => Some(*val),
        Expr::Var(id) => {
            // Look for `id = Const(v)` in stmts
            for stmt in stmts.iter().rev() {
                if let Statement::Assign { dst, expr } = stmt {
                    if *dst == *id {
                        if let Expr::Const(val, _) = expr {
                            return Some(*val);
                        }
                        return None;
                    }
                }
            }
            None
        }
        Expr::UnOp { op: UnOp::Not, operand } => {
            resolve_to_const(operand, stmts).map(|v| if v == 0 { 1 } else { 0 })
        }
        _ => None,
    }
}

/// Build statements for a single block.
fn build_block_statements(
    ctx: &PipelineCtx,
    block: &retent_ir::Block,
    _block_idx: usize,
) -> Vec<Statement> {
    let mut stmts = Vec::new();

    // Convert phi nodes to assignments.
    // A phi merges values from predecessors — we pick the first operand's value
    // as a simplified representation. The SSA rename pass already resolved which
    // definition reaches each use, so the phi result just needs a declaration.
    if (block.id as usize) < ctx.ssa.phis.len() {
        for phi in &ctx.ssa.phis[block.id as usize] {
            if let Some(&(_, src_val)) = phi.operands.first() {
                stmts.push(Statement::Assign {
                    dst: phi.result,
                    expr: Expr::Var(src_val),
                });
            }
        }
    }

    for eff in &block.effects {
        match eff.opcode {
            // Skip control flow -- handled by terminators.
            Opcode::Branch | Opcode::CondBranch | Opcode::Return | Opcode::Unreachable => {}

            // Phi nodes are handled above.
            Opcode::Phi => {}

            // Arguments: not emitted as statements (they are parameters).
            Opcode::Arg => {}

            // Constants: only emit if used (dead code elimination should
            // have removed unused constants, but be safe).
            Opcode::Const => {}

            // Calls: emit as function call statements.
            Opcode::Call => {
                let site = ctx
                    .call_sites
                    .iter()
                    .find(|s| s.call_id == eff.result);

                if let Some(site) = site {
                    let (target, args) = calls::call_site_to_expr_resolved(site, &ctx.value_defs);
                    // Suppress result assignment for known void functions.
                    let is_void = match &site.target {
                        calls::CallTarget::Direct { name: Some(name), .. } => {
                            crate::types::known_signatures().iter()
                                .any(|s| s.name == name && s.ret == retent_emit::CType::Void)
                        }
                        _ => false,
                    };
                    let result = if is_void { None } else { site.return_info.as_ref().map(|r| r.value) };
                    stmts.push(Statement::Call {
                        result,
                        target,
                        args,
                    });
                } else {
                    // Fallback: emit raw call.
                    stmts.push(Statement::Call {
                        result: Some(eff.result),
                        target: CallTarget::Address(eff.operands[0] as u64),
                        args: Vec::new(),
                    });
                }
            }

            // Load: emit as an assignment from a memory read.
            Opcode::Load => {
                let addr_expr = value_to_expr(ctx, eff.operands[0]);
                let load_expr = Expr::Load {
                    addr: Box::new(addr_expr),
                    width: eff.width,
                };
                stmts.push(Statement::Assign {
                    dst: eff.result,
                    expr: load_expr,
                });
            }

            // Store: emit as a memory write.
            Opcode::Store => {
                let addr_expr = value_to_expr(ctx, eff.operands[0]);
                let value_expr = value_to_expr(ctx, eff.operands[1]);
                stmts.push(Statement::Store {
                    addr: addr_expr,
                    value: value_expr,
                    width: eff.width,
                });
            }

            // Arithmetic and bitwise: emit as assignments.
            Opcode::Add | Opcode::Sub | Opcode::Mul | Opcode::DivU
            | Opcode::DivS | Opcode::RemU | Opcode::RemS
            | Opcode::And | Opcode::Or | Opcode::Xor
            | Opcode::Shl | Opcode::ShrU | Opcode::ShrS
            | Opcode::Rol | Opcode::Ror => {
                let lhs = value_to_expr(ctx, eff.operands[0]);
                let rhs = value_to_expr(ctx, eff.operands[1]);
                let op = opcode_to_binop(eff.opcode);
                let expr = Expr::BinOp {
                    op,
                    lhs: Box::new(lhs),
                    rhs: Box::new(rhs),
                };
                stmts.push(Statement::Assign {
                    dst: eff.result,
                    expr,
                });
            }

            // Comparisons: emit as assignments.
            Opcode::CmpEq | Opcode::CmpNe | Opcode::CmpLtU
            | Opcode::CmpLtS | Opcode::CmpLeU | Opcode::CmpLeS => {
                let lhs = value_to_expr(ctx, eff.operands[0]);
                let rhs = value_to_expr(ctx, eff.operands[1]);
                let op = opcode_to_binop(eff.opcode);
                let expr = Expr::BinOp {
                    op,
                    lhs: Box::new(lhs),
                    rhs: Box::new(rhs),
                };
                stmts.push(Statement::Assign {
                    dst: eff.result,
                    expr,
                });
            }

            // Extensions: emit as casts.
            Opcode::Extend | Opcode::ZeroExtend | Opcode::SignExtend
            | Opcode::Truncate => {
                let inner = value_to_expr(ctx, eff.operands[0]);
                let ty = CType::from_width(eff.width);
                stmts.push(Statement::Assign {
                    dst: eff.result,
                    expr: Expr::Cast {
                        ty,
                        expr: Box::new(inner),
                    },
                });
            }

            // Undefined and opaque: emit as a comment.
            Opcode::Undefined => {
                stmts.push(Statement::Comment(format!(
                    "v{} = undefined",
                    eff.result
                )));
            }
            Opcode::Opaque => {
                stmts.push(Statement::Comment(format!(
                    "v{} = opaque(v{}, v{})",
                    eff.result, eff.operands[0], eff.operands[1]
                )));
            }
        }
    }

    fold_constants(&mut stmts);
    eliminate_dead_assignments(&mut stmts);
    stmts
}

/// Peephole constant folding on statements.
/// Rewrites patterns like `x ^ x → 0`, `x - x → 0`, `x & x → x`, `x == x → 1`.
fn fold_constants(stmts: &mut Vec<Statement>) {
    for stmt in stmts.iter_mut() {
        if let Statement::Assign { dst, expr } = stmt {
            *expr = fold_expr(expr.clone());
        }
    }
    // Remove useless statements:
    // - phi comments (resolved by SSA or don't add value)
    // - assignments to constants that are never used (dead stores after folding)
    stmts.retain(|stmt| {
        match stmt {
            // Remove phi comments
            Statement::Comment(c) if c.starts_with("phi ") => false,
            // Keep everything else
            _ => true,
        }
    });
}

fn fold_expr(expr: Expr) -> Expr {
    match &expr {
        Expr::BinOp { op, lhs, rhs } if **lhs == **rhs => {
            match op {
                BinOp::Xor | BinOp::Sub => Expr::Const(0, 64),
                BinOp::And | BinOp::Or => *lhs.clone(),
                BinOp::CmpEq | BinOp::CmpLeU | BinOp::CmpLeS => Expr::Const(1, 8),
                BinOp::CmpNe | BinOp::CmpLtU | BinOp::CmpLtS => Expr::Const(0, 8),
                _ => expr,
            }
        }
        Expr::BinOp { op, lhs, rhs } if matches!(**rhs, Expr::Const(0, _)) => {
            match op {
                BinOp::Add | BinOp::Sub | BinOp::Or | BinOp::Xor => *lhs.clone(),
                _ => expr,
            }
        }
        Expr::BinOp { op, lhs, rhs } if matches!(**lhs, Expr::Const(0, _)) => {
            match op {
                BinOp::Add | BinOp::Or | BinOp::Xor => *rhs.clone(),
                _ => expr,
            }
        }
        _ => expr,
    }
}

/// Remove assignments to variables that are never read by any other statement in the block.
fn eliminate_dead_assignments(stmts: &mut Vec<Statement>) {
    use std::collections::HashSet;

    // Collect all VarIds that are READ (appear in expressions).
    let mut used: HashSet<ValueId> = HashSet::new();
    for stmt in stmts.iter() {
        match stmt {
            Statement::Assign { expr, .. } => collect_var_reads(expr, &mut used),
            Statement::Store { addr, value, .. } => {
                collect_var_reads(addr, &mut used);
                collect_var_reads(value, &mut used);
            }
            Statement::Call { args, .. } => {
                for arg in args {
                    collect_var_reads(arg, &mut used);
                }
            }
            Statement::Return(Some(expr)) => collect_var_reads(expr, &mut used),
            _ => {}
        }
    }

    // Remove assignments whose dst is never read AND the expr has no side effects.
    stmts.retain(|stmt| {
        match stmt {
            Statement::Assign { dst, expr } => {
                if used.contains(dst) {
                    return true;
                }
                // Keep if it's a constant assignment to 0 or 1 that might be used
                // by the terminator (we can't see terminators here).
                // Conservative: only remove Const assignments that are clearly dead.
                match expr {
                    Expr::Const(_, _) => false, // Dead constant — safe to remove
                    Expr::Var(_) => false,       // Dead copy — safe to remove
                    _ => true, // Keep anything complex (might have side effects in theory)
                }
            }
            Statement::Comment(_) => true,
            Statement::Nop => false,
            _ => true,
        }
    });
}

fn collect_var_reads(expr: &Expr, used: &mut std::collections::HashSet<ValueId>) {
    match expr {
        Expr::Var(id) => { used.insert(*id); }
        Expr::BinOp { lhs, rhs, .. } => {
            collect_var_reads(lhs, used);
            collect_var_reads(rhs, used);
        }
        Expr::UnOp { operand, .. } => collect_var_reads(operand, used),
        Expr::Load { addr, .. } => collect_var_reads(addr, used),
        Expr::Cast { expr, .. } => collect_var_reads(expr, used),
        Expr::Deref(e) | Expr::AddrOf(e) => collect_var_reads(e, used),
        Expr::Field { base, .. } | Expr::Arrow { base, .. } => collect_var_reads(base, used),
        Expr::Index { base, index } => {
            collect_var_reads(base, used);
            collect_var_reads(index, used);
        }
        Expr::Call { args, .. } => {
            for a in args { collect_var_reads(a, used); }
        }
        Expr::Const(_, _) | Expr::Raw(_) => {}
        Expr::Ternary { cond, then_val, else_val } => {
            collect_var_reads(cond, used);
            collect_var_reads(then_val, used);
            collect_var_reads(else_val, used);
        }
    }
}

fn collect_all_vars_in_stmt(stmt: &Statement, vars: &mut std::collections::HashSet<u32>) {
    match stmt {
        Statement::Assign { dst, expr } => {
            vars.insert(*dst);
            collect_var_reads(expr, vars);
        }
        Statement::Store { addr, value, .. } => {
            collect_var_reads(addr, vars);
            collect_var_reads(value, vars);
        }
        Statement::Call { result, args, target, .. } => {
            if let Some(r) = result { vars.insert(*r); }
            for a in args { collect_var_reads(a, vars); }
            if let CallTarget::Indirect(e) = target { collect_var_reads(e, vars); }
        }
        Statement::Return(Some(e)) => collect_var_reads(e, vars),
        _ => {}
    }
}

fn collect_all_vars_in_terminator(term: &Terminator, vars: &mut std::collections::HashSet<u32>) {
    if let Terminator::CondBranch { condition, .. } = term {
        collect_var_reads(condition, vars);
    }
}

/// Build the terminator for a block.
fn build_terminator(ctx: &PipelineCtx, block: &retent_ir::Block) -> Terminator {
    // Find the last control flow effect.
    for eff in block.effects.iter().rev() {
        match eff.opcode {
            Opcode::Branch => {
                // The target block is in the successors list.
                if let Some(&target) = block.successors.first() {
                    return Terminator::Branch(target);
                }
                // Branch with no successors: this is an epilogue branch (e.g.,
                // `jmp` to callee-saved restoration) or a tail-call return.
                // Treat as Return rather than Unreachable.
                return Terminator::Return;
            }
            Opcode::CondBranch => {
                let condition = value_to_expr(ctx, eff.operands[0]);
                if block.successors.len() >= 2 {
                    return Terminator::CondBranch {
                        condition,
                        true_block: block.successors[0],
                        false_block: block.successors[1],
                    };
                }
                return Terminator::Unreachable;
            }
            Opcode::Return => {
                return Terminator::Return;
            }
            Opcode::Unreachable => {
                return Terminator::Unreachable;
            }
            _ => continue,
        }
    }

    // No terminator found -- if there's a single successor, it's an implicit branch.
    if let Some(&target) = block.successors.first() {
        Terminator::Branch(target)
    } else {
        Terminator::Return
    }
}

/// Find the return value expression for a block that ends with Return.
///
/// Checks exit_regs for RAX, then scans for RAX-tagged effects, then
/// detects tail-call patterns. When a tail call is found, the matching
/// Call statement is removed from `stmts` so the emitter produces
/// `return func(args)` instead of `v = func(args); return v;`.
fn find_return_value(
    ctx: &PipelineCtx,
    block: &retent_ir::Block,
    stmts: &mut Vec<Statement>,
) -> Option<Expr> {
    // Strategy 1: Use exit_regs — the IR records which ValueId is in RAX
    // at block exit.
    if let Some(&(_, rax_val)) = block.exit_regs.iter().find(|(r, _)| *r == retent_ir::reg::RAX) {
        return Some(trace_value_to_expr(ctx, block, rax_val, stmts));
    }

    // Strategy 2: Check the Return effect's operands — the decoder
    // encodes the RAX value in operands[0].
    if let Some(ret_eff) = block.effects.iter().find(|e| e.opcode == Opcode::Return) {
        if ret_eff.operands[0] != 0 {
            return Some(trace_value_to_expr(ctx, block, ret_eff.operands[0], stmts));
        }
    }

    // Strategy 3: Scan for effects tagged with RAX register before Return.
    if let Some(ret_idx) = block.effects.iter().rposition(|e| e.opcode == Opcode::Return) {
        for i in (0..ret_idx).rev() {
            let eff = &block.effects[i];
            if eff.reg == retent_ir::reg::RAX {
                return Some(trace_value_to_expr(ctx, block, eff.result, stmts));
            }
        }
    }

    // Strategy 4: Tail call — if the last call before Return feeds
    // directly into the return, the call result is the return value.
    // Skip calls to known void/noreturn functions.
    {
        let ret_idx = block.effects.iter().rposition(|e| e.opcode == Opcode::Return)
            .unwrap_or(block.effects.len());
        for i in (0..ret_idx).rev() {
            let eff = &block.effects[i];
            if eff.opcode == Opcode::Call {
                if !is_void_call(ctx, eff.result) {
                    return Some(trace_value_to_expr(ctx, block, eff.result, stmts));
                }
                break;
            }
            // Skip non-effectful effects between call and return.
            if !matches!(eff.opcode, Opcode::Const | Opcode::Undefined | Opcode::Opaque) {
                break;
            }
        }
    }

    None
}

/// Trace a ValueId to its defining expression, building a rich Expr tree.
///
/// For constants → Expr::Const.
/// For call results → Expr::Call (and removes the matching Call statement).
/// For arithmetic/comparisons → Expr::BinOp with the full sub-expression.
/// For loads → Expr::Load.
/// For casts → Expr::Cast.
/// Otherwise → Expr::Var (variable reference).
fn trace_value_to_expr(
    ctx: &PipelineCtx,
    block: &retent_ir::Block,
    value_id: ValueId,
    stmts: &mut Vec<Statement>,
) -> Expr {
    // 1. Check local block effects first (most accurate).
    if let Some(eff) = block.effects.iter().find(|e| e.result == value_id) {
        match eff.opcode {
            Opcode::Const => {
                let val = extract_const_u64(eff);
                return Expr::Const(val, eff.width.max(32));
            }
            Opcode::Call => {
                if !is_void_call(ctx, value_id) {
                    return build_return_call_expr(ctx, value_id, stmts);
                }
                // Void call — fall through to Var
                return Expr::Var(value_id);
            }
            Opcode::Add | Opcode::Sub | Opcode::Mul | Opcode::DivU
            | Opcode::DivS | Opcode::RemU | Opcode::RemS
            | Opcode::And | Opcode::Or | Opcode::Xor
            | Opcode::Shl | Opcode::ShrU | Opcode::ShrS => {
                let lhs = value_to_expr(ctx, eff.operands[0]);
                let rhs = value_to_expr(ctx, eff.operands[1]);
                let op = opcode_to_binop(eff.opcode);
                return Expr::BinOp {
                    op,
                    lhs: Box::new(lhs),
                    rhs: Box::new(rhs),
                };
            }
            Opcode::CmpEq | Opcode::CmpNe | Opcode::CmpLtU
            | Opcode::CmpLtS | Opcode::CmpLeU | Opcode::CmpLeS => {
                let lhs = value_to_expr(ctx, eff.operands[0]);
                let rhs = value_to_expr(ctx, eff.operands[1]);
                let op = opcode_to_binop(eff.opcode);
                return Expr::BinOp {
                    op,
                    lhs: Box::new(lhs),
                    rhs: Box::new(rhs),
                };
            }
            Opcode::Load => {
                let addr = value_to_expr(ctx, eff.operands[0]);
                return Expr::Load {
                    addr: Box::new(addr),
                    width: eff.width,
                };
            }
            Opcode::Extend | Opcode::ZeroExtend | Opcode::SignExtend
            | Opcode::Truncate => {
                let inner = value_to_expr(ctx, eff.operands[0]);
                let ty = CType::from_width(eff.width);
                return Expr::Cast {
                    ty,
                    expr: Box::new(inner),
                };
            }
            _ => {
                return Expr::Var(value_id);
            }
        }
    }

    // 2. Check global value_defs (value defined in another block).
    if let Some(eff) = ctx.value_defs.get(&value_id).copied() {
        match eff.opcode {
            Opcode::Const => {
                let val = extract_const_u64(&eff);
                return Expr::Const(val, eff.width.max(32));
            }
            Opcode::Call => {
                if !is_void_call(ctx, value_id) {
                    return build_return_call_expr(ctx, value_id, stmts);
                }
            }
            _ => {}
        }
    }

    Expr::Var(value_id)
}

/// Check if a Call effect targets a known void function.
fn is_void_call(ctx: &PipelineCtx, call_value: ValueId) -> bool {
    if let Some(site) = ctx.call_sites.iter().find(|s| s.call_id == call_value) {
        if let calls::CallTarget::Direct { name: Some(ref name), .. } = site.target {
            return crate::types::known_signatures().iter()
                .any(|s| s.name == *name && s.ret == retent_emit::CType::Void);
        }
    }
    false
}

/// Build an Expr::Call for a return value that comes from a function call.
///
/// Also removes the matching Call statement from `stmts` so the emitter
/// produces `return func(args)` instead of `v = func(args); return v;`.
fn build_return_call_expr(
    ctx: &PipelineCtx,
    call_value: ValueId,
    stmts: &mut Vec<Statement>,
) -> Expr {
    // Find the matching call site by call_id or return_info.value.
    let site = ctx.call_sites.iter().find(|s| {
        s.call_id == call_value
            || s.return_info.as_ref().map_or(false, |r| r.value == call_value)
    });

    if let Some(site) = site {
        let (target, args) = calls::call_site_to_expr_resolved(site, &ctx.value_defs);

        // Remove the matching Call statement to avoid duplicate emission.
        let ret_val = site.return_info.as_ref().map(|r| r.value);
        let call_id = site.call_id;
        stmts.retain(|s| {
            if let Statement::Call { result: Some(r), .. } = s {
                *r != call_value && *r != call_id
                    && ret_val.map_or(true, |rv| *r != rv)
            } else {
                true
            }
        });

        let name = match target {
            CallTarget::Direct(n) => n,
            CallTarget::Address(a) => format!("sub_{:x}", a),
            CallTarget::Indirect(ref e) => {
                return Expr::Call {
                    name: format!("({})", retent_emit::format_expr(e)),
                    args,
                };
            }
        };
        return Expr::Call { name, args };
    }

    Expr::Var(call_value)
}

/// Convert a ValueId to an expression.
fn value_to_expr(ctx: &PipelineCtx, value_id: ValueId) -> Expr {
    // Check if this value was renamed by SSA construction.
    let resolved = ctx.ssa.renamed.get(&value_id).copied().unwrap_or(value_id);

    // Look up the defining effect.
    if let Some(eff) = ctx.value_defs.get(&resolved) {
        if eff.opcode == Opcode::Const {
            let val = extract_const_u64(eff);
            return Expr::Const(val, eff.width);
        }
    }

    Expr::Var(resolved)
}

/// Map an IR opcode to a binary operator.
fn opcode_to_binop(opcode: Opcode) -> BinOp {
    match opcode {
        Opcode::Add => BinOp::Add,
        Opcode::Sub => BinOp::Sub,
        Opcode::Mul => BinOp::Mul,
        Opcode::DivU => BinOp::DivU,
        Opcode::DivS => BinOp::DivS,
        Opcode::RemU => BinOp::RemU,
        Opcode::RemS => BinOp::RemS,
        Opcode::And => BinOp::And,
        Opcode::Or => BinOp::Or,
        Opcode::Xor => BinOp::Xor,
        Opcode::Shl => BinOp::Shl,
        Opcode::ShrU => BinOp::ShrU,
        Opcode::ShrS => BinOp::ShrS,
        Opcode::Rol => BinOp::Or,  // Fallback: rotate not in C.
        Opcode::Ror => BinOp::Or,  // Fallback: rotate not in C.
        Opcode::CmpEq => BinOp::CmpEq,
        Opcode::CmpNe => BinOp::CmpNe,
        Opcode::CmpLtU => BinOp::CmpLtU,
        Opcode::CmpLtS => BinOp::CmpLtS,
        Opcode::CmpLeU => BinOp::CmpLeU,
        Opcode::CmpLeS => BinOp::CmpLeS,
        _ => BinOp::Add, // Should not happen.
    }
}

/// Build a map from ValueId to its defining Effect.
fn build_value_defs(ir: &FunctionIr) -> HashMap<ValueId, Effect> {
    let mut map = HashMap::new();
    for block in &ir.blocks {
        for eff in &block.effects {
            map.insert(eff.result, *eff);
        }
    }
    map
}

/// Extract a u64 from a Const effect.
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
    #[allow(unused_imports)]
    use retent_ssa::StackLayout;

    fn make_simple_ir() -> FunctionIr {
        FunctionIr {
            entry: 0x1000,
            blocks: vec![Block {
                id: 0,
                address: 0x1000,
                effects: vec![
                    Effect {
                        opcode: Opcode::Arg,
                        width: 64,
                        result: 0,
                        operands: [0, 0], // frame pointer
                        origin: 0,
                        ..Default::default()
                    },
                    Effect {
                        opcode: Opcode::Const,
                        width: 32,
                        result: 1,
                        operands: [42, 0],
                        origin: 0,
                        ..Default::default()
                    },
                    Effect {
                        opcode: Opcode::Return,
                        width: 32,
                        result: 2,
                        operands: [1, 0],
                        origin: 0,
                        ..Default::default()
                    },
                ],
                successors: vec![],
                ..Default::default()
            }],
            jump_tables: vec![],
        }
    }

    fn make_simple_ssa() -> SsaOutput {
        use retent_ssa::domtree::DomTree;

        SsaOutput {
            dom_tree: DomTree {
                idom: vec![0],
                rpo: vec![0],
                rpo_index: vec![0],
                children: vec![vec![]],
            },
            predecessors: vec![vec![]],
            successors: vec![vec![]],
            phis: vec![vec![]],
            variables: vec![Variable::Memory],
            renamed: HashMap::new(),
            next_value: 3,
            block_count: 1,
            effect_count: 3,
        }
    }

    #[test]
    fn decompile_simple_function() {
        let ir = make_simple_ir();
        let ssa = make_simple_ssa();
        let config = DecompileConfig::default();

        let result = decompile(&ir, &ssa, &config, &|_| None);
        assert_eq!(result.inner.name, "sub_1000");
        assert_eq!(result.inner.blocks.len(), 1);
    }

    #[test]
    fn decompile_with_name() {
        let ir = make_simple_ir();
        let ssa = make_simple_ssa();
        let config = DecompileConfig {
            function_name: Some("my_func".to_owned()),
            ..Default::default()
        };

        let result = decompile(&ir, &ssa, &config, &|_| None);
        assert_eq!(result.inner.name, "my_func");
    }

    #[test]
    fn decompile_no_type_recovery() {
        let ir = make_simple_ir();
        let ssa = make_simple_ssa();
        let config = DecompileConfig {
            run_type_recovery: false,
            ..Default::default()
        };

        let result = decompile(&ir, &ssa, &config, &|_| None);
        // Should succeed even without type recovery.
        assert!(!result.inner.name.is_empty());
    }

    #[test]
    fn return_type_inference() {
        let ir = make_simple_ir();
        let ssa = make_simple_ssa();
        let config = DecompileConfig {
            run_type_recovery: false,
            ..Default::default()
        };

        let result = decompile(&ir, &ssa, &config, &|_| None);
        // The return effect has width 32 and references a Const,
        // so the return type should be inferred as int32_t or similar.
        // With type recovery off, it falls back to I32.
        match result.inner.return_type {
            CType::I32 | CType::U32 | CType::Unknown(32) => {}
            ref other => panic!("unexpected return type: {:?}", other),
        }
    }
}
