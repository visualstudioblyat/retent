//! Output condensation — fold single-use temporaries and suppress noise.
//!
//! Runs after statement lowering, before emission. Reduces the output
//! from raw SSA verbosity to something a human can read.

use std::collections::{HashMap, HashSet};
use retent_emit::{Expr, Statement, SsaFunction, CallTarget, BinOp, LocalSource};
use retent_types::VarId;

/// Run all condensation passes on a decompiled function.
pub fn condense(func: &mut SsaFunction) {
    condense_with_strings(func, &|_| None);
}

/// Run condensation with optional string resolution.
pub fn condense_with_strings(func: &mut SsaFunction, resolve_string: &dyn Fn(u64) -> Option<String>) {
    condense_with_strings_and_frame(func, resolve_string, None);
}

pub fn condense_with_strings_and_frame(
    func: &mut SsaFunction,
    resolve_string: &dyn Fn(u64) -> Option<String>,
    frame_info: Option<crate::FrameInfo>,
) {
    if let Some(fi) = frame_info {
        resolve_frame_with_info(func, fi);
    } else {
        resolve_frame_offsets(func);
    }
    fold_single_use(func);
    resolve_string_constants(func, resolve_string);
    detect_varargs(func);
    suppress_canary(func);
    suppress_prologue_epilogue(func);
    eliminate_dead_stmts(func);
    fold_single_use(func);
    clamp_expr_depth(func);
    dedup_comments(func);
    suppress_trivial_stmts(func);
    remove_dead_locals(func);
}

/// Clamp expression depth to prevent stack overflow in recursive walkers.
/// Expressions deeper than MAX_SAFE_DEPTH get truncated to `Expr::Raw("...")`.
fn clamp_expr_depth(func: &mut SsaFunction) {
    const MAX_SAFE_DEPTH: u32 = 12;
    for block in &mut func.blocks {
        for stmt in &mut block.stmts {
            match stmt {
                Statement::Assign { expr, .. } => clamp_expr(expr, 0, MAX_SAFE_DEPTH),
                Statement::Store { addr, value, .. } => {
                    clamp_expr(addr, 0, MAX_SAFE_DEPTH);
                    clamp_expr(value, 0, MAX_SAFE_DEPTH);
                }
                Statement::Call { args, .. } => {
                    for arg in args.iter_mut() { clamp_expr(arg, 0, MAX_SAFE_DEPTH); }
                }
                _ => {}
            }
        }
    }
}

fn clamp_expr(expr: &mut Expr, depth: u32, max: u32) {
    if depth >= max {
        *expr = Expr::Raw("/* deep */".to_string());
        return;
    }
    match expr {
        Expr::BinOp { lhs, rhs, .. } => {
            clamp_expr(lhs, depth + 1, max);
            clamp_expr(rhs, depth + 1, max);
        }
        Expr::UnOp { operand, .. } => clamp_expr(operand, depth + 1, max),
        Expr::Load { addr, .. } => clamp_expr(addr, depth + 1, max),
        Expr::Cast { expr: e, .. } => clamp_expr(e, depth + 1, max),
        Expr::Arrow { base, .. } | Expr::Field { base, .. } => clamp_expr(base, depth + 1, max),
        _ => {}
    }
}

/// Remove duplicate comments across the entire function.
fn dedup_comments(func: &mut SsaFunction) {
    let mut seen: std::collections::HashSet<String> = std::collections::HashSet::new();
    for block in &mut func.blocks {
        block.stmts.retain(|stmt| {
            if let Statement::Comment(text) = stmt {
                if !seen.insert(text.clone()) {
                    return false;
                }
            }
            true
        });
    }
}

/// Remove trivial statements: `rsp = rsp - 0`, `x = x`, etc.
fn suppress_trivial_stmts(func: &mut SsaFunction) {
    for block in &mut func.blocks {
        block.stmts.retain(|stmt| {
            match stmt {
                Statement::Assign { dst, expr: Expr::BinOp { op: BinOp::Sub, lhs, rhs } } => {
                    // x = x - 0 → trivial
                    if let (Expr::Var(l), Expr::Const(0, _)) = (lhs.as_ref(), rhs.as_ref()) {
                        if *l == *dst { return false; }
                    }
                    true
                }
                Statement::Assign { dst, expr: Expr::BinOp { op: BinOp::Add, lhs, rhs } } => {
                    // x = x + 0 → trivial
                    if let (Expr::Var(l), Expr::Const(0, _)) = (lhs.as_ref(), rhs.as_ref()) {
                        if *l == *dst { return false; }
                    }
                    true
                }
                Statement::Assign { dst, expr: Expr::Var(src) } => {
                    // x = x → trivial
                    *dst != *src
                }
                _ => true,
            }
        });
    }
}

/// Resolve frame offsets using IR-detected frame info.
/// Rewrites frame_ptr + N → rsp - (frame_size - N).
fn resolve_frame_with_info(func: &mut SsaFunction, fi: crate::FrameInfo) {
    let rsp_id = func.locals.iter().find(|l| l.name.as_deref() == Some("rsp")).map(|l| l.id);
    let rsp_id = match rsp_id {
        Some(id) => id,
        None => return,
    };

    let frame_var = fi.frame_ptr;
    let frame_size = fi.frame_size;

    // Rewrite all uses of frame_var.
    for block in &mut func.blocks {
        for stmt in &mut block.stmts {
            rewrite_frame_refs_in_stmt(stmt, frame_var, rsp_id, frame_size);
        }
    }

    // Remove the frame allocation assignment.
    for block in &mut func.blocks {
        block.stmts.retain(|stmt| {
            if let Statement::Assign { dst, .. } = stmt { *dst != frame_var } else { true }
        });
    }
}

/// Resolve stack frame accesses to rsp-relative offsets.
///
/// Finds the pattern: v_frame = rsp - CONST (frame allocation)
/// Then rewrites every v_frame + N to rsp - (CONST - N).
/// This matches how Ghidra/IDA/Binary Ninja display stack variables.
fn resolve_frame_offsets(func: &mut SsaFunction) {
    // Step 1: Find the frame allocation — an assignment of the form
    // v_frame = rsp - CONST (or v_frame = rsp + negative_const).
    // The rsp variable is whichever local is named "rsp".
    let rsp_id = func.locals.iter().find(|l| l.name.as_deref() == Some("rsp")).map(|l| l.id);
    let rsp_id = match rsp_id {
        Some(id) => id,
        None => return,
    };

    // Scan for v_frame = BinOp(Sub, Var(rsp), Const(N)) in statements,
    // OR find any undeclared variable used with rsp-like patterns.
    let mut frame_var: Option<VarId> = None;
    let mut frame_size: u64 = 0;

    // Strategy 1: look in statements for explicit rsp - N assignment.
    for block in &func.blocks {
        for stmt in &block.stmts {
            if let Statement::Assign { dst, expr } = stmt {
                if let Expr::BinOp { op: BinOp::Sub, lhs, rhs } = expr {
                    if let (Expr::Var(lhs_id), Expr::Const(val, _)) = (lhs.as_ref(), rhs.as_ref()) {
                        if *lhs_id == rsp_id && *val > 16 {
                            frame_var = Some(*dst);
                            frame_size = *val as u64;
                            break;
                        }
                    }
                }
            }
        }
        if frame_var.is_some() { break; }
    }

    // Strategy 2: if no explicit assignment found, look for an undeclared variable
    // that's used as a base for many store/load operations (heuristic: the frame ptr).
    if frame_var.is_none() {
        let mut base_counts: HashMap<VarId, u32> = HashMap::new();
        for block in &func.blocks {
            for stmt in &block.stmts {
                if let Statement::Store { addr, .. } = stmt {
                    if let Expr::BinOp { op: BinOp::Add, lhs, rhs } = addr {
                        if let (Expr::Var(id), Expr::Const(_, _)) = (lhs.as_ref(), rhs.as_ref()) {
                            if *id != rsp_id {
                                *base_counts.entry(*id).or_default() += 1;
                            }
                        }
                    }
                    if let Expr::Var(id) = addr {
                        if *id != rsp_id {
                            *base_counts.entry(*id).or_default() += 1;
                        }
                    }
                }
            }
        }
        // The variable used as base in the most stores is likely the frame pointer.
        if let Some((&best_var, count)) = base_counts.iter().max_by_key(|(_, c)| *c) {
            if *count >= 3 {
                // Guess frame size from the first rsp store offset.
                // rsp + 56 = arg store → frame is at rsp - (something > 56)
                // The difference between rsp-based and v7-based offsets reveals the frame size.
                // rsp + 56 stores to the same slot as v7 + 24 when frame_size = 56 - 24 = 32? No.
                // Actually: rsp stores use entry_rsp, v7 stores use entry_rsp - frame_size.
                // rsp + 56 = entry_rsp + 56 (wait — rsp at entry points above the return address)
                // The decoder computes: rsp = entry_rsp, then sub rsp, N → v7 = rsp - N
                // So v7 + offset = entry_rsp - N + offset = entry_rsp - (N - offset)
                // We need N. Look at the prologue suppression — it found 216 earlier.
                // For now, check if 216 works (most common frame size for this function).
                // A proper fix would read it from the IR's first Sub effect on RSP.
                frame_var = Some(best_var);
                // Can't determine frame size without IR access here.
                // Skip frame resolution — it'll be done when we have the IR.
                return;
            }
        }
    }

    let frame_var = match frame_var {
        Some(v) => v,
        None => return,
    };

    // Step 2: Rewrite every occurrence of frame_var in expressions.
    // frame_var + N  →  rsp - (frame_size - N)
    // frame_var      →  rsp - frame_size
    // *(T *)(frame_var + N)  →  *(T *)(rsp - (frame_size - N))
    for block in &mut func.blocks {
        for stmt in &mut block.stmts {
            rewrite_frame_refs_in_stmt(stmt, frame_var, rsp_id, frame_size);
        }
    }

    // Step 3: Remove the frame allocation statement itself.
    for block in &mut func.blocks {
        block.stmts.retain(|stmt| {
            if let Statement::Assign { dst, .. } = stmt {
                *dst != frame_var
            } else {
                true
            }
        });
    }
}

fn rewrite_frame_refs_in_stmt(stmt: &mut Statement, frame_var: VarId, rsp_id: VarId, frame_size: u64) {
    match stmt {
        Statement::Assign { expr, .. } => rewrite_frame_refs(expr, frame_var, rsp_id, frame_size),
        Statement::Store { addr, value, .. } => {
            rewrite_frame_refs(addr, frame_var, rsp_id, frame_size);
            rewrite_frame_refs(value, frame_var, rsp_id, frame_size);
        }
        Statement::Call { args, target, .. } => {
            for arg in args.iter_mut() {
                rewrite_frame_refs(arg, frame_var, rsp_id, frame_size);
            }
            if let CallTarget::Indirect(e) = target {
                rewrite_frame_refs(e, frame_var, rsp_id, frame_size);
            }
        }
        _ => {}
    }
}

fn rewrite_frame_refs(expr: &mut Expr, frame_var: VarId, rsp_id: VarId, frame_size: u64) {
    // Pattern: BinOp(Add, Var(frame_var), Const(N)) → BinOp(Sub, Var(rsp), Const(frame_size - N))
    let replacement = match expr {
        Expr::BinOp { op: BinOp::Add, lhs, rhs } => {
            if let (Expr::Var(id), Expr::Const(offset, w)) = (lhs.as_ref(), rhs.as_ref()) {
                if *id == frame_var {
                    let off = *offset as u64;
                    if off <= frame_size {
                        // frame_ptr + N where N <= frame_size → rsp - (frame_size - N)
                        Some(Expr::BinOp {
                            op: BinOp::Sub,
                            lhs: Box::new(Expr::Var(rsp_id)),
                            rhs: Box::new(Expr::Const(frame_size - off, *w)),
                        })
                    } else {
                        // frame_ptr + N where N > frame_size → rsp + (N - frame_size)
                        Some(Expr::BinOp {
                            op: BinOp::Add,
                            lhs: Box::new(Expr::Var(rsp_id)),
                            rhs: Box::new(Expr::Const(off - frame_size, *w)),
                        })
                    }
                } else { None }
            } else { None }
        }
        Expr::Var(id) if *id == frame_var => {
            Some(Expr::BinOp {
                op: BinOp::Sub,
                lhs: Box::new(Expr::Var(rsp_id)),
                rhs: Box::new(Expr::Const(frame_size, 64)),
            })
        }
        _ => None,
    };

    if let Some(r) = replacement {
        *expr = r;
        return;
    }

    // Recurse into sub-expressions.
    match expr {
        Expr::BinOp { lhs, rhs, .. } => {
            rewrite_frame_refs(lhs, frame_var, rsp_id, frame_size);
            rewrite_frame_refs(rhs, frame_var, rsp_id, frame_size);
        }
        Expr::UnOp { operand, .. } => rewrite_frame_refs(operand, frame_var, rsp_id, frame_size),
        Expr::Load { addr, .. } => rewrite_frame_refs(addr, frame_var, rsp_id, frame_size),
        Expr::Cast { expr: e, .. } => rewrite_frame_refs(e, frame_var, rsp_id, frame_size),
        _ => {}
    }
}

fn eliminate_dead_stmts(func: &mut SsaFunction) {
    let mut counts: HashMap<VarId, usize> = HashMap::new();
    for block in &func.blocks {
        for stmt in &block.stmts {
            count_reads_in_stmt(stmt, &mut counts);
        }
        count_reads_in_terminator(&block.terminator, &mut counts);
    }

    for block in &mut func.blocks {
        block.stmts.retain(|stmt| {
            if let Statement::Assign { dst, expr } = stmt {
                if counts.get(dst).copied().unwrap_or(0) == 0 {
                    // Keep if expression has side effects (calls, stores).
                    return has_side_effects(expr);
                }
            }
            true
        });
    }
}

fn has_side_effects(expr: &Expr) -> bool {
    match expr {
        Expr::Call { .. } => true,
        Expr::BinOp { lhs, rhs, .. } => has_side_effects(lhs) || has_side_effects(rhs),
        Expr::UnOp { operand, .. } => has_side_effects(operand),
        Expr::Load { .. } => false, // reads are pure
        Expr::Cast { expr, .. } => has_side_effects(expr),
        _ => false,
    }
}

fn resolve_string_constants(func: &mut SsaFunction, resolve: &dyn Fn(u64) -> Option<String>) {
    for block in &mut func.blocks {
        for stmt in &mut block.stmts {
            resolve_consts_in_stmt(stmt, resolve);
        }
    }
}

fn resolve_consts_in_stmt(stmt: &mut Statement, resolve: &dyn Fn(u64) -> Option<String>) {
    match stmt {
        Statement::Call { args, .. } => {
            for arg in args.iter_mut() {
                resolve_consts_in_expr(arg, resolve);
            }
        }
        Statement::Assign { expr, .. } => resolve_consts_in_expr(expr, resolve),
        Statement::Store { value, .. } => resolve_consts_in_expr(value, resolve),
        _ => {}
    }
}

fn resolve_consts_in_expr(expr: &mut Expr, resolve: &dyn Fn(u64) -> Option<String>) {
    match expr {
        Expr::Const(val, _) => {
            let addr = *val as u64;
            if addr > 0x1000 {
                if let Some(s) = resolve(addr) {
                    *expr = Expr::Raw(format!("\"{}\"", s));
                }
            }
        }
        Expr::BinOp { lhs, rhs, .. } => {
            resolve_consts_in_expr(lhs, resolve);
            resolve_consts_in_expr(rhs, resolve);
        }
        Expr::UnOp { operand, .. } => resolve_consts_in_expr(operand, resolve),
        Expr::Load { addr, .. } => resolve_consts_in_expr(addr, resolve),
        _ => {}
    }
}

// ---------------------------------------------------------------------------
// Pass 1: Fold single-use temporaries into their use site
// ---------------------------------------------------------------------------

/// If `vN = expr` and vN is used exactly once (as an address in a Store/Load,
/// or in another Assign), inline `expr` at the use site and delete the def.
const MAX_FOLD_DEPTH: u32 = 8;

fn expr_depth(expr: &Expr) -> u32 {
    match expr {
        Expr::BinOp { lhs, rhs, .. } => 1 + expr_depth(lhs).max(expr_depth(rhs)),
        Expr::UnOp { operand, .. } | Expr::Deref(operand) | Expr::AddrOf(operand) => 1 + expr_depth(operand),
        Expr::Load { addr, .. } => 1 + expr_depth(addr),
        Expr::Cast { expr: e, .. } => 1 + expr_depth(e),
        Expr::Index { base, index } => 1 + expr_depth(base).max(expr_depth(index)),
        Expr::Ternary { cond, then_val, else_val } => {
            1 + expr_depth(cond).max(expr_depth(then_val)).max(expr_depth(else_val))
        }
        _ => 0,
    }
}

fn stmt_max_depth(stmt: &Statement) -> u32 {
    match stmt {
        Statement::Assign { expr, .. } => expr_depth(expr),
        Statement::Store { addr, value, .. } => expr_depth(addr).max(expr_depth(value)),
        Statement::Call { args, .. } => args.iter().map(|a| expr_depth(a)).max().unwrap_or(0),
        Statement::Return(Some(e)) => expr_depth(e),
        _ => 0,
    }
}

fn fold_single_use(func: &mut SsaFunction) {
    // Count how many times each VarId is READ across all blocks.
    let mut use_count: HashMap<VarId, usize> = HashMap::new();
    for block in &func.blocks {
        for stmt in &block.stmts {
            count_reads_in_stmt(stmt, &mut use_count);
        }
        count_reads_in_terminator(&block.terminator, &mut use_count);
    }

    // Build a map from VarId → defining Expr for vars that should be inlined.
    // Single-use vars are always inlined (if shallow enough).
    // Multi-use vars with "cheap" expressions (Arrow, Field, Var, Const, Load)
    // are also inlined — `arg0->field_a8` is always more readable than
    // `tmp_107`, even when used in multiple places. This mirrors the
    // propagation pass's `is_cheap` logic and catches Arrow expressions
    // that were connected through phi elimination after propagation ran.
    let mut defs: HashMap<VarId, Expr> = HashMap::new();
    for block in &func.blocks {
        for stmt in &block.stmts {
            if let Statement::Assign { dst, expr } = stmt {
                let uses = use_count.get(dst).copied().unwrap_or(0);
                let cheap = matches!(
                    expr,
                    Expr::Var(_)
                        | Expr::Const(..)
                        | Expr::Raw(_)
                ) || (matches!(expr, Expr::Arrow { .. } | Expr::Field { .. }) && expr_depth(expr) <= 2);
                if (uses == 1 || (uses > 0 && cheap))
                    && expr_depth(expr) < MAX_FOLD_DEPTH
                {
                    defs.insert(*dst, expr.clone());
                }
            }
        }
    }

    if defs.is_empty() {
        return;
    }

    // Substitute and remove definitions.
    for block in &mut func.blocks {
        let mut new_stmts = Vec::with_capacity(block.stmts.len());
        for stmt in std::mem::take(&mut block.stmts) {
            if let Statement::Assign { dst, .. } = &stmt {
                if defs.contains_key(dst) {
                    continue; // Remove the definition — it's been inlined.
                }
            }
            let substituted = substitute_stmt(stmt.clone(), &defs);
            if stmt_max_depth(&substituted) > MAX_FOLD_DEPTH {
                new_stmts.push(stmt); // Too deep after substitution — keep original.
            } else {
                new_stmts.push(substituted);
            }
        }
        block.stmts = new_stmts;
        block.terminator = substitute_terminator(block.terminator.clone(), &defs);
    }
}

fn stmt_references_var(stmt: &Statement, var: VarId) -> bool {
    match stmt {
        Statement::Assign { expr, .. } => expr_references_var(expr, var),
        Statement::Store { addr, value, .. } => expr_references_var(addr, var) || expr_references_var(value, var),
        Statement::Call { args, target, .. } => {
            args.iter().any(|a| expr_references_var(a, var))
                || matches!(target, CallTarget::Indirect(e) if expr_references_var(e, var))
        }
        Statement::Return(Some(e)) => expr_references_var(e, var),
        _ => false,
    }
}

fn expr_references_var(expr: &Expr, var: VarId) -> bool {
    match expr {
        Expr::Var(id) => *id == var,
        Expr::BinOp { lhs, rhs, .. } => expr_references_var(lhs, var) || expr_references_var(rhs, var),
        Expr::UnOp { operand, .. } | Expr::Deref(operand) | Expr::AddrOf(operand) => expr_references_var(operand, var),
        Expr::Load { addr, .. } => expr_references_var(addr, var),
        Expr::Cast { expr: e, .. } => expr_references_var(e, var),
        Expr::Index { base, index } => expr_references_var(base, var) || expr_references_var(index, var),
        Expr::Ternary { cond, then_val, else_val } => {
            expr_references_var(cond, var) || expr_references_var(then_val, var) || expr_references_var(else_val, var)
        }
        _ => false,
    }
}

fn count_reads_in_expr(expr: &Expr, counts: &mut HashMap<VarId, usize>) {
    match expr {
        Expr::Var(id) => { *counts.entry(*id).or_default() += 1; }
        Expr::BinOp { lhs, rhs, .. } => {
            count_reads_in_expr(lhs, counts);
            count_reads_in_expr(rhs, counts);
        }
        Expr::UnOp { operand, .. } => count_reads_in_expr(operand, counts),
        Expr::Load { addr, .. } => count_reads_in_expr(addr, counts),
        Expr::Cast { expr, .. } => count_reads_in_expr(expr, counts),
        Expr::Deref(e) => count_reads_in_expr(e, counts),
        Expr::AddrOf(e) => count_reads_in_expr(e, counts),
        Expr::Field { base, .. } | Expr::Arrow { base, .. } => count_reads_in_expr(base, counts),
        Expr::Index { base, index } => {
            count_reads_in_expr(base, counts);
            count_reads_in_expr(index, counts);
        }
        Expr::Call { args, .. } => { for a in args { count_reads_in_expr(a, counts); } }
        Expr::Ternary { cond, then_val, else_val } => {
            count_reads_in_expr(cond, counts);
            count_reads_in_expr(then_val, counts);
            count_reads_in_expr(else_val, counts);
        }
        Expr::Const(..) | Expr::Raw(_) => {}
    }
}

fn count_reads_in_stmt(stmt: &Statement, counts: &mut HashMap<VarId, usize>) {
    match stmt {
        Statement::Assign { expr, .. } => count_reads_in_expr(expr, counts),
        Statement::Store { addr, value, .. } => {
            count_reads_in_expr(addr, counts);
            count_reads_in_expr(value, counts);
        }
        Statement::Call { target, args, .. } => {
            if let CallTarget::Indirect(e) = target { count_reads_in_expr(e, counts); }
            for a in args { count_reads_in_expr(a, counts); }
        }
        Statement::Return(Some(e)) => count_reads_in_expr(e, counts),
        Statement::Return(None) | Statement::Comment(_) | Statement::Nop => {}
    }
}

fn count_reads_in_terminator(term: &retent_emit::Terminator, counts: &mut HashMap<VarId, usize>) {
    if let retent_emit::Terminator::CondBranch { condition, .. } = term {
        count_reads_in_expr(condition, counts);
    }
}

fn substitute_expr(expr: Expr, defs: &HashMap<VarId, Expr>) -> Expr {
    substitute_expr_depth(expr, defs, 0)
}

fn substitute_expr_depth(expr: Expr, defs: &HashMap<VarId, Expr>, depth: u32) -> Expr {
    if depth > 10 { return expr; }
    match expr {
        Expr::Var(id) => {
            if let Some(replacement) = defs.get(&id) {
                replacement.clone()
            } else {
                Expr::Var(id)
            }
        }
        Expr::BinOp { op, lhs, rhs } => Expr::BinOp {
            op,
            lhs: Box::new(substitute_expr_depth(*lhs, defs, depth + 1)),
            rhs: Box::new(substitute_expr_depth(*rhs, defs, depth + 1)),
        },
        Expr::UnOp { op, operand } => Expr::UnOp {
            op,
            operand: Box::new(substitute_expr_depth(*operand, defs, depth + 1)),
        },
        Expr::Load { addr, width } => Expr::Load {
            addr: Box::new(substitute_expr_depth(*addr, defs, depth + 1)),
            width,
        },
        Expr::Cast { ty, expr: inner } => Expr::Cast {
            ty,
            expr: Box::new(substitute_expr_depth(*inner, defs, depth + 1)),
        },
        Expr::Deref(e) => Expr::Deref(Box::new(substitute_expr_depth(*e, defs, depth + 1))),
        Expr::AddrOf(e) => Expr::AddrOf(Box::new(substitute_expr_depth(*e, defs, depth + 1))),
        Expr::Index { base, index } => Expr::Index {
            base: Box::new(substitute_expr_depth(*base, defs, depth + 1)),
            index: Box::new(substitute_expr_depth(*index, defs, depth + 1)),
        },
        Expr::Call { name, args } => Expr::Call {
            name,
            args: args.into_iter().map(|a| substitute_expr(a, defs)).collect(),
        },
        Expr::Ternary { cond, then_val, else_val } => Expr::Ternary {
            cond: Box::new(substitute_expr_depth(*cond, defs, depth + 1)),
            then_val: Box::new(substitute_expr(*then_val, defs)),
            else_val: Box::new(substitute_expr(*else_val, defs)),
        },
        other => other,
    }
}

fn substitute_stmt(stmt: Statement, defs: &HashMap<VarId, Expr>) -> Statement {
    match stmt {
        Statement::Assign { dst, expr } => Statement::Assign {
            dst,
            expr: substitute_expr(expr, defs),
        },
        Statement::Store { addr, value, width } => Statement::Store {
            addr: substitute_expr(addr, defs),
            value: substitute_expr(value, defs),
            width,
        },
        Statement::Call { result, target, args } => {
            let target = match target {
                CallTarget::Indirect(e) => CallTarget::Indirect(substitute_expr(e, defs)),
                other => other,
            };
            Statement::Call {
                result,
                target,
                args: args.into_iter().map(|a| substitute_expr(a, defs)).collect(),
            }
        }
        Statement::Return(Some(e)) => Statement::Return(Some(substitute_expr(e, defs))),
        other => other,
    }
}

fn substitute_terminator(
    term: retent_emit::Terminator,
    defs: &HashMap<VarId, Expr>,
) -> retent_emit::Terminator {
    match term {
        retent_emit::Terminator::CondBranch { condition, true_block, false_block } => {
            retent_emit::Terminator::CondBranch {
                condition: substitute_expr(condition, defs),
                true_block,
                false_block,
            }
        }
        other => other,
    }
}

// ---------------------------------------------------------------------------
// Pass 2: Suppress stack canary load/check/fail
// ---------------------------------------------------------------------------

/// Detect the x86-64 SysV varargs prologue pattern and replace with va_start.
///
/// Pattern: stores of constants 24 (gp_offset) and 48 (fp_offset) to stack,
/// plus register saves for rcx/r8/r9, plus SSE saves guarded by al test.
/// Reference: SysV x86-64 ABI, section 3.5.7 (Variable Argument Lists).
fn detect_varargs(func: &mut SsaFunction) {
    // Look for the gp_offset and fp_offset stores: Const(24) and Const(48).
    let mut has_gp_offset = false;
    let mut has_fp_offset = false;
    let mut has_sse_guard = false; // if (al != 0) { SSE saves }
    let mut vararg_stmts: HashSet<usize> = HashSet::new(); // indices to remove

    for block in &func.blocks {
        for (i, stmt) in block.stmts.iter().enumerate() {
            if let Statement::Store { value, width, .. } = stmt {
                // gp_offset = 24 (0x18) stored as uint32_t
                if *width == 32 {
                    if let Expr::Const(24, _) = value {
                        has_gp_offset = true;
                    }
                    if let Expr::Const(48, _) = value {
                        has_fp_offset = true;
                    }
                }
            }
        }
    }

    if !has_gp_offset || !has_fp_offset {
        return; // Not a varargs function.
    }

    // It's varargs. Suppress ALL stores before the first real call — they're va_start setup.
    // This includes: register saves (rcx/r8/r9 → stack), gp_offset, fp_offset,
    // overflow_arg_area, reg_save_area, and SSE saves.
    for block in &mut func.blocks {
        let mut keep = Vec::new();
        let mut removed_count = 0;
        let mut past_first_call = false;
        for stmt in std::mem::take(&mut block.stmts) {
            if past_first_call {
                keep.push(stmt);
                continue;
            }
            let suppress = match &stmt {
                Statement::Store { .. } => true,
                Statement::Comment(s) if s.contains("opaque") || s.contains("va_start") => true,
                Statement::Call { .. } => { past_first_call = true; false }
                _ => false,
            };
            if suppress {
                removed_count += 1;
            } else {
                keep.push(stmt);
            }
        }
        if removed_count > 0 && block.stmts.is_empty() {
            // Only add the comment to the first block that had removals.
            keep.insert(0, Statement::Comment("va_start(ap, ...)".to_string()));
        }
        block.stmts = keep;
    }

    // Also remove the register saves for arg3-arg5 (they go into the save area).
    // These are stores of arg3/arg4/arg5 that happen before the gp_offset store.
    // For now, keep them — they're useful context. The condense fold may inline them.
}

/// Remove the stack canary pattern:
///   - Load from constant 40 (fs:0x28 — canary load)
///   - Comparison with canary at function exit
///   - Branch to __stack_chk_fail
fn suppress_canary(func: &mut SsaFunction) {
    // Find VarIds that are assigned from *(uint64_t *)40 — these are canary loads.
    let mut canary_vars: HashSet<VarId> = HashSet::new();

    for block in &func.blocks {
        for stmt in &block.stmts {
            if let Statement::Assign { dst, expr } = stmt {
                if is_canary_load(expr) {
                    canary_vars.insert(*dst);
                }
            }
        }
    }

    if canary_vars.is_empty() {
        return;
    }

    // Remove canary loads and any statement that only uses canary vars.
    for block in &mut func.blocks {
        block.stmts.retain(|stmt| {
            match stmt {
                Statement::Assign { dst, expr } => {
                    if canary_vars.contains(dst) { return false; }
                    // Also remove comparisons involving canary vars
                    if expr_uses_any(expr, &canary_vars) {
                        canary_vars.insert(*dst);
                        return false;
                    }
                    true
                }
                Statement::Call { target: CallTarget::Direct(name), .. } => {
                    name != "__stack_chk_fail"
                }
                _ => true,
            }
        });

        // Canary branch folding is done in a second pass below (borrow conflict).
    }

    // Second pass: fold canary CondBranches to the non-fail side.
    for bi in 0..func.blocks.len() {
        if let retent_emit::Terminator::CondBranch { ref condition, true_block, false_block } = func.blocks[bi].terminator {
            if expr_uses_any(condition, &canary_vars) {
                let true_is_fail = is_chk_fail_block(&func.blocks, true_block);
                let false_is_fail = is_chk_fail_block(&func.blocks, false_block);
                let normal = if true_is_fail {
                    false_block
                } else if false_is_fail {
                    true_block
                } else {
                    continue;
                };
                func.blocks[bi].terminator = retent_emit::Terminator::Branch(normal);
            }
        }
    }
}

fn is_chk_fail_block(blocks: &[retent_emit::SsaBlock], block_id: u32) -> bool {
    let idx = block_id as usize;
    if idx >= blocks.len() { return false; }
    let block = &blocks[idx];
    block.stmts.iter().any(|s| {
        if let retent_emit::Statement::Call { target, .. } = s {
            match target {
                retent_emit::CallTarget::Direct(name) => name == "__stack_chk_fail",
                _ => false,
            }
        } else {
            false
        }
    })
}

fn is_canary_load(expr: &Expr) -> bool {
    // Pattern: *(uint64_t *)40  or  *(uint64_t *)0x28
    if let Expr::Load { addr, width: 64 } = expr {
        if let Expr::Const(val, _) = addr.as_ref() {
            return *val == 40 || *val == 0x28;
        }
    }
    false
}

fn expr_uses_any(expr: &Expr, vars: &HashSet<VarId>) -> bool {
    match expr {
        Expr::Var(id) => vars.contains(id),
        Expr::BinOp { lhs, rhs, .. } => expr_uses_any(lhs, vars) || expr_uses_any(rhs, vars),
        Expr::UnOp { operand, .. } => expr_uses_any(operand, vars),
        Expr::Load { addr, .. } => expr_uses_any(addr, vars),
        Expr::Cast { expr, .. } => expr_uses_any(expr, vars),
        Expr::Deref(e) | Expr::AddrOf(e) => expr_uses_any(e, vars),
        Expr::Index { base, index } => expr_uses_any(base, vars) || expr_uses_any(index, vars),
        Expr::Call { args, .. } => args.iter().any(|a| expr_uses_any(a, vars)),
        Expr::Ternary { cond, then_val, else_val } => {
            expr_uses_any(cond, vars) || expr_uses_any(then_val, vars) || expr_uses_any(else_val, vars)
        }
        _ => false,
    }
}

// ---------------------------------------------------------------------------
// Pass 3: Suppress prologue/epilogue
// ---------------------------------------------------------------------------

/// Remove frame setup (rsp - N at start) and teardown (rsp + N at end).
fn suppress_prologue_epilogue(func: &mut SsaFunction) {
    if func.blocks.is_empty() {
        return;
    }

    // Prologue: first block, first Assign that's Sub(something, large_const).
    // This is the frame allocation: sub rsp, N.
    let mut frame_var: Option<VarId> = None;
    let mut frame_size: Option<u64> = None;

    if let Some(first_block) = func.blocks.first() {
        for stmt in &first_block.stmts {
            if let Statement::Assign { dst, expr } = stmt {
                if let Expr::BinOp { op: BinOp::Sub, rhs, .. } = expr {
                    if let Expr::Const(val, _) = rhs.as_ref() {
                        if *val >= 32 {
                            frame_var = Some(*dst);
                            frame_size = Some(*val);
                            break;
                        }
                    }
                }
            }
        }
    }

    // If we found a frame allocation, remove it from the first block.
    if let (Some(fvar), Some(fsize)) = (frame_var, frame_size) {
        if let Some(first_block) = func.blocks.first_mut() {
            first_block.stmts.retain(|stmt| {
                if let Statement::Assign { dst, .. } = stmt {
                    *dst != fvar
                } else {
                    true
                }
            });
        }

        // Epilogue: last block, last Assign that's Add(something, same_const).
        if let Some(last_block) = func.blocks.last_mut() {
            last_block.stmts.retain(|stmt| {
                if let Statement::Assign { expr, .. } = stmt {
                    if let Expr::BinOp { op: BinOp::Add, rhs, .. } = expr {
                        if let Expr::Const(val, _) = rhs.as_ref() {
                            return *val != fsize;
                        }
                    }
                }
                true
            });
        }
    }
}

// ---------------------------------------------------------------------------
// Pass 4: Remove dead local declarations
// ---------------------------------------------------------------------------

/// Remove Local declarations for variables that never appear in any statement.
fn remove_dead_locals(func: &mut SsaFunction) {
    // Collect vars that are USED (read) anywhere
    let mut used: HashSet<VarId> = HashSet::new();
    for block in &func.blocks {
        for stmt in &block.stmts {
            collect_all_vars_in_stmt(stmt, &mut used);
        }
        collect_all_vars_in_terminator(&block.terminator, &mut used);
    }

    // Collect vars that are ASSIGNED (written) in the body
    let mut assigned: HashSet<VarId> = HashSet::new();
    for block in &func.blocks {
        for stmt in &block.stmts {
            if let Statement::Assign { dst, .. } = stmt {
                assigned.insert(*dst);
            }
            if let Statement::Call { result: Some(r), .. } = stmt {
                assigned.insert(*r);
            }
        }
    }

    // Keep a local only if it's used AND either assigned or a stack/phi variable.
    // Variables that are only read (register inputs) don't need declarations.
    func.locals.retain(|local| {
        if !used.contains(&local.id) {
            return false; // Not used at all — dead
        }
        // Keep stack slots always (they represent real memory locations).
        if matches!(local.source, LocalSource::StackSlot { .. }) {
            return true;
        }
        // Named register locals: keep only if assigned in the body.
        // Read-only register references (rsp, rdx) don't need declarations.
        if local.name.is_some() {
            return assigned.contains(&local.id);
        }
        // Keep if it's assigned in the body
        assigned.contains(&local.id)
    });
}

fn collect_all_vars_in_stmt(stmt: &Statement, used: &mut HashSet<VarId>) {
    match stmt {
        Statement::Assign { dst, expr } => {
            used.insert(*dst);
            collect_all_vars_in_expr(expr, used);
        }
        Statement::Store { addr, value, .. } => {
            collect_all_vars_in_expr(addr, used);
            collect_all_vars_in_expr(value, used);
        }
        Statement::Call { result, target, args } => {
            if let Some(r) = result { used.insert(*r); }
            if let CallTarget::Indirect(e) = target { collect_all_vars_in_expr(e, used); }
            for a in args { collect_all_vars_in_expr(a, used); }
        }
        Statement::Return(Some(e)) => collect_all_vars_in_expr(e, used),
        _ => {}
    }
}

fn collect_all_vars_in_expr(expr: &Expr, used: &mut HashSet<VarId>) {
    match expr {
        Expr::Var(id) => { used.insert(*id); }
        Expr::BinOp { lhs, rhs, .. } => {
            collect_all_vars_in_expr(lhs, used);
            collect_all_vars_in_expr(rhs, used);
        }
        Expr::UnOp { operand, .. } => collect_all_vars_in_expr(operand, used),
        Expr::Load { addr, .. } => collect_all_vars_in_expr(addr, used),
        Expr::Cast { expr, .. } => collect_all_vars_in_expr(expr, used),
        Expr::Deref(e) | Expr::AddrOf(e) => collect_all_vars_in_expr(e, used),
        Expr::Index { base, index } => {
            collect_all_vars_in_expr(base, used);
            collect_all_vars_in_expr(index, used);
        }
        Expr::Call { args, .. } => { for a in args { collect_all_vars_in_expr(a, used); } }
        Expr::Ternary { cond, then_val, else_val } => {
            collect_all_vars_in_expr(cond, used);
            collect_all_vars_in_expr(then_val, used);
            collect_all_vars_in_expr(else_val, used);
        }
        _ => {}
    }
}

fn collect_all_vars_in_terminator(term: &retent_emit::Terminator, used: &mut HashSet<VarId>) {
    if let retent_emit::Terminator::CondBranch { condition, .. } = term {
        collect_all_vars_in_expr(condition, used);
    }
}

// ---------------------------------------------------------------------------
// Pass: Resolve global symbol names (GOT/COPY data entries)
// ---------------------------------------------------------------------------

/// Replace loads from known global addresses with their symbol names.
///
/// When the binary has GOT entries or COPY relocations for data symbols
/// like `stdout`, `stderr`, `optarg`, etc., a load from their address
/// (e.g. `*(uint64_t *)0x30268`) should be shown as just `stdout`.
pub fn resolve_global_names(func: &mut SsaFunction, resolve_name: &dyn Fn(u64) -> Option<String>) {
    for block in &mut func.blocks {
        for stmt in &mut block.stmts {
            resolve_globals_in_stmt(stmt, resolve_name);
        }
    }
}

fn resolve_globals_in_stmt(stmt: &mut Statement, resolve_name: &dyn Fn(u64) -> Option<String>) {
    match stmt {
        Statement::Assign { expr, .. } => resolve_globals_in_expr(expr, resolve_name),
        Statement::Store { addr, value, .. } => {
            // Direct address references: Store to Const(addr) → resolve to global name.
            // This handles cases like `*(uint8_t *)0x31310 = 1` → `g_31310 = 1`
            // which aren't through GOT loads.
            if let Expr::Const(addr_val, _) = addr {
                if let Some(name) = resolve_name(*addr_val) {
                    *addr = Expr::Raw(name);
                } else if *addr_val > 0x10000 {
                    // Synthetic name for data-section globals without symbols.
                    // Storing to a high constant address is always a global variable.
                    *addr = Expr::Raw(format!("g_{:x}", addr_val));
                }
            }
            resolve_globals_in_expr(addr, resolve_name);
            resolve_globals_in_expr(value, resolve_name);
        }
        Statement::Call { args, target, .. } => {
            for arg in args.iter_mut() {
                resolve_globals_in_expr(arg, resolve_name);
            }
            if let CallTarget::Indirect(e) = target {
                resolve_globals_in_expr(e, resolve_name);
            }
        }
        Statement::Return(Some(e)) => resolve_globals_in_expr(e, resolve_name),
        _ => {}
    }
}

fn resolve_globals_in_expr(expr: &mut Expr, resolve_name: &dyn Fn(u64) -> Option<String>) {
    // Check if this is a Load from a constant address that maps to a known global.
    let replacement = match expr {
        Expr::Load { addr, .. } => {
            if let Expr::Const(got_addr, _) = addr.as_ref() {
                resolve_name(*got_addr)
            } else {
                None
            }
        }
        _ => None,
    };

    if let Some(name) = replacement {
        *expr = Expr::Raw(name);
        return;
    }

    // Recurse into sub-expressions.
    match expr {
        Expr::BinOp { lhs, rhs, .. } => {
            resolve_globals_in_expr(lhs, resolve_name);
            resolve_globals_in_expr(rhs, resolve_name);
        }
        Expr::UnOp { operand, .. } => resolve_globals_in_expr(operand, resolve_name),
        Expr::Load { addr, .. } => resolve_globals_in_expr(addr, resolve_name),
        Expr::Cast { expr: e, .. } => resolve_globals_in_expr(e, resolve_name),
        Expr::Deref(e) | Expr::AddrOf(e) => resolve_globals_in_expr(e, resolve_name),
        Expr::Index { base, index } => {
            resolve_globals_in_expr(base, resolve_name);
            resolve_globals_in_expr(index, resolve_name);
        }
        _ => {}
    }
}
