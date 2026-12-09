//! Expression propagation (forward substitution).
//!
//! Inlines single-use and multi-level definitions into their use sites,
//! turning separate statements into compound expressions.  Runs until
//! convergence, respects expression-depth limits, and handles function
//! call results.
//!
//! **Key difference from `condense::fold_single_use`:**
//! - Runs multiple passes until no more substitutions are possible.
//! - Tracks expression depth to avoid blowup.
//! - Keeps call results at their original evaluation sites.
//! - Removes dead definitions after each round.

use std::collections::HashMap;

use retent_emit::{
    BinOp, CallTarget, Expr, Statement, SsaFunction, Terminator,
};
use retent_types::VarId;

// ---------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------

/// Maximum expression depth after substitution.  Any result deeper than
/// this is rejected and the original definition kept.
const MAX_DEPTH: u32 = 4;

/// Absolute maximum expression depth in the final output.  Expressions
/// deeper than this cause stack overflows in the emitter's recursive
/// formatter.  Checked after each propagation round.
const MAX_TOTAL_DEPTH: u32 = 15;

/// Maximum number of propagation rounds (convergence safety net).
const MAX_ROUNDS: usize = 20;

// ---------------------------------------------------------------------------
// Public entry point
// ---------------------------------------------------------------------------

/// Run expression propagation on `func` until convergence.
pub fn propagate(func: &mut SsaFunction) {
    // Run propagation in a bounded-stack thread to prevent stack overflow
    // on functions with pathological expression nesting (e.g., 0x5fb0 in ls).
    let mut func_clone = func.clone();
    let result = std::thread::Builder::new()
        .stack_size(4 * 1024 * 1024) // 4MB — enough for normal, dies on pathological
        .spawn(move || {
            propagate_inner(&mut func_clone);
            func_clone
        })
        .ok()
        .and_then(|h| h.join().ok());

    if let Some(propagated) = result {
        *func = propagated;
    }
    // If thread died (stack overflow), func is unchanged — safe.
}

fn propagate_inner(func: &mut SsaFunction) {
    for _ in 0..MAX_ROUNDS {
        let changed = propagate_round(func);
        if !changed {
            break;
        }
        if max_expr_depth_in_func(func) > MAX_TOTAL_DEPTH {
            break;
        }
    }
    clamp_all_exprs(func, MAX_TOTAL_DEPTH);

    // Final dead-definition sweep.
    remove_dead_defs(func);
}

/// Find the maximum expression depth across all statements in the function.
fn max_expr_depth_in_func(func: &SsaFunction) -> u32 {
    let mut max = 0u32;
    for block in &func.blocks {
        for stmt in &block.stmts {
            let d = match stmt {
                Statement::Assign { expr, .. } => expr_depth(expr),
                Statement::Store { addr, value, .. } => expr_depth(addr).max(expr_depth(value)),
                Statement::Call { args, .. } => args.iter().map(|a| expr_depth(a)).max().unwrap_or(0),
                _ => 0,
            };
            if d > max { max = d; }
        }
    }
    max
}

// ---------------------------------------------------------------------------
// One round of propagation
// ---------------------------------------------------------------------------

/// Perform a single propagation round.  Returns `true` if any
/// substitutions were made (caller should re-run).
fn propagate_round(func: &mut SsaFunction) -> bool {
    // 1. Build use counts across the whole function.
    let use_counts = count_all_uses(func);

    // 2. Build the map of candidate definitions.
    //    Only collect defs with exactly 1 use.
    let defs = collect_single_use_defs(func, &use_counts);
    if defs.is_empty() {
        return false;
    }

    // 3. Filter: decide which defs are safe to inline.
    let inlinable = filter_inlinable(defs);
    if inlinable.is_empty() {
        return false;
    }

    // 4. Substitute and remove inlined definitions.
    let changed = apply_substitutions(func, &inlinable);
    changed
}

// ---------------------------------------------------------------------------
// Step 1 — use counting
// ---------------------------------------------------------------------------

fn count_all_uses(func: &SsaFunction) -> HashMap<VarId, usize> {
    let mut counts: HashMap<VarId, usize> = HashMap::new();
    for block in &func.blocks {
        for stmt in &block.stmts {
            count_reads_stmt(stmt, &mut counts);
        }
        count_reads_terminator(&block.terminator, &mut counts);
    }
    counts
}

fn count_reads_expr(expr: &Expr, counts: &mut HashMap<VarId, usize>) {
    match expr {
        Expr::Var(id) => {
            *counts.entry(*id).or_default() += 1;
        }
        Expr::BinOp { lhs, rhs, .. } => {
            count_reads_expr(lhs, counts);
            count_reads_expr(rhs, counts);
        }
        Expr::UnOp { operand, .. } | Expr::Deref(operand) | Expr::AddrOf(operand) => {
            count_reads_expr(operand, counts);
        }
        Expr::Load { addr, .. } => count_reads_expr(addr, counts),
        Expr::Cast { expr: e, .. } => count_reads_expr(e, counts),
        Expr::Field { base, .. } | Expr::Arrow { base, .. } => {
            count_reads_expr(base, counts);
        }
        Expr::Index { base, index } => {
            count_reads_expr(base, counts);
            count_reads_expr(index, counts);
        }
        Expr::Call { args, .. } => {
            for a in args {
                count_reads_expr(a, counts);
            }
        }
        Expr::Ternary {
            cond,
            then_val,
            else_val,
        } => {
            count_reads_expr(cond, counts);
            count_reads_expr(then_val, counts);
            count_reads_expr(else_val, counts);
        }
        Expr::Const(..) | Expr::Raw(_) => {}
    }
}

fn count_reads_stmt(stmt: &Statement, counts: &mut HashMap<VarId, usize>) {
    match stmt {
        Statement::Assign { expr, .. } => count_reads_expr(expr, counts),
        Statement::Store { addr, value, .. } => {
            count_reads_expr(addr, counts);
            count_reads_expr(value, counts);
        }
        Statement::Call { target, args, .. } => {
            if let CallTarget::Indirect(e) = target {
                count_reads_expr(e, counts);
            }
            for a in args {
                count_reads_expr(a, counts);
            }
        }
        Statement::Return(Some(e)) => count_reads_expr(e, counts),
        Statement::Return(None) | Statement::Comment(_) | Statement::Nop => {}
    }
}

fn count_reads_terminator(term: &Terminator, counts: &mut HashMap<VarId, usize>) {
    if let Terminator::CondBranch { condition, .. } = term {
        count_reads_expr(condition, counts);
    }
}

// ---------------------------------------------------------------------------
// Step 2 — collect single-use definitions
// ---------------------------------------------------------------------------

fn collect_single_use_defs(
    func: &SsaFunction,
    use_counts: &HashMap<VarId, usize>,
) -> HashMap<VarId, Expr> {
    let mut defs = HashMap::new();

    for block in &func.blocks {
        for stmt in &block.stmts {
            if let Statement::Assign { dst, expr } = stmt {
                let uses = use_counts.get(dst).copied().unwrap_or(0);
                let trivial = matches!(expr, Expr::Var(_) | Expr::Const(..) | Expr::Raw(_));
                let shallow_field = matches!(expr, Expr::Arrow { .. } | Expr::Field { .. })
                    && expr_depth(expr) <= 2;
                if (uses == 1 || (uses > 0 && (trivial || shallow_field)))
                    && !matches!(expr, Expr::Call { .. })
                {
                    defs.insert(*dst, expr.clone());
                }
            }
        }
    }
    defs
}

// ---------------------------------------------------------------------------
// Step 3 — filter: which defs are safe and profitable to inline?
// ---------------------------------------------------------------------------

fn expr_depth(expr: &Expr) -> u32 {
    expr_depth_bounded(expr, 0)
}

fn expr_depth_bounded(expr: &Expr, depth: u32) -> u32 {
    if depth > 50 { return depth; } // prevent stack overflow in depth calculation itself
    match expr {
        Expr::BinOp { lhs, rhs, .. } => 1 + expr_depth_bounded(lhs, depth + 1).max(expr_depth_bounded(rhs, depth + 1)),
        Expr::UnOp { operand, .. } | Expr::Deref(operand) | Expr::AddrOf(operand) => {
            1 + expr_depth_bounded(operand, depth + 1)
        }
        Expr::Load { addr, .. } => 1 + expr_depth_bounded(addr, depth + 1),
        Expr::Cast { expr: e, .. } => 1 + expr_depth_bounded(e, depth + 1),
        Expr::Field { base, .. } | Expr::Arrow { base, .. } => 1 + expr_depth_bounded(base, depth + 1),
        Expr::Index { base, index } => 1 + expr_depth_bounded(base, depth + 1).max(expr_depth_bounded(index, depth + 1)),
        Expr::Ternary {
            cond,
            then_val,
            else_val,
        } => {
            1 + expr_depth(cond)
                .max(expr_depth(then_val))
                .max(expr_depth(else_val))
        }
        Expr::Call { args, .. } => {
            1 + args.iter().map(|a| expr_depth(a)).max().unwrap_or(0)
        }
        Expr::Var(_) | Expr::Const(..) | Expr::Raw(_) => 0,
    }
}

/// Returns true if `expr` is "cheap" — always profitable to inline
/// regardless of context (Var, Const, Load, Field, Arrow).
fn is_cheap(expr: &Expr) -> bool {
    matches!(
        expr,
        Expr::Var(_)
            | Expr::Const(..)
            | Expr::Raw(_)
            | Expr::Load { .. }
            | Expr::Field { .. }
            | Expr::Arrow { .. }
    )
}

fn filter_inlinable(mut defs: HashMap<VarId, Expr>) -> HashMap<VarId, Expr> {
    defs.retain(|_, expr| is_cheap(expr) || expr_depth(expr) < MAX_DEPTH);
    defs
}

fn apply_substitutions(func: &mut SsaFunction, inlinable: &HashMap<VarId, Expr>) -> bool {
    let mut changed = false;
    for block in &mut func.blocks {
        for stmt in &mut block.stmts {
            let replacement = substitute_stmt(stmt.clone(), inlinable);
            changed |= replacement != *stmt;
            *stmt = replacement;
        }

        let replacement = substitute_terminator(block.terminator.clone(), inlinable);
        changed |= replacement != block.terminator;
        block.terminator = replacement;
    }

    // The depth limit can leave references to a candidate definition.
    // Count surviving uses before removing any assignments.
    remove_dead_defs(func);
    changed
}

// ---------------------------------------------------------------------------
// Substitution helpers
// ---------------------------------------------------------------------------

fn substitute_expr(expr: Expr, defs: &HashMap<VarId, Expr>) -> Expr {
    substitute_expr_bounded(expr, defs, 0)
}

fn substitute_expr_bounded(
    expr: Expr,
    defs: &HashMap<VarId, Expr>,
    depth: u32,
) -> Expr {
    if depth > 40 {
        return expr;
    }
    match expr {
        Expr::Var(id) => {
            if let Some(replacement) = defs.get(&id) {
                // Check depth limit after substitution.
                let d = expr_depth(replacement);
                if d + depth <= MAX_DEPTH + 4 {
                    // Recursively substitute into the replacement so that
                    // chained single-use defs (v1=a+b; v2=v1*c) resolve
                    // in one pass.
                    substitute_expr_bounded(replacement.clone(), defs, depth + 1)
                } else {
                    Expr::Var(id)
                }
            } else {
                Expr::Var(id)
            }
        }
        Expr::BinOp { op, lhs, rhs } => Expr::BinOp {
            op,
            lhs: Box::new(substitute_expr_bounded(*lhs, defs, depth + 1)),
            rhs: Box::new(substitute_expr_bounded(*rhs, defs, depth + 1)),
        },
        Expr::UnOp { op, operand } => Expr::UnOp {
            op,
            operand: Box::new(substitute_expr_bounded(*operand, defs, depth + 1)),
        },
        Expr::Load { addr, width } => Expr::Load {
            addr: Box::new(substitute_expr_bounded(*addr, defs, depth + 1)),
            width,
        },
        Expr::Cast { ty, expr: inner } => Expr::Cast {
            ty,
            expr: Box::new(substitute_expr_bounded(*inner, defs, depth + 1)),
        },
        Expr::Deref(e) => {
            Expr::Deref(Box::new(substitute_expr_bounded(*e, defs, depth + 1)))
        }
        Expr::AddrOf(e) => {
            Expr::AddrOf(Box::new(substitute_expr_bounded(*e, defs, depth + 1)))
        }
        Expr::Field { base, field } => Expr::Field {
            base: Box::new(substitute_expr_bounded(*base, defs, depth + 1)),
            field,
        },
        Expr::Arrow { base, field } => Expr::Arrow {
            base: Box::new(substitute_expr_bounded(*base, defs, depth + 1)),
            field,
        },
        Expr::Index { base, index } => Expr::Index {
            base: Box::new(substitute_expr_bounded(*base, defs, depth + 1)),
            index: Box::new(substitute_expr_bounded(*index, defs, depth + 1)),
        },
        Expr::Call { name, args } => Expr::Call {
            name,
            args: args
                .into_iter()
                .map(|a| substitute_expr_bounded(a, defs, depth + 1))
                .collect(),
        },
        Expr::Ternary {
            cond,
            then_val,
            else_val,
        } => Expr::Ternary {
            cond: Box::new(substitute_expr_bounded(*cond, defs, depth + 1)),
            then_val: Box::new(substitute_expr_bounded(*then_val, defs, depth + 1)),
            else_val: Box::new(substitute_expr_bounded(*else_val, defs, depth + 1)),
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
        Statement::Call {
            result,
            target,
            args,
        } => {
            let target = match target {
                CallTarget::Indirect(e) => {
                    CallTarget::Indirect(substitute_expr(e, defs))
                }
                other => other,
            };
            Statement::Call {
                result,
                target,
                args: args
                    .into_iter()
                    .map(|a| substitute_expr(a, defs))
                    .collect(),
            }
        }
        Statement::Return(Some(e)) => {
            Statement::Return(Some(substitute_expr(e, defs)))
        }
        other => other,
    }
}

fn substitute_terminator(
    term: Terminator,
    defs: &HashMap<VarId, Expr>,
) -> Terminator {
    match term {
        Terminator::CondBranch {
            condition,
            true_block,
            false_block,
        } => Terminator::CondBranch {
            condition: substitute_expr(condition, defs),
            true_block,
            false_block,
        },
        other => other,
    }
}

// ---------------------------------------------------------------------------
// Dead definition removal
// ---------------------------------------------------------------------------

/// Remove definitions whose result is never read.
/// Truncate any expression deeper than `max_depth` to a Var placeholder.
pub fn clamp_all_exprs(func: &mut SsaFunction, max_depth: u32) {
    for block in &mut func.blocks {
        for stmt in &mut block.stmts {
            match stmt {
                Statement::Assign { expr, .. } => clamp_expr(expr, 0, max_depth),
                Statement::Store { addr, value, .. } => {
                    clamp_expr(addr, 0, max_depth);
                    clamp_expr(value, 0, max_depth);
                }
                Statement::Call { args, .. } => {
                    for a in args { clamp_expr(a, 0, max_depth); }
                }
                Statement::Return(Some(e)) => clamp_expr(e, 0, max_depth),
                _ => {}
            }
        }
    }
}

fn clamp_expr(expr: &mut Expr, depth: u32, max: u32) {
    if depth >= max {
        *expr = Expr::Raw("/* deep */".into());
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

fn remove_dead_defs(func: &mut SsaFunction) {
    let use_counts = count_all_uses(func);

    for block in &mut func.blocks {
        block.stmts.retain(|stmt| {
            match stmt {
                Statement::Assign { dst, expr } => {
                    if use_counts.get(dst).copied().unwrap_or(0) == 0 {
                        // Keep if the expr might have side effects (shouldn't
                        // for Assign, but be safe).
                        matches!(expr, Expr::Call { .. })
                    } else {
                        true
                    }
                }
                _ => true,
            }
        });
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use retent_emit::{SsaBlock, SsaFunction, Terminator};

    fn make_func(stmts: Vec<Statement>, term: Terminator) -> SsaFunction {
        SsaFunction {
            name: "test".into(),
            entry: 0,
            return_type: retent_emit::CType::I32,
            params: vec![],
            locals: vec![],
            blocks: vec![SsaBlock {
                id: 0,
                stmts,
                terminator: term,
            }],
            structs: vec![],
            switch_tables: vec![],
        }
    }

    #[test]
    fn propagate_single_use_var() {
        // v1 = a + b; v2 = v1 * c; return v2  -->  return (a + b) * c
        let stmts = vec![
            Statement::Assign {
                dst: 1,
                expr: Expr::BinOp {
                    op: BinOp::Add,
                    lhs: Box::new(Expr::Var(10)),
                    rhs: Box::new(Expr::Var(11)),
                },
            },
            Statement::Assign {
                dst: 2,
                expr: Expr::BinOp {
                    op: BinOp::Mul,
                    lhs: Box::new(Expr::Var(1)),
                    rhs: Box::new(Expr::Var(12)),
                },
            },
            Statement::Return(Some(Expr::Var(2))),
        ];
        let mut func = make_func(stmts, Terminator::Return);
        propagate(&mut func);

        // v1 and v2 should be inlined; only return remains.
        assert_eq!(func.blocks[0].stmts.len(), 1);
        if let Statement::Return(Some(expr)) = &func.blocks[0].stmts[0] {
            // Should be (a + b) * c
            if let Expr::BinOp {
                op: BinOp::Mul,
                lhs,
                ..
            } = expr
            {
                assert!(matches!(lhs.as_ref(), Expr::BinOp { op: BinOp::Add, .. }));
            } else {
                panic!("expected BinOp::Mul, got {:?}", expr);
            }
        } else {
            panic!("expected Return, got {:?}", func.blocks[0].stmts[0]);
        }
    }

    #[test]
    fn propagate_multi_level() {
        // v1 = a + b; v2 = v1 * c; v3 = v2 - d; return v3
        // Should collapse to: return ((a + b) * c) - d
        let stmts = vec![
            Statement::Assign {
                dst: 1,
                expr: Expr::BinOp {
                    op: BinOp::Add,
                    lhs: Box::new(Expr::Var(10)),
                    rhs: Box::new(Expr::Var(11)),
                },
            },
            Statement::Assign {
                dst: 2,
                expr: Expr::BinOp {
                    op: BinOp::Mul,
                    lhs: Box::new(Expr::Var(1)),
                    rhs: Box::new(Expr::Var(12)),
                },
            },
            Statement::Assign {
                dst: 3,
                expr: Expr::BinOp {
                    op: BinOp::Sub,
                    lhs: Box::new(Expr::Var(2)),
                    rhs: Box::new(Expr::Var(13)),
                },
            },
            Statement::Return(Some(Expr::Var(3))),
        ];
        let mut func = make_func(stmts, Terminator::Return);
        propagate(&mut func);

        // Should collapse to a single return statement.
        assert_eq!(func.blocks[0].stmts.len(), 1);
        assert!(matches!(func.blocks[0].stmts[0], Statement::Return(_)));
    }

    #[test]
    fn depth_limited_substitution_keeps_the_definition() {
        let mut use_expr = Expr::Var(1);
        for _ in 0..9 {
            use_expr = Expr::Cast {
                ty: retent_emit::CType::U64,
                expr: Box::new(use_expr),
            };
        }
        let stmts = vec![
            Statement::Assign {
                dst: 1,
                expr: Expr::Var(10),
            },
            Statement::Return(Some(use_expr)),
        ];
        let mut func = make_func(stmts, Terminator::Return);
        propagate(&mut func);
        assert!(matches!(func.blocks[0].stmts[0], Statement::Assign { dst: 1, .. }));
    }

    #[test]
    fn propagate_call_result() {
        // The branch must use the result of the original call.
        let stmts = vec![Statement::Call {
            result: Some(1),
            target: CallTarget::Direct("strlen".into()),
            args: vec![Expr::Var(10)],
        }];
        let term = Terminator::CondBranch {
            condition: Expr::BinOp {
                op: BinOp::CmpEq,
                lhs: Box::new(Expr::Var(1)),
                rhs: Box::new(Expr::Const(0, 64)),
            },
            true_block: 1,
            false_block: 2,
        };
        let mut func = make_func(stmts, term);
        propagate(&mut func);

        assert_eq!(func.blocks[0].stmts.len(), 1);
        if let Statement::Call { result, .. } = &func.blocks[0].stmts[0] {
            assert_eq!(*result, Some(1));
        } else {
            panic!("expected Call statement");
        }
        if let Terminator::CondBranch { condition, .. } = &func.blocks[0].terminator {
            if let Expr::BinOp { lhs, .. } = condition {
                assert!(matches!(lhs.as_ref(), Expr::Var(1)));
            } else {
                panic!("expected BinOp in condition");
            }
        } else {
            panic!("expected CondBranch");
        }
    }

    #[test]
    fn no_propagate_multi_use() {
        // v1 = a + b; v2 = v1 * c; v3 = v1 - d; return v2
        // v1 has 2 uses — should NOT be inlined.
        // v3 is dead (unused) so it gets removed, but v1 stays (2 uses).
        let stmts = vec![
            Statement::Assign {
                dst: 1,
                expr: Expr::BinOp {
                    op: BinOp::Add,
                    lhs: Box::new(Expr::Var(10)),
                    rhs: Box::new(Expr::Var(11)),
                },
            },
            Statement::Assign {
                dst: 2,
                expr: Expr::BinOp {
                    op: BinOp::Mul,
                    lhs: Box::new(Expr::Var(1)),
                    rhs: Box::new(Expr::Var(12)),
                },
            },
            Statement::Assign {
                dst: 3,
                expr: Expr::BinOp {
                    op: BinOp::Sub,
                    lhs: Box::new(Expr::Var(1)),
                    rhs: Box::new(Expr::Var(13)),
                },
            },
            Statement::Return(Some(Expr::BinOp {
                op: BinOp::Add,
                lhs: Box::new(Expr::Var(2)),
                rhs: Box::new(Expr::Var(3)),
            })),
        ];
        let mut func = make_func(stmts, Terminator::Return);
        propagate(&mut func);

        // v1 has 2 uses — it stays. v2 and v3 have 1 use each so they
        // get inlined into the return. That leaves v1 def + return.
        assert_eq!(func.blocks[0].stmts.len(), 2);
        // First stmt should still be v1 = a + b
        assert!(matches!(func.blocks[0].stmts[0], Statement::Assign { dst: 1, .. }));
    }
}
