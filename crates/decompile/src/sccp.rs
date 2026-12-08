//! Sparse Conditional Constant Propagation (SCCP).
//!
//! Textbook SCCP (Cooper & Torczon, Ch. 10): propagate constants through
//! the SSA graph and eliminate dead branches.  Runs before the condense
//! pass so that later stages see simpler expressions.
//!
//! Algorithm:
//! 1. Initialize all SSA values as TOP (unknown).
//! 2. Put the entry block on the CFG worklist.
//! 3. For each reachable block, evaluate each instruction:
//!    - If all operands are constants, fold to a constant.
//!    - If the result changes from TOP to a constant, add all uses to the
//!      SSA worklist.
//! 4. For conditional branches with constant conditions, mark only the
//!    taken edge as executable.
//! 5. Repeat until both worklists are empty.
//! 6. Rewrite: replace expressions with their constant values, convert
//!    resolved conditional branches to unconditional, and remove
//!    unreachable blocks.

use std::collections::{HashMap, HashSet, VecDeque};

use retent_emit::{BinOp, Expr, SsaBlock, SsaFunction, Statement, Terminator, UnOp};
use retent_types::VarId;

// ---------------------------------------------------------------------------
// Lattice
// ---------------------------------------------------------------------------

/// The three-level lattice for SCCP: Top > Const > Bottom.
///
/// - `Top`: no information yet (the value has not been reached).
/// - `Const`: the value is a known constant (value, width in bits).
/// - `Bottom`: the value is overdefined -- not a single constant.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Lattice {
    Top,
    Const(u64, u16),
    Bottom,
}

impl Lattice {
    /// Meet two lattice values.  The meet moves *down* the lattice:
    /// Top /\ x = x,  Const(a) /\ Const(a) = Const(a),
    /// otherwise Bottom.
    fn meet(self, other: Lattice) -> Lattice {
        match (self, other) {
            (Lattice::Top, x) | (x, Lattice::Top) => x,
            (Lattice::Const(a, wa), Lattice::Const(b, wb)) if a == b && wa == wb => {
                Lattice::Const(a, wa)
            }
            _ => Lattice::Bottom,
        }
    }
}

// ---------------------------------------------------------------------------
// Use-def bookkeeping
// ---------------------------------------------------------------------------

/// For each VarId, the set of (block_index, stmt_index) that *use* it.
type UseMap = HashMap<VarId, Vec<(usize, usize)>>;

/// For each VarId, the set of block indices whose *terminator* uses it.
type TermUseMap = HashMap<VarId, Vec<usize>>;

/// Collect every Var reference inside an expression.
fn collect_vars(expr: &Expr, out: &mut Vec<VarId>) {
    match expr {
        Expr::Var(id) => out.push(*id),
        Expr::Const(_, _) | Expr::Raw(_) => {}
        Expr::BinOp { lhs, rhs, .. } => {
            collect_vars(lhs, out);
            collect_vars(rhs, out);
        }
        Expr::UnOp { operand, .. } => collect_vars(operand, out),
        Expr::Load { addr, .. } => collect_vars(addr, out),
        Expr::Cast { expr, .. } => collect_vars(expr, out),
        Expr::Deref(e) | Expr::AddrOf(e) => collect_vars(e, out),
        Expr::Field { base, .. } | Expr::Arrow { base, .. } => collect_vars(base, out),
        Expr::Index { base, index } => {
            collect_vars(base, out);
            collect_vars(index, out);
        }
        Expr::Call { args, .. } => {
            for a in args {
                collect_vars(a, out);
            }
        }
        Expr::Ternary {
            cond,
            then_val,
            else_val,
        } => {
            collect_vars(cond, out);
            collect_vars(then_val, out);
            collect_vars(else_val, out);
        }
    }
}

/// Build the use-map (which statements read a given VarId) and
/// the terminator use-map.
fn build_use_maps(blocks: &[SsaBlock]) -> (UseMap, TermUseMap) {
    let mut uses: UseMap = HashMap::new();
    let mut term_uses: TermUseMap = HashMap::new();

    for (bi, block) in blocks.iter().enumerate() {
        for (si, stmt) in block.stmts.iter().enumerate() {
            let mut vars = Vec::new();
            match stmt {
                Statement::Assign { expr, .. } => collect_vars(expr, &mut vars),
                Statement::Store { addr, value, .. } => {
                    collect_vars(addr, &mut vars);
                    collect_vars(value, &mut vars);
                }
                Statement::Call { args, target, .. } => {
                    for a in args {
                        collect_vars(a, &mut vars);
                    }
                    if let retent_emit::CallTarget::Indirect(e) = target {
                        collect_vars(e, &mut vars);
                    }
                }
                Statement::Return(Some(e)) => collect_vars(e, &mut vars),
                _ => {}
            }
            for v in vars {
                uses.entry(v).or_default().push((bi, si));
            }
        }
        // Terminator
        if let Terminator::CondBranch { condition, .. } = &block.terminator {
            let mut vars = Vec::new();
            collect_vars(condition, &mut vars);
            for v in vars {
                term_uses.entry(v).or_default().push(bi);
            }
        }
    }

    (uses, term_uses)
}

// ---------------------------------------------------------------------------
// Constant evaluation
// ---------------------------------------------------------------------------

/// Try to evaluate an expression to a constant given the current lattice.
/// Returns `None` if any operand is Bottom or not yet Const.
fn eval_expr(expr: &Expr, lattice: &HashMap<VarId, Lattice>) -> Option<(u64, u16)> {
    match expr {
        Expr::Const(v, w) => Some((*v, *w)),

        Expr::Var(id) => match lattice.get(id) {
            Some(Lattice::Const(v, w)) => Some((*v, *w)),
            _ => None,
        },

        Expr::BinOp { op, lhs, rhs } => {
            let (lv, lw) = eval_expr(lhs, lattice)?;
            let (rv, rw) = eval_expr(rhs, lattice)?;
            let w = lw.max(rw);
            let result = eval_binop(*op, lv, rv, w)?;
            Some((result, w))
        }

        Expr::UnOp { op, operand } => {
            let (v, w) = eval_expr(operand, lattice)?;
            let result = eval_unop(*op, v, w)?;
            Some((result, w))
        }

        Expr::Cast { ty, expr } => {
            let (v, _) = eval_expr(expr, lattice)?;
            let w = ty.width_bits().unwrap_or(64);
            // Truncate to the target width.
            let masked = if w >= 64 { v } else { v & ((1u64 << w) - 1) };
            Some((masked, w))
        }

        // Loads, calls, derefs -- cannot evaluate statically.
        _ => None,
    }
}

/// Evaluate a binary operation on two constants.
fn eval_binop(op: BinOp, lhs: u64, rhs: u64, width: u16) -> Option<u64> {
    let mask = if width >= 64 {
        u64::MAX
    } else {
        (1u64 << width) - 1
    };
    let result = match op {
        BinOp::Add => lhs.wrapping_add(rhs) & mask,
        BinOp::Sub => lhs.wrapping_sub(rhs) & mask,
        BinOp::Mul => lhs.wrapping_mul(rhs) & mask,
        BinOp::DivU => {
            if rhs == 0 {
                return None;
            }
            lhs / rhs
        }
        BinOp::DivS => {
            if rhs == 0 {
                return None;
            }
            // Signed division: sign-extend to i64.
            let sl = sign_extend(lhs, width);
            let sr = sign_extend(rhs, width);
            ((sl.wrapping_div(sr)) as u64) & mask
        }
        BinOp::RemU => {
            if rhs == 0 {
                return None;
            }
            lhs % rhs
        }
        BinOp::RemS => {
            if rhs == 0 {
                return None;
            }
            let sl = sign_extend(lhs, width);
            let sr = sign_extend(rhs, width);
            ((sl.wrapping_rem(sr)) as u64) & mask
        }
        BinOp::And => lhs & rhs,
        BinOp::Or => lhs | rhs,
        BinOp::Xor => lhs ^ rhs,
        BinOp::Shl => {
            if rhs >= width as u64 {
                0
            } else {
                (lhs << rhs) & mask
            }
        }
        BinOp::ShrU => {
            let masked_lhs = lhs & mask;
            if rhs >= width as u64 {
                0
            } else {
                masked_lhs >> rhs
            }
        }
        BinOp::ShrS => {
            let sl = sign_extend(lhs, width);
            if rhs >= 64 {
                if sl < 0 { mask } else { 0 }
            } else {
                ((sl >> rhs) as u64) & mask
            }
        }

        // Comparisons return 0 or 1.
        BinOp::CmpEq => bool_to_u64(lhs == rhs),
        BinOp::CmpNe => bool_to_u64(lhs != rhs),
        BinOp::CmpLtU => bool_to_u64(lhs < rhs),
        BinOp::CmpLeU => bool_to_u64(lhs <= rhs),
        BinOp::CmpGtU => bool_to_u64(lhs > rhs),
        BinOp::CmpGeU => bool_to_u64(lhs >= rhs),
        BinOp::CmpLtS => bool_to_u64(sign_extend(lhs, width) < sign_extend(rhs, width)),
        BinOp::CmpLeS => bool_to_u64(sign_extend(lhs, width) <= sign_extend(rhs, width)),
        BinOp::CmpGtS => bool_to_u64(sign_extend(lhs, width) > sign_extend(rhs, width)),
        BinOp::CmpGeS => bool_to_u64(sign_extend(lhs, width) >= sign_extend(rhs, width)),
        BinOp::LogicAnd => bool_to_u64(lhs != 0 && rhs != 0),
        BinOp::LogicOr => bool_to_u64(lhs != 0 || rhs != 0),
    };
    Some(result)
}

/// Evaluate a unary operation on a constant.
fn eval_unop(op: UnOp, val: u64, width: u16) -> Option<u64> {
    let mask = if width >= 64 {
        u64::MAX
    } else {
        (1u64 << width) - 1
    };
    let result = match op {
        UnOp::Neg => (0u64.wrapping_sub(val)) & mask,
        UnOp::Not => (!val) & mask,
        UnOp::LogicNot => bool_to_u64(val == 0),
    };
    Some(result)
}

fn sign_extend(val: u64, width: u16) -> i64 {
    if width >= 64 {
        val as i64
    } else {
        let shift = 64 - width;
        ((val << shift) as i64) >> shift
    }
}

fn bool_to_u64(b: bool) -> u64 {
    if b { 1 } else { 0 }
}

// ---------------------------------------------------------------------------
// SCCP solver
// ---------------------------------------------------------------------------

struct SccpSolver {
    /// Lattice value for every VarId we have seen.
    lattice: HashMap<VarId, Lattice>,
    /// Which blocks are executable (reachable).
    reachable: HashSet<usize>,
    /// Which edges (from_block, to_block) are executable.
    exec_edges: HashSet<(usize, usize)>,
    /// CFG worklist: block indices to visit.
    cfg_worklist: VecDeque<usize>,
    /// SSA worklist: VarIds whose lattice value changed -- re-evaluate
    /// all statements that use them.
    ssa_worklist: VecDeque<VarId>,
}

impl SccpSolver {
    fn new() -> Self {
        Self {
            lattice: HashMap::new(),
            reachable: HashSet::new(),
            exec_edges: HashSet::new(),
            cfg_worklist: VecDeque::new(),
            ssa_worklist: VecDeque::new(),
        }
    }

    /// Get the lattice value for a VarId.  Defaults to Top.
    fn get(&self, id: VarId) -> Lattice {
        self.lattice.get(&id).copied().unwrap_or(Lattice::Top)
    }

    /// Update the lattice for `id`.  Returns true if the value changed.
    fn update(&mut self, id: VarId, new_val: Lattice) -> bool {
        let old = self.get(id);
        let met = old.meet(new_val);
        if met != old {
            self.lattice.insert(id, met);
            true
        } else {
            false
        }
    }

    /// Evaluate a statement and update the lattice.  Returns the dst VarId
    /// if the lattice changed (so callers can push uses onto the SSA worklist).
    fn eval_stmt(&mut self, stmt: &Statement) -> Option<VarId> {
        match stmt {
            Statement::Assign { dst, expr } => {
                let new_val = match eval_expr(expr, &self.lattice) {
                    Some((v, w)) => Lattice::Const(v, w),
                    None => {
                        // Check if any operand is Bottom -> this goes Bottom.
                        // If all operands are still Top, leave as Top.
                        if any_operand_bottom(expr, &self.lattice) {
                            Lattice::Bottom
                        } else {
                            // Some operand is Top, some might be Const.
                            // If there's a non-const non-top, it's Bottom.
                            if any_operand_non_const(expr, &self.lattice) {
                                Lattice::Bottom
                            } else {
                                // All operands are either Top or Const but we
                                // couldn't evaluate (e.g. load).  Mark Bottom
                                // for safety since loads etc. aren't foldable.
                                if is_pure_expr(expr) {
                                    Lattice::Top
                                } else {
                                    Lattice::Bottom
                                }
                            }
                        }
                    }
                };
                if self.update(*dst, new_val) {
                    Some(*dst)
                } else {
                    None
                }
            }
            Statement::Call { result: Some(dst), .. } => {
                // Calls produce unknown values.
                if self.update(*dst, Lattice::Bottom) {
                    Some(*dst)
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    /// Run the solver on the function's blocks.
    fn solve(&mut self, blocks: &[SsaBlock], use_map: &UseMap, term_use_map: &TermUseMap) {
        // Seed: entry block is reachable.
        if !blocks.is_empty() {
            self.cfg_worklist.push_back(0);
        }

        loop {
            // Process CFG worklist items.
            while let Some(bi) = self.cfg_worklist.pop_front() {
                if bi >= blocks.len() {
                    continue;
                }
                let first_visit = self.reachable.insert(bi);
                if !first_visit {
                    continue;
                }

                let block = &blocks[bi];

                // Evaluate every statement in the newly reachable block.
                for stmt in &block.stmts {
                    if let Some(changed_var) = self.eval_stmt(stmt) {
                        self.ssa_worklist.push_back(changed_var);
                    }
                }

                // Process the terminator to discover successor edges.
                self.process_terminator(bi, block, blocks.len());
            }

            // Process SSA worklist items.
            if let Some(var) = self.ssa_worklist.pop_front() {
                // Re-evaluate every statement that uses this variable,
                // but only if the statement is in a reachable block.
                if let Some(locs) = use_map.get(&var) {
                    for &(bi, si) in locs {
                        if self.reachable.contains(&bi) && bi < blocks.len() {
                            let block = &blocks[bi];
                            if si < block.stmts.len() {
                                if let Some(changed) = self.eval_stmt(&block.stmts[si]) {
                                    self.ssa_worklist.push_back(changed);
                                }
                            }
                        }
                    }
                }
                // Re-evaluate any terminator that uses this variable.
                if let Some(term_blocks) = term_use_map.get(&var) {
                    for &bi in term_blocks {
                        if self.reachable.contains(&bi) && bi < blocks.len() {
                            self.process_terminator(bi, &blocks[bi], blocks.len());
                        }
                    }
                }
                continue;
            }

            // Both worklists empty.
            break;
        }
    }

    /// Examine a block's terminator and add successor edges / blocks.
    fn process_terminator(&mut self, bi: usize, block: &SsaBlock, num_blocks: usize) {
        match &block.terminator {
            Terminator::Branch(target) => {
                self.add_edge(bi, *target as usize, num_blocks);
            }
            Terminator::CondBranch {
                condition,
                true_block,
                false_block,
            } => {
                match eval_expr(condition, &self.lattice) {
                    Some((0, _)) => {
                        // Condition is false: only the false edge is executable.
                        self.add_edge(bi, *false_block as usize, num_blocks);
                    }
                    Some(_) => {
                        // Condition is true (non-zero): only the true edge.
                        self.add_edge(bi, *true_block as usize, num_blocks);
                    }
                    None => {
                        // Cannot resolve: both edges are executable.
                        self.add_edge(bi, *true_block as usize, num_blocks);
                        self.add_edge(bi, *false_block as usize, num_blocks);
                    }
                }
            }
            Terminator::Return | Terminator::Unreachable => {
                // No successors.
            }
        }
    }

    fn add_edge(&mut self, from: usize, to: usize, num_blocks: usize) {
        if to >= num_blocks {
            return;
        }
        if self.exec_edges.insert((from, to)) {
            // New edge: if the target block hasn't been visited, add it.
            if !self.reachable.contains(&to) {
                self.cfg_worklist.push_back(to);
            }
        }
    }
}

/// Returns true if the expression is "pure" -- evaluable when all operands
/// are known, with no side effects.
fn is_pure_expr(expr: &Expr) -> bool {
    match expr {
        Expr::Const(_, _) | Expr::Var(_) | Expr::Raw(_) => true,
        Expr::BinOp { lhs, rhs, .. } => is_pure_expr(lhs) && is_pure_expr(rhs),
        Expr::UnOp { operand, .. } => is_pure_expr(operand),
        Expr::Cast { expr, .. } => is_pure_expr(expr),
        // Loads, derefs, calls, etc. are not pure.
        _ => false,
    }
}

/// Returns true if any Var operand inside `expr` is Bottom in the lattice.
fn any_operand_bottom(expr: &Expr, lattice: &HashMap<VarId, Lattice>) -> bool {
    match expr {
        Expr::Var(id) => matches!(lattice.get(id), Some(Lattice::Bottom)),
        Expr::Const(_, _) | Expr::Raw(_) => false,
        Expr::BinOp { lhs, rhs, .. } => {
            any_operand_bottom(lhs, lattice) || any_operand_bottom(rhs, lattice)
        }
        Expr::UnOp { operand, .. } => any_operand_bottom(operand, lattice),
        Expr::Cast { expr, .. } => any_operand_bottom(expr, lattice),
        Expr::Deref(e) | Expr::AddrOf(e) => any_operand_bottom(e, lattice),
        Expr::Load { addr, .. } => any_operand_bottom(addr, lattice),
        Expr::Field { base, .. } | Expr::Arrow { base, .. } => any_operand_bottom(base, lattice),
        Expr::Index { base, index } => {
            any_operand_bottom(base, lattice) || any_operand_bottom(index, lattice)
        }
        Expr::Call { args, .. } => args.iter().any(|a| any_operand_bottom(a, lattice)),
        Expr::Ternary {
            cond,
            then_val,
            else_val,
        } => {
            any_operand_bottom(cond, lattice)
                || any_operand_bottom(then_val, lattice)
                || any_operand_bottom(else_val, lattice)
        }
    }
}

/// Returns true if any Var operand is non-const (Bottom).
/// Unlike `any_operand_bottom`, this returns false if all operands are
/// either Top or Const.
fn any_operand_non_const(expr: &Expr, lattice: &HashMap<VarId, Lattice>) -> bool {
    any_operand_bottom(expr, lattice)
}

// ---------------------------------------------------------------------------
// Rewrite phase
// ---------------------------------------------------------------------------

/// Simplify algebraic identity operations after constant substitution.
/// E.g. `0 + x -> x`, `x - 0 -> x`, `1 * x -> x`, `x * 1 -> x`,
/// `x & x -> x`, `x ^ 0 -> x`, `x | 0 -> x`.
fn simplify_identity(op: BinOp, lhs: Expr, rhs: Expr) -> Expr {
    // rhs is Const(0, _)
    if let Expr::Const(0, _) = &rhs {
        match op {
            BinOp::Add | BinOp::Sub | BinOp::Or | BinOp::Xor
            | BinOp::Shl | BinOp::ShrU | BinOp::ShrS => return lhs,
            _ => {}
        }
    }
    // lhs is Const(0, _)
    if let Expr::Const(0, _) = &lhs {
        match op {
            BinOp::Add | BinOp::Or | BinOp::Xor => return rhs,
            BinOp::Mul | BinOp::And | BinOp::Shl | BinOp::ShrU | BinOp::ShrS => {
                return lhs; // 0 * x = 0, 0 & x = 0, 0 << x = 0
            }
            _ => {}
        }
    }
    // rhs is Const(1, _)
    if let Expr::Const(1, _) = &rhs {
        match op {
            BinOp::Mul | BinOp::DivU | BinOp::DivS => return lhs,
            _ => {}
        }
    }
    // lhs is Const(1, _)
    if let Expr::Const(1, _) = &lhs {
        match op {
            BinOp::Mul => return rhs,
            _ => {}
        }
    }
    Expr::BinOp {
        op,
        lhs: Box::new(lhs),
        rhs: Box::new(rhs),
    }
}

/// Substitute known constants into an expression.
fn substitute_consts(expr: &Expr, lattice: &HashMap<VarId, Lattice>) -> Expr {
    match expr {
        Expr::Var(id) => match lattice.get(id) {
            Some(Lattice::Const(v, w)) => Expr::Const(*v, *w),
            _ => expr.clone(),
        },

        Expr::BinOp { op, lhs, rhs } => {
            let new_lhs = substitute_consts(lhs, lattice);
            let new_rhs = substitute_consts(rhs, lattice);
            // Try to fold the entire thing.
            if let (Expr::Const(lv, lw), Expr::Const(rv, rw)) = (&new_lhs, &new_rhs) {
                let w = (*lw).max(*rw);
                if let Some(result) = eval_binop(*op, *lv, *rv, w) {
                    return Expr::Const(result, w);
                }
            }
            // Try algebraic identity simplification.
            simplify_identity(*op, new_lhs, new_rhs)
        }

        Expr::UnOp { op, operand } => {
            let new_op = substitute_consts(operand, lattice);
            if let Expr::Const(v, w) = &new_op {
                if let Some(result) = eval_unop(*op, *v, *w) {
                    return Expr::Const(result, *w);
                }
            }
            Expr::UnOp {
                op: *op,
                operand: Box::new(new_op),
            }
        }

        Expr::Cast { ty, expr: inner } => {
            let new_inner = substitute_consts(inner, lattice);
            if let Expr::Const(v, _) = &new_inner {
                let w = ty.width_bits().unwrap_or(64);
                let masked = if w >= 64 { *v } else { *v & ((1u64 << w) - 1) };
                return Expr::Const(masked, w);
            }
            Expr::Cast {
                ty: ty.clone(),
                expr: Box::new(new_inner),
            }
        }

        Expr::Load { addr, width } => {
            let new_addr = substitute_consts(addr, lattice);
            Expr::Load {
                addr: Box::new(new_addr),
                width: *width,
            }
        }

        Expr::Deref(inner) => {
            Expr::Deref(Box::new(substitute_consts(inner, lattice)))
        }

        Expr::AddrOf(inner) => {
            Expr::AddrOf(Box::new(substitute_consts(inner, lattice)))
        }

        Expr::Field { base, field } => Expr::Field {
            base: Box::new(substitute_consts(base, lattice)),
            field: field.clone(),
        },

        Expr::Arrow { base, field } => Expr::Arrow {
            base: Box::new(substitute_consts(base, lattice)),
            field: field.clone(),
        },

        Expr::Index { base, index } => Expr::Index {
            base: Box::new(substitute_consts(base, lattice)),
            index: Box::new(substitute_consts(index, lattice)),
        },

        Expr::Call { name, args } => Expr::Call {
            name: name.clone(),
            args: args.iter().map(|a| substitute_consts(a, lattice)).collect(),
        },

        Expr::Ternary {
            cond,
            then_val,
            else_val,
        } => {
            let new_cond = substitute_consts(cond, lattice);
            // If the condition is now a constant, simplify.
            if let Expr::Const(v, _) = &new_cond {
                return if *v != 0 {
                    substitute_consts(then_val, lattice)
                } else {
                    substitute_consts(else_val, lattice)
                };
            }
            Expr::Ternary {
                cond: Box::new(new_cond),
                then_val: Box::new(substitute_consts(then_val, lattice)),
                else_val: Box::new(substitute_consts(else_val, lattice)),
            }
        }

        Expr::Const(_, _) | Expr::Raw(_) => expr.clone(),
    }
}

/// Rewrite the function in place using the solved lattice.
fn rewrite(func: &mut SsaFunction, solver: &SccpSolver) {
    let lattice = &solver.lattice;

    // Phase 1: Substitute constants into all reachable blocks.
    for (bi, block) in func.blocks.iter_mut().enumerate() {
        if !solver.reachable.contains(&bi) {
            continue;
        }

        // Rewrite statements.
        for stmt in block.stmts.iter_mut() {
            match stmt {
                Statement::Assign { dst, expr } => {
                    // If the destination itself is a known constant, replace
                    // the whole RHS with that constant.
                    if let Some(Lattice::Const(v, w)) = lattice.get(dst) {
                        *expr = Expr::Const(*v, *w);
                    } else {
                        *expr = substitute_consts(expr, lattice);
                    }
                }
                Statement::Store { addr, value, .. } => {
                    *addr = substitute_consts(addr, lattice);
                    *value = substitute_consts(value, lattice);
                }
                Statement::Call { args, .. } => {
                    for arg in args.iter_mut() {
                        *arg = substitute_consts(arg, lattice);
                    }
                }
                Statement::Return(Some(expr)) => {
                    *expr = substitute_consts(expr, lattice);
                }
                _ => {}
            }
        }

        // Rewrite terminator: resolve conditional branches.
        match &block.terminator {
            Terminator::CondBranch {
                condition,
                true_block,
                false_block,
            } => {
                let new_cond = substitute_consts(condition, lattice);
                match &new_cond {
                    Expr::Const(0, _) => {
                        block.terminator = Terminator::Branch(*false_block);
                    }
                    Expr::Const(_, _) => {
                        block.terminator = Terminator::Branch(*true_block);
                    }
                    _ => {
                        block.terminator = Terminator::CondBranch {
                            condition: new_cond,
                            true_block: *true_block,
                            false_block: *false_block,
                        };
                    }
                }
            }
            _ => {}
        }
    }

    // Phase 2: Remove unreachable blocks.
    // We must keep block indices stable for successors that are stored as
    // BlockId (u32) values.  Instead of removing, we clear unreachable
    // blocks to empty + Unreachable terminator, then strip trailing
    // unreachable blocks.
    //
    // Build the set of blocks still targeted by any reachable terminator.
    let mut referenced: HashSet<usize> = HashSet::new();
    referenced.insert(0); // entry is always referenced
    for (bi, block) in func.blocks.iter().enumerate() {
        if !solver.reachable.contains(&bi) {
            continue;
        }
        match &block.terminator {
            Terminator::Branch(t) => {
                referenced.insert(*t as usize);
            }
            Terminator::CondBranch {
                true_block,
                false_block,
                ..
            } => {
                referenced.insert(*true_block as usize);
                referenced.insert(*false_block as usize);
            }
            _ => {}
        }
    }

    for (bi, block) in func.blocks.iter_mut().enumerate() {
        if !solver.reachable.contains(&bi) && !referenced.contains(&bi) && block.stmts.is_empty() {
            block.terminator = Terminator::Unreachable;
        }
    }

    // Strip trailing empty unreachable blocks.
    while func.blocks.len() > 1 {
        let last = func.blocks.last().unwrap();
        if last.stmts.is_empty() && matches!(last.terminator, Terminator::Unreachable) {
            func.blocks.pop();
        } else {
            break;
        }
    }
}

// ---------------------------------------------------------------------------
// Public entry point
// ---------------------------------------------------------------------------

/// Run Sparse Conditional Constant Propagation on `func`.
///
/// This folds constant expressions, eliminates dead branches whose
/// condition is statically known, and removes unreachable blocks.
pub fn propagate(func: &mut SsaFunction) {
    if func.blocks.is_empty() {
        return;
    }

    let (use_map, term_use_map) = build_use_maps(&func.blocks);

    let mut solver = SccpSolver::new();

    // Seed the lattice with constants already present in statements.
    // Walk every block and find `Assign { dst, Const(v, w) }`.
    for block in &func.blocks {
        for stmt in &block.stmts {
            if let Statement::Assign { dst, expr: Expr::Const(v, w) } = stmt {
                solver.lattice.insert(*dst, Lattice::Const(*v, *w));
            }
        }
    }

    solver.solve(&func.blocks, &use_map, &term_use_map);
    rewrite(func, &solver);
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use retent_emit::{CallTarget, SsaBlock, SsaFunction, CType};

    fn make_func(blocks: Vec<SsaBlock>) -> SsaFunction {
        SsaFunction {
            name: "test".to_owned(),
            entry: 0x1000,
            return_type: CType::I32,
            params: vec![],
            locals: vec![],
            blocks,
            structs: vec![],
            switch_tables: vec![],
        }
    }

    #[test]
    fn fold_const_binop() {
        // v1 = 3; v2 = 5; v3 = v1 + v2  =>  v3 = 8
        let blocks = vec![SsaBlock {
            id: 0,
            stmts: vec![
                Statement::Assign {
                    dst: 1,
                    expr: Expr::Const(3, 32),
                },
                Statement::Assign {
                    dst: 2,
                    expr: Expr::Const(5, 32),
                },
                Statement::Assign {
                    dst: 3,
                    expr: Expr::BinOp {
                        op: BinOp::Add,
                        lhs: Box::new(Expr::Var(1)),
                        rhs: Box::new(Expr::Var(2)),
                    },
                },
            ],
            terminator: Terminator::Return,
        }];
        let mut func = make_func(blocks);
        propagate(&mut func);

        // v3 should now be Const(8, 32).
        if let Statement::Assign { expr, .. } = &func.blocks[0].stmts[2] {
            assert_eq!(*expr, Expr::Const(8, 32));
        } else {
            panic!("expected assignment");
        }
    }

    #[test]
    fn fold_cond_branch_true() {
        // v1 = 1; if (v1) goto B1 else goto B2
        //  => goto B1, B2 unreachable
        let blocks = vec![
            SsaBlock {
                id: 0,
                stmts: vec![Statement::Assign {
                    dst: 1,
                    expr: Expr::Const(1, 8),
                }],
                terminator: Terminator::CondBranch {
                    condition: Expr::Var(1),
                    true_block: 1,
                    false_block: 2,
                },
            },
            SsaBlock {
                id: 1,
                stmts: vec![],
                terminator: Terminator::Return,
            },
            SsaBlock {
                id: 2,
                stmts: vec![],
                terminator: Terminator::Return,
            },
        ];
        let mut func = make_func(blocks);
        propagate(&mut func);

        // Block 0 should now be Branch(1).
        assert!(
            matches!(func.blocks[0].terminator, Terminator::Branch(1)),
            "expected unconditional branch to block 1, got {:?}",
            func.blocks[0].terminator
        );
    }

    #[test]
    fn fold_cond_branch_false() {
        // v1 = 5; v2 = 5; v3 = (v1 > v2);  if (v3) goto B1 else B2
        //  => v3 = 0, goto B2
        let blocks = vec![
            SsaBlock {
                id: 0,
                stmts: vec![
                    Statement::Assign {
                        dst: 1,
                        expr: Expr::Const(5, 32),
                    },
                    Statement::Assign {
                        dst: 2,
                        expr: Expr::Const(5, 32),
                    },
                    Statement::Assign {
                        dst: 3,
                        expr: Expr::BinOp {
                            op: BinOp::CmpGtU,
                            lhs: Box::new(Expr::Var(1)),
                            rhs: Box::new(Expr::Var(2)),
                        },
                    },
                ],
                terminator: Terminator::CondBranch {
                    condition: Expr::Var(3),
                    true_block: 1,
                    false_block: 2,
                },
            },
            SsaBlock {
                id: 1,
                stmts: vec![],
                terminator: Terminator::Return,
            },
            SsaBlock {
                id: 2,
                stmts: vec![],
                terminator: Terminator::Return,
            },
        ];
        let mut func = make_func(blocks);
        propagate(&mut func);

        assert!(
            matches!(func.blocks[0].terminator, Terminator::Branch(2)),
            "expected unconditional branch to block 2, got {:?}",
            func.blocks[0].terminator
        );
    }

    #[test]
    fn propagate_through_chain() {
        // v1 = 10; v2 = v1 + 5; v3 = v2 * 2  =>  v3 = 30
        let blocks = vec![SsaBlock {
            id: 0,
            stmts: vec![
                Statement::Assign {
                    dst: 1,
                    expr: Expr::Const(10, 32),
                },
                Statement::Assign {
                    dst: 2,
                    expr: Expr::BinOp {
                        op: BinOp::Add,
                        lhs: Box::new(Expr::Var(1)),
                        rhs: Box::new(Expr::Const(5, 32)),
                    },
                },
                Statement::Assign {
                    dst: 3,
                    expr: Expr::BinOp {
                        op: BinOp::Mul,
                        lhs: Box::new(Expr::Var(2)),
                        rhs: Box::new(Expr::Const(2, 32)),
                    },
                },
            ],
            terminator: Terminator::Return,
        }];
        let mut func = make_func(blocks);
        propagate(&mut func);

        if let Statement::Assign { expr, .. } = &func.blocks[0].stmts[2] {
            assert_eq!(*expr, Expr::Const(30, 32));
        } else {
            panic!("expected assignment");
        }
    }

    #[test]
    fn unreachable_block_removed() {
        // Block 0: goto B1
        // Block 1: return
        // Block 2: (dead) return
        let blocks = vec![
            SsaBlock {
                id: 0,
                stmts: vec![],
                terminator: Terminator::Branch(1),
            },
            SsaBlock {
                id: 1,
                stmts: vec![],
                terminator: Terminator::Return,
            },
            SsaBlock {
                id: 2,
                stmts: vec![],
                terminator: Terminator::Return,
            },
        ];
        let mut func = make_func(blocks);
        propagate(&mut func);

        // Block 2 should be stripped (trailing unreachable).
        assert_eq!(func.blocks.len(), 2);
    }

    #[test]
    fn empty_function() {
        let mut func = make_func(vec![]);
        propagate(&mut func);
        assert!(func.blocks.is_empty());
    }
}
