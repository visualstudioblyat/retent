//! Phi-congruence merging — out-of-SSA translation.
//!
//! SSA form introduces multiple "versions" of a variable (v1, v2, v3) that
//! are joined by phi nodes at control-flow merge points.  A proper
//! decompiler merges these back into a single high-level variable so that
//! the output reads like source code rather than SSA IR.
//!
//! **Algorithm (simplified Sreedhar / Ghidra merge.cc):**
//!
//! 1. *Build phi-congruence classes.*  For each phi node
//!    `v3 = phi(B1:v1, B2:v2)`, the variables v1, v2, v3 are
//!    "phi-congruent" and should map to the same high-level variable.
//!    We use a union-find to compute transitive closure.
//!
//! 2. *Pick a representative* for each class — the lowest-numbered member,
//!    which tends to be the original definition or a parameter (better names).
//!
//! 3. *Rename* every variable reference in the function body from any
//!    class member to its representative.
//!
//! 4. *Remove trivial copies* (`x = x`) that result from merging.
//!
//! 5. *Remove dead locals* — declarations for variables that no longer
//!    appear after renaming.
//!
//! This is the V1 "simple merge" that skips full interference checking.
//! It covers ~90% of phi patterns.  A future V2 would add liveness-based
//! interference detection and copy insertion for the remaining cases.
//!
//! **Reference:** Sreedhar et al., "Translating Out of Static Single
//! Assignment Form" (SAS 1999); Ghidra `Decompiler/src/decompile/cpp/merge.cc`.

use std::collections::{HashMap, HashSet};

use retent_emit::{Expr, Statement, SsaFunction, CallTarget, Terminator};
use retent_ssa::builder::PhiNode;
use retent_types::VarId;

// ---------------------------------------------------------------------------
// Union-Find
// ---------------------------------------------------------------------------

/// A simple union-find (disjoint set) structure for VarId merging.
struct UnionFind {
    parent: HashMap<VarId, VarId>,
    rank: HashMap<VarId, u32>,
}

impl UnionFind {
    fn new() -> Self {
        Self {
            parent: HashMap::new(),
            rank: HashMap::new(),
        }
    }

    /// Ensure a node exists in the structure.
    fn make_set(&mut self, x: VarId) {
        self.parent.entry(x).or_insert(x);
        self.rank.entry(x).or_insert(0);
    }

    /// Find the representative of `x` with path compression.
    fn find(&mut self, x: VarId) -> VarId {
        self.make_set(x);
        let p = self.parent[&x];
        if p != x {
            let root = self.find(p);
            self.parent.insert(x, root);
            root
        } else {
            x
        }
    }

    /// Union two sets.  After union, the representative is deterministic:
    /// we always prefer the *smaller* VarId as the root (which tends to be
    /// the original definition — lower SSA numbers come from earlier effects
    /// and are more likely to have meaningful names or parameter mappings).
    fn union(&mut self, a: VarId, b: VarId) {
        let ra = self.find(a);
        let rb = self.find(b);
        if ra == rb {
            return;
        }
        // Always pick the smaller VarId as root so that original defs
        // (lower IDs) become the representative.
        let (keep, merge) = if ra < rb { (ra, rb) } else { (rb, ra) };
        self.parent.insert(merge, keep);
        // Bump rank if equal.
        let rk = self.rank[&keep];
        let rm = self.rank[&merge];
        if rk == rm {
            self.rank.insert(keep, rk + 1);
        }
    }
}

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

/// Eliminate phi nodes by merging phi-congruent variables.
///
/// `phis` is the phi-node table from SSA construction (one `Vec<PhiNode>`
/// per block).  `func` is the decompiled function whose statements still
/// contain the phi-copy assignments emitted by `build_block_statements`.
///
/// This must run **before** `condense` so that the single-use folding pass
/// sees the already-merged variable names and can fold more aggressively.
pub fn eliminate_phis(func: &mut SsaFunction, phis: &[Vec<PhiNode>]) {
    if phis.is_empty() {
        return;
    }

    // ---------------------------------------------------------------
    // Step 1: Build phi-congruence classes via union-find.
    // ---------------------------------------------------------------
    let mut uf = UnionFind::new();

    for block_phis in phis {
        for phi in block_phis {
            // The phi result and all its operands should be the same
            // high-level variable.
            let result = phi.result;
            uf.make_set(result);
            for &(_pred_block, operand) in &phi.operands {
                if operand != 0 {
                    uf.make_set(operand);
                    uf.union(result, operand);
                }
            }
        }
    }

    // ---------------------------------------------------------------
    // Step 2: Build the renaming map: member → representative.
    // ---------------------------------------------------------------
    // Collect all VarIds that participate in any phi class.
    let all_phi_vars: Vec<VarId> = uf.parent.keys().copied().collect();
    let mut rename: HashMap<VarId, VarId> = HashMap::new();

    for v in &all_phi_vars {
        let rep = uf.find(*v);
        if rep != *v {
            rename.insert(*v, rep);
        }
    }

    if rename.is_empty() {
        return; // Nothing to merge.
    }

    // ---------------------------------------------------------------
    // Step 3: Apply renaming across the entire function.
    // ---------------------------------------------------------------

    // Rename in params.
    for param in &mut func.params {
        if let Some(ref mut vid) = param.var_id {
            if let Some(&rep) = rename.get(vid) {
                *vid = rep;
            }
        }
    }

    // Rename in blocks (statements and terminators).
    for block in &mut func.blocks {
        for stmt in &mut block.stmts {
            rename_in_stmt(stmt, &rename);
        }
        rename_in_terminator(&mut block.terminator, &rename);
    }

    // ---------------------------------------------------------------
    // Step 4: Remove trivial copy assignments (x = x).
    // ---------------------------------------------------------------
    for block in &mut func.blocks {
        block.stmts.retain(|stmt| {
            !is_trivial_copy(stmt)
        });
    }

    // ---------------------------------------------------------------
    // Step 5: Remove locals that are no longer referenced.
    // ---------------------------------------------------------------
    // First, rename local IDs themselves.  If a local's ID was renamed,
    // it's been merged into another local — remove it.
    let mut kept_ids: HashSet<VarId> = HashSet::new();
    func.locals.retain(|local| {
        if rename.contains_key(&local.id) {
            false // This local was merged into the representative.
        } else if !kept_ids.insert(local.id) {
            false // Duplicate — already kept.
        } else {
            true
        }
    });

    // Final sweep: remove locals that have no references in the body.
    let mut used: HashSet<VarId> = HashSet::new();
    for block in &func.blocks {
        for stmt in &block.stmts {
            collect_vars_in_stmt(stmt, &mut used);
        }
        collect_vars_in_terminator(&block.terminator, &mut used);
    }

    func.locals.retain(|local| used.contains(&local.id));
}

// ---------------------------------------------------------------------------
// Renaming helpers
// ---------------------------------------------------------------------------

fn rename_in_stmt(stmt: &mut Statement, rename: &HashMap<VarId, VarId>) {
    match stmt {
        Statement::Assign { dst, expr } => {
            if let Some(&rep) = rename.get(dst) {
                *dst = rep;
            }
            rename_in_expr(expr, rename);
        }
        Statement::Store { addr, value, .. } => {
            rename_in_expr(addr, rename);
            rename_in_expr(value, rename);
        }
        Statement::Call { result, target, args } => {
            if let Some(r) = result {
                if let Some(&rep) = rename.get(r) {
                    *r = rep;
                }
            }
            if let CallTarget::Indirect(e) = target {
                rename_in_expr(e, rename);
            }
            for arg in args.iter_mut() {
                rename_in_expr(arg, rename);
            }
        }
        Statement::Return(Some(e)) => {
            rename_in_expr(e, rename);
        }
        Statement::Return(None) | Statement::Comment(_) | Statement::Nop => {}
    }
}

fn rename_in_terminator(term: &mut Terminator, rename: &HashMap<VarId, VarId>) {
    if let Terminator::CondBranch { condition, .. } = term {
        rename_in_expr(condition, rename);
    }
}

fn rename_in_expr(expr: &mut Expr, rename: &HashMap<VarId, VarId>) {
    match expr {
        Expr::Var(id) => {
            if let Some(&rep) = rename.get(id) {
                *id = rep;
            }
        }
        Expr::BinOp { lhs, rhs, .. } => {
            rename_in_expr(lhs, rename);
            rename_in_expr(rhs, rename);
        }
        Expr::UnOp { operand, .. } => {
            rename_in_expr(operand, rename);
        }
        Expr::Load { addr, .. } => {
            rename_in_expr(addr, rename);
        }
        Expr::Cast { expr: e, .. } => {
            rename_in_expr(e, rename);
        }
        Expr::Deref(e) | Expr::AddrOf(e) => {
            rename_in_expr(e, rename);
        }
        Expr::Field { base, .. } | Expr::Arrow { base, .. } => {
            rename_in_expr(base, rename);
        }
        Expr::Index { base, index } => {
            rename_in_expr(base, rename);
            rename_in_expr(index, rename);
        }
        Expr::Call { args, .. } => {
            for a in args.iter_mut() {
                rename_in_expr(a, rename);
            }
        }
        Expr::Ternary { cond, then_val, else_val } => {
            rename_in_expr(cond, rename);
            rename_in_expr(then_val, rename);
            rename_in_expr(else_val, rename);
        }
        Expr::Const(..) | Expr::Raw(_) => {}
    }
}

// ---------------------------------------------------------------------------
// Utility
// ---------------------------------------------------------------------------

/// A statement is a trivial copy if it's `Assign { dst: x, expr: Var(x) }`.
fn is_trivial_copy(stmt: &Statement) -> bool {
    if let Statement::Assign { dst, expr: Expr::Var(src) } = stmt {
        *dst == *src
    } else {
        false
    }
}

fn collect_vars_in_stmt(stmt: &Statement, used: &mut HashSet<VarId>) {
    match stmt {
        Statement::Assign { dst, expr } => {
            used.insert(*dst);
            collect_vars_in_expr(expr, used);
        }
        Statement::Store { addr, value, .. } => {
            collect_vars_in_expr(addr, used);
            collect_vars_in_expr(value, used);
        }
        Statement::Call { result, target, args } => {
            if let Some(r) = result {
                used.insert(*r);
            }
            if let CallTarget::Indirect(e) = target {
                collect_vars_in_expr(e, used);
            }
            for a in args {
                collect_vars_in_expr(a, used);
            }
        }
        Statement::Return(Some(e)) => {
            collect_vars_in_expr(e, used);
        }
        Statement::Return(None) | Statement::Comment(_) | Statement::Nop => {}
    }
}

fn collect_vars_in_terminator(term: &Terminator, used: &mut HashSet<VarId>) {
    if let Terminator::CondBranch { condition, .. } = term {
        collect_vars_in_expr(condition, used);
    }
}

fn collect_vars_in_expr(expr: &Expr, used: &mut HashSet<VarId>) {
    match expr {
        Expr::Var(id) => {
            used.insert(*id);
        }
        Expr::BinOp { lhs, rhs, .. } => {
            collect_vars_in_expr(lhs, used);
            collect_vars_in_expr(rhs, used);
        }
        Expr::UnOp { operand, .. } => {
            collect_vars_in_expr(operand, used);
        }
        Expr::Load { addr, .. } => {
            collect_vars_in_expr(addr, used);
        }
        Expr::Cast { expr: e, .. } => {
            collect_vars_in_expr(e, used);
        }
        Expr::Deref(e) | Expr::AddrOf(e) => {
            collect_vars_in_expr(e, used);
        }
        Expr::Field { base, .. } | Expr::Arrow { base, .. } => {
            collect_vars_in_expr(base, used);
        }
        Expr::Index { base, index } => {
            collect_vars_in_expr(base, used);
            collect_vars_in_expr(index, used);
        }
        Expr::Call { args, .. } => {
            for a in args {
                collect_vars_in_expr(a, used);
            }
        }
        Expr::Ternary { cond, then_val, else_val } => {
            collect_vars_in_expr(cond, used);
            collect_vars_in_expr(then_val, used);
            collect_vars_in_expr(else_val, used);
        }
        Expr::Const(..) | Expr::Raw(_) => {}
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use retent_emit::{
        CType, Local, LocalSource, Param, SsaBlock, SsaFunction, SwitchTable,
    };

    /// Helper: build a minimal function with one phi node.
    ///
    /// Block 0: v1 = 42
    /// Block 1: v3 = phi(B0:v1, B1:v2)   →   v3 = v1 (copy)
    ///          v4 = v3 + 1
    fn make_phi_function() -> (SsaFunction, Vec<Vec<PhiNode>>) {
        let func = SsaFunction {
            name: "test".to_owned(),
            entry: 0x1000,
            return_type: CType::I32,
            params: vec![],
            locals: vec![
                Local {
                    id: 1,
                    name: Some("x".to_owned()),
                    ty: CType::U64,
                    source: LocalSource::Synthetic,
                    initial_value: None,
                },
                Local {
                    id: 2,
                    name: None,
                    ty: CType::U64,
                    source: LocalSource::Synthetic,
                    initial_value: None,
                },
                Local {
                    id: 3,
                    name: None,
                    ty: CType::U64,
                    source: LocalSource::Synthetic,
                    initial_value: None,
                },
                Local {
                    id: 4,
                    name: None,
                    ty: CType::U64,
                    source: LocalSource::Synthetic,
                    initial_value: None,
                },
            ],
            blocks: vec![
                SsaBlock {
                    id: 0,
                    stmts: vec![Statement::Assign {
                        dst: 1,
                        expr: Expr::Const(42, 64),
                    }],
                    terminator: Terminator::Branch(1),
                },
                SsaBlock {
                    id: 1,
                    stmts: vec![
                        // Phi copy: v3 = v1
                        Statement::Assign {
                            dst: 3,
                            expr: Expr::Var(1),
                        },
                        // Use of phi result: v4 = v3 + 1
                        Statement::Assign {
                            dst: 4,
                            expr: Expr::BinOp {
                                op: retent_emit::BinOp::Add,
                                lhs: Box::new(Expr::Var(3)),
                                rhs: Box::new(Expr::Const(1, 64)),
                            },
                        },
                    ],
                    terminator: Terminator::Return,
                },
            ],
            structs: vec![],
            switch_tables: vec![],
        };

        let phis = vec![
            vec![], // Block 0: no phis
            vec![PhiNode {
                var: 0,
                result: 3,
                operands: vec![(0, 1), (1, 2)],
            }],
        ];

        (func, phis)
    }

    #[test]
    fn phi_merge_basic() {
        let (mut func, phis) = make_phi_function();

        // Before: locals 1, 2, 3, 4 all exist.
        assert_eq!(func.locals.len(), 4);

        eliminate_phis(&mut func, &phis);

        // After merging: v3 and v2 should be renamed to v1 (smallest).
        // The phi copy (v3 = v1 → v1 = v1) should be removed.
        // Block 1 should have: v4 = v1 + 1  (v3 replaced with v1).
        assert_eq!(func.blocks[1].stmts.len(), 1);
        if let Statement::Assign { dst, expr } = &func.blocks[1].stmts[0] {
            assert_eq!(*dst, 4);
            if let Expr::BinOp { lhs, .. } = expr {
                assert_eq!(**lhs, Expr::Var(1));
            } else {
                panic!("expected BinOp");
            }
        } else {
            panic!("expected Assign");
        }

        // Locals 2 and 3 should be gone (merged into 1).
        let local_ids: Vec<VarId> = func.locals.iter().map(|l| l.id).collect();
        assert!(local_ids.contains(&1), "representative should remain");
        assert!(!local_ids.contains(&2), "merged var should be removed");
        assert!(!local_ids.contains(&3), "phi result should be removed");
        assert!(local_ids.contains(&4), "non-phi var should remain");
    }

    #[test]
    fn empty_phis_is_noop() {
        let (mut func, _) = make_phi_function();
        let orig_stmts = func.blocks[1].stmts.len();
        eliminate_phis(&mut func, &[]);
        assert_eq!(func.blocks[1].stmts.len(), orig_stmts);
    }

    #[test]
    fn chain_merge() {
        // Test transitive merging: phi1 merges (v1, v2) → v3,
        // phi2 merges (v3, v4) → v5.  All should become v1.
        let func = SsaFunction {
            name: "chain".to_owned(),
            entry: 0x2000,
            return_type: CType::Void,
            params: vec![],
            locals: vec![
                Local { id: 1, name: None, ty: CType::U64, source: LocalSource::Synthetic, initial_value: None },
                Local { id: 2, name: None, ty: CType::U64, source: LocalSource::Synthetic, initial_value: None },
                Local { id: 3, name: None, ty: CType::U64, source: LocalSource::Synthetic, initial_value: None },
                Local { id: 4, name: None, ty: CType::U64, source: LocalSource::Synthetic, initial_value: None },
                Local { id: 5, name: None, ty: CType::U64, source: LocalSource::Synthetic, initial_value: None },
                Local { id: 6, name: None, ty: CType::U64, source: LocalSource::Synthetic, initial_value: None },
            ],
            blocks: vec![SsaBlock {
                id: 0,
                stmts: vec![
                    Statement::Assign { dst: 3, expr: Expr::Var(1) },
                    Statement::Assign { dst: 5, expr: Expr::Var(3) },
                    Statement::Assign { dst: 6, expr: Expr::BinOp {
                        op: retent_emit::BinOp::Add,
                        lhs: Box::new(Expr::Var(5)),
                        rhs: Box::new(Expr::Const(1, 64)),
                    }},
                ],
                terminator: Terminator::Return,
            }],
            structs: vec![],
            switch_tables: vec![],
        };

        let phis = vec![vec![
            PhiNode { var: 0, result: 3, operands: vec![(0, 1), (1, 2)] },
            PhiNode { var: 0, result: 5, operands: vec![(0, 3), (1, 4)] },
        ]];

        let mut func = func;
        eliminate_phis(&mut func, &phis);

        // v5 = v3 → both merged into v1.  v5 = v1 → trivial, removed.
        // v3 = v1 → trivial, removed.
        // v6 = v1 + 1 (both v5 and v3 replaced with v1).
        assert_eq!(func.blocks[0].stmts.len(), 1);
        if let Statement::Assign { expr: Expr::BinOp { lhs, .. }, .. } = &func.blocks[0].stmts[0] {
            assert_eq!(**lhs, Expr::Var(1));
        }

        // Only v1 and v6 should remain as locals.
        let ids: HashSet<VarId> = func.locals.iter().map(|l| l.id).collect();
        assert!(ids.contains(&1));
        assert!(ids.contains(&6));
        assert!(!ids.contains(&2));
        assert!(!ids.contains(&3));
        assert!(!ids.contains(&4));
        assert!(!ids.contains(&5));
    }
}
