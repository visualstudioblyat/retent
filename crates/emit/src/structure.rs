//! Simple control flow structuring for v1.
//!
//! Walks the CFG and recovers if/else and while constructs. Anything
//! that doesn't fit these patterns falls back to goto. The T1-T2
//! structurer in `retent-decompile` will produce better results later;
//! this gives us readable output now.
//!
//! Strategy:
//! 1. Walk blocks in RPO (reverse postorder).
//! 2. Detect back-edges (target dominates source) → while loops.
//! 3. Detect diamond patterns (cond branch where both arms converge) → if/else.
//! 4. Everything else → sequential blocks with goto for non-fallthrough edges.

use std::collections::{BTreeSet, HashMap, HashSet};

use retent_types::BlockId;

use crate::expr::Expr;
use crate::types::{SsaBlock, SsaFunction, Terminator};

// ---------------------------------------------------------------------------
// Region tree — the structured output
// ---------------------------------------------------------------------------

/// A region of structured control flow. The emitter walks this tree
/// to produce indented C text.
#[derive(Debug, Clone)]
pub enum Region {
    /// Emit the body of a single basic block (no terminator — that's
    /// encoded in the region structure).
    Block(BlockId),

    /// A sequence of regions executed in order.
    Seq(Vec<Region>),

    /// `if (condition) { then } else { else }`
    IfThenElse {
        condition: Expr,
        then_body: Vec<Region>,
        else_body: Vec<Region>,
    },

    /// `while (condition) { body }`
    WhileLoop {
        condition: Expr,
        body: Vec<Region>,
    },

    /// `do { body } while (condition);`
    DoWhile {
        body: Vec<Region>,
        condition: Expr,
    },

    /// A goto to a labeled block (fallback).
    Goto(BlockId),

    /// A label for a goto target.
    Label(BlockId),
}

// ---------------------------------------------------------------------------
// CFG analysis
// ---------------------------------------------------------------------------

/// Build a structured region tree from the function's CFG.
///
/// This is the v1 structurer: it handles the common patterns and falls
/// back to gotos. Good enough for most small-to-medium functions.
pub fn structure_cfg(func: &SsaFunction) -> Vec<Region> {
    if func.blocks.is_empty() {
        return Vec::new();
    }

    let mut ctx = StructureCtx::new(func);
    ctx.analyze();
    ctx.build()
}

struct StructureCtx<'a> {
    func: &'a SsaFunction,
    /// Predecessors for each block.
    preds: Vec<Vec<BlockId>>,
    /// RPO ordering.
    rpo: Vec<BlockId>,
    /// RPO index of each block (block_id → position in rpo).
    rpo_pos: Vec<u32>,
    /// Blocks that are back-edge targets (loop headers).
    loop_headers: HashSet<BlockId>,
    /// For each loop header, the set of blocks in the loop body.
    loop_bodies: HashMap<BlockId, BTreeSet<BlockId>>,
    /// Blocks that need a label for goto.
    needs_label: HashSet<BlockId>,
    /// Blocks already structured.
    visited: HashSet<BlockId>,
}

const NO_POS: u32 = u32::MAX;

impl<'a> StructureCtx<'a> {
    fn new(func: &'a SsaFunction) -> Self {
        let n = func.blocks.len();
        // Predecessors are computed in analyze() after construction.
        Self {
            func,
            preds: vec![Vec::new(); n],
            rpo: Vec::new(),
            rpo_pos: vec![NO_POS; n],
            loop_headers: HashSet::new(),
            loop_bodies: HashMap::new(),
            needs_label: HashSet::new(),
            visited: HashSet::new(),
        }
    }

    fn succ_ids(block: &SsaBlock) -> Vec<BlockId> {
        match &block.terminator {
            Terminator::Branch(target) => vec![*target],
            Terminator::CondBranch {
                true_block,
                false_block,
                ..
            } => vec![*true_block, *false_block],
            Terminator::Return | Terminator::Unreachable => vec![],
        }
    }

    fn analyze(&mut self) {
        // Rebuild predecessors properly.
        let n = self.func.blocks.len();
        self.preds = vec![Vec::new(); n];
        for block in &self.func.blocks {
            for succ in Self::succ_ids(block) {
                if (succ as usize) < n {
                    self.preds[succ as usize].push(block.id);
                }
            }
        }

        // Compute RPO.
        self.compute_rpo();

        // Detect back-edges and loop bodies.
        self.detect_loops();
    }

    fn compute_rpo(&mut self) {
        let n = self.func.blocks.len();
        if n == 0 {
            return;
        }
        let mut visited = vec![false; n];
        let mut order = Vec::with_capacity(n);
        self.dfs_postorder(0, &mut visited, &mut order);
        order.reverse();
        self.rpo = order;
        for (pos, &block_id) in self.rpo.iter().enumerate() {
            if (block_id as usize) < n {
                self.rpo_pos[block_id as usize] = pos as u32;
            }
        }
    }

    fn dfs_postorder(&self, start: BlockId, visited: &mut Vec<bool>, order: &mut Vec<BlockId>) {
        // Iterative DFS to avoid stack overflow on large functions.
        let mut stack: Vec<(BlockId, bool)> = vec![(start, false)];
        while let Some((block_id, children_done)) = stack.pop() {
            let idx = block_id as usize;
            if idx >= visited.len() {
                continue;
            }
            if children_done {
                order.push(block_id);
                continue;
            }
            if visited[idx] {
                continue;
            }
            visited[idx] = true;
            stack.push((block_id, true)); // revisit for postorder
            let block = &self.func.blocks[idx];
            for succ in Self::succ_ids(block).into_iter().rev() {
                if (succ as usize) < visited.len() && !visited[succ as usize] {
                    stack.push((succ, false));
                }
            }
        }
    }

    fn detect_loops(&mut self) {
        // A back-edge is an edge from a block to a block that appears
        // earlier in RPO (the target dominates the source in a reducible CFG).
        for &block_id in &self.rpo {
            let block = &self.func.blocks[block_id as usize];
            for succ in Self::succ_ids(block) {
                let succ_pos = self.rpo_pos.get(succ as usize).copied().unwrap_or(NO_POS);
                let block_pos = self.rpo_pos[block_id as usize];
                if succ_pos <= block_pos {
                    // Back-edge: succ is a loop header.
                    self.loop_headers.insert(succ);
                    // Collect the natural loop body.
                    let body = self.natural_loop(succ, block_id);
                    self.loop_bodies.insert(succ, body);
                }
            }
        }
    }

    /// Compute the natural loop body: all blocks that can reach `latch`
    /// without going through `header`, plus `header` itself.
    fn natural_loop(&self, header: BlockId, latch: BlockId) -> BTreeSet<BlockId> {
        let mut body = BTreeSet::new();
        body.insert(header);
        if header == latch {
            return body;
        }
        // Work backwards from the latch.
        let mut worklist = vec![latch];
        body.insert(latch);
        while let Some(block) = worklist.pop() {
            for &pred in &self.preds[block as usize] {
                if !body.contains(&pred) {
                    body.insert(pred);
                    worklist.push(pred);
                }
            }
        }
        body
    }

    // -- Build the region tree ----------------------------------------------

    fn build(&mut self) -> Vec<Region> {
        self.structure_range(&self.rpo.clone(), &HashSet::new())
    }

    /// Structure a contiguous slice of RPO blocks, skipping any that
    /// belong to an inner region we've already handled.
    fn structure_range(
        &mut self,
        blocks: &[BlockId],
        skip: &HashSet<BlockId>,
    ) -> Vec<Region> {
        let mut regions = Vec::new();
        let mut i = 0;

        while i < blocks.len() {
            let block_id = blocks[i];
            if skip.contains(&block_id) || self.visited.contains(&block_id) {
                i += 1;
                continue;
            }

            // Check if this block is a loop header.
            if self.loop_headers.contains(&block_id) {
                if let Some(region) = self.try_structure_loop(block_id, blocks, i) {
                    regions.push(region);
                    // Mark loop body blocks as visited.
                    if let Some(body) = self.loop_bodies.get(&block_id).cloned() {
                        for &b in &body {
                            self.visited.insert(b);
                        }
                    }
                    i += 1;
                    continue;
                }
            }

            // Check if this block has a conditional branch → if/else.
            let block = &self.func.blocks[block_id as usize];
            if let Terminator::CondBranch {
                condition,
                true_block,
                false_block,
            } = &block.terminator
            {
                if let Some(region) =
                    self.try_structure_if_else(block_id, condition, *true_block, *false_block)
                {
                    self.visited.insert(block_id);
                    regions.push(Region::Block(block_id));
                    regions.push(region);
                    i += 1;
                    continue;
                }
            }

            // Simple block — emit it directly.
            self.visited.insert(block_id);
            regions.push(Region::Block(block_id));

            // Handle the terminator.
            match &self.func.blocks[block_id as usize].terminator {
                Terminator::Branch(target) => {
                    // If the target is the next block in RPO, it's fallthrough.
                    let next_in_rpo = blocks.get(i + 1).copied();
                    if next_in_rpo != Some(*target) {
                        self.needs_label.insert(*target);
                        regions.push(Region::Goto(*target));
                    }
                }
                Terminator::CondBranch { .. } => {
                    // If we didn't structure it above, emit as goto.
                    let block = &self.func.blocks[block_id as usize];
                    if let Terminator::CondBranch {
                        condition,
                        true_block,
                        false_block,
                    } = &block.terminator
                    {
                        self.needs_label.insert(*true_block);
                        self.needs_label.insert(*false_block);
                        // Emit as: if (cond) goto Ltrue; goto Lfalse;
                        regions.push(Region::IfThenElse {
                            condition: condition.clone(),
                            then_body: vec![Region::Goto(*true_block)],
                            else_body: vec![Region::Goto(*false_block)],
                        });
                    }
                }
                Terminator::Return | Terminator::Unreachable => {
                    // No edges to handle.
                }
            }

            i += 1;
        }

        // Insert labels where needed.
        self.insert_labels(&mut regions);
        regions
    }

    fn try_structure_loop(&mut self, header: BlockId, _blocks: &[BlockId], _pos: usize) -> Option<Region> {
        let body = self.loop_bodies.get(&header)?.clone();
        let header_block = &self.func.blocks[header as usize];

        match &header_block.terminator {
            // while (cond) { ... } — header has a conditional branch,
            // one target is inside the loop and one exits.
            Terminator::CondBranch {
                condition,
                true_block,
                false_block,
            } => {
                let true_in_loop = body.contains(true_block);
                let false_in_loop = body.contains(false_block);

                if true_in_loop && !false_in_loop {
                    // while (condition) { body }
                    let inner_blocks: Vec<BlockId> =
                        body.iter().copied().filter(|&b| b != header).collect();
                    let inner_regions = self.structure_range(&inner_blocks, &HashSet::new());
                    Some(Region::WhileLoop {
                        condition: condition.clone(),
                        body: inner_regions,
                    })
                } else if !true_in_loop && false_in_loop {
                    // while (!condition) { body } — the false branch stays in the loop.
                    let inner_blocks: Vec<BlockId> =
                        body.iter().copied().filter(|&b| b != header).collect();
                    let inner_regions = self.structure_range(&inner_blocks, &HashSet::new());
                    Some(Region::WhileLoop {
                        condition: negate_expr(condition),
                        body: inner_regions,
                    })
                } else {
                    // Both in or both out — can't structure as simple while.
                    None
                }
            }
            // Unconditional header → do-while. The exit condition is at
            // the latch (the last block in the loop body).
            Terminator::Branch(_) => {
                // Find the latch — the block with the back-edge to header.
                let latch = body.iter().copied().find(|&b| {
                    let succs = Self::succ_ids(&self.func.blocks[b as usize]);
                    succs.contains(&header)
                });
                if let Some(latch_id) = latch {
                    let latch_block = &self.func.blocks[latch_id as usize];
                    if let Terminator::CondBranch {
                        condition,
                        true_block,
                        false_block: _,
                    } = &latch_block.terminator
                    {
                        let cond = if *true_block == header {
                            condition.clone()
                        } else {
                            negate_expr(condition)
                        };
                        let inner_blocks: Vec<BlockId> =
                            body.iter().copied().filter(|&b| b != latch_id).collect();
                        let inner_regions = self.structure_range(&inner_blocks, &HashSet::new());
                        self.visited.insert(latch_id);
                        return Some(Region::DoWhile {
                            body: inner_regions,
                            condition: cond,
                        });
                    }
                }
                None
            }
            _ => None,
        }
    }

    fn try_structure_if_else(
        &mut self,
        _block_id: BlockId,
        condition: &Expr,
        true_block: BlockId,
        false_block: BlockId,
    ) -> Option<Region> {
        // Simple diamond: both arms are single blocks that branch to the
        // same merge point.
        let true_succs = Self::succ_ids(&self.func.blocks[true_block as usize]);
        let false_succs = Self::succ_ids(&self.func.blocks[false_block as usize]);

        // Both are single blocks (possibly with a return or a branch to
        // the same merge point).
        let true_term = &self.func.blocks[true_block as usize].terminator;
        let false_term = &self.func.blocks[false_block as usize].terminator;

        // Case 1: both return — simple if/else with returns.
        if matches!(true_term, Terminator::Return) && matches!(false_term, Terminator::Return) {
            self.visited.insert(true_block);
            self.visited.insert(false_block);
            return Some(Region::IfThenElse {
                condition: condition.clone(),
                then_body: vec![Region::Block(true_block)],
                else_body: vec![Region::Block(false_block)],
            });
        }

        // Case 2: diamond — both branch to the same merge block.
        if true_succs.len() == 1 && false_succs.len() == 1 && true_succs[0] == false_succs[0] {
            self.visited.insert(true_block);
            self.visited.insert(false_block);
            return Some(Region::IfThenElse {
                condition: condition.clone(),
                then_body: vec![Region::Block(true_block)],
                else_body: vec![Region::Block(false_block)],
            });
        }

        // Case 3: if-then (no else) — one arm falls through to the other's target.
        if true_succs.len() == 1 && true_succs[0] == false_block {
            // The true branch merges back to false_block: if (cond) { true_block }
            self.visited.insert(true_block);
            return Some(Region::IfThenElse {
                condition: condition.clone(),
                then_body: vec![Region::Block(true_block)],
                else_body: vec![],
            });
        }
        if false_succs.len() == 1 && false_succs[0] == true_block {
            // The false branch merges back to true_block: if (!cond) { false_block }
            self.visited.insert(false_block);
            return Some(Region::IfThenElse {
                condition: negate_expr(condition),
                then_body: vec![Region::Block(false_block)],
                else_body: vec![],
            });
        }

        // Case 4: one arm returns, the other continues.
        if matches!(true_term, Terminator::Return) {
            self.visited.insert(true_block);
            return Some(Region::IfThenElse {
                condition: condition.clone(),
                then_body: vec![Region::Block(true_block)],
                else_body: vec![],
            });
        }
        if matches!(false_term, Terminator::Return) {
            self.visited.insert(false_block);
            return Some(Region::IfThenElse {
                condition: negate_expr(condition),
                then_body: vec![Region::Block(false_block)],
                else_body: vec![],
            });
        }

        None
    }

    /// Insert `Label` regions before any block that is a goto target.
    fn insert_labels(&self, regions: &mut Vec<Region>) {
        let mut i = 0;
        while i < regions.len() {
            if let Region::Block(block_id) = &regions[i] {
                if self.needs_label.contains(block_id) {
                    regions.insert(i, Region::Label(*block_id));
                    i += 1; // skip past the label we just inserted
                }
            }
            i += 1;
        }
    }
}

// ---------------------------------------------------------------------------
// Expression negation
// ---------------------------------------------------------------------------

/// Negate a boolean expression, simplifying where possible.
/// `a == b` → `a != b`, `a < b` → `a >= b`, etc.
fn negate_expr(expr: &Expr) -> Expr {
    match expr {
        Expr::BinOp { op, lhs, rhs } => {
            if let Some(negated) = negate_comparison(*op) {
                return Expr::BinOp {
                    op: negated,
                    lhs: lhs.clone(),
                    rhs: rhs.clone(),
                };
            }
            // Can't simplify — wrap in !().
            Expr::UnOp {
                op: crate::expr::UnOp::LogicNot,
                operand: Box::new(expr.clone()),
            }
        }
        Expr::UnOp {
            op: crate::expr::UnOp::LogicNot,
            operand,
        } => {
            // Double negation: !!x → x.
            *operand.clone()
        }
        _ => Expr::UnOp {
            op: crate::expr::UnOp::LogicNot,
            operand: Box::new(expr.clone()),
        },
    }
}

/// Negate a comparison operator, if it has a natural inverse.
fn negate_comparison(op: crate::expr::BinOp) -> Option<crate::expr::BinOp> {
    use crate::expr::BinOp::*;
    match op {
        CmpEq => Some(CmpNe),
        CmpNe => Some(CmpEq),
        CmpLtU => Some(CmpGeU),
        CmpLeU => Some(CmpGtU),
        CmpGtU => Some(CmpLeU),
        CmpGeU => Some(CmpLtU),
        CmpLtS => Some(CmpGeS),
        CmpLeS => Some(CmpGtS),
        CmpGtS => Some(CmpLeS),
        CmpGeS => Some(CmpLtS),
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::expr::BinOp;

    #[test]
    fn negate_eq() {
        let expr = Expr::BinOp {
            op: BinOp::CmpEq,
            lhs: Box::new(Expr::Var(0)),
            rhs: Box::new(Expr::Const(0, 32)),
        };
        let neg = negate_expr(&expr);
        match neg {
            Expr::BinOp { op, .. } => assert_eq!(op, BinOp::CmpNe),
            _ => panic!("expected BinOp"),
        }
    }

    #[test]
    fn double_negation() {
        let inner = Expr::Var(0);
        let expr = Expr::UnOp {
            op: crate::expr::UnOp::LogicNot,
            operand: Box::new(inner.clone()),
        };
        let neg = negate_expr(&expr);
        match neg {
            Expr::Var(0) => {}
            other => panic!("expected Var(0), got {:?}", other),
        }
    }
}
