//! Control flow structuring with goto reduction.
//!
//! Walks the CFG and recovers if/else and while constructs. Anything
//! that doesn't fit these patterns falls back to goto. After initial
//! structuring, a goto reduction pass eliminates trivial gotos:
//!   - `goto L; L:` → removed
//!   - `if (c) { goto L; } else { goto M; } M:` → `if (c) { goto L; }`
//!   - `if (c) { goto L; } <code>; L:` → `if (!c) { <code> }`
//!
//! Strategy:
//! 1. Walk blocks in RPO (reverse postorder).
//! 2. Detect back-edges (target dominates source) → while loops.
//! 3. Detect diamond and multi-block if/else patterns.
//! 4. Goto reduction pass on the resulting region tree.

use std::collections::{BTreeSet, HashMap, HashSet};

use retent_types::BlockId;

use crate::expr::Expr;
use crate::types::{SsaBlock, SsaFunction, Terminator};

// ---------------------------------------------------------------------------
// Region tree — the structured output
// ---------------------------------------------------------------------------

/// A region of structured control flow. The emitter walks this tree
/// to produce indented C text.
#[derive(Debug, Clone, PartialEq)]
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

    /// `switch (index) { case 0: ... case 1: ... }`
    Switch {
        index: Expr,
        cases: Vec<(Vec<u64>, Vec<Region>)>,
        default: Vec<Region>,
    },

    /// A goto to a labeled block (fallback).
    Goto(BlockId),

    /// A label for a goto target.
    Label(BlockId),

    /// `break;` from an enclosing loop.
    Break,

    /// `continue;` to the top of an enclosing loop.
    Continue,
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

/// Goto reduction post-pass. Eliminates trivial gotos from the region tree.
///
/// Transformations applied (iterated to fixpoint):
/// 1. `goto L; L:` → remove the goto (target is next statement)
/// 2. `if (c) { goto A; } else { goto B; } B:` → `if (c) { goto A; }`
/// 3. `if (c) { goto L; } <code>; L:` → `if (!c) { <code> }`
pub fn reduce_gotos(regions: Vec<Region>) -> Vec<Region> {
    let mut result = regions;
    // Iterate until no more changes (usually 2-3 passes).
    for _ in 0..10 {
        let before_len = count_gotos(&result);
        result = pass_remove_goto_to_next(result);
        result = pass_simplify_if_goto_fallthrough(result);
        result = pass_condition_inversion(result);
        result = pass_remove_trailing_goto_in_if(result);
        result = pass_remove_orphaned_labels(result);
        result = pass_recurse_reduce(result);
        let after_len = count_gotos(&result);
        if after_len >= before_len {
            break;
        }
    }
    // Final cleanup of orphaned labels.
    pass_remove_orphaned_labels(result)
}

struct StructureCtx<'a> {
    func: &'a SsaFunction,
    /// Predecessors for each block.
    preds: Vec<Vec<BlockId>>,
    /// RPO ordering.
    rpo: Vec<BlockId>,
    /// RPO index of each block (block_id → position in rpo).
    rpo_pos: Vec<u32>,
    /// Immediate dominator of each block.
    idom: Vec<u32>,
    /// Blocks that are back-edge targets (loop headers).
    loop_headers: HashSet<BlockId>,
    /// For each loop header, the set of blocks in the loop body.
    loop_bodies: HashMap<BlockId, BTreeSet<BlockId>>,
    /// Blocks that need a label for goto.
    needs_label: HashSet<BlockId>,
    /// Blocks already structured.
    visited: HashSet<BlockId>,
    /// Current loop header stack (for break/continue detection).
    loop_stack: Vec<BlockId>,
    /// Map from dispatch block ID to switch table info.
    switch_dispatch: HashMap<BlockId, SwitchInfo>,
}

/// Pre-computed switch table info for the structurer.
#[derive(Clone)]
struct SwitchInfo {
    /// Target block IDs in table order (index = case value).
    targets: Vec<BlockId>,
}

const NO_POS: u32 = u32::MAX;

impl<'a> StructureCtx<'a> {
    fn new(func: &'a SsaFunction) -> Self {
        let n = func.blocks.len();
        let mut switch_dispatch = HashMap::new();
        for st in &func.switch_tables {
            switch_dispatch.insert(st.dispatch_block, SwitchInfo {
                targets: st.targets.clone(),
            });
        }
        Self {
            func,
            preds: vec![Vec::new(); n],
            rpo: Vec::new(),
            rpo_pos: vec![NO_POS; n],
            idom: vec![NO_POS; n],
            loop_headers: HashSet::new(),
            loop_bodies: HashMap::new(),
            needs_label: HashSet::new(),
            visited: HashSet::new(),
            loop_stack: Vec::new(),
            switch_dispatch,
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
        let n = self.func.blocks.len();
        self.preds = vec![Vec::new(); n];
        for block in &self.func.blocks {
            for succ in Self::succ_ids(block) {
                if (succ as usize) < n {
                    self.preds[succ as usize].push(block.id);
                }
            }
        }

        self.compute_rpo();
        self.compute_dominators();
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

    // -- Dominator computation (Cooper-Harvey-Kennedy) -------------------------

    fn compute_dominators(&mut self) {
        if self.rpo.is_empty() {
            return;
        }
        let entry = self.rpo[0];
        self.idom[entry as usize] = entry;

        let mut changed = true;
        let mut passes = 0u32;
        while changed && passes < 50 {
            changed = false;
            passes += 1;
            for &node in &self.rpo[1..] {
                let mut best = NO_POS;
                for &pred in &self.preds[node as usize] {
                    if self.idom[pred as usize] == NO_POS {
                        continue;
                    }
                    best = if best == NO_POS {
                        pred
                    } else {
                        self.intersect(pred, best)
                    };
                }
                if best != NO_POS && self.idom[node as usize] != best {
                    self.idom[node as usize] = best;
                    changed = true;
                }
            }
        }
    }

    fn intersect(&self, mut a: BlockId, mut b: BlockId) -> BlockId {
        while a != b {
            while self.rpo_pos[a as usize] > self.rpo_pos[b as usize] {
                a = self.idom[a as usize];
            }
            while self.rpo_pos[b as usize] > self.rpo_pos[a as usize] {
                b = self.idom[b as usize];
            }
        }
        a
    }

    /// Whether `a` dominates `b`.
    fn dominates(&self, a: BlockId, mut b: BlockId) -> bool {
        let n = self.func.blocks.len();
        if a as usize >= n || b as usize >= n {
            return false;
        }
        if self.idom[a as usize] == NO_POS || self.idom[b as usize] == NO_POS {
            return false;
        }
        while self.rpo_pos[b as usize] > self.rpo_pos[a as usize] {
            b = self.idom[b as usize];
        }
        a == b
    }

    fn detect_loops(&mut self) {
        for &block_id in &self.rpo {
            let block = &self.func.blocks[block_id as usize];
            for succ in Self::succ_ids(block) {
                let succ_pos = self.rpo_pos.get(succ as usize).copied().unwrap_or(NO_POS);
                let block_pos = self.rpo_pos[block_id as usize];
                if succ_pos <= block_pos {
                    self.loop_headers.insert(succ);
                    let body = self.natural_loop(succ, block_id);
                    // Merge with existing body for headers with multiple latches.
                    self.loop_bodies.entry(succ).or_default().extend(body);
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

    // -- Build the region tree ------------------------------------------------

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

            // Check if this block leads to a switch/case dispatch.
            {
                let block = &self.func.blocks[block_id as usize];
                if let Some(switch_region) = self.try_structure_switch(block_id, block) {
                    self.visited.insert(block_id);
                    regions.push(Region::Block(block_id));
                    regions.push(switch_region);
                    i += 1;
                    continue;
                }
            }

            // Check if this block has a conditional branch -> if/else.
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

            // Simple block -- emit it directly.
            self.visited.insert(block_id);
            regions.push(Region::Block(block_id));

            // Handle the terminator.
            match &self.func.blocks[block_id as usize].terminator {
                Terminator::Branch(target) => {
                    let next_in_rpo = blocks.get(i + 1).copied();
                    if next_in_rpo == Some(*target) {
                        // Fallthrough: no goto needed.
                    } else if !self.loop_stack.is_empty() {
                        let current_header = *self.loop_stack.last().unwrap();
                        if *target == current_header {
                            // Jump to enclosing loop header -> continue.
                            regions.push(Region::Continue);
                        } else if let Some(body) = self.loop_bodies.get(&current_header) {
                            if !body.contains(target) {
                                // Jump out of current loop -> break.
                                regions.push(Region::Break);
                            } else {
                                self.needs_label.insert(*target);
                                regions.push(Region::Goto(*target));
                            }
                        } else {
                            self.needs_label.insert(*target);
                            regions.push(Region::Goto(*target));
                        }
                    } else {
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
                        // Check for break/continue in loops.
                        let (then_region, else_region) = if !self.loop_stack.is_empty() {
                            let current_header = *self.loop_stack.last().unwrap();
                            let loop_body = self.loop_bodies.get(&current_header).cloned();

                            let then_r = if *true_block == current_header {
                                Region::Continue
                            } else if loop_body.as_ref().map_or(false, |b| !b.contains(true_block)) {
                                Region::Break
                            } else {
                                self.needs_label.insert(*true_block);
                                Region::Goto(*true_block)
                            };

                            let else_r = if *false_block == current_header {
                                Region::Continue
                            } else if loop_body.as_ref().map_or(false, |b| !b.contains(false_block)) {
                                Region::Break
                            } else {
                                self.needs_label.insert(*false_block);
                                Region::Goto(*false_block)
                            };

                            (then_r, else_r)
                        } else {
                            self.needs_label.insert(*true_block);
                            self.needs_label.insert(*false_block);
                            (Region::Goto(*true_block), Region::Goto(*false_block))
                        };

                        regions.push(Region::IfThenElse {
                            condition: condition.clone(),
                            then_body: vec![then_region],
                            else_body: vec![else_region],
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
            Terminator::CondBranch {
                condition,
                true_block,
                false_block,
            } => {
                let true_in_loop = body.contains(true_block);
                let false_in_loop = body.contains(false_block);

                if true_in_loop && !false_in_loop {
                    let inner_blocks: Vec<BlockId> =
                        body.iter().copied().filter(|&b| b != header).collect();
                    self.loop_stack.push(header);
                    let inner_regions = self.structure_range(&inner_blocks, &HashSet::new());
                    self.loop_stack.pop();
                    Some(Region::WhileLoop {
                        condition: condition.clone(),
                        body: inner_regions,
                    })
                } else if !true_in_loop && false_in_loop {
                    let inner_blocks: Vec<BlockId> =
                        body.iter().copied().filter(|&b| b != header).collect();
                    self.loop_stack.push(header);
                    let inner_regions = self.structure_range(&inner_blocks, &HashSet::new());
                    self.loop_stack.pop();
                    Some(Region::WhileLoop {
                        condition: negate_expr(condition),
                        body: inner_regions,
                    })
                } else {
                    None
                }
            }
            Terminator::Branch(_) => {
                // Find the latch -- the block with the back-edge to header.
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
                        self.loop_stack.push(header);
                        let inner_regions = self.structure_range(&inner_blocks, &HashSet::new());
                        self.loop_stack.pop();
                        self.visited.insert(latch_id);
                        return Some(Region::DoWhile {
                            body: inner_regions,
                            condition: cond,
                        });
                    }
                }
                // Infinite loop fallback.
                let inner_blocks: Vec<BlockId> =
                    body.iter().copied().filter(|&b| b != header).collect();
                self.loop_stack.push(header);
                let inner_regions = self.structure_range(&inner_blocks, &HashSet::new());
                self.loop_stack.pop();
                Some(Region::WhileLoop {
                    condition: Expr::Const(1, 32),
                    body: inner_regions,
                })
            }
            _ => None,
        }
    }

    /// Try to structure a switch/case from a jump table dispatch.
    ///
    /// Pattern: the current block has a CondBranch where one arm is the
    /// default case and the other leads to the dispatch block.  Or the
    /// current block IS the dispatch block (direct indirect jmp).
    fn try_structure_switch(&mut self, block_id: BlockId, block: &SsaBlock) -> Option<Region> {
        // Case 1: this block IS the dispatch block.
        if let Some(info) = self.switch_dispatch.get(&block_id).cloned() {
            return self.build_switch_region(block_id, &info, None);
        }

        // Case 2: this block's CondBranch leads to a dispatch block.
        if let Terminator::CondBranch { condition, true_block, false_block } = &block.terminator {
            // The dispatch block is typically the false_block (the "in bounds" path).
            // The true_block is typically the default (the "out of bounds" path).
            if let Some(info) = self.switch_dispatch.get(false_block).cloned() {
                return self.build_switch_from_bounds_check(
                    block_id, condition, *true_block, *false_block, &info,
                );
            }
            // Or inverted: dispatch is true_block, default is false_block.
            if let Some(info) = self.switch_dispatch.get(true_block).cloned() {
                return self.build_switch_from_bounds_check(
                    block_id, &negate_expr(condition), *false_block, *true_block, &info,
                );
            }
        }

        None
    }

    /// Build a switch region from a bounds check + dispatch pattern.
    fn build_switch_from_bounds_check(
        &mut self,
        _bounds_block: BlockId,
        condition: &Expr,
        default_block: BlockId,
        dispatch_block: BlockId,
        info: &SwitchInfo,
    ) -> Option<Region> {
        // Extract the switch index from the condition expression.
        // The condition is the bounds check: typically CmpLtU(bound, index)
        // meaning "bound < index" (unsigned), i.e., index > bound.
        // true_block = default (out of bounds), false_block = dispatch.
        // So the index is the RHS of the comparison.
        //
        // Other patterns:
        // - CmpLeU(index, bound): index <= bound, true = dispatch, false = default
        //   → when this branch is inverted the index is the LHS
        let index_expr = match condition {
            Expr::BinOp { op, lhs, rhs } => {
                match op {
                    // CmpLtU(bound, index) means bound < index, so index is RHS.
                    crate::expr::BinOp::CmpLtU | crate::expr::BinOp::CmpLtS => {
                        (**rhs).clone()
                    }
                    // CmpLeU(index, bound) means index <= bound, so index is LHS.
                    crate::expr::BinOp::CmpLeU | crate::expr::BinOp::CmpLeS => {
                        (**lhs).clone()
                    }
                    // CmpGtU(index, bound) means index > bound, so index is LHS.
                    crate::expr::BinOp::CmpGtU | crate::expr::BinOp::CmpGtS => {
                        (**lhs).clone()
                    }
                    // CmpGeU(bound, index) means bound >= index, so index is RHS.
                    crate::expr::BinOp::CmpGeU | crate::expr::BinOp::CmpGeS => {
                        (**rhs).clone()
                    }
                    // Other comparisons: take LHS as a guess.
                    _ => (**lhs).clone(),
                }
            }
            Expr::UnOp { operand, .. } => {
                // Negated: !(...) — unwrap and try again.
                match operand.as_ref() {
                    Expr::BinOp { op, lhs, rhs } => {
                        match op {
                            crate::expr::BinOp::CmpLtU | crate::expr::BinOp::CmpLtS => (**rhs).clone(),
                            crate::expr::BinOp::CmpLeU | crate::expr::BinOp::CmpLeS => (**lhs).clone(),
                            _ => (**lhs).clone(),
                        }
                    }
                    _ => Expr::Raw("/* switch index */".to_string()),
                }
            }
            _ => Expr::Raw("/* switch index */".to_string()),
        };

        self.build_switch_region(dispatch_block, info, Some((index_expr, default_block)))
    }

    /// Build a Switch region from jump table info.
    fn build_switch_region(
        &mut self,
        dispatch_block: BlockId,
        info: &SwitchInfo,
        index_and_default: Option<(Expr, BlockId)>,
    ) -> Option<Region> {
        let (index_expr, default_block) = match index_and_default {
            Some((expr, def)) => (expr, Some(def)),
            None => (Expr::Raw("/* switch index */".to_string()), None),
        };

        // Mark dispatch block as visited.
        self.visited.insert(dispatch_block);

        // Group consecutive case values that go to the same target block.
        let mut case_groups: Vec<(Vec<u64>, BlockId)> = Vec::new();
        for (case_val, &target) in info.targets.iter().enumerate() {
            if let Some(last) = case_groups.last_mut() {
                if last.1 == target {
                    last.0.push(case_val as u64);
                    continue;
                }
            }
            case_groups.push((vec![case_val as u64], target));
        }

        // Build case bodies. Each case structures just the target block.
        let mut cases: Vec<(Vec<u64>, Vec<Region>)> = Vec::new();
        for (values, target) in &case_groups {
            if default_block == Some(*target) {
                continue; // Skip the default case — it's handled separately.
            }
            if !self.visited.contains(target) {
                self.visited.insert(*target);
                let body = vec![Region::Block(*target)];
                cases.push((values.clone(), body));
            }
        }

        // Build default body.
        let default_body = if let Some(def) = default_block {
            if !self.visited.contains(&def) {
                self.visited.insert(def);
                vec![Region::Block(def)]
            } else {
                vec![]
            }
        } else {
            vec![]
        };

        Some(Region::Switch {
            index: index_expr,
            cases,
            default: default_body,
        })
    }

    fn try_structure_if_else(
        &mut self,
        block_id: BlockId,
        condition: &Expr,
        true_block: BlockId,
        false_block: BlockId,
    ) -> Option<Region> {
        // Don't structure if either target is a back-edge (handled by loop logic).
        if self.dominates(true_block, block_id) || self.dominates(false_block, block_id) {
            return None;
        }

        let true_succs = Self::succ_ids(&self.func.blocks[true_block as usize]);
        let false_succs = Self::succ_ids(&self.func.blocks[false_block as usize]);
        let true_term = &self.func.blocks[true_block as usize].terminator;
        let false_term = &self.func.blocks[false_block as usize].terminator;

        // Case 1: both return -- simple if/else with returns.
        if matches!(true_term, Terminator::Return) && matches!(false_term, Terminator::Return) {
            self.visited.insert(true_block);
            self.visited.insert(false_block);
            return Some(Region::IfThenElse {
                condition: condition.clone(),
                then_body: vec![Region::Block(true_block)],
                else_body: vec![Region::Block(false_block)],
            });
        }

        // Case 2: diamond -- both branch to the same merge block.
        if true_succs.len() == 1 && false_succs.len() == 1 && true_succs[0] == false_succs[0] {
            self.visited.insert(true_block);
            self.visited.insert(false_block);
            return Some(Region::IfThenElse {
                condition: condition.clone(),
                then_body: vec![Region::Block(true_block)],
                else_body: vec![Region::Block(false_block)],
            });
        }

        // Case 3: if-then (no else) -- one arm falls through to the other's target.
        if true_succs.len() == 1 && true_succs[0] == false_block {
            self.visited.insert(true_block);
            return Some(Region::IfThenElse {
                condition: condition.clone(),
                then_body: vec![Region::Block(true_block)],
                else_body: vec![],
            });
        }
        if false_succs.len() == 1 && false_succs[0] == true_block {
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

        // Cases 5-6 (multi-block arms) are handled by the goto reduction
        // post-pass, which safely folds `if (c) { goto L; } <code>; L:` into
        // `if (!c) { <code> }` without risk of dropping blocks.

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
// Goto reduction passes
// ---------------------------------------------------------------------------

/// Count total gotos in a region tree.
fn count_gotos(regions: &[Region]) -> usize {
    let mut count = 0;
    for region in regions {
        match region {
            Region::Goto(_) => count += 1,
            Region::Seq(inner) => count += count_gotos(inner),
            Region::IfThenElse { then_body, else_body, .. } => {
                count += count_gotos(then_body);
                count += count_gotos(else_body);
            }
            Region::WhileLoop { body, .. } => count += count_gotos(body),
            Region::DoWhile { body, .. } => count += count_gotos(body),
            Region::Switch { cases, default, .. } => {
                for (_, body) in cases { count += count_gotos(body); }
                count += count_gotos(default);
            }
            _ => {}
        }
    }
    count
}

/// Pass 1: Remove `goto L; L:` -- goto immediately followed by its own label.
fn pass_remove_goto_to_next(regions: Vec<Region>) -> Vec<Region> {
    let mut result = Vec::with_capacity(regions.len());
    let mut i = 0;
    while i < regions.len() {
        if i + 1 < regions.len() {
            if let Region::Goto(target) = &regions[i] {
                if let Region::Label(label) = &regions[i + 1] {
                    if target == label {
                        // Skip the goto; keep the label (may be needed by others).
                        i += 1;
                        continue;
                    }
                }
            }
        }
        result.push(regions[i].clone());
        i += 1;
    }
    result
}

/// Pass 2: Simplify `if (c) { goto A; } else { goto B; }` when one target
/// is the immediately following label.
fn pass_simplify_if_goto_fallthrough(regions: Vec<Region>) -> Vec<Region> {
    let mut result = Vec::with_capacity(regions.len());
    let mut i = 0;
    while i < regions.len() {
        if i + 1 < regions.len() {
            if let Region::IfThenElse { condition, then_body, else_body } = &regions[i] {
                // Check: if (c) { goto A; } else { goto B; } Label(B):
                if then_body.len() == 1 && else_body.len() == 1 {
                    if let (Region::Goto(a), Region::Goto(b)) = (&then_body[0], &else_body[0]) {
                        if let Region::Label(next_label) = &regions[i + 1] {
                            if b == next_label {
                                // else branch falls through -> if (c) { goto A; }
                                result.push(Region::IfThenElse {
                                    condition: condition.clone(),
                                    then_body: vec![Region::Goto(*a)],
                                    else_body: vec![],
                                });
                                i += 1;
                                continue;
                            }
                            if a == next_label {
                                // then branch falls through -> if (!c) { goto B; }
                                result.push(Region::IfThenElse {
                                    condition: negate_expr(condition),
                                    then_body: vec![Region::Goto(*b)],
                                    else_body: vec![],
                                });
                                i += 1;
                                continue;
                            }
                        }
                        // Also check: Label(B) is after a Block that immediately
                        // follows (the label might be attached to a Block).
                        if let Region::Block(next_block) = &regions[i + 1] {
                            if *b == *next_block {
                                // else block is next in sequence
                                result.push(Region::IfThenElse {
                                    condition: condition.clone(),
                                    then_body: vec![Region::Goto(*a)],
                                    else_body: vec![],
                                });
                                i += 1;
                                continue;
                            }
                            if *a == *next_block {
                                result.push(Region::IfThenElse {
                                    condition: negate_expr(condition),
                                    then_body: vec![Region::Goto(*b)],
                                    else_body: vec![],
                                });
                                i += 1;
                                continue;
                            }
                        }
                    }
                }
            }
        }
        result.push(regions[i].clone());
        i += 1;
    }
    result
}

/// Pass 3: Condition inversion.
/// `if (c) { goto L; } <code>; L:` -> `if (!c) { <code> }`
///
/// This is the most impactful pass: it converts chains of if-goto into
/// nested if/else blocks. Processes from the END of the list to handle
/// inner cascades before outer ones, so nested gotos are resolved before
/// being wrapped in outer if-bodies.
fn pass_condition_inversion(regions: Vec<Region>) -> Vec<Region> {
    // Process from right to left: build result in reverse, then reverse.
    // This ensures inner if-gotos in cascades are inverted first.
    let mut result = regions.clone();

    // Find all invertible positions, starting from the end.
    let mut changed = true;
    while changed {
        changed = false;
        // Scan from the end to find the LAST invertible if-goto.
        let mut i = result.len();
        while i > 0 {
            i -= 1;
            if let Some((new_regions, skip_to)) = try_invert_at(&result, i) {
                // Rebuild result: regions[0..i] + inverted + regions[skip_to..]
                let mut new_result = result[..i].to_vec();
                new_result.extend(new_regions);
                new_result.extend_from_slice(&result[skip_to..]);
                result = new_result;
                changed = true;
                break; // Restart from the end after each change.
            }
        }
    }

    result
}

/// Try to invert the if-goto at position `i` in the region list.
/// Returns the replacement regions and the index to skip to.
/// Labels are NEVER removed here -- the orphaned label pass handles cleanup.
fn try_invert_at(regions: &[Region], i: usize) -> Option<(Vec<Region>, usize)> {
    if let Region::IfThenElse { condition, then_body, else_body } = &regions[i] {
        // Pattern: if (c) { goto L; } with empty else
        if else_body.is_empty() && then_body.len() == 1 {
            if let Region::Goto(target) = &then_body[0] {
                if let Some(label_pos) = find_label_pos(regions, i + 1, *target) {
                    let between: Vec<Region> = regions[i + 1..label_pos].to_vec();
                    if !contains_goto_to(&between, *target) {
                        let replacement = vec![Region::IfThenElse {
                            condition: negate_expr(condition),
                            then_body: between,
                            else_body: vec![],
                        }];

                        // Always keep the label; orphaned label pass cleans up later.
                        return Some((replacement, label_pos));
                    }
                }
            }
        }

        // Pattern: if (c) { } else { goto L; }
        if then_body.is_empty() && else_body.len() == 1 {
            if let Region::Goto(target) = &else_body[0] {
                if let Some(label_pos) = find_label_pos(regions, i + 1, *target) {
                    let between: Vec<Region> = regions[i + 1..label_pos].to_vec();
                    if !contains_goto_to(&between, *target) {
                        let replacement = vec![Region::IfThenElse {
                            condition: condition.clone(),
                            then_body: between,
                            else_body: vec![],
                        }];

                        return Some((replacement, label_pos));
                    }
                }
            }
        }
    }

    None
}

/// Pass 4: Remove trailing gotos from if-bodies when the target follows
/// the if statement.
///
/// Pattern: `if (!c) { ...; goto L; } L:` -> `if (!c) { ...; }`
///
/// This catches gotos that ended up inside nested if-bodies after condition
/// inversion. The trailing goto is redundant because control falls through
/// to the label after the if block.
fn pass_remove_trailing_goto_in_if(regions: Vec<Region>) -> Vec<Region> {
    let mut result = Vec::with_capacity(regions.len());
    for i in 0..regions.len() {
        if let Region::IfThenElse { condition, then_body, else_body } = &regions[i] {
            // Find the label(s) that immediately follow this if statement.
            let next_labels = collect_next_labels(&regions, i + 1);

            let new_then = strip_trailing_goto(then_body, &next_labels);
            let new_else = strip_trailing_goto(else_body, &next_labels);

            if new_then != *then_body || new_else != *else_body {
                result.push(Region::IfThenElse {
                    condition: condition.clone(),
                    then_body: new_then,
                    else_body: new_else,
                });
                continue;
            }
        }
        result.push(regions[i].clone());
    }
    result
}

/// Collect label IDs that appear in the region list at and after `start_pos`,
/// stopping at the first non-label, non-block region.
fn collect_next_labels(regions: &[Region], start_pos: usize) -> HashSet<BlockId> {
    let mut labels = HashSet::new();
    for j in start_pos..regions.len() {
        match &regions[j] {
            Region::Label(id) => { labels.insert(*id); }
            Region::Block(_) => { /* blocks can appear between labels */ }
            _ => break,
        }
    }
    labels
}

/// If the last region in `body` is a Goto to a label in `targets`, remove it.
/// Also handles the case where the goto is the last item in a nested if-body.
fn strip_trailing_goto(body: &[Region], targets: &HashSet<BlockId>) -> Vec<Region> {
    if body.is_empty() {
        return body.to_vec();
    }
    let last_idx = body.len() - 1;
    match &body[last_idx] {
        Region::Goto(id) if targets.contains(id) => {
            body[..last_idx].to_vec()
        }
        Region::IfThenElse { condition, then_body, else_body } => {
            // Recursively strip from nested if-bodies.
            let new_then = strip_trailing_goto(then_body, targets);
            let new_else = strip_trailing_goto(else_body, targets);
            if new_then != *then_body || new_else != *else_body {
                let mut result = body[..last_idx].to_vec();
                result.push(Region::IfThenElse {
                    condition: condition.clone(),
                    then_body: new_then,
                    else_body: new_else,
                });
                return result;
            }
            body.to_vec()
        }
        _ => body.to_vec(),
    }
}

/// Remove labels that have no matching goto anywhere in the tree.
fn pass_remove_orphaned_labels(regions: Vec<Region>) -> Vec<Region> {
    // Collect all goto targets in the entire tree.
    let mut goto_targets = HashSet::new();
    collect_all_goto_targets(&regions, &mut goto_targets);

    regions.into_iter().filter_map(|region| match region {
        Region::Label(id) if !goto_targets.contains(&id) => None,
        Region::IfThenElse { condition, then_body, else_body } => {
            Some(Region::IfThenElse {
                condition,
                then_body: pass_remove_orphaned_labels(then_body),
                else_body: pass_remove_orphaned_labels(else_body),
            })
        }
        Region::WhileLoop { condition, body } => {
            Some(Region::WhileLoop {
                condition,
                body: pass_remove_orphaned_labels(body),
            })
        }
        Region::DoWhile { body, condition } => {
            Some(Region::DoWhile {
                body: pass_remove_orphaned_labels(body),
                condition,
            })
        }
        Region::Seq(inner) => Some(Region::Seq(pass_remove_orphaned_labels(inner))),
        Region::Switch { index, cases, default } => {
            Some(Region::Switch {
                index,
                cases: cases.into_iter()
                    .map(|(vals, body)| (vals, pass_remove_orphaned_labels(body)))
                    .collect(),
                default: pass_remove_orphaned_labels(default),
            })
        }
        other => Some(other),
    }).collect()
}

/// Collect all goto target IDs in a region tree.
fn collect_all_goto_targets(regions: &[Region], targets: &mut HashSet<BlockId>) {
    for region in regions {
        match region {
            Region::Goto(id) => { targets.insert(*id); }
            Region::Seq(inner) => collect_all_goto_targets(inner, targets),
            Region::IfThenElse { then_body, else_body, .. } => {
                collect_all_goto_targets(then_body, targets);
                collect_all_goto_targets(else_body, targets);
            }
            Region::WhileLoop { body, .. } | Region::DoWhile { body, .. } => {
                collect_all_goto_targets(body, targets);
            }
            Region::Switch { cases, default, .. } => {
                for (_, body) in cases { collect_all_goto_targets(body, targets); }
                collect_all_goto_targets(default, targets);
            }
            _ => {}
        }
    }
}

/// Recursively apply goto reduction to nested regions, passing context
/// about labels visible at the outer level.
fn pass_recurse_reduce(regions: Vec<Region>) -> Vec<Region> {
    let mut result = Vec::with_capacity(regions.len());
    for i in 0..regions.len() {
        match &regions[i] {
            Region::IfThenElse { condition, then_body, else_body } => {
                // Collect labels that follow this if statement at the current level.
                let outer_labels = collect_all_labels_after(&regions, i + 1);

                // Apply goto reduction inside the bodies, with awareness of outer labels.
                let new_then = reduce_gotos_with_context(then_body.clone(), &outer_labels);
                let new_else = reduce_gotos_with_context(else_body.clone(), &outer_labels);
                result.push(Region::IfThenElse {
                    condition: condition.clone(),
                    then_body: new_then,
                    else_body: new_else,
                });
            }
            Region::WhileLoop { condition, body } => {
                result.push(Region::WhileLoop {
                    condition: condition.clone(),
                    body: reduce_gotos(body.clone()),
                });
            }
            Region::DoWhile { body, condition } => {
                result.push(Region::DoWhile {
                    body: reduce_gotos(body.clone()),
                    condition: condition.clone(),
                });
            }
            Region::Seq(inner) => {
                result.push(Region::Seq(reduce_gotos(inner.clone())));
            }
            Region::Switch { index, cases, default } => {
                result.push(Region::Switch {
                    index: index.clone(),
                    cases: cases.iter()
                        .map(|(vals, body)| (vals.clone(), reduce_gotos(body.clone())))
                        .collect(),
                    default: reduce_gotos(default.clone()),
                });
            }
            other => {
                result.push(other.clone());
            }
        }
    }
    result
}

/// Collect ALL labels that appear anywhere after position `start_pos`.
fn collect_all_labels_after(regions: &[Region], start_pos: usize) -> HashSet<BlockId> {
    let mut labels = HashSet::new();
    for j in start_pos..regions.len() {
        collect_labels_in_region(&regions[j], &mut labels);
    }
    labels
}

/// Collect all Label IDs in a region tree.
fn collect_labels_in_region(region: &Region, labels: &mut HashSet<BlockId>) {
    match region {
        Region::Label(id) => { labels.insert(*id); }
        Region::Seq(inner) => {
            for r in inner {
                collect_labels_in_region(r, labels);
            }
        }
        Region::IfThenElse { then_body, else_body, .. } => {
            for r in then_body {
                collect_labels_in_region(r, labels);
            }
            for r in else_body {
                collect_labels_in_region(r, labels);
            }
        }
        Region::WhileLoop { body, .. } | Region::DoWhile { body, .. } => {
            for r in body {
                collect_labels_in_region(r, labels);
            }
        }
        Region::Switch { cases, default, .. } => {
            for (_, body) in cases {
                for r in body {
                    collect_labels_in_region(r, labels);
                }
            }
            for r in default {
                collect_labels_in_region(r, labels);
            }
        }
        _ => {}
    }
}

/// Apply goto reduction with knowledge of labels visible at the outer level.
/// Gotos to outer labels can be treated as "exit from this scope" and
/// condition inversion can be applied.
fn reduce_gotos_with_context(regions: Vec<Region>, outer_labels: &HashSet<BlockId>) -> Vec<Region> {
    // First, apply standard reduction.
    let mut result = regions;
    for _ in 0..10 {
        let before = count_gotos(&result);
        result = pass_remove_goto_to_next(result);
        result = pass_simplify_if_goto_fallthrough(result);
        result = pass_condition_inversion(result);
        result = pass_remove_trailing_goto_in_if(result);
        result = pass_invert_goto_to_outer(result, outer_labels);
        // Recurse into nested regions, passing accumulated outer labels.
        result = pass_recurse_reduce_with_context(result, outer_labels);
        let after = count_gotos(&result);
        if after >= before {
            break;
        }
    }
    result
}

/// Recursively apply goto reduction to nested regions, passing outer labels
/// down to deeper levels.
fn pass_recurse_reduce_with_context(regions: Vec<Region>, inherited_labels: &HashSet<BlockId>) -> Vec<Region> {
    let mut result = Vec::with_capacity(regions.len());
    for i in 0..regions.len() {
        match &regions[i] {
            Region::IfThenElse { condition, then_body, else_body } => {
                // Labels after this if at the current level + inherited outer labels.
                let mut outer_labels = collect_all_labels_after(&regions, i + 1);
                for &label in inherited_labels {
                    outer_labels.insert(label);
                }

                let new_then = reduce_gotos_with_context(then_body.clone(), &outer_labels);
                let new_else = reduce_gotos_with_context(else_body.clone(), &outer_labels);
                result.push(Region::IfThenElse {
                    condition: condition.clone(),
                    then_body: new_then,
                    else_body: new_else,
                });
            }
            Region::WhileLoop { condition, body } => {
                result.push(Region::WhileLoop {
                    condition: condition.clone(),
                    body: reduce_gotos(body.clone()),
                });
            }
            Region::DoWhile { body, condition } => {
                result.push(Region::DoWhile {
                    body: reduce_gotos(body.clone()),
                    condition: condition.clone(),
                });
            }
            Region::Seq(inner) => {
                result.push(Region::Seq(reduce_gotos(inner.clone())));
            }
            Region::Switch { index, cases, default } => {
                result.push(Region::Switch {
                    index: index.clone(),
                    cases: cases.iter()
                        .map(|(vals, body)| (vals.clone(), reduce_gotos(body.clone())))
                        .collect(),
                    default: reduce_gotos(default.clone()),
                });
            }
            other => {
                result.push(other.clone());
            }
        }
    }
    result
}

/// Invert gotos that target labels at the outer level.
///
/// Pattern: `if (c) { goto L; } <code>` where L is an outer label
/// -> `if (!c) { <code> }` with the remaining code after this if
fn pass_invert_goto_to_outer(regions: Vec<Region>, outer_labels: &HashSet<BlockId>) -> Vec<Region> {
    let mut result = Vec::new();
    let mut i = 0;
    while i < regions.len() {
        if let Region::IfThenElse { condition, then_body, else_body } = &regions[i] {
            // Pattern: if (c) { goto L; } where L is an outer label
            if else_body.is_empty() && then_body.len() == 1 {
                if let Region::Goto(target) = &then_body[0] {
                    if outer_labels.contains(target) {
                        // Collect all remaining regions in this scope.
                        let remaining: Vec<Region> = regions[i + 1..].to_vec();
                        // Check that remaining code doesn't have gotos to the same outer target
                        // (those would need their own inversion first).
                        // Only invert if remaining is non-empty.
                        if !remaining.is_empty() && !contains_goto_to(&remaining, *target) {
                            result.push(Region::IfThenElse {
                                condition: negate_expr(condition),
                                then_body: remaining,
                                else_body: vec![],
                            });
                            break; // consumed all remaining
                        }
                    }
                }
            }
        }
        result.push(regions[i].clone());
        i += 1;
    }
    result
}

/// Find the position of `Label(target)` starting from `start_pos`.
fn find_label_pos(regions: &[Region], start_pos: usize, target: BlockId) -> Option<usize> {
    for j in start_pos..regions.len() {
        if let Region::Label(id) = &regions[j] {
            if *id == target {
                return Some(j);
            }
        }
    }
    None
}

/// Check if any region in the list contains a goto to the given target.
fn contains_goto_to(regions: &[Region], target: BlockId) -> bool {
    for region in regions {
        match region {
            Region::Goto(id) if *id == target => return true,
            Region::Seq(inner) => {
                if contains_goto_to(inner, target) {
                    return true;
                }
            }
            Region::IfThenElse { then_body, else_body, .. } => {
                if contains_goto_to(then_body, target) || contains_goto_to(else_body, target) {
                    return true;
                }
            }
            Region::WhileLoop { body, .. } | Region::DoWhile { body, .. } => {
                if contains_goto_to(body, target) {
                    return true;
                }
            }
            Region::Switch { cases, default, .. } => {
                for (_, body) in cases {
                    if contains_goto_to(body, target) { return true; }
                }
                if contains_goto_to(default, target) { return true; }
            }
            _ => {}
        }
    }
    false
}

// ---------------------------------------------------------------------------
// Expression negation
// ---------------------------------------------------------------------------

/// Negate a boolean expression, simplifying where possible.
/// `a == b` -> `a != b`, `a < b` -> `a >= b`, etc.
pub(crate) fn negate_expr(expr: &Expr) -> Expr {
    match expr {
        Expr::BinOp { op, lhs, rhs } => {
            if let Some(negated) = negate_comparison(*op) {
                return Expr::BinOp {
                    op: negated,
                    lhs: lhs.clone(),
                    rhs: rhs.clone(),
                };
            }
            Expr::UnOp {
                op: crate::expr::UnOp::LogicNot,
                operand: Box::new(expr.clone()),
            }
        }
        Expr::UnOp {
            op: crate::expr::UnOp::LogicNot,
            operand,
        } => {
            // Double negation: !!x -> x.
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

    #[test]
    fn goto_to_next_removed() {
        let regions = vec![
            Region::Goto(5),
            Region::Label(5),
            Region::Block(5),
        ];
        let reduced = pass_remove_goto_to_next(regions);
        // The goto should be removed, label and block remain.
        assert_eq!(reduced.len(), 2);
        assert!(matches!(&reduced[0], Region::Label(5)));
    }

    #[test]
    fn if_goto_fallthrough_simplified() {
        let cond = Expr::Var(0);
        let regions = vec![
            Region::IfThenElse {
                condition: cond.clone(),
                then_body: vec![Region::Goto(10)],
                else_body: vec![Region::Goto(5)],
            },
            Region::Label(5),
            Region::Block(5),
        ];
        let reduced = pass_simplify_if_goto_fallthrough(regions);
        // Should simplify to: if (cond) { goto 10; } Label(5) Block(5)
        assert_eq!(reduced.len(), 3);
        if let Region::IfThenElse { else_body, .. } = &reduced[0] {
            assert!(else_body.is_empty(), "else body should be empty after fallthrough simplification");
        } else {
            panic!("expected IfThenElse");
        }
    }

    #[test]
    fn condition_inversion() {
        let cond = Expr::Var(0);
        let regions = vec![
            Region::IfThenElse {
                condition: cond.clone(),
                then_body: vec![Region::Goto(10)],
                else_body: vec![],
            },
            Region::Block(5),
            Region::Block(6),
            Region::Label(10),
            Region::Block(10),
        ];
        let reduced = pass_condition_inversion(regions);
        // Should become: if (!cond) { Block(5); Block(6); } Label(10) Block(10)
        // or if the label is removable, just: if (!cond) { Block(5); Block(6); } Block(10)
        assert!(reduced.len() < 5, "should have fewer regions after inversion, got {}", reduced.len());
        if let Region::IfThenElse { then_body, else_body, .. } = &reduced[0] {
            assert_eq!(then_body.len(), 2, "then body should contain the two blocks");
            assert!(else_body.is_empty());
        } else {
            panic!("expected IfThenElse, got {:?}", reduced[0]);
        }
    }
}
