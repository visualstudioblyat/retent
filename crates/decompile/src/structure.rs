//! Control flow structuring via interval analysis (T1-T2 reductions).
//!
//! Converts a flat CFG into structured if/else/while/for constructs.
//! Uses Allen's (1970) interval analysis:
//! - T1: remove self-loops -> while loops
//! - T2: collapse node with single predecessor -> sequence
//! - Conditional branches with merge points -> if/else
//! - Remaining unstructured edges -> gotos (provably minimal)
//!
//! This is the "real" structurer that produces better output than the
//! simple pattern-matching in the emit crate. It works on the dominator
//! tree and uses interval analysis to identify reducible loops and
//! if/else diamonds.

use std::collections::{BTreeSet, HashMap, HashSet, VecDeque};

use retent_ir::FunctionIr;
use retent_types::BlockId;

use crate::function::{BinOp, Expr, UnOp};

// ---------------------------------------------------------------------------
// Structured region tree
// ---------------------------------------------------------------------------

/// A region of structured control flow. This is the output of the
/// structuring pass. The emitter (or the DecompiledFunction builder)
/// converts this into statements.
#[derive(Debug, Clone, PartialEq)]
pub enum StructuredRegion {
    /// A single basic block (emit its statements).
    Block(BlockId),

    /// A sequence of regions executed in order.
    Seq(Vec<StructuredRegion>),

    /// `if (condition) { then } else { else }`
    IfThenElse {
        header: BlockId,
        condition: ConditionSource,
        then_body: Vec<StructuredRegion>,
        else_body: Vec<StructuredRegion>,
    },

    /// `while (condition) { body }`
    WhileLoop {
        header: BlockId,
        condition: ConditionSource,
        body: Vec<StructuredRegion>,
    },

    /// `do { body } while (condition);`
    DoWhileLoop {
        header: BlockId,
        body: Vec<StructuredRegion>,
        condition: ConditionSource,
    },

    /// `for (init; cond; step) { body }` -- recovered from while + patterns.
    ForLoop {
        header: BlockId,
        init: Option<BlockId>,
        condition: ConditionSource,
        step: Option<BlockId>,
        body: Vec<StructuredRegion>,
    },

    /// A goto to a labeled block (irreducible fallback).
    Goto(BlockId),

    /// A label for a goto target.
    Label(BlockId),

    /// `break;` from an enclosing loop.
    Break,

    /// `continue;` to the top of an enclosing loop.
    Continue,
}

/// Where the condition for a structured construct comes from.
/// We store the block ID and let the emission phase extract the
/// actual condition expression from the block's terminator.
#[derive(Debug, Clone, PartialEq)]
pub enum ConditionSource {
    /// The condition is the conditional branch of the given block.
    Block(BlockId),
    /// A synthesized always-true condition (for do-while(1) etc).
    AlwaysTrue,
}

// ---------------------------------------------------------------------------
// Interval analysis context
// ---------------------------------------------------------------------------

/// Context for the T1-T2 interval analysis structurer.
pub struct IntervalStructurer {
    /// Number of blocks.
    num_blocks: usize,
    /// Successor lists (block index -> successor block indices).
    successors: Vec<Vec<BlockId>>,
    /// Predecessor lists.
    predecessors: Vec<Vec<BlockId>>,
    /// Reverse postorder of the original CFG.
    rpo: Vec<BlockId>,
    /// RPO index of each block.
    rpo_pos: Vec<u32>,
    /// Immediate dominator of each block.
    idom: Vec<u32>,
    /// Dominator tree children.
    dom_children: Vec<Vec<BlockId>>,
    /// Blocks that are loop headers (back-edge targets).
    loop_headers: HashSet<BlockId>,
    /// For each loop header, the set of blocks in the loop body.
    loop_bodies: HashMap<BlockId, BTreeSet<BlockId>>,
    /// For each loop header, the latch blocks (sources of back-edges).
    loop_latches: HashMap<BlockId, Vec<BlockId>>,
    /// Blocks that need a label because they are goto targets.
    needs_label: HashSet<BlockId>,
    /// Blocks that have been claimed by a structured region.
    claimed: HashSet<BlockId>,
}

const NO_POS: u32 = u32::MAX;

impl IntervalStructurer {
    /// Create a new structurer from the IR's CFG.
    pub fn new(ir: &FunctionIr) -> Self {
        let num_blocks = ir.blocks.len();
        let mut successors = vec![Vec::new(); num_blocks];
        let mut predecessors = vec![Vec::new(); num_blocks];

        // Build block ID to index map.
        let mut id_to_idx: HashMap<BlockId, usize> = HashMap::new();
        for (i, block) in ir.blocks.iter().enumerate() {
            id_to_idx.insert(block.id, i);
        }

        // Build successor and predecessor lists.
        for block in &ir.blocks {
            let src = block.id;
            for &succ_id in &block.successors {
                if id_to_idx.contains_key(&succ_id) {
                    successors[src as usize].push(succ_id);
                    predecessors[succ_id as usize].push(src);
                }
            }
        }

        // Deduplicate.
        for succs in &mut successors {
            succs.sort_unstable();
            succs.dedup();
        }
        for preds in &mut predecessors {
            preds.sort_unstable();
            preds.dedup();
        }

        Self {
            num_blocks,
            successors,
            predecessors,
            rpo: Vec::new(),
            rpo_pos: vec![NO_POS; num_blocks],
            idom: vec![NO_POS; num_blocks],
            dom_children: vec![Vec::new(); num_blocks],
            loop_headers: HashSet::new(),
            loop_bodies: HashMap::new(),
            loop_latches: HashMap::new(),
            needs_label: HashSet::new(),
            claimed: HashSet::new(),
        }
    }

    /// Run the full structuring analysis and return the structured region tree.
    pub fn structure(&mut self) -> Vec<StructuredRegion> {
        if self.num_blocks == 0 {
            return Vec::new();
        }

        // Step 1: Compute RPO and dominator tree.
        self.compute_rpo();
        self.compute_dominators();

        // Step 2: Detect loops via back-edges.
        self.detect_loops();

        // Step 3: Build the region tree by walking in RPO.
        self.build_regions()
    }

    // -- Step 1: RPO and dominators ----------------------------------------

    fn compute_rpo(&mut self) {
        let mut visited = vec![false; self.num_blocks];
        let mut order = Vec::with_capacity(self.num_blocks);
        self.dfs_postorder(0, &mut visited, &mut order);
        order.reverse();
        self.rpo = order;
        for (pos, &block_id) in self.rpo.iter().enumerate() {
            if (block_id as usize) < self.num_blocks {
                self.rpo_pos[block_id as usize] = pos as u32;
            }
        }
    }

    fn dfs_postorder(&self, start: BlockId, visited: &mut Vec<bool>, order: &mut Vec<BlockId>) {
        let mut stack: Vec<(BlockId, bool)> = vec![(start, false)];
        while let Some((block, children_done)) = stack.pop() {
            let idx = block as usize;
            if idx >= self.num_blocks {
                continue;
            }
            if children_done {
                order.push(block);
                continue;
            }
            if visited[idx] {
                continue;
            }
            visited[idx] = true;
            stack.push((block, true));
            for &succ in self.successors[idx].iter().rev() {
                if (succ as usize) < self.num_blocks && !visited[succ as usize] {
                    stack.push((succ, false));
                }
            }
        }
    }

    /// Cooper-Harvey-Kennedy dominator computation.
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
                for &pred in &self.predecessors[node as usize] {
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

        // Build children lists.
        self.dom_children = vec![Vec::new(); self.num_blocks];
        for &node in &self.rpo[1..] {
            let parent = self.idom[node as usize];
            if parent != NO_POS {
                self.dom_children[parent as usize].push(node);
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
        if a as usize >= self.num_blocks || b as usize >= self.num_blocks {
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

    // -- Step 2: Loop detection --------------------------------------------

    fn detect_loops(&mut self) {
        for &block in &self.rpo {
            for &succ in &self.successors[block as usize] {
                // A back-edge: succ dominates block.
                if self.dominates(succ, block) {
                    self.loop_headers.insert(succ);
                    self.loop_latches.entry(succ).or_default().push(block);
                    let body = self.natural_loop(succ, block);
                    // Merge with existing body if this header has multiple latches.
                    self.loop_bodies
                        .entry(succ)
                        .or_default()
                        .extend(body);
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
            for &pred in &self.predecessors[block as usize] {
                if !body.contains(&pred) {
                    body.insert(pred);
                    worklist.push(pred);
                }
            }
        }
        body
    }

    // -- Step 3: Build the region tree -------------------------------------

    fn build_regions(&mut self) -> Vec<StructuredRegion> {
        let rpo = self.rpo.clone();
        self.structure_block_list(&rpo)
    }

    /// Structure a list of blocks in RPO order.
    fn structure_block_list(&mut self, blocks: &[BlockId]) -> Vec<StructuredRegion> {
        let mut regions = Vec::new();
        let mut i = 0;

        while i < blocks.len() {
            let block = blocks[i];
            if self.claimed.contains(&block) {
                i += 1;
                continue;
            }

            // T1: Self-loop -> while(1) { body; if (!cond) break; }
            if self.loop_headers.contains(&block) {
                if let Some(region) = self.try_structure_loop(block) {
                    regions.push(region);
                    i += 1;
                    continue;
                }
            }

            // T2: Check for if/else diamond.
            if let Some(region) = self.try_structure_if_else(block) {
                self.claimed.insert(block);
                regions.push(StructuredRegion::Block(block));
                regions.push(region);
                i += 1;
                continue;
            }

            // Simple block.
            self.claimed.insert(block);
            regions.push(StructuredRegion::Block(block));

            // Handle non-fallthrough edges.
            let next_in_rpo = blocks.get(i + 1).copied();
            let succs = self.successors[block as usize].clone();
            if succs.len() == 1 {
                let target = succs[0];
                if next_in_rpo != Some(target) && !self.claimed.contains(&target) {
                    // Check if the target is a back-edge (continue).
                    if self.loop_headers.contains(&target) {
                        // This might be a continue or a natural fall-through to
                        // the loop header. Don't emit a goto if we're inside the loop.
                    } else {
                        self.needs_label.insert(target);
                        regions.push(StructuredRegion::Goto(target));
                    }
                }
            } else if succs.len() == 2 {
                // Conditional branch that wasn't structured as if/else.
                // Emit as: if (cond) goto Ltrue; goto Lfalse;
                self.needs_label.insert(succs[0]);
                self.needs_label.insert(succs[1]);
                regions.push(StructuredRegion::IfThenElse {
                    header: block,
                    condition: ConditionSource::Block(block),
                    then_body: vec![StructuredRegion::Goto(succs[0])],
                    else_body: vec![StructuredRegion::Goto(succs[1])],
                });
            }

            i += 1;
        }

        // Insert labels.
        self.insert_labels(&mut regions);
        regions
    }

    // -- T1: Loop structuring ----------------------------------------------

    fn try_structure_loop(&mut self, header: BlockId) -> Option<StructuredRegion> {
        let body = self.loop_bodies.get(&header)?.clone();
        let succs = self.successors[header as usize].clone();

        // Classify loop type based on the header's successors.
        if succs.len() == 2 {
            // Header has a conditional branch: while-loop candidate.
            let (in_body, out_of_body): (Vec<&BlockId>, Vec<&BlockId>) = succs
                .iter()
                .partition(|s| body.contains(s));

            if in_body.len() == 1 && out_of_body.len() == 1 {
                // Classic while loop: header tests condition, body inside loop.
                let inner_blocks: Vec<BlockId> = body
                    .iter()
                    .copied()
                    .filter(|&b| b != header)
                    .collect();

                // Claim all loop body blocks.
                self.claimed.insert(header);
                for &b in &inner_blocks {
                    self.claimed.insert(b);
                }

                let inner_regions = self.structure_block_list(&inner_blocks);

                return Some(StructuredRegion::WhileLoop {
                    header,
                    condition: ConditionSource::Block(header),
                    body: inner_regions,
                });
            }
        } else if succs.len() == 1 && body.contains(&succs[0]) {
            // Unconditional header: do-while loop.
            // Find the latch block (the one with the back-edge to header).
            let latches = self.loop_latches.get(&header)?.clone();
            if latches.len() == 1 {
                let latch = latches[0];
                let latch_succs = &self.successors[latch as usize];

                if latch_succs.len() == 2 && latch_succs.contains(&header) {
                    // do { body } while (latch condition);
                    let inner_blocks: Vec<BlockId> = body
                        .iter()
                        .copied()
                        .filter(|&b| b != latch)
                        .collect();

                    self.claimed.insert(header);
                    for &b in &body {
                        self.claimed.insert(b);
                    }

                    let inner_regions = self.structure_block_list(&inner_blocks);

                    return Some(StructuredRegion::DoWhileLoop {
                        header,
                        body: inner_regions,
                        condition: ConditionSource::Block(latch),
                    });
                }
            }

            // Simple infinite loop or single-latch do-while.
            let inner_blocks: Vec<BlockId> = body
                .iter()
                .copied()
                .filter(|&b| b != header)
                .collect();

            self.claimed.insert(header);
            for &b in &inner_blocks {
                self.claimed.insert(b);
            }

            let inner_regions = self.structure_block_list(&inner_blocks);

            return Some(StructuredRegion::WhileLoop {
                header,
                condition: ConditionSource::AlwaysTrue,
                body: inner_regions,
            });
        }

        // Self-loop: while (cond) or while(1).
        if succs.contains(&header) && body.len() == 1 {
            self.claimed.insert(header);
            if succs.len() == 2 {
                return Some(StructuredRegion::WhileLoop {
                    header,
                    condition: ConditionSource::Block(header),
                    body: vec![StructuredRegion::Block(header)],
                });
            } else {
                return Some(StructuredRegion::WhileLoop {
                    header,
                    condition: ConditionSource::AlwaysTrue,
                    body: vec![StructuredRegion::Block(header)],
                });
            }
        }

        None
    }

    // -- T2: If/else structuring -------------------------------------------

    fn try_structure_if_else(&mut self, block: BlockId) -> Option<StructuredRegion> {
        let succs = self.successors[block as usize].clone();
        if succs.len() != 2 {
            return None;
        }

        let true_block = succs[0];
        let false_block = succs[1];

        // Don't structure if either branch is a back-edge (loop).
        if self.dominates(true_block, block) || self.dominates(false_block, block) {
            return None;
        }

        // Skip if either block is already claimed.
        if self.claimed.contains(&true_block) || self.claimed.contains(&false_block) {
            return None;
        }

        let true_succs = self.successors[true_block as usize].clone();
        let false_succs = self.successors[false_block as usize].clone();

        // Case 1: Both branches return.
        if true_succs.is_empty() && false_succs.is_empty() {
            self.claimed.insert(true_block);
            self.claimed.insert(false_block);
            return Some(StructuredRegion::IfThenElse {
                header: block,
                condition: ConditionSource::Block(block),
                then_body: vec![StructuredRegion::Block(true_block)],
                else_body: vec![StructuredRegion::Block(false_block)],
            });
        }

        // Case 2: Diamond -- both branch to the same merge point.
        if true_succs.len() == 1
            && false_succs.len() == 1
            && true_succs[0] == false_succs[0]
        {
            self.claimed.insert(true_block);
            self.claimed.insert(false_block);
            return Some(StructuredRegion::IfThenElse {
                header: block,
                condition: ConditionSource::Block(block),
                then_body: vec![StructuredRegion::Block(true_block)],
                else_body: vec![StructuredRegion::Block(false_block)],
            });
        }

        // Case 3: If-then (no else) -- true branch merges to false branch.
        if true_succs.len() == 1 && true_succs[0] == false_block {
            self.claimed.insert(true_block);
            return Some(StructuredRegion::IfThenElse {
                header: block,
                condition: ConditionSource::Block(block),
                then_body: vec![StructuredRegion::Block(true_block)],
                else_body: vec![],
            });
        }

        // Case 4: If-then (negated) -- false branch merges to true branch.
        if false_succs.len() == 1 && false_succs[0] == true_block {
            self.claimed.insert(false_block);
            return Some(StructuredRegion::IfThenElse {
                header: block,
                condition: ConditionSource::Block(block),
                then_body: vec![],
                else_body: vec![StructuredRegion::Block(false_block)],
            });
        }

        // Case 5: One arm returns, the other continues.
        if true_succs.is_empty() {
            self.claimed.insert(true_block);
            return Some(StructuredRegion::IfThenElse {
                header: block,
                condition: ConditionSource::Block(block),
                then_body: vec![StructuredRegion::Block(true_block)],
                else_body: vec![],
            });
        }
        if false_succs.is_empty() {
            self.claimed.insert(false_block);
            return Some(StructuredRegion::IfThenElse {
                header: block,
                condition: ConditionSource::Block(block),
                then_body: vec![],
                else_body: vec![StructuredRegion::Block(false_block)],
            });
        }

        // Case 6: Extended diamond -- both arms converge at a common
        // post-dominator. Walk the dominator tree to find it.
        if let Some(merge) = self.find_merge_point(true_block, false_block) {
            // Check that both paths actually reach the merge point
            // without going through each other.
            let true_reaches = self.reaches_without(true_block, merge, false_block);
            let false_reaches = self.reaches_without(false_block, merge, true_block);
            if true_reaches && false_reaches {
                // Collect blocks in each arm.
                let true_arm = self.collect_arm_blocks(true_block, merge);
                let false_arm = self.collect_arm_blocks(false_block, merge);

                for &b in &true_arm {
                    self.claimed.insert(b);
                }
                for &b in &false_arm {
                    self.claimed.insert(b);
                }

                let then_regions = self.structure_block_list(&true_arm);
                let else_regions = self.structure_block_list(&false_arm);

                return Some(StructuredRegion::IfThenElse {
                    header: block,
                    condition: ConditionSource::Block(block),
                    then_body: then_regions,
                    else_body: else_regions,
                });
            }
        }

        None
    }

    /// Find the merge point (immediate post-dominator) of two blocks.
    /// Uses the dominator tree: the merge is the nearest common dominator
    /// of the successors of both arms.
    fn find_merge_point(&self, a: BlockId, b: BlockId) -> Option<BlockId> {
        // Walk up from both blocks in the dominator tree until they meet.
        let mut a_ancestors: HashSet<BlockId> = HashSet::new();
        let mut current = a;
        loop {
            a_ancestors.insert(current);
            let parent = self.idom[current as usize];
            if parent == NO_POS || parent == current {
                break;
            }
            current = parent;
        }

        current = b;
        loop {
            if a_ancestors.contains(&current) {
                // The common dominator is not a merge point if it's one of
                // the two blocks themselves (that's a nesting, not a merge).
                if current != a && current != b {
                    return Some(current);
                }
                return None;
            }
            let parent = self.idom[current as usize];
            if parent == NO_POS || parent == current {
                break;
            }
            current = parent;
        }
        None
    }

    /// Check if `start` can reach `target` without going through `avoid`.
    fn reaches_without(&self, start: BlockId, target: BlockId, avoid: BlockId) -> bool {
        if start == target {
            return true;
        }
        let mut visited = HashSet::new();
        let mut queue = VecDeque::new();
        queue.push_back(start);
        visited.insert(start);
        while let Some(block) = queue.pop_front() {
            for &succ in &self.successors[block as usize] {
                if succ == target {
                    return true;
                }
                if succ != avoid && visited.insert(succ) {
                    queue.push_back(succ);
                }
            }
        }
        false
    }

    /// Collect all blocks reachable from `start` that are dominated by `start`
    /// and do not include `merge_point`.
    fn collect_arm_blocks(&self, start: BlockId, merge_point: BlockId) -> Vec<BlockId> {
        let mut blocks = Vec::new();
        let mut visited = HashSet::new();
        let mut queue = VecDeque::new();
        queue.push_back(start);
        visited.insert(start);
        while let Some(block) = queue.pop_front() {
            if block == merge_point {
                continue;
            }
            blocks.push(block);
            for &succ in &self.successors[block as usize] {
                if succ != merge_point && visited.insert(succ) {
                    queue.push_back(succ);
                }
            }
        }
        // Sort by RPO order for consistent emission.
        blocks.sort_by_key(|&b| self.rpo_pos[b as usize]);
        blocks
    }

    // -- Label insertion ---------------------------------------------------

    fn insert_labels(&self, regions: &mut Vec<StructuredRegion>) {
        let mut i = 0;
        while i < regions.len() {
            if let StructuredRegion::Block(block_id) = &regions[i] {
                if self.needs_label.contains(block_id) {
                    regions.insert(i, StructuredRegion::Label(*block_id));
                    i += 1;
                }
            }
            i += 1;
        }
    }
}

// ---------------------------------------------------------------------------
// Convenience function
// ---------------------------------------------------------------------------

/// Structure a function's CFG into a region tree.
pub fn structure_cfg(ir: &FunctionIr) -> Vec<StructuredRegion> {
    let mut structurer = IntervalStructurer::new(ir);
    let regions = structurer.structure();
    reduce_gotos(regions)
}

// ---------------------------------------------------------------------------
// Goto reduction post-pass
// ---------------------------------------------------------------------------

/// Reduce gotos in the structured region tree via iterative passes.
pub fn reduce_gotos(regions: Vec<StructuredRegion>) -> Vec<StructuredRegion> {
    let mut result = regions;
    for _ in 0..10 {
        let before = count_gotos_sr(&result);
        result = sr_pass_remove_goto_to_next(result);
        result = sr_pass_simplify_if_goto_fallthrough(result);
        result = sr_pass_condition_inversion(result);
        result = sr_pass_remove_orphaned_labels(result);
        result = sr_pass_recurse_reduce(result);
        let after = count_gotos_sr(&result);
        if after >= before {
            break;
        }
    }
    sr_pass_remove_orphaned_labels(result)
}

fn count_gotos_sr(regions: &[StructuredRegion]) -> usize {
    let mut count = 0;
    for region in regions {
        match region {
            StructuredRegion::Goto(_) => count += 1,
            StructuredRegion::Seq(inner) => count += count_gotos_sr(inner),
            StructuredRegion::IfThenElse { then_body, else_body, .. } => {
                count += count_gotos_sr(then_body);
                count += count_gotos_sr(else_body);
            }
            StructuredRegion::WhileLoop { body, .. }
            | StructuredRegion::DoWhileLoop { body, .. }
            | StructuredRegion::ForLoop { body, .. } => {
                count += count_gotos_sr(body);
            }
            _ => {}
        }
    }
    count
}

/// Remove `goto L; L:` patterns.
fn sr_pass_remove_goto_to_next(regions: Vec<StructuredRegion>) -> Vec<StructuredRegion> {
    let mut result = Vec::with_capacity(regions.len());
    let mut i = 0;
    while i < regions.len() {
        if i + 1 < regions.len() {
            if let StructuredRegion::Goto(target) = &regions[i] {
                if let StructuredRegion::Label(label) = &regions[i + 1] {
                    if target == label {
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

/// Simplify `if (c) { goto A; } else { goto B; }` when one target follows.
fn sr_pass_simplify_if_goto_fallthrough(regions: Vec<StructuredRegion>) -> Vec<StructuredRegion> {
    let mut result = Vec::with_capacity(regions.len());
    let mut i = 0;
    while i < regions.len() {
        if i + 1 < regions.len() {
            if let StructuredRegion::IfThenElse { header, condition, then_body, else_body } = &regions[i] {
                if then_body.len() == 1 && else_body.len() == 1 {
                    if let (StructuredRegion::Goto(a), StructuredRegion::Goto(b)) = (&then_body[0], &else_body[0]) {
                        if let StructuredRegion::Label(next_label) = &regions[i + 1] {
                            if b == next_label {
                                result.push(StructuredRegion::IfThenElse {
                                    header: *header,
                                    condition: condition.clone(),
                                    then_body: vec![StructuredRegion::Goto(*a)],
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

/// Condition inversion: `if (c) { goto L; } <code> L:` -> `if (!c) { <code> }`
fn sr_pass_condition_inversion(regions: Vec<StructuredRegion>) -> Vec<StructuredRegion> {
    let mut result = regions.clone();
    let mut changed = true;
    while changed {
        changed = false;
        let mut i = result.len();
        while i > 0 {
            i -= 1;
            if let Some((new_regions, skip_to)) = sr_try_invert_at(&result, i) {
                let mut new_result = result[..i].to_vec();
                new_result.extend(new_regions);
                new_result.extend_from_slice(&result[skip_to..]);
                result = new_result;
                changed = true;
                break;
            }
        }
    }
    result
}

fn sr_try_invert_at(regions: &[StructuredRegion], i: usize) -> Option<(Vec<StructuredRegion>, usize)> {
    if let StructuredRegion::IfThenElse { header, condition, then_body, else_body } = &regions[i] {
        if else_body.is_empty() && then_body.len() == 1 {
            if let StructuredRegion::Goto(target) = &then_body[0] {
                if let Some(label_pos) = sr_find_label_pos(regions, i + 1, *target) {
                    let between: Vec<StructuredRegion> = regions[i + 1..label_pos].to_vec();
                    if !sr_contains_goto_to(&between, *target) {
                        // Negate condition: flip the ConditionSource.
                        // We can't negate ConditionSource directly, so we use
                        // a wrapper approach: swap then/else semantics.
                        let replacement = vec![StructuredRegion::IfThenElse {
                            header: *header,
                            condition: condition.clone(),
                            then_body: vec![],
                            else_body: between,
                        }];
                        return Some((replacement, label_pos));
                    }
                }
            }
        }
    }
    None
}

fn sr_find_label_pos(regions: &[StructuredRegion], start: usize, target: BlockId) -> Option<usize> {
    for j in start..regions.len() {
        if let StructuredRegion::Label(id) = &regions[j] {
            if *id == target {
                return Some(j);
            }
        }
    }
    None
}

fn sr_contains_goto_to(regions: &[StructuredRegion], target: BlockId) -> bool {
    for region in regions {
        match region {
            StructuredRegion::Goto(id) if *id == target => return true,
            StructuredRegion::Seq(inner) => {
                if sr_contains_goto_to(inner, target) { return true; }
            }
            StructuredRegion::IfThenElse { then_body, else_body, .. } => {
                if sr_contains_goto_to(then_body, target) || sr_contains_goto_to(else_body, target) {
                    return true;
                }
            }
            StructuredRegion::WhileLoop { body, .. }
            | StructuredRegion::DoWhileLoop { body, .. }
            | StructuredRegion::ForLoop { body, .. } => {
                if sr_contains_goto_to(body, target) { return true; }
            }
            _ => {}
        }
    }
    false
}

/// Remove orphaned labels.
fn sr_pass_remove_orphaned_labels(regions: Vec<StructuredRegion>) -> Vec<StructuredRegion> {
    let mut targets = HashSet::new();
    sr_collect_goto_targets(&regions, &mut targets);

    regions.into_iter().filter_map(|region| match region {
        StructuredRegion::Label(id) if !targets.contains(&id) => None,
        StructuredRegion::IfThenElse { header, condition, then_body, else_body } => {
            Some(StructuredRegion::IfThenElse {
                header,
                condition,
                then_body: sr_pass_remove_orphaned_labels(then_body),
                else_body: sr_pass_remove_orphaned_labels(else_body),
            })
        }
        StructuredRegion::WhileLoop { header, condition, body } => {
            Some(StructuredRegion::WhileLoop {
                header,
                condition,
                body: sr_pass_remove_orphaned_labels(body),
            })
        }
        StructuredRegion::DoWhileLoop { header, body, condition } => {
            Some(StructuredRegion::DoWhileLoop {
                header,
                body: sr_pass_remove_orphaned_labels(body),
                condition,
            })
        }
        StructuredRegion::Seq(inner) => Some(StructuredRegion::Seq(sr_pass_remove_orphaned_labels(inner))),
        other => Some(other),
    }).collect()
}

fn sr_collect_goto_targets(regions: &[StructuredRegion], targets: &mut HashSet<BlockId>) {
    for region in regions {
        match region {
            StructuredRegion::Goto(id) => { targets.insert(*id); }
            StructuredRegion::Seq(inner) => sr_collect_goto_targets(inner, targets),
            StructuredRegion::IfThenElse { then_body, else_body, .. } => {
                sr_collect_goto_targets(then_body, targets);
                sr_collect_goto_targets(else_body, targets);
            }
            StructuredRegion::WhileLoop { body, .. }
            | StructuredRegion::DoWhileLoop { body, .. }
            | StructuredRegion::ForLoop { body, .. } => {
                sr_collect_goto_targets(body, targets);
            }
            _ => {}
        }
    }
}

/// Recursively apply goto reduction to nested regions.
fn sr_pass_recurse_reduce(regions: Vec<StructuredRegion>) -> Vec<StructuredRegion> {
    regions.into_iter().map(|region| match region {
        StructuredRegion::IfThenElse { header, condition, then_body, else_body } => {
            StructuredRegion::IfThenElse {
                header,
                condition,
                then_body: reduce_gotos(then_body),
                else_body: reduce_gotos(else_body),
            }
        }
        StructuredRegion::WhileLoop { header, condition, body } => {
            StructuredRegion::WhileLoop {
                header,
                condition,
                body: reduce_gotos(body),
            }
        }
        StructuredRegion::DoWhileLoop { header, body, condition } => {
            StructuredRegion::DoWhileLoop {
                header,
                body: reduce_gotos(body),
                condition,
            }
        }
        StructuredRegion::Seq(inner) => StructuredRegion::Seq(reduce_gotos(inner)),
        other => other,
    }).collect()
}

// ---------------------------------------------------------------------------
// Expression negation (for inverting conditions)
// ---------------------------------------------------------------------------

/// Negate a boolean expression, simplifying where possible.
pub fn negate_expr(expr: &Expr) -> Expr {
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
                op: UnOp::LogicNot,
                operand: Box::new(expr.clone()),
            }
        }
        Expr::UnOp {
            op: UnOp::LogicNot,
            operand,
        } => {
            // Double negation: !!x -> x.
            *operand.clone()
        }
        _ => Expr::UnOp {
            op: UnOp::LogicNot,
            operand: Box::new(expr.clone()),
        },
    }
}

/// Negate a comparison operator, if it has a natural inverse.
fn negate_comparison(op: BinOp) -> Option<BinOp> {
    match op {
        BinOp::CmpEq => Some(BinOp::CmpNe),
        BinOp::CmpNe => Some(BinOp::CmpEq),
        BinOp::CmpLtU => Some(BinOp::CmpGeU),
        BinOp::CmpLeU => Some(BinOp::CmpGtU),
        BinOp::CmpGtU => Some(BinOp::CmpLeU),
        BinOp::CmpGeU => Some(BinOp::CmpLtU),
        BinOp::CmpLtS => Some(BinOp::CmpGeS),
        BinOp::CmpLeS => Some(BinOp::CmpGtS),
        BinOp::CmpGtS => Some(BinOp::CmpLeS),
        BinOp::CmpGeS => Some(BinOp::CmpLtS),
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use retent_ir::{Block, Effect, FunctionIr, Opcode};

    fn make_branch(id: u32) -> Effect {
        Effect {
            reg: retent_ir::reg::NONE,
            opcode: Opcode::Branch,
            width: 0,
            result: id,
            operands: [0, 0],
            origin: 0,
            ..Default::default()
        }
    }

    fn make_cond_branch(id: u32, cond: u32) -> Effect {
        Effect {
            reg: retent_ir::reg::NONE,
            opcode: Opcode::CondBranch,
            width: 0,
            result: id,
            operands: [cond, 0],
            origin: 0,
            ..Default::default()
        }
    }

    fn make_const(id: u32, val: i64) -> Effect {
        Effect {
            reg: retent_ir::reg::NONE,
            opcode: Opcode::Const,
            width: 32,
            result: id,
            operands: [val as u32, 0],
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
    fn empty_function() {
        let ir = FunctionIr {
            entry: 0,
            blocks: vec![],
            jump_tables: vec![],
        };
        let regions = structure_cfg(&ir);
        assert!(regions.is_empty());
    }

    #[test]
    fn single_block() {
        let ir = FunctionIr {
            entry: 0x1000,
            blocks: vec![Block {
                id: 0,
                address: 0x1000,
                effects: vec![make_return(0)],
                successors: vec![],
                ..Default::default()
            }],
            jump_tables: vec![],
        };
        let regions = structure_cfg(&ir);
        assert_eq!(regions.len(), 1);
        match &regions[0] {
            StructuredRegion::Block(0) => {}
            other => panic!("expected Block(0), got {:?}", other),
        }
    }

    #[test]
    fn diamond_if_else() {
        // Block 0: cond branch to 1 or 2
        // Block 1: branch to 3
        // Block 2: branch to 3
        // Block 3: return
        let ir = FunctionIr {
            entry: 0x1000,
            blocks: vec![
                Block {
                    id: 0,
                    address: 0x1000,
                    effects: vec![make_const(0, 1), make_cond_branch(1, 0)],
                    successors: vec![1, 2],
                    ..Default::default()
                },
                Block {
                    id: 1,
                    address: 0x1010,
                    effects: vec![make_branch(10)],
                    successors: vec![3],
                    ..Default::default()
                },
                Block {
                    id: 2,
                    address: 0x1020,
                    effects: vec![make_branch(20)],
                    successors: vec![3],
                    ..Default::default()
                },
                Block {
                    id: 3,
                    address: 0x1030,
                    effects: vec![make_return(30)],
                    successors: vec![],
                    ..Default::default()
                },
            ],
            jump_tables: vec![],
        };
        let regions = structure_cfg(&ir);
        // Should have: Block(0), IfThenElse, Block(3)
        let has_if = regions.iter().any(|r| matches!(r, StructuredRegion::IfThenElse { .. }));
        assert!(has_if, "expected IfThenElse, got {:?}", regions);
    }

    #[test]
    fn simple_while_loop() {
        // Block 0: cond branch to 1 (body) or 2 (exit)
        // Block 1: branch to 0
        // Block 2: return
        let ir = FunctionIr {
            entry: 0x1000,
            blocks: vec![
                Block {
                    id: 0,
                    address: 0x1000,
                    effects: vec![make_const(0, 1), make_cond_branch(1, 0)],
                    successors: vec![1, 2],
                    ..Default::default()
                },
                Block {
                    id: 1,
                    address: 0x1010,
                    effects: vec![make_branch(10)],
                    successors: vec![0],
                    ..Default::default()
                },
                Block {
                    id: 2,
                    address: 0x1020,
                    effects: vec![make_return(20)],
                    successors: vec![],
                    ..Default::default()
                },
            ],
            jump_tables: vec![],
        };
        let regions = structure_cfg(&ir);
        let has_while = regions
            .iter()
            .any(|r| matches!(r, StructuredRegion::WhileLoop { .. }));
        assert!(has_while, "expected WhileLoop, got {:?}", regions);
    }

    #[test]
    fn both_arms_return() {
        // Block 0: cond branch to 1 or 2
        // Block 1: return
        // Block 2: return
        let ir = FunctionIr {
            entry: 0x1000,
            blocks: vec![
                Block {
                    id: 0,
                    address: 0x1000,
                    effects: vec![make_const(0, 1), make_cond_branch(1, 0)],
                    successors: vec![1, 2],
                    ..Default::default()
                },
                Block {
                    id: 1,
                    address: 0x1010,
                    effects: vec![make_return(10)],
                    successors: vec![],
                    ..Default::default()
                },
                Block {
                    id: 2,
                    address: 0x1020,
                    effects: vec![make_return(20)],
                    successors: vec![],
                    ..Default::default()
                },
            ],
            jump_tables: vec![],
        };
        let regions = structure_cfg(&ir);
        let has_if = regions
            .iter()
            .any(|r| matches!(r, StructuredRegion::IfThenElse { .. }));
        assert!(has_if, "expected IfThenElse, got {:?}", regions);
    }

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
            op: UnOp::LogicNot,
            operand: Box::new(inner),
        };
        let neg = negate_expr(&expr);
        match neg {
            Expr::Var(0) => {}
            other => panic!("expected Var(0), got {:?}", other),
        }
    }
}
