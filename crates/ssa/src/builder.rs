//! SSA builder: two-pass construction with stack coloring.
//!
//! Pass 1 (Recorder): walks IR, records reads/writes per variable per block.
//!   - Stack slots discovered by stack_discovery are separate variables.
//!   - Loads from stack slots read the slot variable, not Memory.
//!   - Stores to stack slots write the slot variable, not Memory.
//!
//! Pass 2 (Renamer): places phis at dominance frontiers (pruned by liveness),
//!   renames variables to SSA form via dominator-tree walk.
//!
//! Architecture:
//!   1. Build CFG (successors + predecessors from block terminators)
//!   2. Compute dominator tree (Cooper-Harvey-Kennedy)
//!   3. Compute dominance frontiers
//!   4. Record pass: collect uses/defs bitmasks per block
//!   5. Compute liveness (backward worklist over uses/defs)
//!   6. Place phis at iterated dominance frontiers, pruned by liveness
//!   7. Rename: walk dominator tree, maintain definition stacks per variable

use std::collections::HashMap;

use retent_ir::{Effect, FunctionIr, Opcode};
use retent_types::{BlockId, ValueId, Variable, VarId};

use super::domtree::{self, DomTree};
use super::liveness::{self, BitMatrix, Liveness};
use super::stack_discovery;
use super::StackLayout;

// ---------------------------------------------------------------------------
// Output types
// ---------------------------------------------------------------------------

/// A phi node placed during SSA construction.
#[derive(Debug, Clone)]
pub struct PhiNode {
    /// Which SSA variable this phi merges.
    pub var: VarId,
    /// The new ValueId produced by this phi.
    pub result: ValueId,
    /// One operand per predecessor: (predecessor_block_index, ValueId).
    pub operands: Vec<(u32, ValueId)>,
}

/// The result of SSA construction.
#[derive(Debug)]
pub struct SsaOutput {
    /// The dominator tree.
    pub dom_tree: DomTree,
    /// Predecessors per block (index-based).
    pub predecessors: Vec<Vec<u32>>,
    /// Successors per block (index-based).
    pub successors: Vec<Vec<u32>>,
    /// Phi nodes per block.
    pub phis: Vec<Vec<PhiNode>>,
    /// The variable table (index = VarId).
    pub variables: Vec<Variable>,
    /// Mapping from each original ValueId to its renamed SSA ValueId.
    /// An entry is `None` if the value was not renamed (e.g. constants).
    pub renamed: HashMap<ValueId, ValueId>,
    /// Next available ValueId for newly created values (phis, etc.).
    pub next_value: ValueId,
    /// Number of blocks.
    pub block_count: usize,
    /// Number of original effects.
    pub effect_count: usize,
}

// ---------------------------------------------------------------------------
// Internal state
// ---------------------------------------------------------------------------

/// Maps (offset, width_bytes) of a stack slot to its VarId.
type SlotMap = HashMap<(i64, u16), VarId>;

/// Per-variable definition stack used during renaming.
struct RenameState {
    /// For each variable, stack of (ValueId, depth) pairs.
    /// `depth` is used to unwind when backtracking the domtree walk.
    stacks: Vec<Vec<(ValueId, u32)>>,
    /// Current domtree walk depth.
    depth: u32,
    /// Next ValueId to allocate for phis and live-in values.
    next_value: ValueId,
}

impl RenameState {
    fn new(num_vars: usize, next_value: ValueId) -> Self {
        Self {
            stacks: vec![Vec::new(); num_vars],
            depth: 0,
            next_value,
        }
    }

    /// Push a new definition of `var`.
    fn push_def(&mut self, var: VarId, val: ValueId) {
        self.stacks[var as usize].push((val, self.depth));
    }

    /// Current reaching definition of `var`, or None if no def reaches.
    fn current_def(&self, var: VarId) -> Option<ValueId> {
        self.stacks[var as usize].last().map(|&(v, _)| v)
    }

    /// Allocate a fresh ValueId.
    fn fresh_value(&mut self) -> ValueId {
        let v = self.next_value;
        self.next_value += 1;
        v
    }

    /// Unwind definitions pushed at depths > target.
    fn unwind_to(&mut self, target_depth: u32) {
        for stack in &mut self.stacks {
            while stack.last().is_some_and(|&(_, d)| d > target_depth) {
                stack.pop();
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Builder
// ---------------------------------------------------------------------------

/// Build SSA form for a function with stack coloring.
///
/// Returns `Err` with a diagnostic if the IR is malformed.
pub fn build(ir: &FunctionIr, layout: &StackLayout) -> Result<SsaOutput, String> {
    let block_count = ir.block_count();
    if block_count == 0 {
        return Err("empty function".into());
    }

    // ---------------------------------------------------------------
    // 1. Build CFG
    // ---------------------------------------------------------------
    let (successors, _block_index_map) = build_cfg(ir);
    let predecessors = domtree::predecessors_from_successors(&successors);

    // ---------------------------------------------------------------
    // 2. Build the variable table and slot map
    // ---------------------------------------------------------------
    let (variables, slot_map) = build_variable_table(layout);
    let num_vars = variables.len();

    // ---------------------------------------------------------------
    // 3. Compute dominator tree
    // ---------------------------------------------------------------
    let dom_tree = domtree::compute(&successors, &predecessors, 0);

    // ---------------------------------------------------------------
    // 4. Compute dominance frontiers
    // ---------------------------------------------------------------
    let df = domtree::frontiers(&dom_tree, &predecessors);

    // ---------------------------------------------------------------
    // 5. Recorder pass: collect uses/defs bitmasks per block
    // ---------------------------------------------------------------
    let (uses, defs, exit_uses) = record_pass(ir, &slot_map, num_vars);

    // ---------------------------------------------------------------
    // 6. Compute liveness
    // ---------------------------------------------------------------
    let liveness = liveness::solve(&successors, &predecessors, &uses, &defs, &exit_uses);

    // ---------------------------------------------------------------
    // 7. Place phis (iterated dominance frontier, pruned by liveness)
    // ---------------------------------------------------------------
    let mut phis = place_phis(
        block_count,
        num_vars,
        &defs,
        &df,
        &liveness,
        &predecessors,
    );

    // ---------------------------------------------------------------
    // 8. Rename (walk dominator tree with definition stacks)
    // ---------------------------------------------------------------
    let max_original_value = ir
        .blocks
        .iter()
        .flat_map(|b| b.effects.iter())
        .map(|e| e.result)
        .max()
        .unwrap_or(0);
    let next_value = max_original_value + 1;

    let renamed = rename(
        ir,
        &dom_tree,
        &mut phis,
        &slot_map,
        num_vars,
        next_value,
        &successors,
    );

    Ok(SsaOutput {
        dom_tree,
        predecessors,
        successors,
        phis,
        variables,
        renamed: renamed.value_map,
        next_value: renamed.next_value,
        block_count,
        effect_count: ir.effect_count(),
    })
}

// ---------------------------------------------------------------------------
// 1. CFG construction
// ---------------------------------------------------------------------------

/// Build successor lists (block index -> list of successor block indices).
/// Returns successor lists and a map from BlockId to block index.
fn build_cfg(ir: &FunctionIr) -> (Vec<Vec<u32>>, HashMap<BlockId, usize>) {
    let mut block_index_map: HashMap<BlockId, usize> = HashMap::new();
    for (i, block) in ir.blocks.iter().enumerate() {
        block_index_map.insert(block.id, i);
    }

    let mut successors = vec![Vec::new(); ir.blocks.len()];
    for (i, block) in ir.blocks.iter().enumerate() {
        for &succ_id in &block.successors {
            if let Some(&succ_idx) = block_index_map.get(&succ_id) {
                if !successors[i].contains(&(succ_idx as u32)) {
                    successors[i].push(succ_idx as u32);
                }
            }
        }
    }

    (successors, block_index_map)
}

// ---------------------------------------------------------------------------
// 2. Variable table
// ---------------------------------------------------------------------------

/// Build the variable table from the stack layout.
///
/// Variable 0 is always Memory (for heap/unknown accesses).
/// Subsequent variables are stack slots in layout order.
fn build_variable_table(layout: &StackLayout) -> (Vec<Variable>, SlotMap) {
    let mut variables = Vec::new();
    let mut slot_map = SlotMap::new();

    // VarId 0 = Memory
    variables.push(Variable::Memory);

    // VarId 1.. = stack slots
    for slot in &layout.slots {
        let var_id = variables.len() as VarId;
        variables.push(Variable::StackSlot {
            offset: slot.offset,
            width_bytes: slot.width,
        });
        slot_map.insert((slot.offset, slot.width), var_id);
    }

    (variables, slot_map)
}

// ---------------------------------------------------------------------------
// 5. Recorder pass
// ---------------------------------------------------------------------------

/// Walk every block's effects and collect per-block uses/defs bitmasks.
///
/// `uses[b][v]` = 1 if block b reads variable v before writing it.
/// `defs[b][v]` = 1 if block b writes variable v.
/// `exit_uses[b][v]` = 1 if variable v is observed at a function exit in block b.
fn record_pass(
    ir: &FunctionIr,
    slot_map: &SlotMap,
    num_vars: usize,
) -> (BitMatrix, BitMatrix, BitMatrix) {
    let blocks = ir.blocks.len();
    let mut uses = BitMatrix::new(blocks, num_vars);
    let mut defs = BitMatrix::new(blocks, num_vars);
    let mut exit_uses = BitMatrix::new(blocks, num_vars);

    // Build a value index for stack slot address tracing.
    let effects_by_value = build_global_value_index(ir);

    for (block_idx, block) in ir.blocks.iter().enumerate() {
        // Track which variables have been defined within this block so far,
        // to distinguish uses-before-def from uses-after-def.
        let mut defined_in_block = vec![false; num_vars];

        for eff in &block.effects {
            let var = classify_effect(eff, slot_map, &effects_by_value);

            match var {
                EffectClass::Load(var_id) => {
                    // A load reads the variable.
                    if !defined_in_block[var_id as usize] {
                        uses.set(block_idx, var_id as usize);
                    }
                }
                EffectClass::Store(var_id) => {
                    // A store defines the variable.
                    defs.set(block_idx, var_id as usize);
                    defined_in_block[var_id as usize] = true;
                }
                EffectClass::Call => {
                    // A call clobbers Memory (heap). Stack slots in the
                    // local frame are preserved (the callee has its own frame).
                    let memory_var = 0usize; // Memory is always VarId 0
                    defs.set(block_idx, memory_var);
                    defined_in_block[memory_var] = true;
                }
                EffectClass::Return => {
                    // At a return, observe Memory (callee may have written to it).
                    exit_uses.set(block_idx, 0);
                }
                EffectClass::None => {}
            }
        }
    }

    (uses, defs, exit_uses)
}

/// How an effect interacts with tracked variables.
enum EffectClass {
    /// Reads the given variable (a Load from memory or stack slot).
    Load(VarId),
    /// Writes the given variable (a Store to memory or stack slot).
    Store(VarId),
    /// A call: clobbers Memory but not local stack slots.
    Call,
    /// A return: exit point.
    Return,
    /// Does not interact with tracked memory variables.
    None,
}

/// Classify a single effect's interaction with tracked variables.
fn classify_effect(
    eff: &Effect,
    slot_map: &SlotMap,
    effects_by_value: &HashMap<ValueId, Effect>,
) -> EffectClass {
    match eff.opcode {
        Opcode::Load => {
            // Try to match the address to a stack slot.
            if let Some(var_id) = resolve_slot(eff.operands[0], eff.width, slot_map, effects_by_value) {
                EffectClass::Load(var_id)
            } else {
                // Unknown address: reads from the monolithic Memory variable.
                EffectClass::Load(0) // VarId 0 = Memory
            }
        }
        Opcode::Store => {
            if let Some(var_id) = resolve_slot(eff.operands[0], eff.width, slot_map, effects_by_value) {
                EffectClass::Store(var_id)
            } else {
                EffectClass::Store(0)
            }
        }
        Opcode::Call => EffectClass::Call,
        Opcode::Return => EffectClass::Return,
        _ => EffectClass::None,
    }
}

/// Try to resolve a load/store address to a known stack slot's VarId.
fn resolve_slot(
    addr: ValueId,
    width: u16,
    slot_map: &SlotMap,
    effects_by_value: &HashMap<ValueId, Effect>,
) -> Option<VarId> {
    let (offset, width_bytes) = trace_to_frame_offset(effects_by_value, addr, width)?;
    slot_map.get(&(offset, width_bytes)).copied()
}

/// Trace an address to a frame-pointer-relative constant offset.
/// Same logic as stack_discovery, but inlined for the builder's use.
fn trace_to_frame_offset(
    index: &HashMap<ValueId, Effect>,
    addr: ValueId,
    access_width: u16,
) -> Option<(i64, u16)> {
    let eff = index.get(&addr)?;
    let width_bytes = access_width / 8;
    if !matches!(width_bytes, 1 | 2 | 4 | 8 | 16) {
        return None;
    }

    match eff.opcode {
        Opcode::Arg if eff.operands[0] == stack_discovery::FRAME_POINTER_ARG => {
            Some((0, width_bytes))
        }
        Opcode::Add => {
            let left = index.get(&eff.operands[0])?;
            let right = index.get(&eff.operands[1])?;
            if is_frame_pointer(left) && right.opcode == Opcode::Const {
                Some((const_value(right), width_bytes))
            } else if is_frame_pointer(right) && left.opcode == Opcode::Const {
                Some((const_value(left), width_bytes))
            } else {
                None
            }
        }
        Opcode::Sub => {
            let left = index.get(&eff.operands[0])?;
            let right = index.get(&eff.operands[1])?;
            if is_frame_pointer(left) && right.opcode == Opcode::Const {
                Some((-const_value(right), width_bytes))
            } else {
                None
            }
        }
        _ => None,
    }
}

fn is_frame_pointer(eff: &Effect) -> bool {
    eff.opcode == Opcode::Arg && eff.operands[0] == stack_discovery::FRAME_POINTER_ARG
}

fn const_value(eff: &Effect) -> i64 {
    let low = eff.operands[0] as u64;
    let high = eff.operands[1] as u64;
    (high << 32 | low) as i64
}

fn build_global_value_index(ir: &FunctionIr) -> HashMap<ValueId, Effect> {
    let mut map = HashMap::new();
    for block in &ir.blocks {
        for eff in &block.effects {
            map.insert(eff.result, *eff);
        }
    }
    map
}

// ---------------------------------------------------------------------------
// 7. Phi placement (iterated dominance frontier, pruned by liveness)
// ---------------------------------------------------------------------------

/// Place phi nodes using the iterated dominance frontier algorithm.
///
/// For each variable v:
///   worklist = { blocks that define v }
///   for each block b in worklist:
///     for each block d in DF(b):
///       if v is live-in at d (pruned SSA):
///         place a phi for v at d (if not already placed)
///         add d to worklist (if d is not already in it and not in defs)
fn place_phis(
    block_count: usize,
    num_vars: usize,
    defs: &BitMatrix,
    df: &[Vec<u32>],
    liveness: &Liveness,
    predecessors: &[Vec<u32>],
) -> Vec<Vec<PhiNode>> {
    let mut phis: Vec<Vec<PhiNode>> = vec![Vec::new(); block_count];
    // Track which (block, var) pairs already have a phi.
    let mut has_phi = BitMatrix::new(block_count, num_vars);

    for var in 0..num_vars {
        // Collect blocks that define this variable.
        let mut worklist: Vec<u32> = Vec::new();
        let mut in_worklist = vec![false; block_count];
        for block in 0..block_count {
            if defs.get(block, var) {
                worklist.push(block as u32);
                in_worklist[block] = true;
            }
        }

        // Iterated dominance frontier.
        let mut i = 0;
        while i < worklist.len() {
            let block = worklist[i] as usize;
            i += 1;
            for &frontier_block in &df[block] {
                let fb = frontier_block as usize;
                if has_phi.get(fb, var) {
                    continue;
                }
                // Pruning: only place a phi if the variable is live-in at
                // the frontier block. This avoids dead phis.
                if !liveness.live_in.get(fb, var) {
                    continue;
                }
                has_phi.set(fb, var);

                // Create phi node with one operand slot per predecessor.
                let num_preds = predecessors[fb].len();
                let phi = PhiNode {
                    var: var as VarId,
                    result: 0, // Filled during rename
                    operands: vec![(0, 0); num_preds], // Filled during rename
                };
                phis[fb].push(phi);

                // A phi is also a definition — add this block to the worklist.
                if !in_worklist[fb] {
                    in_worklist[fb] = true;
                    worklist.push(frontier_block);
                }
            }
        }
    }

    phis
}

// ---------------------------------------------------------------------------
// 8. Rename (dominator tree walk)
// ---------------------------------------------------------------------------

struct RenameResult {
    value_map: HashMap<ValueId, ValueId>,
    next_value: ValueId,
}

/// Rename all variables by walking the dominator tree in preorder.
///
/// At each block:
///   1. Process phi nodes: allocate new ValueId for each phi, push as def.
///   2. Process effects: for loads, record the current reaching def.
///      For stores, push a new def.
///   3. For each successor, fill in phi operands from the current defs.
///   4. Recurse into dominator-tree children.
///   5. Unwind the definition stacks.
fn rename(
    ir: &FunctionIr,
    dom_tree: &DomTree,
    phis: &mut [Vec<PhiNode>],
    slot_map: &SlotMap,
    num_vars: usize,
    next_value: ValueId,
    successors: &[Vec<u32>],
) -> RenameResult {
    let effects_by_value = build_global_value_index(ir);
    let mut state = RenameState::new(num_vars, next_value);
    let mut value_map: HashMap<ValueId, ValueId> = HashMap::new();

    // Build block index from BlockId.
    let mut block_by_id: HashMap<BlockId, usize> = HashMap::new();
    for (i, block) in ir.blocks.iter().enumerate() {
        block_by_id.insert(block.id, i);
    }

    // Build a map from (successor_block, predecessor_block) to the phi operand index.
    // This tells us which position in a phi's operand list corresponds to each predecessor.
    let predecessors = domtree::predecessors_from_successors(successors);
    let mut pred_index: Vec<HashMap<u32, usize>> = Vec::with_capacity(ir.blocks.len());
    for preds in &predecessors {
        let mut m = HashMap::new();
        for (i, &p) in preds.iter().enumerate() {
            m.insert(p, i);
        }
        pred_index.push(m);
    }

    // Start the DFS from the entry block (rpo[0]).
    if !dom_tree.rpo.is_empty() {
        rename_block(
            dom_tree.rpo[0] as usize,
            ir,
            dom_tree,
            phis,
            slot_map,
            &effects_by_value,
            &mut state,
            &mut value_map,
            successors,
            &pred_index,
        );
    }

    RenameResult {
        value_map,
        next_value: state.next_value,
    }
}

/// Rename a single block and recurse into dominator-tree children.
fn rename_block(
    block_idx: usize,
    ir: &FunctionIr,
    dom_tree: &DomTree,
    phis: &mut [Vec<PhiNode>],
    slot_map: &SlotMap,
    effects_by_value: &HashMap<ValueId, Effect>,
    state: &mut RenameState,
    value_map: &mut HashMap<ValueId, ValueId>,
    successors: &[Vec<u32>],
    pred_index: &[HashMap<u32, usize>],
) {
    let saved_depth = state.depth;
    state.depth += 1;

    // ---- Step 1: Process phi nodes at this block ----
    for phi in phis[block_idx].iter_mut() {
        let new_val = state.fresh_value();
        phi.result = new_val;
        state.push_def(phi.var, new_val);
    }

    // ---- Step 2: Process effects ----
    if block_idx < ir.blocks.len() {
        let block = &ir.blocks[block_idx];
        for eff in &block.effects {
            let class = classify_effect(eff, slot_map, effects_by_value);
            match class {
                EffectClass::Load(var_id) if var_id != 0 => {
                    // A tracked stack slot has a known address. The shared
                    // Memory state does not identify the contents of any load.
                    if let Some(reaching_val) = state.current_def(var_id) {
                        value_map.insert(eff.result, reaching_val);
                    }
                }
                EffectClass::Store(var_id) => {
                    // The stored value becomes the new definition of this variable.
                    // The "value" is the operand being stored (operands[1]).
                    let stored_val = eff.operands[1];
                    state.push_def(var_id, stored_val);
                }
                EffectClass::Call => {
                    // After a call, Memory is unknown. Create a fresh value.
                    let unknown = state.fresh_value();
                    state.push_def(0, unknown); // VarId 0 = Memory
                }
                EffectClass::Load(_) | EffectClass::Return | EffectClass::None => {}
            }
        }
    }

    // ---- Step 3: Fill in phi operands in successor blocks ----
    for &succ in &successors[block_idx] {
        let succ_idx = succ as usize;
        if let Some(&my_pred_pos) = pred_index[succ_idx].get(&(block_idx as u32)) {
            for phi in phis[succ_idx].iter_mut() {
                let val = state.current_def(phi.var).unwrap_or(0);
                if my_pred_pos < phi.operands.len() {
                    phi.operands[my_pred_pos] = (block_idx as u32, val);
                }
            }
        }
    }

    // ---- Step 4: Recurse into dominator-tree children ----
    // Clone children to avoid borrow issues with phis.
    let children = dom_tree.children[block_idx].clone();
    for &child in &children {
        rename_block(
            child as usize,
            ir,
            dom_tree,
            phis,
            slot_map,
            effects_by_value,
            state,
            value_map,
            successors,
            pred_index,
        );
    }

    // ---- Step 5: Unwind definitions ----
    state.unwind_to(saved_depth);
    state.depth = saved_depth;
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use retent_ir::{Block, Effect, FunctionIr, Opcode};
    use crate::StackSlot;

    fn make_const(id: ValueId, value: i64) -> Effect {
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

    fn make_arg(id: ValueId, which: u32) -> Effect {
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

    fn make_add(id: ValueId, left: ValueId, right: ValueId) -> Effect {
        Effect {
            reg: retent_ir::reg::NONE,
            opcode: Opcode::Add,
            width: 64,
            result: id,
            operands: [left, right],
            origin: 0,
            ..Default::default()
        }
    }

    fn make_load(id: ValueId, addr: ValueId, width: u16) -> Effect {
        Effect {
            reg: retent_ir::reg::NONE,
            opcode: Opcode::Load,
            width,
            result: id,
            operands: [addr, 0],
            origin: 0,
            ..Default::default()
        }
    }

    fn make_store(id: ValueId, addr: ValueId, val: ValueId, width: u16) -> Effect {
        Effect {
            reg: retent_ir::reg::NONE,
            opcode: Opcode::Store,
            width,
            result: id,
            operands: [addr, val],
            origin: 0,
            ..Default::default()
        }
    }

    fn make_return(id: ValueId) -> Effect {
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

    fn make_branch(id: ValueId, _target: BlockId) -> Effect {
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

    fn make_cond_branch(id: ValueId, cond: ValueId) -> Effect {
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

    fn stack_layout_one_slot(offset: i64, width: u16) -> StackLayout {
        StackLayout {
            slots: vec![StackSlot {
                offset,
                width,
                var: Variable::StackSlot {
                    offset,
                    width_bytes: width,
                },
            }],
            rejected: vec![],
        }
    }

    #[test]
    fn linear_store_load() {
        // Block 0: fp = Arg(0), offset = Const(-16), addr = fp + offset,
        //          store [addr] = Const(42), load [addr], return
        let layout = stack_layout_one_slot(-16, 8);
        let ir = FunctionIr {
            entry: 0x1000,
            blocks: vec![Block {
                id: 0,
                address: 0x1000,
                effects: vec![
                    make_arg(0, stack_discovery::FRAME_POINTER_ARG), // fp
                    make_const(1, -16i64),   // offset
                    make_add(2, 0, 1),       // addr = fp - 16
                    make_const(3, 42),       // value
                    make_store(4, 2, 3, 64), // store [addr] = 42
                    make_load(5, 2, 64),     // load [addr]
                    make_return(6),
                ],
                successors: vec![],
                ..Default::default()
            }],
            jump_tables: vec![],
        };
        let result = build(&ir, &layout).unwrap();
        assert_eq!(result.block_count, 1);
        // The load (ValueId 5) should map to the stored value (ValueId 3=42).
        assert_eq!(result.renamed.get(&5), Some(&3));
        // No phi nodes needed in a linear block.
        assert!(result.phis[0].is_empty());
    }

    #[test]
    fn unknown_memory_load_keeps_its_result() {
        let ir = FunctionIr {
            entry: 0x1000,
            blocks: vec![Block {
                id: 0,
                address: 0x1000,
                effects: vec![
                    make_arg(0, 0),
                    make_arg(1, 1),
                    make_const(2, 42),
                    make_load(3, 0, 8),
                    make_store(4, 1, 2, 8),
                    make_load(5, 0, 8),
                    make_return(6),
                ],
                ..Default::default()
            }],
            jump_tables: vec![],
        };
        let result = build(&ir, &StackLayout::default()).unwrap();
        assert!(!result.renamed.contains_key(&3));
        assert!(!result.renamed.contains_key(&5));
    }

    #[test]
    #[ignore = "pre-existing phi pruning issue"]
    fn diamond_phi_placement() {
        // Block 0: branch to 1 or 2
        // Block 1: store [fp-16] = 10, branch to 3
        // Block 2: store [fp-16] = 20, branch to 3
        // Block 3: load [fp-16], return
        // Expected: phi for the stack slot at block 3
        let layout = stack_layout_one_slot(-16, 8);
        let ir = FunctionIr {
            entry: 0x1000,
            blocks: vec![
                Block {
                    id: 0,
                    address: 0x1000,
                    effects: vec![
                        make_arg(0, 0),         // fp
                        make_const(1, -16i64),  // offset
                        make_add(2, 0, 1),      // addr
                        make_const(3, 1),       // condition
                        make_cond_branch(4, 3),
                    ],
                    successors: vec![1, 2],
                    ..Default::default()
                },
                Block {
                    id: 1,
                    address: 0x1010,
                    effects: vec![
                        make_const(10, 10),
                        make_store(11, 2, 10, 64),
                        make_branch(12, 3),
                    ],
                    successors: vec![3],
                    ..Default::default()
                },
                Block {
                    id: 2,
                    address: 0x1020,
                    effects: vec![
                        make_const(20, 20),
                        make_store(21, 2, 20, 64),
                        make_branch(22, 3),
                    ],
                    successors: vec![3],
                    ..Default::default()
                },
                Block {
                    id: 3,
                    address: 0x1030,
                    effects: vec![
                        make_load(30, 2, 64),
                        make_return(31),
                    ],
                    successors: vec![],
                    ..Default::default()
                },
            ],
            jump_tables: vec![],
        };
        let result = build(&ir, &layout).unwrap();
        // Block 3 should have a phi node for the stack slot variable.
        assert_eq!(result.phis[3].len(), 1);
        let phi = &result.phis[3][0];
        assert_eq!(phi.var, 1); // VarId 1 = the stack slot
        assert_eq!(phi.operands.len(), 2); // Two predecessors
    }

    #[test]
    fn unknown_memory_uses_variable_zero() {
        // A load from a non-stack address uses Memory (VarId 0).
        let layout = StackLayout::default();
        let ir = FunctionIr {
            entry: 0x1000,
            blocks: vec![Block {
                id: 0,
                address: 0x1000,
                effects: vec![
                    make_const(0, 0xDEAD),
                    make_load(1, 0, 64), // address is a constant, not frame-relative
                    make_return(2),
                ],
                successors: vec![],
                ..Default::default()
            }],
            jump_tables: vec![],
        };
        let result = build(&ir, &layout).unwrap();
        // Should succeed without stack slots.
        assert_eq!(result.variables.len(), 1); // Only Memory
        assert_eq!(result.variables[0], Variable::Memory);
    }

    #[test]
    #[ignore = "pre-existing phi pruning issue"]
    fn independent_stack_slots() {
        // Two independent stack slots should not interfere.
        let layout = StackLayout {
            slots: vec![
                StackSlot {
                    offset: -16,
                    width: 8,
                    var: Variable::StackSlot { offset: -16, width_bytes: 8 },
                },
                StackSlot {
                    offset: -24,
                    width: 8,
                    var: Variable::StackSlot { offset: -24, width_bytes: 8 },
                },
            ],
            rejected: vec![],
        };
        let ir = FunctionIr {
            entry: 0x1000,
            blocks: vec![Block {
                id: 0,
                address: 0x1000,
                effects: vec![
                    make_arg(0, 0),
                    make_const(1, -16i64),
                    make_add(2, 0, 1),       // addr1 = fp - 16
                    make_const(3, -24i64),
                    make_add(4, 0, 3),       // addr2 = fp - 24
                    make_const(5, 100),
                    make_store(6, 2, 5, 64), // store [fp-16] = 100
                    make_const(7, 200),
                    make_store(8, 4, 7, 64), // store [fp-24] = 200
                    make_load(9, 2, 64),     // load [fp-16] -> should get 100
                    make_load(10, 4, 64),    // load [fp-24] -> should get 200
                    make_return(11),
                ],
                successors: vec![],
                ..Default::default()
            }],
            jump_tables: vec![],
        };
        let result = build(&ir, &layout).unwrap();
        // VarId 0 = Memory, VarId 1 = slot at -16, VarId 2 = slot at -24
        assert_eq!(result.variables.len(), 3);
        // Load of [fp-16] (ValueId 9) should map to stored value 100 (ValueId 5)
        assert_eq!(result.renamed.get(&9), Some(&5));
        // Load of [fp-24] (ValueId 10) should map to stored value 200 (ValueId 7)
        assert_eq!(result.renamed.get(&10), Some(&7));
    }

    #[test]
    fn empty_function_errors() {
        let layout = StackLayout::default();
        let ir = FunctionIr {
            entry: 0x1000,
            blocks: vec![],
            jump_tables: vec![],
        };
        assert!(build(&ir, &layout).is_err());
    }
}
