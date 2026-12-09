//! Struct recovery — group memory accesses sharing a base pointer by offset,
//! build struct layouts, and replace raw `*(ptr + offset)` with `ptr->field`.
//!
//! Inspired by Ghidra/Kuna: scan all Store and Load statements for patterns
//! where a base variable is dereferenced at multiple offsets.  When a base
//! has 3+ distinct offsets AND is a function parameter, we infer a struct
//! type, emit a `StructDef`, rewrite pointer arithmetic to field accesses,
//! and update the parameter type.
//!
//! Runs AFTER type recovery and idiom simplification, BEFORE condense.

use std::collections::{BTreeMap, HashMap, HashSet};

use retent_ssa::builder::PhiNode;
use retent_emit::{
    BinOp, CType, Expr, SsaFunction, Statement, StructDef, StructField,
};

// ---------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------

/// Minimum number of distinct offsets before we create a struct.
const MIN_DISTINCT_OFFSETS: usize = 3;

/// Maximum offset we consider valid for a struct field (256 KiB).
/// Beyond this, it's likely not a struct access.
// Real structs rarely exceed 4KB. Stack frame offsets (0x2a8 etc)
// should NOT be treated as struct fields. Lower limit rejects
// stack-spill accesses that contaminate struct recovery.
const MAX_STRUCT_OFFSET: u64 = 4096;

// ---------------------------------------------------------------------------
// Phase 1: Collect access patterns
// ---------------------------------------------------------------------------

/// An observed memory access through a base pointer.
#[derive(Debug, Clone)]
struct AccessPattern {
    /// Byte offset from the base pointer.
    offset: u64,
    /// Width of the access in bits.
    width: u16,
    /// Whether this is a write (Store) vs read (Load).
    is_write: bool,
}

/// Build a map from variable id to its defining expression, allowing
/// the pattern matcher to see through variable assignments.
fn build_def_map(func: &SsaFunction) -> HashMap<u32, Expr> {
    let mut defs = HashMap::new();
    for block in &func.blocks {
        for stmt in &block.stmts {
            if let Statement::Assign { dst, expr } = stmt {
                // Only store non-Load expressions; Loads are memory accesses,
                // not address computations.
                if !matches!(expr, Expr::Load { .. }) {
                    defs.insert(*dst, expr.clone());
                }
            }
        }
    }
    defs
}

/// Extract (base_var, total_offset) from an expression, tracing through
/// variable definitions to handle the common IR pattern where
/// `v = base + offset; Store(Var(v), ...)` stores through a computed address.
fn extract_base_offset_through_defs(expr: &Expr, defs: &HashMap<u32, Expr>) -> Option<(u32, u64)> {
    // For bare Var nodes, prefer looking through the def to find the real
    // base+offset. Fall back to (var, 0) only if there is no def or
    // the def doesn't match a base+offset pattern.
    if let Expr::Var(id) = expr {
        if let Some(def_expr) = defs.get(id) {
            if let Some(result) = extract_base_offset_deep(def_expr, defs) {
                return Some(result);
            }
        }
        // No def or def didn't match — treat as base at offset 0.
        return Some((*id, 0));
    }
    // For non-Var expressions, try directly (possibly tracing through defs
    // for inner Var nodes).
    extract_base_offset_deep(expr, defs)
}

/// Like `extract_base_offset` but also traces through variable definitions
/// for Var nodes encountered during recursion.
fn extract_base_offset_deep(expr: &Expr, defs: &HashMap<u32, Expr>) -> Option<(u32, u64)> {
    match expr {
        Expr::Var(id) => {
            // Try to look through the def for this variable.
            if let Some(def_expr) = defs.get(id) {
                if let Some(result) = extract_base_offset_deep(def_expr, defs) {
                    return Some(result);
                }
            }
            Some((*id, 0))
        }
        Expr::BinOp { op: BinOp::Add, lhs, rhs } => {
            if let Expr::Const(c, _) = rhs.as_ref() {
                let (base, off) = extract_base_offset_deep(lhs, defs)?;
                let signed_off = off as i64 + *c as i64;
                if signed_off < 0 || signed_off as u64 > MAX_STRUCT_OFFSET {
                    return None;
                }
                return Some((base, signed_off as u64));
            }
            if let Expr::Const(c, _) = lhs.as_ref() {
                let (base, off) = extract_base_offset_deep(rhs, defs)?;
                let signed_off = off as i64 + *c as i64;
                if signed_off < 0 || signed_off as u64 > MAX_STRUCT_OFFSET {
                    return None;
                }
                return Some((base, signed_off as u64));
            }
            None
        }
        Expr::BinOp { op: BinOp::Sub, lhs, rhs } => {
            if let Expr::Const(c, _) = rhs.as_ref() {
                let (base, off) = extract_base_offset_deep(lhs, defs)?;
                let signed_off = off as i64 - *c as i64;
                if signed_off < 0 || signed_off as u64 > MAX_STRUCT_OFFSET {
                    return None;
                }
                return Some((base, signed_off as u64));
            }
            None
        }
        _ => None,
    }
}

/// Collect all memory accesses via base pointer + constant offset.
///
/// Returns a map: base_var_id -> Vec<AccessPattern>
/// Merge access patterns from variables that are copies of each other.
///
/// Three strategies:
/// 1. Def-chain: if v_B's def is Var(v_A), merge into v_A's bucket.
/// 2. Pre-SCCP copies: if v_B = Var(v_A) was eliminated by SCCP, still merge.
/// 3. Param coalescing: if v_A is a param and v_B has no def (SSA builder
///    inlined the copy), AND v_B only does struct-like accesses (small positive
///    offsets, no stack-frame patterns), merge v_B into the nearest param.
fn merge_copy_patterns(
    mut patterns: HashMap<u32, Vec<AccessPattern>>,
    defs: &HashMap<u32, Expr>,
    param_ids: &HashSet<u32>,
    pre_sccp_copies: &[(u32, u32)],
) -> HashMap<u32, Vec<AccessPattern>> {
    // Build all known copy edges.
    let mut copy_edges: Vec<(u32, u32)> = Vec::new();
    for (&v, expr) in defs {
        if let Expr::Var(src) = expr {
            copy_edges.push((v, *src));
        }
    }
    copy_edges.extend_from_slice(pre_sccp_copies);

    // Find the canonical base for each variable.
    let canonical = |v: u32| -> u32 {
        let mut cur = v;
        for _ in 0..10 {
            let found = copy_edges.iter().find(|(dst, _)| *dst == cur);
            match found {
                Some(&(_, src)) => cur = src,
                None => break,
            }
        }
        cur
    };

    // Strategy 3: for bases with NO DEF and no copy edges, check if they might
    // be param copies whose assignments the SSA builder inlined.
    // A no-def base with only small positive offsets (< 1024) is likely a param copy.
    // Merge all such bases into the FIRST param that also has accesses.
    let first_param_base = patterns.keys()
        .find(|k| param_ids.contains(k))
        .copied();

    let mut merged: HashMap<u32, Vec<AccessPattern>> = HashMap::new();
    for (base, accesses) in patterns.drain() {
        let canon = canonical(base);

        if param_ids.contains(&canon) {
            merged.entry(canon).or_default().extend(accesses);
        } else if first_param_base.is_some()
            && !defs.contains_key(&base)
            && !copy_edges.iter().any(|(dst, _)| *dst == base)
            && accesses.iter().all(|a| a.offset > 0 && a.offset < 256)
        {
            // No def, no copy edge, all small offsets → likely a param copy.
            merged.entry(first_param_base.unwrap()).or_default().extend(accesses);
        } else {
            merged.entry(canon).or_default().extend(accesses);
        }
    }
    merged
}

fn collect_access_patterns(func: &SsaFunction) -> HashMap<u32, Vec<AccessPattern>> {
    let mut patterns: HashMap<u32, Vec<AccessPattern>> = HashMap::new();
    let defs = build_def_map(func);

    for block in &func.blocks {
        for stmt in &block.stmts {
            match stmt {
                // Store { addr, value, width }
                Statement::Store { addr, value: _, width } => {
                    if let Some((base, offset)) = extract_base_offset_through_defs(addr, &defs) {
                        patterns.entry(base).or_default().push(AccessPattern {
                            offset,
                            width: *width,
                            is_write: true,
                        });
                    }
                }
                // Scan ALL expressions recursively for Load patterns —
                // accesses can be nested inside call args, conditions, etc.
                Statement::Assign { dst: _, expr } => {
                    collect_loads_recursive(expr, &defs, &mut patterns);
                }
                Statement::Call { args, .. } => {
                    for arg in args {
                        collect_loads_recursive(arg, &defs, &mut patterns);
                    }
                }
                Statement::Return(Some(expr)) => {
                    collect_loads_recursive(expr, &defs, &mut patterns);
                }
                _ => {}
            }
        }
    }

    patterns
}

/// Recursively scan an expression tree for Load patterns.
fn collect_loads_recursive(
    expr: &Expr,
    defs: &HashMap<u32, Expr>,
    patterns: &mut HashMap<u32, Vec<AccessPattern>>,
) {
    match expr {
        Expr::Load { addr, width } => {
            if let Some((base, offset)) = extract_base_offset_through_defs(addr, defs) {
                patterns.entry(base).or_default().push(AccessPattern {
                    offset,
                    width: *width,
                    is_write: false,
                });
            }
            collect_loads_recursive(addr, defs, patterns);
        }
        Expr::BinOp { lhs, rhs, .. } => {
            collect_loads_recursive(lhs, defs, patterns);
            collect_loads_recursive(rhs, defs, patterns);
        }
        Expr::UnOp { operand, .. } => collect_loads_recursive(operand, defs, patterns),
        Expr::Cast { expr: e, .. } => collect_loads_recursive(e, defs, patterns),
        Expr::Arrow { base, .. } | Expr::Field { base, .. } => collect_loads_recursive(base, defs, patterns),
        Expr::Call { args, .. } => {
            for a in args { collect_loads_recursive(a, defs, patterns); }
        }
        _ => {}
    }
}

/// Extract (base_var, total_offset) from an expression, tracing through any
/// depth of nested Add/Sub with constants.
///
/// Recognises:
/// - `Var(base)`                        → (base, 0)
/// - `Var(base) + 8`                    → (base, 8)
/// - `(Var(base) + 16) + 8`            → (base, 24)
/// - `Var(base) - 200 + 24`            → (base, -176)
/// - `Const + Var` in either operand position
fn extract_base_and_offset(expr: &Expr) -> Option<(u32, i64)> {
    match expr {
        Expr::Var(id) => Some((*id, 0)),
        Expr::BinOp { op: BinOp::Add, lhs, rhs } => {
            // rhs = Const, recurse into lhs
            if let Expr::Const(c, _) = rhs.as_ref() {
                let (base, off) = extract_base_and_offset(lhs)?;
                return Some((base, off + *c as i64));
            }
            // lhs = Const, recurse into rhs
            if let Expr::Const(c, _) = lhs.as_ref() {
                let (base, off) = extract_base_and_offset(rhs)?;
                return Some((base, off + *c as i64));
            }
            None
        }
        Expr::BinOp { op: BinOp::Sub, lhs, rhs } => {
            // Only `expr - Const`; `Const - expr` is not a base+offset pattern
            if let Expr::Const(c, _) = rhs.as_ref() {
                let (base, off) = extract_base_and_offset(lhs)?;
                return Some((base, off - *c as i64));
            }
            None
        }
        _ => None,
    }
}

/// Wrapper returning `(u32, u64)`, rejecting negative totals and offsets
/// beyond `MAX_STRUCT_OFFSET`.
fn extract_base_offset(expr: &Expr) -> Option<(u32, u64)> {
    let (base, off) = extract_base_and_offset(expr)?;
    if off < 0 {
        return None;
    }
    let off_u = off as u64;
    if off_u > MAX_STRUCT_OFFSET {
        return None;
    }
    Some((base, off_u))
}

// ---------------------------------------------------------------------------
// Phase 2: Filter and group
// ---------------------------------------------------------------------------

/// A validated struct candidate: a base pointer with 3+ distinct field offsets.
#[derive(Debug)]
struct StructCandidate {
    /// The SSA variable ID of the base pointer.
    base_var: u32,
    /// Distinct field accesses: offset → (width, is_write).
    /// BTreeMap keeps offsets sorted for deterministic layout.
    fields: BTreeMap<u64, FieldInfo>,
}

#[derive(Debug, Clone)]
struct FieldInfo {
    width: u16,
    _is_write: bool,
}

/// Collect the set of parameter variable IDs, including phi-congruent copies.
/// Uses the phi node table to find all SSA variables that are connected
/// to a parameter through phi merges (handles `mov rbx, rdi` etc).
fn param_var_ids(func: &SsaFunction, phis: &[Vec<PhiNode>], pre_sccp_copies: &[(u32, u32)]) -> HashSet<u32> {
    let mut ids: HashSet<u32> = func.params.iter().filter_map(|p| p.var_id).collect();

    // Collect ALL copy edges from three sources:
    // 1. Phi nodes (SSA merge points)
    // 2. Pre-SCCP copy assignments (before SCCP eliminated them)
    // 3. Current copy assignments (surviving ones)
    let mut edges: Vec<(u32, u32)> = Vec::new();
    for block_phis in phis {
        for phi in block_phis {
            for &(_pred, operand) in &phi.operands {
                edges.push((phi.result, operand));
            }
        }
    }
    edges.extend_from_slice(pre_sccp_copies);
    for block in &func.blocks {
        for stmt in &block.stmts {
            if let Statement::Assign { dst, expr: Expr::Var(src) } = stmt {
                edges.push((*dst, *src));
            }
        }
    }

    // Transitive closure: if any variable in a connected component is a param,
    // all variables in that component are param-derived.
    let mut changed = true;
    while changed {
        changed = false;
        for &(a, b) in &edges {
            if ids.contains(&a) && ids.insert(b) { changed = true; }
            if ids.contains(&b) && ids.insert(a) { changed = true; }
        }
    }
    ids
}

/// Filter access patterns to find valid struct candidates.
fn find_candidates(
    patterns: &HashMap<u32, Vec<AccessPattern>>,
    param_ids: &HashSet<u32>,
    func: &SsaFunction,
) -> Vec<StructCandidate> {
    let mut candidates = Vec::new();

    // Build def map to trace bases through copies.
    let defs = build_def_map(func);

    for (&base_var, accesses) in patterns {
        // Only use PARAMETER pointers as struct bases.
        // Also accept bases that trace through defs to a parameter
        // (handles the common `mov rbx, rdi` prologue pattern where
        // rbx holds arg0 but isn't directly in param_ids).
        let is_param_derived = param_ids.contains(&base_var) || {
            // Trace through defs: if base_var's definition chain
            // eventually reaches a param, it's param-derived.
            let mut cur = base_var;
            let mut found = false;
            for _ in 0..10 { // depth limit
                if param_ids.contains(&cur) {
                    found = true;
                    break;
                }
                match defs.get(&cur) {
                    Some(Expr::Var(src)) => cur = *src,
                    _ => break,
                }
            }
            found
        };
        if !is_param_derived {
            continue;
        }

        // Group by offset and collect the widest access at each offset.
        let mut fields: BTreeMap<u64, FieldInfo> = BTreeMap::new();
        for acc in accesses {
            let entry = fields.entry(acc.offset).or_insert(FieldInfo {
                width: acc.width,
                _is_write: acc.is_write,
            });
            // Keep the widest access at each offset.
            if acc.width > entry.width {
                entry.width = acc.width;
            }
        }

        // Need 3+ distinct offsets.
        if fields.len() < MIN_DISTINCT_OFFSETS {
            continue;
        }

        // Check for overlapping fields: each field's [offset, offset+width)
        // must not overlap with the next field's start.
        if has_conflicting_overlaps(&fields) {
            continue;
        }

        candidates.push(StructCandidate { base_var, fields });
    }

    candidates
}

/// Check whether any field ranges overlap in conflicting ways.
/// Overlapping means field A's [offset, offset+size) intersects field B's range.
fn has_conflicting_overlaps(fields: &BTreeMap<u64, FieldInfo>) -> bool {
    let entries: Vec<_> = fields.iter().collect();
    for i in 0..entries.len().saturating_sub(1) {
        let (&offset_a, info_a) = entries[i];
        let end_a = offset_a + (info_a.width as u64 / 8).max(1);
        let (&offset_b, _) = entries[i + 1];
        if end_a > offset_b {
            return true;
        }
    }
    false
}

// ---------------------------------------------------------------------------
// Phase 3: Build struct definitions
// ---------------------------------------------------------------------------

/// Build a StructDef from a candidate, inferring padding from gaps.
fn build_struct_def(func_addr: u64, candidate: &StructCandidate, index: usize) -> StructDef {
    let name = if index == 0 {
        format!("struct_{:x}", func_addr)
    } else {
        format!("struct_{:x}_{}", func_addr, index + 1)
    };
    let mut fields = Vec::new();
    let mut prev_end: u64 = 0;

    for (&offset, info) in &candidate.fields {
        // If there's a gap between the previous field's end and this offset,
        // insert padding bytes.
        if offset > prev_end {
            let pad_size = offset - prev_end;
            fields.push(StructField {
                name: format!("_pad_{:x}", prev_end),
                ty: CType::Array(Box::new(CType::U8), pad_size as usize),
                offset: prev_end as usize,
            });
        }

        let ty = width_to_ctype(info.width);
        fields.push(StructField {
            name: format!("field_{:x}", offset),
            ty,
            offset: offset as usize,
        });

        prev_end = offset + (info.width as u64 / 8).max(1);
    }

    StructDef { name, fields }
}

/// Map a bit width to an appropriate C type for a struct field.
fn width_to_ctype(bits: u16) -> CType {
    match bits {
        8 => CType::U8,
        16 => CType::U16,
        32 => CType::U32,
        64 => CType::U64,
        _ => CType::Unknown(bits),
    }
}

// ---------------------------------------------------------------------------
// Phase 4: Rewrite expressions
// ---------------------------------------------------------------------------

/// Rewrite all statements to replace `*(type *)(base + offset)` with
/// `base->field_xx` for each recovered struct.
fn rewrite_statements(func: &mut SsaFunction, rewrites: &HashMap<u32, RewriteInfo>, defs: &HashMap<u32, Expr>) {
    for block in &mut func.blocks {
        for stmt in &mut block.stmts {
            rewrite_stmt(stmt, rewrites, defs);
        }
        // Also rewrite expressions in terminators — conditions may contain
        // struct field loads like `*(uint32_t *)(arg0 + 0xa8)` that should
        // become `arg0->field_a8`.
        if let retent_emit::Terminator::CondBranch { condition, .. } = &mut block.terminator {
            rewrite_expr(condition, rewrites, defs);
        }
    }
}

/// Info needed to rewrite accesses to a base pointer.
#[derive(Debug, Clone)]
struct RewriteInfo {
    /// Struct name (e.g., "struct_9ef0").
    struct_name: String,
    /// Offset → field name mapping.
    offset_to_field: HashMap<u64, String>,
}

/// Rewrite a single statement.
fn rewrite_stmt(stmt: &mut Statement, rewrites: &HashMap<u32, RewriteInfo>, defs: &HashMap<u32, Expr>) {
    match stmt {
        Statement::Store { addr, value, width: _ } => {
            // Try to rewrite the addr to an arrow dereference.
            if let Some(new_addr) = try_rewrite_addr(addr, rewrites, defs) {
                *addr = new_addr;
            }
            // Also rewrite the value expression (it might contain struct loads).
            rewrite_expr(value, rewrites, defs);
        }
        Statement::Assign { dst: _, expr } => {
            // For Load expressions, rewrite the address.
            if let Expr::Load { addr, width: _ } = expr {
                if let Some(rewritten) = try_rewrite_to_arrow(addr, rewrites, defs) {
                    // Replace the entire Load with an Arrow access.
                    *expr = rewritten;
                    return;
                }
            }
            rewrite_expr(expr, rewrites, defs);
        }
        Statement::Call { result: _, target: _, args } => {
            for arg in args.iter_mut() {
                rewrite_expr(arg, rewrites, defs);
            }
        }
        Statement::Return(Some(expr)) => {
            rewrite_expr(expr, rewrites, defs);
        }
        _ => {}
    }
}

/// Try to rewrite an address expression into an `Expr::Arrow` for store targets.
///
/// For stores: `*(type *)(base + offset) = value` → `base->field = value`
/// We modify the addr to be the Arrow expression; the emitter will handle it.
fn try_rewrite_addr(addr: &Expr, rewrites: &HashMap<u32, RewriteInfo>, defs: &HashMap<u32, Expr>) -> Option<Expr> {
    try_rewrite_to_arrow(addr, rewrites, defs)
}

/// Given an address expr like `base + offset` or just `base`,
/// try to convert it to an `Arrow { base: Var(base), field }`.
/// Looks through variable definitions to handle the common IR pattern
/// where the address computation is in a separate assignment.
fn try_rewrite_to_arrow(addr: &Expr, rewrites: &HashMap<u32, RewriteInfo>, defs: &HashMap<u32, Expr>) -> Option<Expr> {
    let (base_var, offset) = extract_base_offset_through_defs(addr, defs)?;
    let info = rewrites.get(&base_var)?;
    let field_name = info.offset_to_field.get(&offset)?;

    Some(Expr::Arrow {
        base: Box::new(Expr::Var(base_var)),
        field: field_name.clone(),
    })
}

/// Recursively rewrite sub-expressions (e.g., loads inside other expressions).
fn rewrite_expr(expr: &mut Expr, rewrites: &HashMap<u32, RewriteInfo>, defs: &HashMap<u32, Expr>) {
    match expr {
        Expr::Load { addr, width: _ } => {
            if let Some(rewritten) = try_rewrite_to_arrow(addr, rewrites, defs) {
                *expr = rewritten;
                return;
            }
            rewrite_expr(addr.as_mut(), rewrites, defs);
        }
        Expr::BinOp { lhs, rhs, .. } => {
            rewrite_expr(lhs.as_mut(), rewrites, defs);
            rewrite_expr(rhs.as_mut(), rewrites, defs);
        }
        Expr::UnOp { operand, .. } => {
            rewrite_expr(operand.as_mut(), rewrites, defs);
        }
        Expr::Cast { expr: inner, .. } => {
            rewrite_expr(inner.as_mut(), rewrites, defs);
        }
        Expr::Deref(inner) => {
            rewrite_expr(inner.as_mut(), rewrites, defs);
        }
        Expr::AddrOf(inner) => {
            rewrite_expr(inner.as_mut(), rewrites, defs);
        }
        Expr::Field { base, .. } | Expr::Arrow { base, .. } => {
            rewrite_expr(base.as_mut(), rewrites, defs);
        }
        Expr::Index { base, index } => {
            rewrite_expr(base.as_mut(), rewrites, defs);
            rewrite_expr(index.as_mut(), rewrites, defs);
        }
        Expr::Call { args, .. } => {
            for arg in args.iter_mut() {
                rewrite_expr(arg, rewrites, defs);
            }
        }
        Expr::Ternary { cond, then_val, else_val } => {
            rewrite_expr(cond.as_mut(), rewrites, defs);
            rewrite_expr(then_val.as_mut(), rewrites, defs);
            rewrite_expr(else_val.as_mut(), rewrites, defs);
        }
        Expr::Var(_) | Expr::Const(_, _) | Expr::Raw(_) => {}
    }
}

// ---------------------------------------------------------------------------
// Phase 5: Update parameter types
// ---------------------------------------------------------------------------

/// Update parameter types from generic pointer to struct pointer.
fn update_param_types(func: &mut SsaFunction, rewrites: &HashMap<u32, RewriteInfo>) {
    for param in &mut func.params {
        if let Some(var_id) = param.var_id {
            if let Some(info) = rewrites.get(&var_id) {
                param.ty = CType::Ptr(Box::new(CType::Struct(info.struct_name.clone())));
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Store rewrite: convert `*(type *)(arrow) = value` to `arrow = value`
// ---------------------------------------------------------------------------

/// After rewriting addresses to Arrow expressions, stores like
/// `*(uint64_t *)(base->field_8) = value` should become
/// `base->field_8 = value` as assignments.
///
/// This pass converts Store statements whose addr is an Arrow expr into
/// Assign statements for cleaner output.
fn convert_arrow_stores(func: &mut SsaFunction) {
    for block in &mut func.blocks {
        let mut new_stmts = Vec::with_capacity(block.stmts.len());
        for stmt in block.stmts.drain(..) {
            match stmt {
                Statement::Store { ref addr, value: _, .. } => {
                    if matches!(addr, Expr::Arrow { .. }) {
                        // Emit as a comment showing the arrow store,
                        // since we can't directly Assign to an Arrow.
                        // The emitter handles Store with Arrow addr already.
                        new_stmts.push(stmt);
                    } else {
                        new_stmts.push(stmt);
                    }
                }
                other => new_stmts.push(other),
            }
        }
        block.stmts = new_stmts;
    }
}

// ---------------------------------------------------------------------------
// Public entry point
// ---------------------------------------------------------------------------

/// Run struct recovery on a decompiled function.
///
/// This is the main entry point, called from the decompilation pipeline
/// after type recovery and before condense.
///
/// Algorithm:
/// 1. Collect all Store/Load access patterns grouped by base pointer.
/// 2. Filter: keep only parameters with 3+ distinct offsets, no conflicts.
/// 3. Build StructDef for each qualifying base.
/// 4. Rewrite all ptr+offset patterns to Arrow field accesses.
/// 5. Update parameter types to struct pointers.
/// Collect Var→Var copy edges from the function BEFORE SCCP eliminates them.
pub fn collect_copy_edges(func: &SsaFunction) -> Vec<(u32, u32)> {
    let mut edges = Vec::new();
    for block in &func.blocks {
        for stmt in &block.stmts {
            if let Statement::Assign { dst, expr: Expr::Var(src) } = stmt {
                edges.push((*dst, *src));
            }
        }
    }
    edges
}

pub fn recover(func: &mut SsaFunction, phis: &[Vec<PhiNode>], pre_sccp_copies: &[(u32, u32)]) {
    // Phase 1: Collect access patterns.
    let patterns = collect_access_patterns(func);

    if patterns.is_empty() {
        return;
    }

    // Phase 1b: Compute param equivalence, then merge access patterns.
    let defs = build_def_map(func);
    let param_ids = param_var_ids(func, phis, pre_sccp_copies);
    let patterns = merge_copy_patterns(patterns, &defs, &param_ids, pre_sccp_copies);

    // Phase 2: Filter and find candidates.
    let candidates = find_candidates(&patterns, &param_ids, func);

    if candidates.is_empty() {
        return;
    }

    // Phase 3: Build struct definitions and rewrite info.
    let mut rewrites: HashMap<u32, RewriteInfo> = HashMap::new();
    let mut struct_defs = Vec::new();

    for (ci, candidate) in candidates.iter().enumerate() {
        let sdef = build_struct_def(func.entry, candidate, ci);

        let mut offset_to_field = HashMap::new();
        for field in &sdef.fields {
            // Skip padding fields.
            if !field.name.starts_with("_pad_") {
                offset_to_field.insert(field.offset as u64, field.name.clone());
            }
        }

        rewrites.insert(
            candidate.base_var,
            RewriteInfo {
                struct_name: sdef.name.clone(),
                offset_to_field,
            },
        );

        struct_defs.push(sdef);
    }

    // Phase 4: Rewrite expressions.
    let defs = build_def_map(func);

    rewrite_statements(func, &rewrites, &defs);

    // Post-rewrite: clean up stores with Arrow addresses.
    convert_arrow_stores(func);

    // Phase 5: Update parameter types.
    update_param_types(func, &rewrites);

    // Store the struct definitions on the function.
    func.structs.extend(struct_defs);
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use retent_emit::{
        SsaBlock, SsaFunction, Statement, Terminator, Param, Local, LocalSource,
    };

    /// Helper: build a minimal function with stores through arg0 at multiple offsets.
    fn make_struct_function() -> SsaFunction {
        SsaFunction {
            name: "sub_1000".to_owned(),
            entry: 0x1000,
            return_type: CType::Void,
            params: vec![Param {
                name: String::new(),
                ty: CType::Ptr(Box::new(CType::Void)),
                var_id: Some(1),
            }],
            locals: vec![Local {
                id: 2,
                name: None,
                ty: CType::U64,
                source: LocalSource::Synthetic,
                initial_value: None,
            }],
            blocks: vec![SsaBlock {
                id: 0,
                stmts: vec![
                    // *(uint64_t *)(arg0 + 0) = ...
                    Statement::Store {
                        addr: Expr::Var(1),
                        value: Expr::Const(42, 64),
                        width: 64,
                    },
                    // *(uint64_t *)(arg0 + 8) = ...
                    Statement::Store {
                        addr: Expr::BinOp {
                            op: BinOp::Add,
                            lhs: Box::new(Expr::Var(1)),
                            rhs: Box::new(Expr::Const(8, 64)),
                        },
                        value: Expr::Const(0, 64),
                        width: 64,
                    },
                    // *(uint32_t *)(arg0 + 0x10) = ...
                    Statement::Store {
                        addr: Expr::BinOp {
                            op: BinOp::Add,
                            lhs: Box::new(Expr::Var(1)),
                            rhs: Box::new(Expr::Const(0x10, 64)),
                        },
                        value: Expr::Const(1, 32),
                        width: 32,
                    },
                    // v2 = *(uint64_t *)(arg0 + 0x70)
                    Statement::Assign {
                        dst: 2,
                        expr: Expr::Load {
                            addr: Box::new(Expr::BinOp {
                                op: BinOp::Add,
                                lhs: Box::new(Expr::Var(1)),
                                rhs: Box::new(Expr::Const(0x70, 64)),
                            }),
                            width: 64,
                        },
                    },
                ],
                terminator: Terminator::Return,
            }],
            structs: vec![],
            switch_tables: vec![],
        }
    }

    #[test]
    fn test_collect_patterns() {
        let func = make_struct_function();
        let patterns = collect_access_patterns(&func);

        // All accesses through var 1.
        assert!(patterns.contains_key(&1));
        let accesses = &patterns[&1];
        assert_eq!(accesses.len(), 4);

        // Check distinct offsets: 0, 8, 0x10, 0x70.
        let offsets: HashSet<u64> = accesses.iter().map(|a| a.offset).collect();
        assert!(offsets.contains(&0));
        assert!(offsets.contains(&8));
        assert!(offsets.contains(&0x10));
        assert!(offsets.contains(&0x70));
    }

    #[test]
    fn test_find_candidates() {
        let func = make_struct_function();
        let patterns = collect_access_patterns(&func);
        let param_ids = param_var_ids(&func, &[], &[]);
        let candidates = find_candidates(&patterns, &param_ids, &func);

        assert_eq!(candidates.len(), 1);
        assert_eq!(candidates[0].base_var, 1);
        assert_eq!(candidates[0].fields.len(), 4);
    }

    #[test]
    fn test_build_struct_def() {
        let func = make_struct_function();
        let patterns = collect_access_patterns(&func);
        let param_ids = param_var_ids(&func, &[], &[]);
        let candidates = find_candidates(&patterns, &param_ids, &func);

        let sdef = build_struct_def(0x1000, &candidates[0], 0);
        assert_eq!(sdef.name, "struct_1000");

        // Should have fields at 0, 8, 0x10, 0x70 plus padding.
        let field_names: Vec<&str> = sdef.fields.iter().map(|f| f.name.as_str()).collect();
        assert!(field_names.contains(&"field_0"));
        assert!(field_names.contains(&"field_8"));
        assert!(field_names.contains(&"field_10"));
        assert!(field_names.contains(&"field_70"));
    }

    #[test]
    fn test_recover_full() {
        let mut func = make_struct_function();
        recover(&mut func, &[], &[]);

        // Should have one struct definition.
        assert_eq!(func.structs.len(), 1);
        assert_eq!(func.structs[0].name, "struct_1000");

        // Parameter type should be updated.
        assert_eq!(
            func.params[0].ty,
            CType::Ptr(Box::new(CType::Struct("struct_1000".to_owned())))
        );

        // Check that at least one statement was rewritten to use Arrow.
        let has_arrow = func.blocks[0].stmts.iter().any(|stmt| {
            match stmt {
                Statement::Store { addr, .. } => matches!(addr, Expr::Arrow { .. }),
                Statement::Assign { expr, .. } => matches!(expr, Expr::Arrow { .. }),
                _ => false,
            }
        });
        assert!(has_arrow, "expected at least one Arrow access after recovery");
    }

    #[test]
    fn test_non_param_base_rejected() {
        let mut func = make_struct_function();
        // Clear params so the base var is not a parameter.
        func.params.clear();

        recover(&mut func, &[], &[]);

        // Non-param bases are rejected to avoid mixing stack frame offsets
        // with struct field offsets.
        assert_eq!(func.structs.len(), 0);
    }

    #[test]
    fn test_too_few_offsets() {
        let mut func = SsaFunction {
            name: "sub_2000".to_owned(),
            entry: 0x2000,
            return_type: CType::Void,
            params: vec![Param {
                name: String::new(),
                ty: CType::U64,
                var_id: Some(1),
            }],
            locals: vec![],
            blocks: vec![SsaBlock {
                id: 0,
                stmts: vec![
                    // Only 2 accesses — not enough for a struct.
                    Statement::Store {
                        addr: Expr::Var(1),
                        value: Expr::Const(0, 64),
                        width: 64,
                    },
                    Statement::Store {
                        addr: Expr::BinOp {
                            op: BinOp::Add,
                            lhs: Box::new(Expr::Var(1)),
                            rhs: Box::new(Expr::Const(8, 64)),
                        },
                        value: Expr::Const(0, 64),
                        width: 64,
                    },
                ],
                terminator: Terminator::Return,
            }],
            structs: vec![],
            switch_tables: vec![],
        };

        recover(&mut func, &[], &[]);
        assert!(func.structs.is_empty());
    }

    #[test]
    fn test_overlapping_fields_rejected() {
        let mut fields: BTreeMap<u64, FieldInfo> = BTreeMap::new();
        // Field at offset 0, width 64 bits (8 bytes) — ends at byte 8.
        fields.insert(0, FieldInfo { width: 64, _is_write: false });
        // Field at offset 4 — overlaps with [0, 8).
        fields.insert(4, FieldInfo { width: 32, _is_write: false });
        // Field at offset 8 — no overlap.
        fields.insert(8, FieldInfo { width: 64, _is_write: false });

        assert!(has_conflicting_overlaps(&fields));
    }

    #[test]
    fn test_non_overlapping_fields_accepted() {
        let mut fields: BTreeMap<u64, FieldInfo> = BTreeMap::new();
        fields.insert(0, FieldInfo { width: 64, _is_write: false });
        fields.insert(8, FieldInfo { width: 64, _is_write: false });
        fields.insert(16, FieldInfo { width: 32, _is_write: false });

        assert!(!has_conflicting_overlaps(&fields));
    }

    #[test]
    fn test_nested_add_extraction() {
        // (Var(1) + 16) + 8 → (1, 24)
        let nested = Expr::BinOp {
            op: BinOp::Add,
            lhs: Box::new(Expr::BinOp {
                op: BinOp::Add,
                lhs: Box::new(Expr::Var(1)),
                rhs: Box::new(Expr::Const(16, 64)),
            }),
            rhs: Box::new(Expr::Const(8, 64)),
        };
        assert_eq!(extract_base_offset(&nested), Some((1, 24)));

        // Var(2) - 200 + 24 → total offset -176, should be None (negative)
        let sub_then_add = Expr::BinOp {
            op: BinOp::Add,
            lhs: Box::new(Expr::BinOp {
                op: BinOp::Sub,
                lhs: Box::new(Expr::Var(2)),
                rhs: Box::new(Expr::Const(200, 64)),
            }),
            rhs: Box::new(Expr::Const(24, 64)),
        };
        assert_eq!(extract_base_offset(&sub_then_add), None);

        // Var(3) - 8 + 24 → (3, 16)
        let sub_positive = Expr::BinOp {
            op: BinOp::Add,
            lhs: Box::new(Expr::BinOp {
                op: BinOp::Sub,
                lhs: Box::new(Expr::Var(3)),
                rhs: Box::new(Expr::Const(8, 64)),
            }),
            rhs: Box::new(Expr::Const(24, 64)),
        };
        assert_eq!(extract_base_offset(&sub_positive), Some((3, 16)));
    }

    #[test]
    fn test_nested_struct_recovery() {
        // Build a function where all accesses use nested Add patterns
        // like (Var(1) + X) + Y instead of flat Var(1) + offset
        let mut func = SsaFunction {
            name: "sub_3000".to_owned(),
            entry: 0x3000,
            return_type: CType::Void,
            params: vec![Param {
                name: String::new(),
                ty: CType::Ptr(Box::new(CType::Void)),
                var_id: Some(1),
            }],
            locals: vec![],
            blocks: vec![SsaBlock {
                id: 0,
                stmts: vec![
                    // *(uint64_t *)((arg0 + 0) + 0) = 42
                    Statement::Store {
                        addr: Expr::BinOp {
                            op: BinOp::Add,
                            lhs: Box::new(Expr::Var(1)),
                            rhs: Box::new(Expr::Const(0, 64)),
                        },
                        value: Expr::Const(42, 64),
                        width: 64,
                    },
                    // *(uint32_t *)((arg0 + 0) + 8) = 0
                    Statement::Store {
                        addr: Expr::BinOp {
                            op: BinOp::Add,
                            lhs: Box::new(Expr::BinOp {
                                op: BinOp::Add,
                                lhs: Box::new(Expr::Var(1)),
                                rhs: Box::new(Expr::Const(0, 64)),
                            }),
                            rhs: Box::new(Expr::Const(8, 64)),
                        },
                        value: Expr::Const(0, 32),
                        width: 32,
                    },
                    // *(uint8_t *)((arg0 + 16) + 4) = 1  → offset 20
                    Statement::Store {
                        addr: Expr::BinOp {
                            op: BinOp::Add,
                            lhs: Box::new(Expr::BinOp {
                                op: BinOp::Add,
                                lhs: Box::new(Expr::Var(1)),
                                rhs: Box::new(Expr::Const(16, 64)),
                            }),
                            rhs: Box::new(Expr::Const(4, 64)),
                        },
                        value: Expr::Const(1, 8),
                        width: 8,
                    },
                ],
                terminator: Terminator::Return,
            }],
            structs: vec![],
            switch_tables: vec![],
        };

        recover(&mut func, &[], &[]);

        assert_eq!(func.structs.len(), 1);
        let sdef = &func.structs[0];
        // Should have fields at offsets 0, 8, 20
        let field_names: Vec<&str> = sdef.fields.iter()
            .filter(|f| !f.name.starts_with("_pad_"))
            .map(|f| f.name.as_str())
            .collect();
        assert!(field_names.contains(&"field_0"));
        assert!(field_names.contains(&"field_8"));
        assert!(field_names.contains(&"field_14")); // 0x14 = 20
    }
}
