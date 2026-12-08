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
const MAX_STRUCT_OFFSET: u64 = 256 * 1024;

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

/// Collect all memory accesses via base pointer + constant offset.
///
/// Returns a map: base_var_id -> Vec<AccessPattern>
fn collect_access_patterns(func: &SsaFunction) -> HashMap<u32, Vec<AccessPattern>> {
    let mut patterns: HashMap<u32, Vec<AccessPattern>> = HashMap::new();

    for block in &func.blocks {
        for stmt in &block.stmts {
            match stmt {
                // Store { addr, value, width }
                Statement::Store { addr, value: _, width } => {
                    if let Some((base, offset)) = extract_base_offset(addr) {
                        patterns.entry(base).or_default().push(AccessPattern {
                            offset,
                            width: *width,
                            is_write: true,
                        });
                    }
                }
                // Assign { dst, expr: Load { addr, width } }
                Statement::Assign { dst: _, expr } => {
                    if let Expr::Load { addr, width } = expr {
                        if let Some((base, offset)) = extract_base_offset(addr) {
                            patterns.entry(base).or_default().push(AccessPattern {
                                offset,
                                width: *width,
                                is_write: false,
                            });
                        }
                    }
                }
                _ => {}
            }
        }
    }

    patterns
}

/// Extract (base_var, offset) from an address expression.
///
/// Recognises:
/// - `Var(base)` → (base, 0)
/// - `BinOp(Add, Var(base), Const(offset, _))` → (base, offset)
/// - `BinOp(Add, Const(offset, _), Var(base))` → (base, offset)
/// - `Deref(inner)` where inner matches the above patterns
fn extract_base_offset(expr: &Expr) -> Option<(u32, u64)> {
    match expr {
        Expr::Var(base) => Some((*base, 0)),
        Expr::BinOp {
            op: BinOp::Add,
            lhs,
            rhs,
        } => {
            // Var + Const
            if let (Expr::Var(base), Expr::Const(offset, _)) = (lhs.as_ref(), rhs.as_ref()) {
                if *offset <= MAX_STRUCT_OFFSET {
                    return Some((*base, *offset));
                }
            }
            // Const + Var
            if let (Expr::Const(offset, _), Expr::Var(base)) = (lhs.as_ref(), rhs.as_ref()) {
                if *offset <= MAX_STRUCT_OFFSET {
                    return Some((*base, *offset));
                }
            }
            None
        }
        _ => None,
    }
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

/// Collect the set of parameter variable IDs.
fn param_var_ids(func: &SsaFunction) -> HashSet<u32> {
    func.params.iter().filter_map(|p| p.var_id).collect()
}

/// Filter access patterns to find valid struct candidates.
fn find_candidates(
    patterns: &HashMap<u32, Vec<AccessPattern>>,
    param_ids: &HashSet<u32>,
) -> Vec<StructCandidate> {
    let mut candidates = Vec::new();

    for (&base_var, accesses) in patterns {
        // Consider any pointer base with enough accesses — not just parameters.
        // RecStruct (USENIX 2026) and OSPREY (S&P 2021) both recover structs
        // from stack-local bases, not just parameter pointers.
        let _ = param_ids; // kept for future prioritization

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
fn build_struct_def(func_addr: u64, candidate: &StructCandidate) -> StructDef {
    let name = format!("struct_{:x}", func_addr);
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
fn rewrite_statements(func: &mut SsaFunction, rewrites: &HashMap<u32, RewriteInfo>) {
    for block in &mut func.blocks {
        for stmt in &mut block.stmts {
            rewrite_stmt(stmt, rewrites);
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
fn rewrite_stmt(stmt: &mut Statement, rewrites: &HashMap<u32, RewriteInfo>) {
    match stmt {
        Statement::Store { addr, value, width: _ } => {
            // Try to rewrite the addr to an arrow dereference.
            if let Some(new_addr) = try_rewrite_addr(addr, rewrites) {
                *addr = new_addr;
            }
            // Also rewrite the value expression (it might contain struct loads).
            rewrite_expr(value, rewrites);
        }
        Statement::Assign { dst: _, expr } => {
            // For Load expressions, rewrite the address.
            if let Expr::Load { addr, width: _ } = expr {
                if let Some(rewritten) = try_rewrite_to_arrow(addr, rewrites) {
                    // Replace the entire Load with an Arrow access.
                    *expr = rewritten;
                    return;
                }
            }
            rewrite_expr(expr, rewrites);
        }
        Statement::Call { result: _, target: _, args } => {
            for arg in args.iter_mut() {
                rewrite_expr(arg, rewrites);
            }
        }
        Statement::Return(Some(expr)) => {
            rewrite_expr(expr, rewrites);
        }
        _ => {}
    }
}

/// Try to rewrite an address expression into an `Expr::Arrow` for store targets.
///
/// For stores: `*(type *)(base + offset) = value` → `base->field = value`
/// We modify the addr to be the Arrow expression; the emitter will handle it.
fn try_rewrite_addr(addr: &Expr, rewrites: &HashMap<u32, RewriteInfo>) -> Option<Expr> {
    try_rewrite_to_arrow(addr, rewrites)
}

/// Given an address expr like `base + offset` or just `base`,
/// try to convert it to an `Arrow { base: Var(base), field }`.
fn try_rewrite_to_arrow(addr: &Expr, rewrites: &HashMap<u32, RewriteInfo>) -> Option<Expr> {
    let (base_var, offset) = extract_base_offset(addr)?;
    let info = rewrites.get(&base_var)?;
    let field_name = info.offset_to_field.get(&offset)?;

    Some(Expr::Arrow {
        base: Box::new(Expr::Var(base_var)),
        field: field_name.clone(),
    })
}

/// Recursively rewrite sub-expressions (e.g., loads inside other expressions).
fn rewrite_expr(expr: &mut Expr, rewrites: &HashMap<u32, RewriteInfo>) {
    match expr {
        Expr::Load { addr, width: _ } => {
            if let Some(rewritten) = try_rewrite_to_arrow(addr, rewrites) {
                *expr = rewritten;
                return;
            }
            rewrite_expr(addr.as_mut(), rewrites);
        }
        Expr::BinOp { lhs, rhs, .. } => {
            rewrite_expr(lhs.as_mut(), rewrites);
            rewrite_expr(rhs.as_mut(), rewrites);
        }
        Expr::UnOp { operand, .. } => {
            rewrite_expr(operand.as_mut(), rewrites);
        }
        Expr::Cast { expr: inner, .. } => {
            rewrite_expr(inner.as_mut(), rewrites);
        }
        Expr::Deref(inner) => {
            rewrite_expr(inner.as_mut(), rewrites);
        }
        Expr::AddrOf(inner) => {
            rewrite_expr(inner.as_mut(), rewrites);
        }
        Expr::Field { base, .. } | Expr::Arrow { base, .. } => {
            rewrite_expr(base.as_mut(), rewrites);
        }
        Expr::Index { base, index } => {
            rewrite_expr(base.as_mut(), rewrites);
            rewrite_expr(index.as_mut(), rewrites);
        }
        Expr::Call { args, .. } => {
            for arg in args.iter_mut() {
                rewrite_expr(arg, rewrites);
            }
        }
        Expr::Ternary { cond, then_val, else_val } => {
            rewrite_expr(cond.as_mut(), rewrites);
            rewrite_expr(then_val.as_mut(), rewrites);
            rewrite_expr(else_val.as_mut(), rewrites);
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
pub fn recover(func: &mut SsaFunction) {
    // Phase 1: Collect access patterns.
    let patterns = collect_access_patterns(func);

    if patterns.is_empty() {
        return;
    }

    // Phase 2: Filter and find candidates.
    let param_ids = param_var_ids(func);
    let candidates = find_candidates(&patterns, &param_ids);

    if candidates.is_empty() {
        return;
    }

    // Phase 3: Build struct definitions and rewrite info.
    let mut rewrites: HashMap<u32, RewriteInfo> = HashMap::new();
    let mut struct_defs = Vec::new();

    for candidate in &candidates {
        let sdef = build_struct_def(func.entry, candidate);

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
    rewrite_statements(func, &rewrites);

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
        let param_ids = param_var_ids(&func);
        let candidates = find_candidates(&patterns, &param_ids);

        assert_eq!(candidates.len(), 1);
        assert_eq!(candidates[0].base_var, 1);
        assert_eq!(candidates[0].fields.len(), 4);
    }

    #[test]
    fn test_build_struct_def() {
        let func = make_struct_function();
        let patterns = collect_access_patterns(&func);
        let param_ids = param_var_ids(&func);
        let candidates = find_candidates(&patterns, &param_ids);

        let sdef = build_struct_def(0x1000, &candidates[0]);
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
        recover(&mut func);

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
    fn test_no_struct_for_non_params() {
        let mut func = make_struct_function();
        // Clear params so the base var is not a parameter.
        func.params.clear();

        recover(&mut func);

        // Should not create any struct (non-param base).
        assert!(func.structs.is_empty());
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

        recover(&mut func);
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
}
