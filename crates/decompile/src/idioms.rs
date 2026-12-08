//! Compiler idiom recognition and reversal.
//!
//! Compilers transform simple operations into complex sequences for performance.
//! This pass recognizes these sequences and reverses them to produce cleaner
//! decompiled output.
//!
//! Recognized idioms (x86-64):
//! - Negation: Sub(0, x) -> -x
//! - Power-of-2 masking: And(x, 2^N-1) -> x % 2^N
//! - Power-of-2 multiply: Shl(x, N) -> x * 2^N (N <= 4)
//! - Power-of-2 divide: ShrU(x, N) -> x / 2^N (N <= 4)
//! - Division by constant: Mul(x, magic) + ShrU -> x / N
//! - Modulo by constant: x - (x / N) * N -> x % N
//! - Sign extension via shift pair: Shl(x, N) + ShrS(_, N) -> (intN_t)x

use std::collections::HashMap;
use retent_emit::{BinOp, CType, Expr, SsaFunction, Statement, UnOp};
use retent_types::VarId;

// ---------------------------------------------------------------------------
// Magic constant table for division by constant
// ---------------------------------------------------------------------------

/// Entry in the division-by-constant lookup table.
struct DivMagic {
    magic: u64,
    shift: u64,
    divisor: u64,
}

/// Lookup table: (magic_constant, shift_amount) -> divisor.
///
/// These are the magic numbers GCC/Clang use when optimizing `uint32_t x / N`
/// into `(uint64_t)x * magic >> shift`. The 32-bit input is zero-extended to
/// 64 bits, multiplied by the magic constant (using 64-bit imul), and then
/// right-shifted by (32 + extra_shift).
const DIV_MAGIC_TABLE: &[DivMagic] = &[
    // uint32_t divisions (64-bit imul + shr pattern)
    DivMagic { magic: 0xAAAAAAAB, shift: 33, divisor: 3 },
    DivMagic { magic: 0xAAAAAAAB, shift: 34, divisor: 6 },
    DivMagic { magic: 0xAAAAAAAB, shift: 35, divisor: 12 },
    DivMagic { magic: 0xAAAAAAAB, shift: 36, divisor: 24 },
    DivMagic { magic: 0xCCCCCCCD, shift: 34, divisor: 5 },
    DivMagic { magic: 0xCCCCCCCD, shift: 35, divisor: 10 },
    DivMagic { magic: 0xCCCCCCCD, shift: 36, divisor: 20 },
    DivMagic { magic: 0xCCCCCCCD, shift: 37, divisor: 40 },
    DivMagic { magic: 0x92492493, shift: 34, divisor: 7 },
    DivMagic { magic: 0x38E38E39, shift: 33, divisor: 9 },
    DivMagic { magic: 0xBA2E8BA3, shift: 35, divisor: 11 },
    DivMagic { magic: 0x88888889, shift: 35, divisor: 15 },
    DivMagic { magic: 0x51EB851F, shift: 35, divisor: 25 },
    DivMagic { magic: 0x51EB851F, shift: 37, divisor: 100 },
    DivMagic { magic: 0x47AE147B, shift: 36, divisor: 50 },
    DivMagic { magic: 0xD1B71759, shift: 34, divisor: 13 },

    // 64-bit magic constants (for Opaque high-multiply patterns)
    // These match when the high 64 bits of a 128-bit multiply are used.
    DivMagic { magic: 0xAAAAAAAAAAAAAAAB, shift: 1, divisor: 3 },
    DivMagic { magic: 0xCCCCCCCCCCCCCCCD, shift: 2, divisor: 5 },
    DivMagic { magic: 0x2492492492492493, shift: 2, divisor: 7 },
    DivMagic { magic: 0xCCCCCCCCCCCCCCCD, shift: 3, divisor: 10 },
    DivMagic { magic: 0xE38E38E38E38E38F, shift: 2, divisor: 9 },
];

/// Look up a divisor given a magic constant and shift amount.
fn lookup_div_magic(magic: u64, shift: u64) -> Option<u64> {
    DIV_MAGIC_TABLE.iter().find(|e| e.magic == magic && e.shift == shift).map(|e| e.divisor)
}

// ---------------------------------------------------------------------------
// Public entry point
// ---------------------------------------------------------------------------

/// Simplify compiler idioms in a decompiled function.
///
/// This pass runs after statement lowering and before the condense pass.
/// It recognizes compiler-generated sequences and replaces them with their
/// higher-level equivalents.
pub fn simplify(func: &mut SsaFunction) {
    for block in &mut func.blocks {
        simplify_block(&mut block.stmts);
    }
}

fn simplify_block(stmts: &mut Vec<Statement>) {
    // Phase 1: Multi-statement patterns (must run before single-expression
    //          simplification to avoid interference).
    simplify_div_by_constant(stmts);
    simplify_sign_extend_pair(stmts);

    // Phase 2: Single-expression patterns.
    for stmt in stmts.iter_mut() {
        match stmt {
            Statement::Assign { expr, .. } => {
                *expr = simplify_expr(expr);
            }
            Statement::Store { addr, value, .. } => {
                *addr = simplify_expr(addr);
                *value = simplify_expr(value);
            }
            Statement::Call { args, target, .. } => {
                for arg in args.iter_mut() {
                    *arg = simplify_expr(arg);
                }
                if let retent_emit::CallTarget::Indirect(e) = target {
                    *e = simplify_expr(e);
                }
            }
            Statement::Return(Some(e)) => {
                *e = simplify_expr(e);
            }
            _ => {}
        }
    }

    // Phase 3: Modulo recognition (depends on division already being recognized).
    simplify_modulo(stmts);
}

// ---------------------------------------------------------------------------
// Single-expression simplification
// ---------------------------------------------------------------------------

/// Pattern-match and simplify a single expression.
/// Recurses into sub-expressions first (bottom-up).
fn simplify_expr(expr: &Expr) -> Expr {
    // First, recursively simplify sub-expressions.
    let expr = simplify_children(expr);

    match &expr {
        // Negation: Sub(0, v) -> Neg(v)
        Expr::BinOp { op: BinOp::Sub, lhs, rhs } => {
            if let Expr::Const(0, _) = lhs.as_ref() {
                return Expr::UnOp {
                    op: UnOp::Neg,
                    operand: rhs.clone(),
                };
            }
            expr
        }

        // Power-of-2 unsigned modulo: And(v, mask) -> v % (mask+1)
        //   when mask = 2^N - 1 (all low bits set)
        Expr::BinOp { op: BinOp::And, lhs, rhs } => {
            if let Expr::Const(mask, w) = rhs.as_ref() {
                let mask_plus_1 = mask.wrapping_add(1);
                if *mask > 0 && mask_plus_1.is_power_of_two() {
                    return Expr::BinOp {
                        op: BinOp::RemU,
                        lhs: lhs.clone(),
                        rhs: Box::new(Expr::Const(mask_plus_1, *w)),
                    };
                }
            }
            // Also handle reversed operand order.
            if let Expr::Const(mask, w) = lhs.as_ref() {
                let mask_plus_1 = mask.wrapping_add(1);
                if *mask > 0 && mask_plus_1.is_power_of_two() {
                    return Expr::BinOp {
                        op: BinOp::RemU,
                        lhs: rhs.clone(),
                        rhs: Box::new(Expr::Const(mask_plus_1, *w)),
                    };
                }
            }
            expr
        }

        // Power-of-2 multiply: Shl(v, N) -> v * 2^N (for small N)
        Expr::BinOp { op: BinOp::Shl, lhs, rhs } => {
            if let Expr::Const(n, w) = rhs.as_ref() {
                if *n >= 1 && *n <= 4 {
                    return Expr::BinOp {
                        op: BinOp::Mul,
                        lhs: lhs.clone(),
                        rhs: Box::new(Expr::Const(1u64 << n, *w)),
                    };
                }
            }
            expr
        }

        // Power-of-2 unsigned divide: ShrU(v, N) -> v / 2^N (for small N)
        Expr::BinOp { op: BinOp::ShrU, lhs, rhs } => {
            if let Expr::Const(n, w) = rhs.as_ref() {
                if *n >= 1 && *n <= 4 {
                    return Expr::BinOp {
                        op: BinOp::DivU,
                        lhs: lhs.clone(),
                        rhs: Box::new(Expr::Const(1u64 << n, *w)),
                    };
                }
            }
            expr
        }

        // Sign extension via inlined shift pair:
        //   ShrS(Shl(v, N), N) -> Cast(signed_type, v)
        //   where the type width = 64 - N
        Expr::BinOp { op: BinOp::ShrS, lhs, rhs } => {
            if let Expr::Const(outer_shift, _) = rhs.as_ref() {
                if let Expr::BinOp { op: BinOp::Shl, lhs: inner_val, rhs: inner_shift } = lhs.as_ref() {
                    if let Expr::Const(inner_n, _) = inner_shift.as_ref() {
                        if *inner_n == *outer_shift && *inner_n > 0 && *inner_n < 64 {
                            let bit_width = 64 - *inner_n;
                            let ty = CType::signed_from_width(bit_width as u16);
                            return Expr::Cast {
                                ty,
                                expr: inner_val.clone(),
                            };
                        }
                    }
                }
            }
            expr
        }

        _ => expr,
    }
}

/// Recursively simplify children of an expression (bottom-up traversal).
fn simplify_children(expr: &Expr) -> Expr {
    match expr {
        Expr::BinOp { op, lhs, rhs } => Expr::BinOp {
            op: *op,
            lhs: Box::new(simplify_expr(lhs)),
            rhs: Box::new(simplify_expr(rhs)),
        },
        Expr::UnOp { op, operand } => Expr::UnOp {
            op: *op,
            operand: Box::new(simplify_expr(operand)),
        },
        Expr::Load { addr, width } => Expr::Load {
            addr: Box::new(simplify_expr(addr)),
            width: *width,
        },
        Expr::Cast { ty, expr: inner } => Expr::Cast {
            ty: ty.clone(),
            expr: Box::new(simplify_expr(inner)),
        },
        Expr::Deref(e) => Expr::Deref(Box::new(simplify_expr(e))),
        Expr::AddrOf(e) => Expr::AddrOf(Box::new(simplify_expr(e))),
        Expr::Index { base, index } => Expr::Index {
            base: Box::new(simplify_expr(base)),
            index: Box::new(simplify_expr(index)),
        },
        Expr::Ternary { cond, then_val, else_val } => Expr::Ternary {
            cond: Box::new(simplify_expr(cond)),
            then_val: Box::new(simplify_expr(then_val)),
            else_val: Box::new(simplify_expr(else_val)),
        },
        // Leaves and things we don't recurse into.
        other => other.clone(),
    }
}

// ---------------------------------------------------------------------------
// Multi-statement: Division by constant (Mul + ShrU)
// ---------------------------------------------------------------------------

/// Recognize the compiler idiom for unsigned division by constant:
///   v2 = Mul(v1, MAGIC_CONSTANT)
///   v3 = ShrU(v2, SHIFT)
/// Replace with:
///   v3 = DivU(v1, DIVISOR)
///
/// Also handles the high-multiply pattern (via Opaque comments) for 64-bit
/// division by constant.
fn simplify_div_by_constant(stmts: &mut Vec<Statement>) {
    // Build a map from VarId to its defining (index, Expr).
    let mut defs: HashMap<VarId, (usize, Expr)> = HashMap::new();
    for (i, stmt) in stmts.iter().enumerate() {
        if let Statement::Assign { dst, expr } = stmt {
            defs.insert(*dst, (i, expr.clone()));
        }
    }

    // Also parse Opaque comments: "vR = opaque(vA, vB)" → map R → (A, B).
    // These represent the high 64 bits of a 128-bit multiply, used in
    // 64-bit division by constant.
    let mut opaque_defs: HashMap<VarId, (VarId, VarId)> = HashMap::new();
    for stmt in stmts.iter() {
        if let Statement::Comment(text) = stmt {
            if let Some(parsed) = parse_opaque_comment(text) {
                opaque_defs.insert(parsed.0, (parsed.1, parsed.2));
            }
        }
    }

    struct Replacement {
        stmt_idx: usize,
        dst: VarId,
        new_expr: Expr,
    }
    let mut replacements: Vec<Replacement> = Vec::new();
    let mut mul_to_remove: Vec<usize> = Vec::new();

    for (i, stmt) in stmts.iter().enumerate() {
        if let Statement::Assign { dst, expr } = stmt {
            // Pattern: v3 = ShrU(v2, SHIFT) where v2 = Mul(v1, MAGIC)
            if let Expr::BinOp { op: BinOp::ShrU, lhs, rhs } = expr {
                if let (Expr::Var(mul_var), Expr::Const(shift, _)) = (lhs.as_ref(), rhs.as_ref()) {
                    // Check if mul_var was defined by a Mul
                    if let Some((mul_idx, mul_expr)) = defs.get(mul_var) {
                        if let Some((input_expr, divisor)) = try_match_mul_div(&mul_expr, *shift) {
                            replacements.push(Replacement {
                                stmt_idx: i,
                                dst: *dst,
                                new_expr: Expr::BinOp {
                                    op: BinOp::DivU,
                                    lhs: Box::new(input_expr),
                                    rhs: Box::new(Expr::Const(divisor, 64)),
                                },
                            });
                            mul_to_remove.push(*mul_idx);
                            continue;
                        }
                    }

                    // Check Opaque (high multiply) pattern for 64-bit division.
                    if let Some(&(op_a, op_b)) = opaque_defs.get(mul_var) {
                        // op_a and op_b are the operands of the Opaque (same as
                        // the Mul operands). One is the input, the other is the
                        // magic constant. Try to resolve the magic constant.
                        if let Some(magic) = resolve_const(&defs, op_b) {
                            if let Some(divisor) = lookup_div_magic(magic, *shift) {
                                replacements.push(Replacement {
                                    stmt_idx: i,
                                    dst: *dst,
                                    new_expr: Expr::BinOp {
                                        op: BinOp::DivU,
                                        lhs: Box::new(Expr::Var(op_a)),
                                        rhs: Box::new(Expr::Const(divisor, 64)),
                                    },
                                });
                                continue;
                            }
                        }
                        if let Some(magic) = resolve_const(&defs, op_a) {
                            if let Some(divisor) = lookup_div_magic(magic, *shift) {
                                replacements.push(Replacement {
                                    stmt_idx: i,
                                    dst: *dst,
                                    new_expr: Expr::BinOp {
                                        op: BinOp::DivU,
                                        lhs: Box::new(Expr::Var(op_b)),
                                        rhs: Box::new(Expr::Const(divisor, 64)),
                                    },
                                });
                                continue;
                            }
                        }
                    }
                }
            }
        }
    }

    // Apply replacements.
    for r in &replacements {
        stmts[r.stmt_idx] = Statement::Assign {
            dst: r.dst,
            expr: r.new_expr.clone(),
        };
    }

    // Remove intermediate Mul statements if their result is only used
    // by the now-replaced ShrU. Count uses of each mul var.
    if !mul_to_remove.is_empty() {
        let mut use_counts: HashMap<VarId, usize> = HashMap::new();
        for stmt in stmts.iter() {
            count_var_uses_in_stmt(stmt, &mut use_counts);
        }
        for &idx in &mul_to_remove {
            if let Statement::Assign { dst, .. } = &stmts[idx] {
                // Only remove if the mul result is not used anywhere
                // (the ShrU that referenced it has been replaced).
                if use_counts.get(dst).copied().unwrap_or(0) == 0 {
                    stmts[idx] = Statement::Nop;
                }
            }
        }
        stmts.retain(|s| !matches!(s, Statement::Nop));
    }
}

/// Try to match a Mul expression as part of the division-by-constant pattern.
/// Returns (input_expr, divisor) if the magic constant and shift match.
fn try_match_mul_div(mul_expr: &Expr, shift: u64) -> Option<(Expr, u64)> {
    if let Expr::BinOp { op: BinOp::Mul, lhs, rhs } = mul_expr {
        // Magic on the right: Mul(input, MAGIC)
        if let Expr::Const(magic, _) = rhs.as_ref() {
            if let Some(divisor) = lookup_div_magic(*magic, shift) {
                return Some((*lhs.clone(), divisor));
            }
        }
        // Magic on the left: Mul(MAGIC, input)
        if let Expr::Const(magic, _) = lhs.as_ref() {
            if let Some(divisor) = lookup_div_magic(*magic, shift) {
                return Some((*rhs.clone(), divisor));
            }
        }
    }
    None
}

/// Parse "vR = opaque(vA, vB)" from a comment string.
/// Returns (R, A, B) if the pattern matches.
fn parse_opaque_comment(text: &str) -> Option<(VarId, VarId, VarId)> {
    // Format: "vR = opaque(vA, vB)"
    let text = text.trim();
    if !text.starts_with('v') || !text.contains("opaque(v") {
        return None;
    }
    let eq_pos = text.find('=')?;
    let result: VarId = text[1..eq_pos].trim().parse().ok()?;
    let open = text.find("opaque(v")?;
    let inner = &text[open + 7..]; // skip "opaque("
    let close = inner.find(')')?;
    let _args = &inner[1..close]; // skip the 'v' already handled
    // Actually, re-parse more carefully.
    let paren_open = text.find('(')?;
    let paren_close = text.find(')')?;
    let args_str = &text[paren_open + 1..paren_close];
    let parts: Vec<&str> = args_str.split(',').collect();
    if parts.len() != 2 {
        return None;
    }
    let a: VarId = parts[0].trim().strip_prefix('v')?.parse().ok()?;
    let b: VarId = parts[1].trim().strip_prefix('v')?.parse().ok()?;
    Some((result, a, b))
}

/// Try to resolve a VarId to a constant value via the defs map.
fn resolve_const(defs: &HashMap<VarId, (usize, Expr)>, var: VarId) -> Option<u64> {
    if let Some((_, expr)) = defs.get(&var) {
        if let Expr::Const(val, _) = expr {
            return Some(*val);
        }
    }
    None
}

// ---------------------------------------------------------------------------
// Multi-statement: Sign extension via shift pair
// ---------------------------------------------------------------------------

/// Recognize sign extension via a shift pair:
///   v2 = Shl(v1, N)
///   v3 = ShrS(v2, N)
/// Replace with:
///   v3 = Cast(signed_type(64-N), v1)
fn simplify_sign_extend_pair(stmts: &mut Vec<Statement>) {
    let mut defs: HashMap<VarId, (usize, Expr)> = HashMap::new();
    for (i, stmt) in stmts.iter().enumerate() {
        if let Statement::Assign { dst, expr } = stmt {
            defs.insert(*dst, (i, expr.clone()));
        }
    }

    struct Replacement {
        stmt_idx: usize,
        dst: VarId,
        new_expr: Expr,
        shl_idx: usize,
    }
    let mut replacements: Vec<Replacement> = Vec::new();

    for (i, stmt) in stmts.iter().enumerate() {
        if let Statement::Assign { dst, expr } = stmt {
            // Pattern: v3 = ShrS(v2, N) where v2 = Shl(v1, N)
            if let Expr::BinOp { op: BinOp::ShrS, lhs, rhs } = expr {
                if let (Expr::Var(shl_var), Expr::Const(outer_shift, _)) = (lhs.as_ref(), rhs.as_ref()) {
                    if let Some((shl_idx, shl_expr)) = defs.get(shl_var) {
                        if let Expr::BinOp { op: BinOp::Shl, lhs: inner_val, rhs: inner_shift } = &shl_expr {
                            if let Expr::Const(inner_n, _) = inner_shift.as_ref() {
                                if *inner_n == *outer_shift && *inner_n > 0 && *inner_n < 64 {
                                    let bit_width = 64 - *inner_n;
                                    let ty = CType::signed_from_width(bit_width as u16);
                                    replacements.push(Replacement {
                                        stmt_idx: i,
                                        dst: *dst,
                                        new_expr: Expr::Cast {
                                            ty,
                                            expr: inner_val.clone(),
                                        },
                                        shl_idx: *shl_idx,
                                    });
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // Apply replacements.
    for r in &replacements {
        stmts[r.stmt_idx] = Statement::Assign {
            dst: r.dst,
            expr: r.new_expr.clone(),
        };
    }

    // Remove intermediate Shl statements if no longer used.
    if !replacements.is_empty() {
        let mut use_counts: HashMap<VarId, usize> = HashMap::new();
        for stmt in stmts.iter() {
            count_var_uses_in_stmt(stmt, &mut use_counts);
        }
        for r in &replacements {
            if let Statement::Assign { dst, .. } = &stmts[r.shl_idx] {
                if use_counts.get(dst).copied().unwrap_or(0) == 0 {
                    stmts[r.shl_idx] = Statement::Nop;
                }
            }
        }
        stmts.retain(|s| !matches!(s, Statement::Nop));
    }
}

// ---------------------------------------------------------------------------
// Multi-statement: Modulo by constant
// ---------------------------------------------------------------------------

/// Recognize modulo by constant after division has already been recognized:
///   v3 = DivU(v1, N)      (already recognized by simplify_div_by_constant)
///   v4 = Mul(v3, N)       (v4 = (v1 / N) * N)
///   v5 = Sub(v1, v4)      (v5 = v1 - (v1 / N) * N = v1 % N)
/// Replace v5 with:
///   v5 = RemU(v1, N)
fn simplify_modulo(stmts: &mut Vec<Statement>) {
    let mut defs: HashMap<VarId, (usize, Expr)> = HashMap::new();
    for (i, stmt) in stmts.iter().enumerate() {
        if let Statement::Assign { dst, expr } = stmt {
            defs.insert(*dst, (i, expr.clone()));
        }
    }

    struct Replacement {
        stmt_idx: usize,
        dst: VarId,
        new_expr: Expr,
        mul_idx: usize,
        div_idx: usize,
    }
    let mut replacements: Vec<Replacement> = Vec::new();

    for (i, stmt) in stmts.iter().enumerate() {
        if let Statement::Assign { dst, expr } = stmt {
            // Pattern: v5 = Sub(v1, v4) where v4 = Mul(v3, N) and v3 = DivU(v1, N)
            if let Expr::BinOp { op: BinOp::Sub, lhs, rhs } = expr {
                if let (Expr::Var(dividend), Expr::Var(mul_var)) = (lhs.as_ref(), rhs.as_ref()) {
                    if let Some((mul_idx, mul_expr)) = defs.get(mul_var) {
                        if let Expr::BinOp { op: BinOp::Mul, lhs: div_var_expr, rhs: mul_const } = &mul_expr {
                            if let (Expr::Var(div_var), Expr::Const(n1, w1)) = (div_var_expr.as_ref(), mul_const.as_ref()) {
                                if let Some((div_idx, div_expr)) = defs.get(div_var) {
                                    if let Expr::BinOp { op: BinOp::DivU, lhs: orig_dividend, rhs: div_const } = &div_expr {
                                        if let Expr::Const(n2, _) = div_const.as_ref() {
                                            // Check: same divisor and same dividend
                                            if *n1 == *n2 {
                                                if let Expr::Var(orig_var) = orig_dividend.as_ref() {
                                                    if *orig_var == *dividend {
                                                        replacements.push(Replacement {
                                                            stmt_idx: i,
                                                            dst: *dst,
                                                            new_expr: Expr::BinOp {
                                                                op: BinOp::RemU,
                                                                lhs: lhs.clone(),
                                                                rhs: Box::new(Expr::Const(*n1, *w1)),
                                                            },
                                                            mul_idx: *mul_idx,
                                                            div_idx: *div_idx,
                                                        });
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // Apply replacements.
    for r in &replacements {
        stmts[r.stmt_idx] = Statement::Assign {
            dst: r.dst,
            expr: r.new_expr.clone(),
        };
    }

    // Remove intermediate Mul and Div if no longer used.
    if !replacements.is_empty() {
        let mut use_counts: HashMap<VarId, usize> = HashMap::new();
        for stmt in stmts.iter() {
            count_var_uses_in_stmt(stmt, &mut use_counts);
        }
        for r in &replacements {
            // Remove the mul (quotient * N) if unused
            if let Statement::Assign { dst, .. } = &stmts[r.mul_idx] {
                if use_counts.get(dst).copied().unwrap_or(0) == 0 {
                    stmts[r.mul_idx] = Statement::Nop;
                }
            }
            // Remove the div if it's only used by the now-removed mul
            if let Statement::Assign { dst, .. } = &stmts[r.div_idx] {
                if use_counts.get(dst).copied().unwrap_or(0) == 0 {
                    stmts[r.div_idx] = Statement::Nop;
                }
            }
        }
        stmts.retain(|s| !matches!(s, Statement::Nop));
    }
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// Count how many times each VarId is READ in a statement's expressions.
fn count_var_uses_in_stmt(stmt: &Statement, counts: &mut HashMap<VarId, usize>) {
    match stmt {
        Statement::Assign { expr, .. } => count_var_uses_in_expr(expr, counts),
        Statement::Store { addr, value, .. } => {
            count_var_uses_in_expr(addr, counts);
            count_var_uses_in_expr(value, counts);
        }
        Statement::Call { target, args, .. } => {
            if let retent_emit::CallTarget::Indirect(e) = target {
                count_var_uses_in_expr(e, counts);
            }
            for a in args {
                count_var_uses_in_expr(a, counts);
            }
        }
        Statement::Return(Some(e)) => count_var_uses_in_expr(e, counts),
        _ => {}
    }
}

fn count_var_uses_in_expr(expr: &Expr, counts: &mut HashMap<VarId, usize>) {
    match expr {
        Expr::Var(id) => { *counts.entry(*id).or_default() += 1; }
        Expr::BinOp { lhs, rhs, .. } => {
            count_var_uses_in_expr(lhs, counts);
            count_var_uses_in_expr(rhs, counts);
        }
        Expr::UnOp { operand, .. } => count_var_uses_in_expr(operand, counts),
        Expr::Load { addr, .. } => count_var_uses_in_expr(addr, counts),
        Expr::Cast { expr, .. } => count_var_uses_in_expr(expr, counts),
        Expr::Deref(e) | Expr::AddrOf(e) => count_var_uses_in_expr(e, counts),
        Expr::Index { base, index } => {
            count_var_uses_in_expr(base, counts);
            count_var_uses_in_expr(index, counts);
        }
        Expr::Call { args, .. } => {
            for a in args { count_var_uses_in_expr(a, counts); }
        }
        Expr::Ternary { cond, then_val, else_val } => {
            count_var_uses_in_expr(cond, counts);
            count_var_uses_in_expr(then_val, counts);
            count_var_uses_in_expr(else_val, counts);
        }
        Expr::Const(..) | Expr::Raw(_) | Expr::Field { .. } | Expr::Arrow { .. } => {}
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use retent_emit::{BinOp, CType, Expr, SsaBlock, SsaFunction, Statement, Terminator, UnOp};

    fn make_func(stmts: Vec<Statement>) -> SsaFunction {
        SsaFunction {
            name: "test".to_owned(),
            entry: 0x1000,
            return_type: CType::I32,
            params: vec![],
            locals: vec![],
            blocks: vec![SsaBlock {
                id: 0,
                stmts,
                terminator: Terminator::Return,
            }],
            structs: vec![],
            switch_tables: vec![],
        }
    }

    #[test]
    fn negation_idiom() {
        // Sub(0, v1) -> Neg(v1)
        let stmts = vec![Statement::Assign {
            dst: 2,
            expr: Expr::BinOp {
                op: BinOp::Sub,
                lhs: Box::new(Expr::Const(0, 64)),
                rhs: Box::new(Expr::Var(1)),
            },
        }];
        let mut func = make_func(stmts);
        simplify(&mut func);
        match &func.blocks[0].stmts[0] {
            Statement::Assign { expr, .. } => {
                assert!(matches!(expr, Expr::UnOp { op: UnOp::Neg, .. }));
            }
            _ => panic!("expected Assign"),
        }
    }

    #[test]
    fn power_of_2_modulo() {
        // And(v1, 0xF) -> v1 % 16
        let stmts = vec![Statement::Assign {
            dst: 2,
            expr: Expr::BinOp {
                op: BinOp::And,
                lhs: Box::new(Expr::Var(1)),
                rhs: Box::new(Expr::Const(0xF, 32)),
            },
        }];
        let mut func = make_func(stmts);
        simplify(&mut func);
        match &func.blocks[0].stmts[0] {
            Statement::Assign { expr, .. } => {
                if let Expr::BinOp { op: BinOp::RemU, rhs, .. } = expr {
                    assert_eq!(**rhs, Expr::Const(16, 32));
                } else {
                    panic!("expected RemU, got {:?}", expr);
                }
            }
            _ => panic!("expected Assign"),
        }
    }

    #[test]
    fn power_of_2_multiply() {
        // Shl(v1, 2) -> v1 * 4
        let stmts = vec![Statement::Assign {
            dst: 2,
            expr: Expr::BinOp {
                op: BinOp::Shl,
                lhs: Box::new(Expr::Var(1)),
                rhs: Box::new(Expr::Const(2, 32)),
            },
        }];
        let mut func = make_func(stmts);
        simplify(&mut func);
        match &func.blocks[0].stmts[0] {
            Statement::Assign { expr, .. } => {
                if let Expr::BinOp { op: BinOp::Mul, rhs, .. } = expr {
                    assert_eq!(**rhs, Expr::Const(4, 32));
                } else {
                    panic!("expected Mul, got {:?}", expr);
                }
            }
            _ => panic!("expected Assign"),
        }
    }

    #[test]
    fn power_of_2_divide() {
        // ShrU(v1, 3) -> v1 / 8
        let stmts = vec![Statement::Assign {
            dst: 2,
            expr: Expr::BinOp {
                op: BinOp::ShrU,
                lhs: Box::new(Expr::Var(1)),
                rhs: Box::new(Expr::Const(3, 32)),
            },
        }];
        let mut func = make_func(stmts);
        simplify(&mut func);
        match &func.blocks[0].stmts[0] {
            Statement::Assign { expr, .. } => {
                if let Expr::BinOp { op: BinOp::DivU, rhs, .. } = expr {
                    assert_eq!(**rhs, Expr::Const(8, 32));
                } else {
                    panic!("expected DivU, got {:?}", expr);
                }
            }
            _ => panic!("expected Assign"),
        }
    }

    #[test]
    fn sign_extension_inlined() {
        // ShrS(Shl(v1, 56), 56) -> (int8_t)v1
        let stmts = vec![Statement::Assign {
            dst: 3,
            expr: Expr::BinOp {
                op: BinOp::ShrS,
                lhs: Box::new(Expr::BinOp {
                    op: BinOp::Shl,
                    lhs: Box::new(Expr::Var(1)),
                    rhs: Box::new(Expr::Const(56, 64)),
                }),
                rhs: Box::new(Expr::Const(56, 64)),
            },
        }];
        let mut func = make_func(stmts);
        simplify(&mut func);
        match &func.blocks[0].stmts[0] {
            Statement::Assign { expr, .. } => {
                if let Expr::Cast { ty, .. } = expr {
                    assert_eq!(*ty, CType::I8);
                } else {
                    panic!("expected Cast, got {:?}", expr);
                }
            }
            _ => panic!("expected Assign"),
        }
    }

    #[test]
    fn sign_extension_pair() {
        // v2 = Shl(v1, 56); v3 = ShrS(v2, 56) -> v3 = (int8_t)v1
        let stmts = vec![
            Statement::Assign {
                dst: 2,
                expr: Expr::BinOp {
                    op: BinOp::Shl,
                    lhs: Box::new(Expr::Var(1)),
                    rhs: Box::new(Expr::Const(56, 64)),
                },
            },
            Statement::Assign {
                dst: 3,
                expr: Expr::BinOp {
                    op: BinOp::ShrS,
                    lhs: Box::new(Expr::Var(2)),
                    rhs: Box::new(Expr::Const(56, 64)),
                },
            },
        ];
        let mut func = make_func(stmts);
        simplify(&mut func);
        // The Shl should be removed and v3 should be Cast(I8, v1)
        assert_eq!(func.blocks[0].stmts.len(), 1);
        match &func.blocks[0].stmts[0] {
            Statement::Assign { dst, expr } => {
                assert_eq!(*dst, 3);
                if let Expr::Cast { ty, .. } = expr {
                    assert_eq!(*ty, CType::I8);
                } else {
                    panic!("expected Cast, got {:?}", expr);
                }
            }
            _ => panic!("expected Assign"),
        }
    }

    #[test]
    fn div_by_3() {
        // v2 = Mul(v1, 0xAAAAAAAB); v3 = ShrU(v2, 33) -> v3 = v1 / 3
        let stmts = vec![
            Statement::Assign {
                dst: 2,
                expr: Expr::BinOp {
                    op: BinOp::Mul,
                    lhs: Box::new(Expr::Var(1)),
                    rhs: Box::new(Expr::Const(0xAAAAAAAB, 64)),
                },
            },
            Statement::Assign {
                dst: 3,
                expr: Expr::BinOp {
                    op: BinOp::ShrU,
                    lhs: Box::new(Expr::Var(2)),
                    rhs: Box::new(Expr::Const(33, 64)),
                },
            },
        ];
        let mut func = make_func(stmts);
        simplify(&mut func);
        // The Mul should be removed and v3 should be DivU(v1, 3)
        assert_eq!(func.blocks[0].stmts.len(), 1);
        match &func.blocks[0].stmts[0] {
            Statement::Assign { dst, expr } => {
                assert_eq!(*dst, 3);
                if let Expr::BinOp { op: BinOp::DivU, lhs, rhs } = expr {
                    assert_eq!(**lhs, Expr::Var(1));
                    assert_eq!(**rhs, Expr::Const(3, 64));
                } else {
                    panic!("expected DivU, got {:?}", expr);
                }
            }
            _ => panic!("expected Assign"),
        }
    }

    #[test]
    fn div_by_10() {
        // v2 = Mul(v1, 0xCCCCCCCD); v3 = ShrU(v2, 35) -> v3 = v1 / 10
        let stmts = vec![
            Statement::Assign {
                dst: 2,
                expr: Expr::BinOp {
                    op: BinOp::Mul,
                    lhs: Box::new(Expr::Var(1)),
                    rhs: Box::new(Expr::Const(0xCCCCCCCD, 64)),
                },
            },
            Statement::Assign {
                dst: 3,
                expr: Expr::BinOp {
                    op: BinOp::ShrU,
                    lhs: Box::new(Expr::Var(2)),
                    rhs: Box::new(Expr::Const(35, 64)),
                },
            },
        ];
        let mut func = make_func(stmts);
        simplify(&mut func);
        assert_eq!(func.blocks[0].stmts.len(), 1);
        match &func.blocks[0].stmts[0] {
            Statement::Assign { dst, expr } => {
                assert_eq!(*dst, 3);
                if let Expr::BinOp { op: BinOp::DivU, rhs, .. } = expr {
                    assert_eq!(**rhs, Expr::Const(10, 64));
                } else {
                    panic!("expected DivU, got {:?}", expr);
                }
            }
            _ => panic!("expected Assign"),
        }
    }

    #[test]
    fn modulo_by_constant() {
        // After division recognition:
        // v3 = DivU(v1, 10); v4 = Mul(v3, 10); v5 = Sub(v1, v4) -> v5 = RemU(v1, 10)
        let stmts = vec![
            Statement::Assign {
                dst: 3,
                expr: Expr::BinOp {
                    op: BinOp::DivU,
                    lhs: Box::new(Expr::Var(1)),
                    rhs: Box::new(Expr::Const(10, 64)),
                },
            },
            Statement::Assign {
                dst: 4,
                expr: Expr::BinOp {
                    op: BinOp::Mul,
                    lhs: Box::new(Expr::Var(3)),
                    rhs: Box::new(Expr::Const(10, 64)),
                },
            },
            Statement::Assign {
                dst: 5,
                expr: Expr::BinOp {
                    op: BinOp::Sub,
                    lhs: Box::new(Expr::Var(1)),
                    rhs: Box::new(Expr::Var(4)),
                },
            },
        ];
        let mut func = make_func(stmts);
        simplify(&mut func);
        // v5 should be RemU(v1, 10), and intermediate Mul/Div should be removed
        let assigns: Vec<_> = func.blocks[0].stmts.iter()
            .filter(|s| matches!(s, Statement::Assign { .. }))
            .collect();
        // Find the RemU
        let found = assigns.iter().any(|s| {
            if let Statement::Assign { dst, expr } = s {
                if *dst == 5 {
                    if let Expr::BinOp { op: BinOp::RemU, rhs, .. } = expr {
                        return **rhs == Expr::Const(10, 64);
                    }
                }
            }
            false
        });
        assert!(found, "expected RemU(v1, 10), stmts: {:?}", func.blocks[0].stmts);
    }

    #[test]
    fn opaque_comment_parsing() {
        assert_eq!(parse_opaque_comment("v37 = opaque(v5, v36)"), Some((37, 5, 36)));
        assert_eq!(parse_opaque_comment("v100 = opaque(v1, v2)"), Some((100, 1, 2)));
        assert_eq!(parse_opaque_comment("not an opaque"), None);
    }
}
