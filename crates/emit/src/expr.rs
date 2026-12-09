//! Expression types and C text formatting.
//!
//! Expressions are the right-hand side of assignments and conditions.
//! Each variant maps directly to a C construct. Formatting respects
//! operator precedence to minimize unnecessary parentheses.

use retent_types::VarId;

use crate::types::CType;

// ---------------------------------------------------------------------------
// Expression AST
// ---------------------------------------------------------------------------

/// An expression in the decompiled output.
#[derive(Debug, Clone, PartialEq)]
pub enum Expr {
    /// A variable reference (resolved to a name during emission).
    Var(VarId),
    /// An integer constant with its width in bits.
    Const(u64, u16),
    /// A binary operation: `lhs op rhs`.
    BinOp {
        op: BinOp,
        lhs: Box<Expr>,
        rhs: Box<Expr>,
    },
    /// A unary operation: `op(expr)`.
    UnOp { op: UnOp, operand: Box<Expr> },
    /// A memory load: `*(type *)addr`.
    Load { addr: Box<Expr>, width: u16 },
    /// A type cast: `(type)expr`.
    Cast { ty: CType, expr: Box<Expr> },
    /// Dereference: `*expr`.
    Deref(Box<Expr>),
    /// Address-of: `&expr`.
    AddrOf(Box<Expr>),
    /// Field access: `expr.field`.
    Field {
        base: Box<Expr>,
        field: String,
    },
    /// Arrow access: `expr->field`.
    Arrow {
        base: Box<Expr>,
        field: String,
    },
    /// Array index: `base[index]`.
    Index {
        base: Box<Expr>,
        index: Box<Expr>,
    },
    /// An inline function call within an expression.
    Call {
        name: String,
        args: Vec<Expr>,
    },
    /// A ternary: `cond ? then_val : else_val`.
    Ternary {
        cond: Box<Expr>,
        then_val: Box<Expr>,
        else_val: Box<Expr>,
    },
    /// Raw text — escape hatch for things the IR can't express yet.
    Raw(String),
}

/// Binary operators, in roughly C precedence order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BinOp {
    // Arithmetic
    Add,
    Sub,
    Mul,
    DivU,
    DivS,
    RemU,
    RemS,
    // Bitwise
    And,
    Or,
    Xor,
    Shl,
    ShrU,
    ShrS,
    // Comparison (unsigned)
    CmpEq,
    CmpNe,
    CmpLtU,
    CmpLeU,
    CmpGtU,
    CmpGeU,
    // Comparison (signed)
    CmpLtS,
    CmpLeS,
    CmpGtS,
    CmpGeS,
    // Logical
    LogicAnd,
    LogicOr,
}

/// Unary operators.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnOp {
    Neg,
    Not,       // bitwise ~
    LogicNot,  // logical !
}

// ---------------------------------------------------------------------------
// Operator precedence (higher = binds tighter)
// ---------------------------------------------------------------------------

/// C operator precedence level. Higher number = tighter binding.
fn binop_precedence(op: BinOp) -> u8 {
    match op {
        BinOp::LogicOr => 3,
        BinOp::LogicAnd => 4,
        BinOp::Or => 5,
        BinOp::Xor => 6,
        BinOp::And => 7,
        BinOp::CmpEq | BinOp::CmpNe => 8,
        BinOp::CmpLtU
        | BinOp::CmpLeU
        | BinOp::CmpGtU
        | BinOp::CmpGeU
        | BinOp::CmpLtS
        | BinOp::CmpLeS
        | BinOp::CmpGtS
        | BinOp::CmpGeS => 9,
        BinOp::Shl | BinOp::ShrU | BinOp::ShrS => 10,
        BinOp::Add | BinOp::Sub => 11,
        BinOp::Mul | BinOp::DivU | BinOp::DivS | BinOp::RemU | BinOp::RemS => 12,
    }
}

/// The C text for a binary operator.
fn binop_text(op: BinOp) -> &'static str {
    match op {
        BinOp::Add => "+",
        BinOp::Sub => "-",
        BinOp::Mul => "*",
        BinOp::DivU | BinOp::DivS => "/",
        BinOp::RemU | BinOp::RemS => "%",
        BinOp::And => "&",
        BinOp::Or => "|",
        BinOp::Xor => "^",
        BinOp::Shl => "<<",
        BinOp::ShrU | BinOp::ShrS => ">>",
        BinOp::CmpEq => "==",
        BinOp::CmpNe => "!=",
        BinOp::CmpLtU | BinOp::CmpLtS => "<",
        BinOp::CmpLeU | BinOp::CmpLeS => "<=",
        BinOp::CmpGtU | BinOp::CmpGtS => ">",
        BinOp::CmpGeU | BinOp::CmpGeS => ">=",
        BinOp::LogicAnd => "&&",
        BinOp::LogicOr => "||",
    }
}

fn unop_text(op: UnOp) -> &'static str {
    match op {
        UnOp::Neg => "-",
        UnOp::Not => "~",
        UnOp::LogicNot => "!",
    }
}

// ---------------------------------------------------------------------------
// Expression formatting
// ---------------------------------------------------------------------------

/// Format an expression as C text. This is the workhorse of the emitter.
///
/// Uses `parent_prec` to decide when parentheses are needed. Pass 0
/// for top-level (no parens needed).
pub fn format_expr(expr: &Expr) -> String {
    format_expr_prec(expr, 0)
}

fn format_expr_prec(expr: &Expr, parent_prec: u8) -> String {
    format_expr_depth(expr, parent_prec, 0)
}

fn format_expr_depth(expr: &Expr, parent_prec: u8, depth: u32) -> String {
    if depth > 20 {
        return "/* deep */".to_string();
    }
    match expr {
        Expr::Var(id) => {
            // Variable names are resolved by the EmitCtx, but when
            // formatting standalone expressions (e.g., in conditions)
            // we fall back to v_N. The main emitter overrides this by
            // pre-substituting names.
            format!("v{}", id)
        }

        Expr::Const(value, width) => format_constant(*value, *width),

        Expr::BinOp { op, lhs, rhs } => {
            let prec = binop_precedence(*op);
            let left = format_expr_depth(lhs, prec, depth + 1);
            // Right operand needs prec+1 for left-associative ops to
            // force parenthesization of `a - (b - c)`.
            let right = format_expr_depth(rhs, prec + 1, depth + 1);
            let text = format!("{} {} {}", left, binop_text(*op), right);
            if prec < parent_prec {
                format!("({})", text)
            } else {
                text
            }
        }

        Expr::UnOp { op, operand } => {
            let inner = format_expr_depth(operand, 13, depth + 1); // unary is high precedence
            format!("{}{}", unop_text(*op), inner)
        }

        Expr::Load { addr, width } => {
            let type_name = crate::width_to_ptr_type(*width);
            let addr_text = format_expr_depth(addr, 13, depth + 1);
            format!("*({} *){}", type_name, addr_text)
        }

        Expr::Cast { ty, expr } => {
            let inner = format_expr_depth(expr, 13, depth + 1);
            format!("({}){}", crate::format_ctype(ty), inner)
        }

        Expr::Deref(inner) => {
            let text = format_expr_depth(inner, 13, depth + 1);
            format!("*{}", text)
        }

        Expr::AddrOf(inner) => {
            let text = format_expr_depth(inner, 13, depth + 1);
            format!("&{}", text)
        }

        Expr::Field { base, field } => {
            let base_text = format_expr_depth(base, 14, depth + 1);
            format!("{}.{}", base_text, field)
        }

        Expr::Arrow { base, field } => {
            let base_text = format_expr_depth(base, 14, depth + 1);
            format!("{}->{}", base_text, field)
        }

        Expr::Index { base, index } => {
            let base_text = format_expr_depth(base, 14, depth + 1);
            let idx_text = format_expr(index);
            format!("{}[{}]", base_text, idx_text)
        }

        Expr::Call { name, args } => {
            let arg_text: Vec<String> = args.iter().map(|a| format_expr(a)).collect();
            format!("{}({})", name, arg_text.join(", "))
        }

        Expr::Ternary {
            cond,
            then_val,
            else_val,
        } => {
            let c = format_expr_depth(cond, 2, depth + 1);
            let t = format_expr(then_val);
            let e = format_expr(else_val);
            let text = format!("{} ? {} : {}", c, t, e);
            if parent_prec > 2 {
                format!("({})", text)
            } else {
                text
            }
        }

        Expr::Raw(text) => text.clone(),
    }
}

/// Format an integer constant in a C-readable way.
///
/// Small values print as decimal. Large values or those whose hex form
/// is more natural (powers of 2, masks) print as hex.
fn format_constant(value: u64, width: u16) -> String {
    // Mask to the actual width.
    let masked = if width >= 64 {
        value
    } else {
        value & ((1u64 << width) - 1)
    };

    if masked == 0 {
        return "0".to_owned();
    }

    // Small decimal values.
    if masked <= 255 && masked.count_ones() > 1 {
        return format!("{}", masked);
    }

    // Check if it's a recognizable pattern: power of 2, mask, or small.
    if masked <= 9 {
        return format!("{}", masked);
    }

    // Values that look better in hex: large, or clean powers of 2.
    if masked > 0xFFFF || (masked & (masked - 1) == 0 && masked > 255) {
        // Suffix for width clarity.
        if width > 32 {
            return format!("0x{:x}ULL", masked);
        }
        return format!("0x{:x}", masked);
    }

    // Everything else: decimal for readability.
    if width > 32 {
        format!("{}LL", masked)
    } else {
        format!("{}", masked)
    }
}

// ---------------------------------------------------------------------------
// Name substitution — replace Var(id) with actual names
// ---------------------------------------------------------------------------

/// Replace all `Var(id)` in an expression with the given name.
/// Used by the emitter to substitute variable names before formatting.
pub fn substitute_names(expr: &Expr, namer: &dyn Fn(VarId) -> String) -> String {
    sub_names_depth(expr, namer, 0)
}

fn sub_names_depth(expr: &Expr, namer: &dyn Fn(VarId) -> String, depth: u32) -> String {
    if depth > 20 { return "/* deep */".to_string(); }
    match expr {
        Expr::Var(id) => namer(*id),
        Expr::Const(v, w) => format_constant(*v, *w),
        Expr::BinOp { op, lhs, rhs } => {
            let l = sub_names_depth(lhs, namer, depth + 1);
            let r = sub_names_depth(rhs, namer, depth + 1);
            let prec = binop_precedence(*op);
            // Simple parenthesization: wrap children that are binops with
            // lower precedence.
            let l = maybe_paren_child(lhs, prec, &l);
            let r = maybe_paren_child(rhs, prec + 1, &r);
            format!("{} {} {}", l, binop_text(*op), r)
        }
        Expr::UnOp { op, operand } => {
            let inner = sub_names_depth(operand, namer, depth + 1);
            format!("{}{}", unop_text(*op), inner)
        }
        Expr::Load { addr, width } => {
            let type_name = crate::width_to_ptr_type(*width);
            let a = sub_names_depth(addr, namer, depth + 1);
            let a = maybe_paren_child(addr, 13, &a);
            format!("*({} *){}", type_name, a)
        }
        Expr::Cast { ty, expr } => {
            let inner = sub_names_depth(expr, namer, depth + 1);
            let inner = maybe_paren_child(expr, 13, &inner);
            format!("({}){}", crate::format_ctype(ty), inner)
        }
        Expr::Deref(inner) => {
            let text = sub_names_depth(inner, namer, depth + 1);
            format!("*{}", text)
        }
        Expr::AddrOf(inner) => {
            let text = sub_names_depth(inner, namer, depth + 1);
            format!("&{}", text)
        }
        Expr::Field { base, field } => {
            let b = sub_names_depth(base, namer, depth + 1);
            format!("{}.{}", b, field)
        }
        Expr::Arrow { base, field } => {
            let b = sub_names_depth(base, namer, depth + 1);
            format!("{}->{}", b, field)
        }
        Expr::Index { base, index } => {
            let b = sub_names_depth(base, namer, depth + 1);
            let i = sub_names_depth(index, namer, depth + 1);
            format!("{}[{}]", b, i)
        }
        Expr::Call { name, args } => {
            let a: Vec<String> = args.iter().map(|a| sub_names_depth(a, namer, depth + 1)).collect();
            format!("{}({})", name, a.join(", "))
        }
        Expr::Ternary {
            cond,
            then_val,
            else_val,
        } => {
            let c = sub_names_depth(cond, namer, depth + 1);
            let t = sub_names_depth(then_val, namer, depth + 1);
            let e = sub_names_depth(else_val, namer, depth + 1);
            format!("{} ? {} : {}", c, t, e)
        }
        Expr::Raw(text) => text.clone(),
    }
}

/// Wrap a formatted child in parens if its expression's precedence is
/// lower than the required level.
fn maybe_paren_child(expr: &Expr, required_prec: u8, formatted: &str) -> String {
    let child_prec = match expr {
        Expr::BinOp { op, .. } => binop_precedence(*op),
        Expr::Ternary { .. } => 2,
        _ => 15, // atoms and unary — no parens needed
    };
    if child_prec < required_prec {
        format!("({})", formatted)
    } else {
        formatted.to_owned()
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn named_load_preserves_address_precedence() {
        let expr = Expr::Load {
            addr: Box::new(Expr::BinOp {
                op: BinOp::Add,
                lhs: Box::new(Expr::Var(1)),
                rhs: Box::new(Expr::Const(3, 64)),
            }),
            width: 8,
        };
        assert_eq!(
            substitute_names(&expr, &|_| "ptr".into()),
            format_expr(&expr).replace("v1", "ptr"),
        );
    }

    #[test]
    fn constant_formatting() {
        assert_eq!(format_constant(0, 32), "0");
        assert_eq!(format_constant(1, 32), "1");
        assert_eq!(format_constant(42, 32), "42");
        assert_eq!(format_constant(256, 32), "0x100");
        assert_eq!(format_constant(0x10000, 32), "0x10000");
        assert_eq!(format_constant(0x100, 64), "0x100ULL");
    }

    #[test]
    fn binop_precedence_parens() {
        // a + b * c should not parenthesize the multiply
        let expr = Expr::BinOp {
            op: BinOp::Add,
            lhs: Box::new(Expr::Raw("a".to_owned())),
            rhs: Box::new(Expr::BinOp {
                op: BinOp::Mul,
                lhs: Box::new(Expr::Raw("b".to_owned())),
                rhs: Box::new(Expr::Raw("c".to_owned())),
            }),
        };
        assert_eq!(format_expr(&expr), "a + b * c");

        // (a + b) * c should parenthesize the add
        let expr2 = Expr::BinOp {
            op: BinOp::Mul,
            lhs: Box::new(Expr::BinOp {
                op: BinOp::Add,
                lhs: Box::new(Expr::Raw("a".to_owned())),
                rhs: Box::new(Expr::Raw("b".to_owned())),
            }),
            rhs: Box::new(Expr::Raw("c".to_owned())),
        };
        assert_eq!(format_expr(&expr2), "(a + b) * c");
    }

    #[test]
    fn right_associativity_parens() {
        // a - (b - c) must parenthesize.
        let expr = Expr::BinOp {
            op: BinOp::Sub,
            lhs: Box::new(Expr::Raw("a".to_owned())),
            rhs: Box::new(Expr::BinOp {
                op: BinOp::Sub,
                lhs: Box::new(Expr::Raw("b".to_owned())),
                rhs: Box::new(Expr::Raw("c".to_owned())),
            }),
        };
        assert_eq!(format_expr(&expr), "a - (b - c)");
    }
}
