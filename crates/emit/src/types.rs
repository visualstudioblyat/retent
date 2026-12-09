//! Types consumed by the C emitter.
//!
//! These represent a function after SSA construction and type recovery,
//! ready for text emission. They are architecture-neutral and carry no
//! ABI noise — callee-save bookkeeping is stripped before we get here.

use serde::{Deserialize, Serialize};

use retent_types::{Address, BlockId, VarId};

use crate::expr::Expr;

// ---------------------------------------------------------------------------
// C types — what the emitter prints
// ---------------------------------------------------------------------------

/// A C type for emission. Covers the common cases; `Unknown(bits)` is the
/// fallback for widths that haven't been refined by type recovery.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum CType {
    Void,
    Bool,
    Char,
    U8,
    I8,
    U16,
    I16,
    U32,
    I32,
    U64,
    I64,
    F32,
    F64,
    Ptr(Box<CType>),
    PtrToPtr(Box<CType>),
    Array(Box<CType>, usize),
    Struct(String),
    /// A width in bits that type recovery hasn't resolved yet.
    /// Printed as `uintN_t`.
    Unknown(u16),
}

impl CType {
    /// Create a CType from a bit width, defaulting to unsigned.
    pub fn from_width(bits: u16) -> Self {
        match bits {
            1 => CType::Bool,
            8 => CType::U8,
            16 => CType::U16,
            32 => CType::U32,
            64 => CType::U64,
            other => CType::Unknown(other),
        }
    }

    /// Create a signed CType from a bit width.
    pub fn signed_from_width(bits: u16) -> Self {
        match bits {
            8 => CType::I8,
            16 => CType::I16,
            32 => CType::I32,
            64 => CType::I64,
            other => CType::Unknown(other),
        }
    }

    /// Whether this type is a pointer (single or double indirection).
    pub fn is_pointer(&self) -> bool {
        matches!(self, CType::Ptr(_) | CType::PtrToPtr(_))
    }

    /// The width in bits, if known.
    pub fn width_bits(&self) -> Option<u16> {
        match self {
            CType::Void => None,
            CType::Bool => Some(1),
            CType::Char | CType::U8 | CType::I8 => Some(8),
            CType::U16 | CType::I16 => Some(16),
            CType::U32 | CType::I32 | CType::F32 => Some(32),
            CType::U64 | CType::I64 | CType::F64 => Some(64),
            CType::Ptr(_) | CType::PtrToPtr(_) => Some(64), // assume 64-bit
            CType::Array(_, _) => None,
            CType::Struct(_) => None,
            CType::Unknown(bits) => Some(*bits),
        }
    }
}

// ---------------------------------------------------------------------------
// Function-level structures
// ---------------------------------------------------------------------------

/// Info about a switch table for the emitter.
#[derive(Debug, Clone)]
pub struct SwitchTable {
    /// Block ID of the dispatch block (the one with the indirect branch).
    pub dispatch_block: BlockId,
    /// Target block IDs in table order (index = case value).
    pub targets: Vec<BlockId>,
}

/// A decompiled function ready for C emission.
///
/// This is the emitter's input contract. The decompilation pipeline
/// fills this after SSA construction, type recovery, and ABI cleanup.
/// By the time we see it, callee-save bookkeeping is gone.
#[derive(Debug, Clone)]
pub struct SsaFunction {
    /// Function name (from symbols, or `sub_ADDR`).
    pub name: String,
    /// Entry address in the original binary.
    pub entry: Address,
    /// Return type.
    pub return_type: CType,
    /// Parameters — in calling convention order, with clean names.
    pub params: Vec<Param>,
    /// Local variables (stack slots + register-allocated locals).
    pub locals: Vec<Local>,
    /// Basic blocks in CFG order.
    pub blocks: Vec<SsaBlock>,
    /// Struct definitions referenced by this function.
    pub structs: Vec<StructDef>,
    /// Recovered switch/jump tables for switch/case emission.
    pub switch_tables: Vec<SwitchTable>,
}

/// A function parameter.
#[derive(Debug, Clone)]
pub struct Param {
    /// Recovered name, or empty string for auto-naming (`arg0`, `arg1`).
    pub name: String,
    /// C type.
    pub ty: CType,
    /// The SSA variable ID this parameter maps to, if known.
    pub var_id: Option<VarId>,
}

/// A local variable.
#[derive(Debug, Clone)]
pub struct Local {
    /// Variable ID in the SSA graph.
    pub id: VarId,
    /// Recovered name, if any. `None` triggers auto-naming.
    pub name: Option<String>,
    /// C type.
    pub ty: CType,
    /// Where this variable came from (for naming).
    pub source: LocalSource,
    /// Initial value, if one was statically determined.
    pub initial_value: Option<Expr>,
}

/// Where a local variable originated — drives auto-naming.
#[derive(Debug, Clone)]
pub enum LocalSource {
    /// Promoted from a stack slot at a known frame-pointer offset.
    StackSlot { offset: i64, width: u16 },
    /// Allocated in a register (SSA name from the register root).
    Register { root: String },
    /// Compiler-generated temporary (e.g., from expression splitting).
    Synthetic,
}

// ---------------------------------------------------------------------------
// Block-level structures
// ---------------------------------------------------------------------------

/// A basic block after SSA construction.
#[derive(Debug, Clone)]
pub struct SsaBlock {
    /// Block ID (index into `SsaFunction::blocks`).
    pub id: BlockId,
    /// Statements in this block (phi nodes are resolved into assignments
    /// or eliminated before we get here).
    pub stmts: Vec<Statement>,
    /// How control leaves this block.
    pub terminator: Terminator,
}

/// A high-level statement — no machine-level noise.
#[derive(Debug, Clone, PartialEq)]
pub enum Statement {
    /// `dst = expr;`
    Assign { dst: VarId, expr: Expr },
    /// `*(type *)addr = value;`
    Store { addr: Expr, value: Expr, width: u16 },
    /// A function call, optionally storing the result.
    Call {
        result: Option<VarId>,
        target: CallTarget,
        args: Vec<Expr>,
    },
    /// `return;` or `return expr;`
    Return(Option<Expr>),
    /// A comment in the output (for debugging or annotation).
    Comment(String),
    /// No-op — skipped during emission.
    Nop,
}

/// How control leaves a basic block.
#[derive(Debug, Clone, PartialEq)]
pub enum Terminator {
    /// Unconditional branch to another block.
    Branch(BlockId),
    /// Conditional branch.
    CondBranch {
        condition: Expr,
        true_block: BlockId,
        false_block: BlockId,
    },
    /// Return from the function (the return statement itself is in `stmts`).
    Return,
    /// Unreachable / no return.
    Unreachable,
}

/// Target of a function call.
#[derive(Debug, Clone, PartialEq)]
pub enum CallTarget {
    /// Call to a named function.
    Direct(String),
    /// Indirect call through a computed pointer.
    Indirect(Expr),
    /// Call to an address without a known symbol.
    Address(Address),
}

// ---------------------------------------------------------------------------
// Struct definitions
// ---------------------------------------------------------------------------

/// A recovered struct definition.
#[derive(Debug, Clone)]
pub struct StructDef {
    pub name: String,
    pub fields: Vec<StructField>,
}

/// A field in a recovered struct.
#[derive(Debug, Clone)]
pub struct StructField {
    pub name: String,
    pub ty: CType,
    /// Byte offset within the struct.
    pub offset: usize,
}
