//! The DecompiledFunction: final output of the decompile pipeline.
//!
//! This is the bridge between the analysis passes (type recovery,
//! control flow structuring, call analysis) and the C emitter.
//! The decompile pipeline fills this struct; the emitter reads it.
//!
//! We re-use the emit crate's types directly (CType, Expr, BinOp, etc.)
//! to avoid duplication and tedious conversion layers. The emit crate
//! owns the C type representation; we produce instances of it.

use retent_types::VarId;

// Re-export the types that the decompile crate uses from emit.
// The emit crate re-exports everything from its `types` and `expr`
// modules at the top level, so we import from `retent_emit::` directly.
pub use retent_emit::{
    BinOp, CType, CallTarget, Expr, Local, LocalSource, Param, Region, SsaBlock,
    SsaFunction, Statement, StructDef, StructField, Terminator, UnOp,
};

// ---------------------------------------------------------------------------
// DecompiledFunction -- the decompile pipeline's output
// ---------------------------------------------------------------------------

/// A fully decompiled function, ready for C emission.
///
/// This struct is the product of:
/// 1. SSA construction (crate `retent-ssa`)
/// 2. Type recovery (crate `retent-decompile`, `types` module)
/// 3. Control flow structuring (crate `retent-decompile`, `structure` module)
/// 4. Call analysis (crate `retent-decompile`, `calls` module)
///
/// It wraps the emit crate's `SsaFunction` with additional metadata
/// that the analysis passes need but the emitter does not.
#[derive(Debug, Clone)]
pub struct DecompiledFunction {
    /// The function in emitter-ready form.
    pub inner: SsaFunction,
    /// Parameter metadata (calling convention slot, confidence).
    pub param_meta: Vec<ParamMeta>,
    /// Type recovery metadata per local.
    pub local_meta: Vec<LocalMeta>,
}

/// Extra metadata about a parameter, beyond what the emitter needs.
#[derive(Debug, Clone)]
pub struct ParamMeta {
    /// Which calling-convention slot this parameter occupies.
    /// For SysV AMD64: 0=rdi, 1=rsi, 2=rdx, 3=rcx, 4=r8, 5=r9.
    pub slot: u32,
    /// Confidence in the parameter type.
    pub confidence: TypeConfidence,
}

/// Extra metadata about a local variable.
#[derive(Debug, Clone)]
pub struct LocalMeta {
    /// Confidence in the local's inferred type.
    pub confidence: TypeConfidence,
    /// Whether this local was promoted from a phi node.
    pub from_phi: bool,
}

/// How confident we are in an inferred type.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum TypeConfidence {
    /// Default from width -- no evidence.
    Default = 0,
    /// Heuristic (e.g., small constant might be int).
    Heuristic = 1,
    /// From usage pattern (e.g., passed to known function).
    Usage = 2,
    /// From calling convention or ABI.
    Convention = 3,
    /// From debug info or symbol table.
    Observed = 4,
}

impl DecompiledFunction {
    /// Create a new DecompiledFunction wrapping an SsaFunction.
    pub fn new(inner: SsaFunction) -> Self {
        let param_count = inner.params.len();
        let local_count = inner.locals.len();
        Self {
            inner,
            param_meta: vec![
                ParamMeta {
                    slot: 0,
                    confidence: TypeConfidence::Default,
                };
                param_count
            ],
            local_meta: vec![
                LocalMeta {
                    confidence: TypeConfidence::Default,
                    from_phi: false,
                };
                local_count
            ],
        }
    }

    /// Get the underlying SsaFunction for emission.
    pub fn as_ssa_function(&self) -> &SsaFunction {
        &self.inner
    }

    /// Take ownership of the underlying SsaFunction.
    pub fn into_ssa_function(self) -> SsaFunction {
        self.inner
    }
}

// ---------------------------------------------------------------------------
// Builder helpers
// ---------------------------------------------------------------------------

/// Create a parameter with a calling convention slot.
pub fn make_param(name: &str, ty: CType, var_id: Option<VarId>, slot: u32) -> (Param, ParamMeta) {
    let param = Param {
        name: name.to_owned(),
        ty,
        var_id,
    };
    let meta = ParamMeta {
        slot,
        confidence: TypeConfidence::Convention,
    };
    (param, meta)
}

/// Create a local variable from a stack slot.
pub fn make_stack_local(
    id: VarId,
    ty: CType,
    offset: i64,
    width: u16,
    name: Option<String>,
) -> Local {
    Local {
        id,
        name,
        ty,
        source: LocalSource::StackSlot { offset, width },
        initial_value: None,
    }
}

/// Create a local variable from a register.
pub fn make_register_local(id: VarId, ty: CType, root: &str, name: Option<String>) -> Local {
    Local {
        id,
        name,
        ty,
        source: LocalSource::Register {
            root: root.to_owned(),
        },
        initial_value: None,
    }
}

/// Create a synthetic temporary variable.
pub fn make_synthetic_local(id: VarId, ty: CType) -> Local {
    Local {
        id,
        name: None,
        ty,
        source: LocalSource::Synthetic,
        initial_value: None,
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_function() {
        let inner = SsaFunction {
            name: "empty".to_owned(),
            entry: 0x1000,
            return_type: CType::Void,
            params: vec![],
            locals: vec![],
            blocks: vec![SsaBlock {
                id: 0,
                stmts: vec![Statement::Return(None)],
                terminator: Terminator::Return,
            }],
            structs: vec![],
            switch_tables: vec![],
        };
        let func = DecompiledFunction::new(inner);
        assert_eq!(func.inner.name, "empty");
        assert_eq!(func.inner.blocks.len(), 1);
    }

    #[test]
    fn param_with_slot() {
        let (param, meta) = make_param("argc", CType::I32, Some(0), 0);
        assert_eq!(param.name, "argc");
        assert_eq!(meta.slot, 0);
    }

    #[test]
    fn stack_local_creation() {
        let local = make_stack_local(10, CType::I32, -8, 4, Some("count".to_owned()));
        assert_eq!(local.id, 10);
        assert_eq!(local.name, Some("count".to_owned()));
        match local.source {
            LocalSource::StackSlot { offset, width } => {
                assert_eq!(offset, -8);
                assert_eq!(width, 4);
            }
            _ => panic!("expected StackSlot"),
        }
    }
}
