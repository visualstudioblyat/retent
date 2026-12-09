//! Cross-function prototype database.
//!
//! Stores recovered function signatures (param count, types, return type)
//! so callers can use callee information during decompilation.
//! Populated during whole-binary batch decompilation in callee-first order.

use std::collections::HashMap;
use retent_emit::CType;

/// A recovered function prototype.
#[derive(Debug, Clone)]
pub struct Prototype {
    pub name: String,
    pub params: Vec<ParamProto>,
    pub return_type: CType,
    pub is_noreturn: bool,
}

/// A recovered parameter.
#[derive(Debug, Clone)]
pub struct ParamProto {
    pub name: String,
    pub ty: CType,
}

/// Database of recovered prototypes, keyed by function entry address.
#[derive(Debug, Default)]
pub struct PrototypeDb {
    entries: HashMap<u64, Prototype>,
}

impl PrototypeDb {
    pub fn new() -> Self {
        Self { entries: HashMap::new() }
    }

    pub fn insert(&mut self, addr: u64, proto: Prototype) {
        self.entries.insert(addr, proto);
    }

    pub fn get(&self, addr: u64) -> Option<&Prototype> {
        self.entries.get(&addr)
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Extract a prototype from a decompiled function result.
    pub fn extract_from(func: &retent_emit::SsaFunction) -> Prototype {
        Prototype {
            name: func.name.clone(),
            params: func.params.iter().map(|p| ParamProto {
                name: if p.name.is_empty() {
                    format!("arg{}", func.params.iter().position(|x| std::ptr::eq(x, p)).unwrap_or(0))
                } else {
                    p.name.clone()
                },
                ty: p.ty.clone(),
            }).collect(),
            return_type: func.return_type.clone(),
            is_noreturn: false,
        }
    }
}
