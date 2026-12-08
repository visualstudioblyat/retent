//! Type recovery via worklist propagation.
//!
//! For each SSA value, infer its C type from:
//! - How it's used (passed to fprintf -> FILE*, compared to 0 -> could be pointer)
//! - Known library function signatures (malloc returns void*, strlen takes char*)
//! - Constant values (small integers, string pointers)
//! - Width (8-bit = char/uint8_t, 32-bit = int/uint32_t, 64-bit = pointer or uint64_t)
//!
//! Algorithm: same as SCCP (Sparse Conditional Constant Propagation).
//! Build a worklist: when a value's type changes, re-evaluate its uses.
//! Types form a lattice: Unknown -> concrete type. We only move DOWN
//! the lattice (refine), never up. Termination is guaranteed because
//! the lattice is finite and we only move in one direction.

use std::collections::{HashMap, HashSet, VecDeque};

use retent_ir::{Effect, FunctionIr, Opcode};
use retent_types::{Address, ValueId};

use crate::function::{CType, TypeConfidence};

// ---------------------------------------------------------------------------
// Type lattice
// ---------------------------------------------------------------------------

/// A type assignment for a single SSA value.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TypeInfo {
    /// The inferred type. `CType::Unknown(bits)` is the top of the lattice.
    pub ty: CType,
    /// Confidence: how sure we are about this type.
    pub confidence: TypeConfidence,
    /// Whether this value has been refined at least once.
    pub refined: bool,
}

impl TypeInfo {
    /// Create a default type from a bit width.
    pub fn from_width(bits: u16) -> Self {
        Self {
            ty: CType::Unknown(bits),
            confidence: TypeConfidence::Default,
            refined: false,
        }
    }

    /// Try to refine this type. Returns true if the type changed.
    /// A refinement only succeeds if the new confidence is >= current
    /// and the type is different.
    pub fn refine(&mut self, new_ty: CType, confidence: TypeConfidence) -> bool {
        if confidence < self.confidence {
            return false;
        }
        if self.ty == new_ty {
            return false;
        }
        // Don't go from a concrete type to Unknown.
        if matches!(new_ty, CType::Unknown(_)) && !matches!(self.ty, CType::Unknown(_)) {
            return false;
        }
        self.ty = new_ty;
        self.confidence = confidence;
        self.refined = true;
        true
    }
}

// ---------------------------------------------------------------------------
// Known library function signatures
// ---------------------------------------------------------------------------

/// A known function signature for type propagation.
#[derive(Debug, Clone)]
pub struct KnownSignature {
    pub name: &'static str,
    pub params: Vec<CType>,
    pub ret: CType,
}

/// Get the database of known library function signatures.
pub fn known_signatures() -> Vec<KnownSignature> {
    vec![
        // Memory allocation
        KnownSignature {
            name: "malloc",
            params: vec![CType::U64],
            ret: CType::Ptr(Box::new(CType::Void)),
        },
        KnownSignature {
            name: "calloc",
            params: vec![CType::U64, CType::U64],
            ret: CType::Ptr(Box::new(CType::Void)),
        },
        KnownSignature {
            name: "realloc",
            params: vec![CType::Ptr(Box::new(CType::Void)), CType::U64],
            ret: CType::Ptr(Box::new(CType::Void)),
        },
        KnownSignature {
            name: "free",
            params: vec![CType::Ptr(Box::new(CType::Void))],
            ret: CType::Void,
        },
        // String functions
        KnownSignature {
            name: "strlen",
            params: vec![CType::Ptr(Box::new(CType::Char))],
            ret: CType::U64,
        },
        KnownSignature {
            name: "strcpy",
            params: vec![CType::Ptr(Box::new(CType::Char)), CType::Ptr(Box::new(CType::Char))],
            ret: CType::Ptr(Box::new(CType::Char)),
        },
        KnownSignature {
            name: "strncpy",
            params: vec![CType::Ptr(Box::new(CType::Char)), CType::Ptr(Box::new(CType::Char)), CType::U64],
            ret: CType::Ptr(Box::new(CType::Char)),
        },
        KnownSignature {
            name: "strcmp",
            params: vec![CType::Ptr(Box::new(CType::Char)), CType::Ptr(Box::new(CType::Char))],
            ret: CType::I32,
        },
        KnownSignature {
            name: "strncmp",
            params: vec![CType::Ptr(Box::new(CType::Char)), CType::Ptr(Box::new(CType::Char)), CType::U64],
            ret: CType::I32,
        },
        KnownSignature {
            name: "strcat",
            params: vec![CType::Ptr(Box::new(CType::Char)), CType::Ptr(Box::new(CType::Char))],
            ret: CType::Ptr(Box::new(CType::Char)),
        },
        KnownSignature {
            name: "strchr",
            params: vec![CType::Ptr(Box::new(CType::Char)), CType::I32],
            ret: CType::Ptr(Box::new(CType::Char)),
        },
        KnownSignature {
            name: "strstr",
            params: vec![CType::Ptr(Box::new(CType::Char)), CType::Ptr(Box::new(CType::Char))],
            ret: CType::Ptr(Box::new(CType::Char)),
        },
        // Memory functions
        KnownSignature {
            name: "memcpy",
            params: vec![CType::Ptr(Box::new(CType::Void)), CType::Ptr(Box::new(CType::Void)), CType::U64],
            ret: CType::Ptr(Box::new(CType::Void)),
        },
        KnownSignature {
            name: "memset",
            params: vec![CType::Ptr(Box::new(CType::Void)), CType::I32, CType::U64],
            ret: CType::Ptr(Box::new(CType::Void)),
        },
        KnownSignature {
            name: "memcmp",
            params: vec![CType::Ptr(Box::new(CType::Void)), CType::Ptr(Box::new(CType::Void)), CType::U64],
            ret: CType::I32,
        },
        KnownSignature {
            name: "memmove",
            params: vec![CType::Ptr(Box::new(CType::Void)), CType::Ptr(Box::new(CType::Void)), CType::U64],
            ret: CType::Ptr(Box::new(CType::Void)),
        },
        // I/O functions
        KnownSignature {
            name: "printf",
            params: vec![CType::Ptr(Box::new(CType::Char))],
            ret: CType::I32,
        },
        KnownSignature {
            name: "fprintf",
            params: vec![CType::Ptr(Box::new(CType::Void)), CType::Ptr(Box::new(CType::Char))],
            ret: CType::I32,
        },
        KnownSignature {
            name: "sprintf",
            params: vec![CType::Ptr(Box::new(CType::Char)), CType::Ptr(Box::new(CType::Char))],
            ret: CType::I32,
        },
        KnownSignature {
            name: "snprintf",
            params: vec![CType::Ptr(Box::new(CType::Char)), CType::U64, CType::Ptr(Box::new(CType::Char))],
            ret: CType::I32,
        },
        KnownSignature {
            name: "puts",
            params: vec![CType::Ptr(Box::new(CType::Char))],
            ret: CType::I32,
        },
        KnownSignature {
            name: "fputs",
            params: vec![CType::Ptr(Box::new(CType::Char)), CType::Ptr(Box::new(CType::Void))],
            ret: CType::I32,
        },
        KnownSignature {
            name: "fopen",
            params: vec![CType::Ptr(Box::new(CType::Char)), CType::Ptr(Box::new(CType::Char))],
            ret: CType::Ptr(Box::new(CType::Void)),
        },
        KnownSignature {
            name: "fclose",
            params: vec![CType::Ptr(Box::new(CType::Void))],
            ret: CType::I32,
        },
        KnownSignature {
            name: "fread",
            params: vec![CType::Ptr(Box::new(CType::Void)), CType::U64, CType::U64, CType::Ptr(Box::new(CType::Void))],
            ret: CType::U64,
        },
        KnownSignature {
            name: "fwrite",
            params: vec![CType::Ptr(Box::new(CType::Void)), CType::U64, CType::U64, CType::Ptr(Box::new(CType::Void))],
            ret: CType::U64,
        },
        // Process / OS
        KnownSignature {
            name: "exit",
            params: vec![CType::I32],
            ret: CType::Void,
        },
        KnownSignature {
            name: "abort",
            params: vec![],
            ret: CType::Void,
        },
        KnownSignature {
            name: "atoi",
            params: vec![CType::Ptr(Box::new(CType::Char))],
            ret: CType::I32,
        },
        KnownSignature {
            name: "atol",
            params: vec![CType::Ptr(Box::new(CType::Char))],
            ret: CType::I64,
        },
        KnownSignature {
            name: "getenv",
            params: vec![CType::Ptr(Box::new(CType::Char))],
            ret: CType::Ptr(Box::new(CType::Char)),
        },
        // Error / assertion
        KnownSignature { name: "__assert_fail", params: vec![CType::Ptr(Box::new(CType::Char)), CType::Ptr(Box::new(CType::Char)), CType::U32, CType::Ptr(Box::new(CType::Char))], ret: CType::Void },
        KnownSignature { name: "error", params: vec![CType::I32, CType::I32, CType::Ptr(Box::new(CType::Char))], ret: CType::Void },
        KnownSignature { name: "perror", params: vec![CType::Ptr(Box::new(CType::Char))], ret: CType::Void },
        KnownSignature { name: "strerror", params: vec![CType::I32], ret: CType::Ptr(Box::new(CType::Char)) },
        KnownSignature { name: "strerror_r", params: vec![CType::I32, CType::Ptr(Box::new(CType::Char)), CType::U64], ret: CType::Ptr(Box::new(CType::Char)) },
        // I/O
        KnownSignature { name: "open", params: vec![CType::Ptr(Box::new(CType::Char)), CType::I32], ret: CType::I32 },
        KnownSignature { name: "close", params: vec![CType::I32], ret: CType::I32 },
        KnownSignature { name: "read", params: vec![CType::I32, CType::Ptr(Box::new(CType::Void)), CType::U64], ret: CType::I64 },
        KnownSignature { name: "write", params: vec![CType::I32, CType::Ptr(Box::new(CType::Void)), CType::U64], ret: CType::I64 },
        // Locale / i18n
        KnownSignature { name: "setlocale", params: vec![CType::I32, CType::Ptr(Box::new(CType::Char))], ret: CType::Ptr(Box::new(CType::Char)) },
        KnownSignature { name: "bindtextdomain", params: vec![CType::Ptr(Box::new(CType::Char)), CType::Ptr(Box::new(CType::Char))], ret: CType::Ptr(Box::new(CType::Char)) },
        KnownSignature { name: "textdomain", params: vec![CType::Ptr(Box::new(CType::Char))], ret: CType::Ptr(Box::new(CType::Char)) },
        KnownSignature { name: "dcgettext", params: vec![CType::Ptr(Box::new(CType::Char)), CType::Ptr(Box::new(CType::Char)), CType::I32], ret: CType::Ptr(Box::new(CType::Char)) },
        KnownSignature { name: "gettext", params: vec![CType::Ptr(Box::new(CType::Char))], ret: CType::Ptr(Box::new(CType::Char)) },
        // Network
        KnownSignature { name: "getnameinfo", params: vec![CType::Ptr(Box::new(CType::Void)), CType::U32, CType::Ptr(Box::new(CType::Char)), CType::U32, CType::Ptr(Box::new(CType::Char)), CType::U32, CType::I32], ret: CType::I32 },
        KnownSignature { name: "getopt_long", params: vec![CType::I32, CType::Ptr(Box::new(CType::Ptr(Box::new(CType::Char)))), CType::Ptr(Box::new(CType::Char)), CType::Ptr(Box::new(CType::Void)), CType::Ptr(Box::new(CType::I32))], ret: CType::I32 },
        // Checked variants
        KnownSignature { name: "__fprintf_chk", params: vec![CType::Ptr(Box::new(CType::Void)), CType::I32, CType::Ptr(Box::new(CType::Char))], ret: CType::I32 },
        KnownSignature { name: "__printf_chk", params: vec![CType::I32, CType::Ptr(Box::new(CType::Char))], ret: CType::I32 },
        KnownSignature { name: "__snprintf_chk", params: vec![CType::Ptr(Box::new(CType::Char)), CType::U64, CType::I32, CType::U64, CType::Ptr(Box::new(CType::Char))], ret: CType::I32 },
        KnownSignature { name: "__vfprintf_chk", params: vec![CType::Ptr(Box::new(CType::Void)), CType::I32, CType::Ptr(Box::new(CType::Char)), CType::Ptr(Box::new(CType::Void))], ret: CType::I32 },
        // Process
        KnownSignature { name: "_exit", params: vec![CType::I32], ret: CType::Void },
        KnownSignature { name: "__stack_chk_fail", params: vec![], ret: CType::Void },
        // String comparison / search
        KnownSignature { name: "strrchr", params: vec![CType::Ptr(Box::new(CType::Char)), CType::I32], ret: CType::Ptr(Box::new(CType::Char)) },
        KnownSignature { name: "strtol", params: vec![CType::Ptr(Box::new(CType::Char)), CType::Ptr(Box::new(CType::Ptr(Box::new(CType::Char)))), CType::I32], ret: CType::I64 },
        KnownSignature { name: "fnmatch", params: vec![CType::Ptr(Box::new(CType::Char)), CType::Ptr(Box::new(CType::Char)), CType::I32], ret: CType::I32 },
        KnownSignature { name: "wcwidth", params: vec![CType::I32], ret: CType::I32 },
        KnownSignature { name: "__ctype_get_mb_cur_max", params: vec![], ret: CType::U64 },
    ]
}

/// Look up a known function signature by name.
fn lookup_signature(name: &str) -> Option<KnownSignature> {
    known_signatures().into_iter().find(|s| s.name == name)
}

// ---------------------------------------------------------------------------
// Use-def graph for worklist propagation
// ---------------------------------------------------------------------------

/// A use of a value: which effect uses it and in which operand position.
#[derive(Debug, Clone)]
struct ValueUse {
    /// The effect that uses this value (identified by its result ValueId).
    effect_id: ValueId,
    /// Which operand position (0 or 1).
    operand_pos: u8,
}

/// The use-def graph: for each value, the list of effects that use it.
struct UseDefGraph {
    /// Map from ValueId to its uses.
    uses: HashMap<ValueId, Vec<ValueUse>>,
    /// Map from ValueId to the effect that defines it.
    defs: HashMap<ValueId, Effect>,
}

impl UseDefGraph {
    fn build(ir: &FunctionIr) -> Self {
        let mut uses: HashMap<ValueId, Vec<ValueUse>> = HashMap::new();
        let mut defs: HashMap<ValueId, Effect> = HashMap::new();

        for block in &ir.blocks {
            for eff in &block.effects {
                defs.insert(eff.result, *eff);

                // Record uses of each operand.
                for (pos, &operand) in eff.operands.iter().enumerate() {
                    // ValueId 0 can be a valid operand (e.g., for Arg effects),
                    // but for most effects, 0 in the second slot means "unused".
                    // We record all uses and let the propagation logic filter.
                    uses.entry(operand).or_default().push(ValueUse {
                        effect_id: eff.result,
                        operand_pos: pos as u8,
                    });
                }
            }
        }

        Self { uses, defs }
    }
}

// ---------------------------------------------------------------------------
// Type recovery context
// ---------------------------------------------------------------------------

/// Context for type recovery.
pub struct TypeRecovery {
    /// Type assignment for each SSA value.
    types: HashMap<ValueId, TypeInfo>,
    /// The use-def graph.
    graph: UseDefGraph,
    /// Worklist of values whose types changed and whose uses need re-evaluation.
    worklist: VecDeque<ValueId>,
    /// Values already in the worklist (avoid duplicates).
    in_worklist: HashSet<ValueId>,
    /// Known function call sites: (call effect id, function name).
    call_sites: Vec<(ValueId, String)>,
    /// Maximum iterations to prevent infinite loops.
    max_iterations: usize,
}

/// Configuration for type recovery.
#[derive(Debug, Clone)]
pub struct TypeRecoveryConfig {
    /// Maximum worklist iterations (default: 100000).
    pub max_iterations: usize,
    /// Whether to infer signedness from comparison operations.
    pub infer_signedness: bool,
    /// Whether to use known library signatures.
    pub use_known_signatures: bool,
    /// External type hints (e.g., from debug info or user annotations).
    pub hints: Vec<TypeHint>,
}

impl Default for TypeRecoveryConfig {
    fn default() -> Self {
        Self {
            max_iterations: 100_000,
            infer_signedness: true,
            use_known_signatures: true,
            hints: Vec::new(),
        }
    }
}

/// An external type hint for a specific value.
#[derive(Debug, Clone)]
pub struct TypeHint {
    pub value_id: ValueId,
    pub ty: CType,
    pub confidence: TypeConfidence,
}

/// Result of type recovery: a type assignment for every SSA value.
#[derive(Debug)]
pub struct TypeRecoveryResult {
    /// Type for each SSA value.
    pub types: HashMap<ValueId, TypeInfo>,
    /// Number of worklist iterations performed.
    pub iterations: usize,
    /// Whether the worklist converged (vs. hitting the iteration limit).
    pub converged: bool,
}

// ---------------------------------------------------------------------------
// Type recovery algorithm
// ---------------------------------------------------------------------------

impl TypeRecovery {
    /// Create a new type recovery context from IR.
    pub fn new(ir: &FunctionIr, config: &TypeRecoveryConfig) -> Self {
        let graph = UseDefGraph::build(ir);
        let mut types = HashMap::new();
        let mut call_sites = Vec::new();

        // Initialize all values with their width-based default type.
        for block in &ir.blocks {
            for eff in &block.effects {
                let info = match eff.opcode {
                    Opcode::Const => infer_constant_type(eff),
                    Opcode::CmpEq | Opcode::CmpNe | Opcode::CmpLtU
                    | Opcode::CmpLtS | Opcode::CmpLeU | Opcode::CmpLeS => {
                        TypeInfo {
                            ty: CType::Bool,
                            confidence: TypeConfidence::Convention,
                            refined: true,
                        }
                    }
                    Opcode::Call => {
                        call_sites.push((eff.result, String::new()));
                        TypeInfo::from_width(eff.width)
                    }
                    _ => TypeInfo::from_width(eff.width),
                };
                types.insert(eff.result, info);
            }
        }

        Self {
            types,
            graph,
            worklist: VecDeque::new(),
            in_worklist: HashSet::new(),
            call_sites,
            max_iterations: config.max_iterations,
        }
    }

    /// Run type recovery to a fixed point.
    pub fn solve(
        &mut self,
        ir: &FunctionIr,
        config: &TypeRecoveryConfig,
        symbol_lookup: &dyn Fn(Address) -> Option<String>,
    ) -> TypeRecoveryResult {
        // Phase 1: Apply external hints.
        for hint in &config.hints {
            if let Some(info) = self.types.get_mut(&hint.value_id) {
                if info.refine(hint.ty.clone(), hint.confidence) {
                    self.enqueue(hint.value_id);
                }
            }
        }

        // Phase 2: Resolve call targets and apply known signatures.
        if config.use_known_signatures {
            self.resolve_call_signatures(ir, symbol_lookup);
        }

        // Phase 3: Initial pass -- seed the worklist from width and usage.
        self.initial_pass(ir, config);

        // Phase 4: Worklist propagation.
        let mut iterations = 0;
        while let Some(value_id) = self.worklist.pop_front() {
            self.in_worklist.remove(&value_id);
            iterations += 1;
            if iterations > self.max_iterations {
                return TypeRecoveryResult {
                    types: self.types.clone(),
                    iterations,
                    converged: false,
                };
            }
            self.propagate_from(value_id, config);
        }

        TypeRecoveryResult {
            types: self.types.clone(),
            iterations,
            converged: true,
        }
    }

    /// Enqueue a value for re-evaluation.
    fn enqueue(&mut self, value_id: ValueId) {
        if self.in_worklist.insert(value_id) {
            self.worklist.push_back(value_id);
        }
    }

    /// Enqueue all uses of a value.
    fn enqueue_uses(&mut self, value_id: ValueId) {
        let use_ids: Vec<ValueId> = self
            .graph
            .uses
            .get(&value_id)
            .map(|uses| uses.iter().map(|u| u.effect_id).collect())
            .unwrap_or_default();
        for id in use_ids {
            self.enqueue(id);
        }
    }

    // -- Phase 2: Resolve call signatures ----------------------------------

    fn resolve_call_signatures(
        &mut self,
        _ir: &FunctionIr,
        symbol_lookup: &dyn Fn(Address) -> Option<String>,
    ) {
        // Resolve each call site's target.
        let sites: Vec<(ValueId, String)> = self.call_sites.clone();
        for (call_id, _) in &sites {
            let eff = match self.graph.defs.get(call_id) {
                Some(e) => *e,
                None => continue,
            };
            let target_value = eff.operands[0];
            let name = if let Some(def) = self.graph.defs.get(&target_value) {
                if def.opcode == Opcode::Const {
                    let addr = extract_const_u64(def);
                    symbol_lookup(addr)
                } else {
                    None
                }
            } else {
                None
            };

            if let Some(ref name) = name {
                // Update the call site name.
                for site in &mut self.call_sites {
                    if site.0 == *call_id {
                        site.1.clone_from(name);
                    }
                }
                // If we know this function's signature, refine the return type.
                if let Some(sig) = lookup_signature(name) {
                    if let Some(info) = self.types.get_mut(call_id) {
                        if info.refine(sig.ret.clone(), TypeConfidence::Convention) {
                            self.enqueue(*call_id);
                        }
                    }
                }
            }
        }
    }

    // -- Phase 3: Initial seeding ------------------------------------------

    fn initial_pass(&mut self, ir: &FunctionIr, config: &TypeRecoveryConfig) {
        for block in &ir.blocks {
            for eff in &block.effects {
                match eff.opcode {
                    Opcode::Add | Opcode::Sub => {
                        self.try_pointer_arithmetic(eff);
                    }
                    Opcode::CmpLtS | Opcode::CmpLeS if config.infer_signedness => {
                        self.try_refine_signed(eff.operands[0]);
                        self.try_refine_signed(eff.operands[1]);
                    }
                    Opcode::DivS | Opcode::RemS if config.infer_signedness => {
                        self.try_refine_signed(eff.operands[0]);
                        self.try_refine_signed(eff.operands[1]);
                        self.try_refine_signed(eff.result);
                    }
                    Opcode::SignExtend if config.infer_signedness => {
                        self.try_refine_signed(eff.operands[0]);
                        self.try_refine_signed(eff.result);
                    }
                    Opcode::ZeroExtend => {
                        self.try_refine_unsigned(eff.operands[0]);
                    }
                    Opcode::Load => {
                        self.try_refine_to_pointer(eff.operands[0], eff.width);
                    }
                    Opcode::Store => {
                        self.try_refine_to_pointer(eff.operands[0], eff.width);
                    }
                    _ => {}
                }
            }
        }
    }

    // -- Phase 4: Worklist propagation -------------------------------------

    fn propagate_from(&mut self, value_id: ValueId, _config: &TypeRecoveryConfig) {
        let ty = match self.types.get(&value_id) {
            Some(info) => info.ty.clone(),
            None => return,
        };

        // Forward propagation: propagate to uses.
        let uses: Vec<ValueUse> = self
            .graph
            .uses
            .get(&value_id)
            .cloned()
            .unwrap_or_default();
        for u in &uses {
            self.propagate_to_use(value_id, &ty, u);
        }

        // Backward propagation: propagate to defining effect's operands.
        if let Some(eff) = self.graph.defs.get(&value_id).copied() {
            self.propagate_to_def(value_id, &ty, &eff);
        }
    }

    /// Forward: propagate a value's type to an effect that uses it.
    fn propagate_to_use(&mut self, _value_id: ValueId, ty: &CType, usage: &ValueUse) {
        let eff = match self.graph.defs.get(&usage.effect_id).copied() {
            Some(e) => e,
            None => return,
        };

        match eff.opcode {
            Opcode::Add | Opcode::Sub => {
                // Pointer + int = pointer.
                if ty.is_pointer() {
                    let other_operand = if usage.operand_pos == 0 {
                        eff.operands[1]
                    } else {
                        eff.operands[0]
                    };
                    let other_is_non_ptr = self
                        .types
                        .get(&other_operand)
                        .is_some_and(|i| !i.ty.is_pointer());
                    if other_is_non_ptr {
                        if self.refine_value(eff.result, ty.clone(), TypeConfidence::Usage) {
                            self.enqueue_uses(eff.result);
                        }
                    }
                }
            }
            Opcode::Phi => {
                // Phi: propagate concrete types to the result.
                if !matches!(ty, CType::Unknown(_)) {
                    if self.refine_value(eff.result, ty.clone(), TypeConfidence::Usage) {
                        self.enqueue_uses(eff.result);
                    }
                }
            }
            Opcode::Store if usage.operand_pos == 1 => {
                // Value stored: propagate value type to address as Ptr(ty).
                if !matches!(ty, CType::Unknown(_)) {
                    let ptr_ty = CType::Ptr(Box::new(ty.clone()));
                    if self.refine_value(eff.operands[0], ptr_ty, TypeConfidence::Usage) {
                        self.enqueue_uses(eff.operands[0]);
                    }
                }
            }
            Opcode::Load if usage.operand_pos == 0 => {
                // If address is Ptr(T), loaded value is T.
                if let CType::Ptr(inner) = ty {
                    if self.refine_value(eff.result, *inner.clone(), TypeConfidence::Usage) {
                        self.enqueue_uses(eff.result);
                    }
                }
            }
            _ => {}
        }
    }

    /// Backward: propagate a value's type to its defining effect's operands.
    fn propagate_to_def(&mut self, _value_id: ValueId, ty: &CType, eff: &Effect) {
        match eff.opcode {
            Opcode::Phi => {
                // Phi: propagate result type to all operands.
                if !matches!(ty, CType::Unknown(_)) {
                    for &operand in &eff.operands {
                        if self.refine_value(operand, ty.clone(), TypeConfidence::Usage) {
                            self.enqueue_uses(operand);
                            self.enqueue(operand);
                        }
                    }
                }
            }
            Opcode::Load => {
                // If loaded type is T, address is Ptr(T).
                if !matches!(ty, CType::Unknown(_)) {
                    let ptr_ty = CType::Ptr(Box::new(ty.clone()));
                    if self.refine_value(eff.operands[0], ptr_ty, TypeConfidence::Usage) {
                        self.enqueue_uses(eff.operands[0]);
                        self.enqueue(eff.operands[0]);
                    }
                }
            }
            Opcode::Extend | Opcode::SignExtend | Opcode::ZeroExtend => {
                if is_signed(ty) {
                    self.try_refine_signed(eff.operands[0]);
                }
            }
            _ => {}
        }
    }

    // -- Helpers -----------------------------------------------------------

    fn refine_value(&mut self, value_id: ValueId, ty: CType, confidence: TypeConfidence) -> bool {
        if let Some(info) = self.types.get_mut(&value_id) {
            info.refine(ty, confidence)
        } else {
            false
        }
    }

    fn try_pointer_arithmetic(&mut self, eff: &Effect) {
        let op0_ptr = self
            .types
            .get(&eff.operands[0])
            .is_some_and(|i| i.ty.is_pointer());
        let op1_ptr = self
            .types
            .get(&eff.operands[1])
            .is_some_and(|i| i.ty.is_pointer());

        if op0_ptr && !op1_ptr {
            let ty = self.types[&eff.operands[0]].ty.clone();
            if self.refine_value(eff.result, ty, TypeConfidence::Usage) {
                self.enqueue(eff.result);
            }
        } else if !op0_ptr && op1_ptr {
            let ty = self.types[&eff.operands[1]].ty.clone();
            if self.refine_value(eff.result, ty, TypeConfidence::Usage) {
                self.enqueue(eff.result);
            }
        }
    }

    fn try_refine_signed(&mut self, value_id: ValueId) {
        if let Some(info) = self.types.get(&value_id).cloned() {
            if let Some(w) = info.ty.width_bits() {
                let signed_ty = CType::signed_from_width(w);
                if self.refine_value(value_id, signed_ty, TypeConfidence::Heuristic) {
                    self.enqueue(value_id);
                }
            }
        }
    }

    fn try_refine_unsigned(&mut self, value_id: ValueId) {
        if let Some(info) = self.types.get(&value_id).cloned() {
            if matches!(info.ty, CType::Unknown(_)) {
                if let Some(w) = info.ty.width_bits() {
                    let unsigned_ty = CType::from_width(w);
                    if self.refine_value(value_id, unsigned_ty, TypeConfidence::Heuristic) {
                        self.enqueue(value_id);
                    }
                }
            }
        }
    }

    fn try_refine_to_pointer(&mut self, value_id: ValueId, pointed_width: u16) {
        let pointed_ty = CType::from_width(pointed_width);
        let ptr_ty = CType::Ptr(Box::new(pointed_ty));
        if self.refine_value(value_id, ptr_ty, TypeConfidence::Usage) {
            self.enqueue(value_id);
        }
    }

    /// Get the inferred type for a value.
    pub fn get_type(&self, value_id: ValueId) -> Option<&TypeInfo> {
        self.types.get(&value_id)
    }

    /// Get the call sites discovered during analysis.
    pub fn call_sites(&self) -> &[(ValueId, String)] {
        &self.call_sites
    }
}

// ---------------------------------------------------------------------------
// Helper functions
// ---------------------------------------------------------------------------

/// Infer a type from a constant value and width.
fn infer_constant_type(eff: &Effect) -> TypeInfo {
    let value = extract_const_u64(eff);
    let width = eff.width;

    // Zero is ambiguous.
    if value == 0 {
        return TypeInfo::from_width(width);
    }

    // Small positive integers (0-127) in 8-bit: likely char.
    if width == 8 && value <= 127 {
        return TypeInfo {
            ty: CType::Char,
            confidence: TypeConfidence::Heuristic,
            refined: true,
        };
    }

    // Typical pointer range on x86-64 (above 0x10000, 64-bit).
    if width == 64 && value > 0x10000 {
        return TypeInfo {
            ty: CType::Ptr(Box::new(CType::Void)),
            confidence: TypeConfidence::Heuristic,
            refined: true,
        };
    }

    // Negative-looking values (high bit set) -> signed.
    let is_negative = match width {
        8 => value & 0x80 != 0,
        16 => value & 0x8000 != 0,
        32 => value & 0x8000_0000 != 0,
        64 => value & 0x8000_0000_0000_0000 != 0,
        _ => false,
    };
    if is_negative {
        return TypeInfo {
            ty: CType::signed_from_width(width),
            confidence: TypeConfidence::Heuristic,
            refined: true,
        };
    }

    // Default: unsigned from width.
    TypeInfo {
        ty: CType::from_width(width),
        confidence: TypeConfidence::Default,
        refined: false,
    }
}

/// Extract a u64 value from a Const effect.
fn extract_const_u64(eff: &Effect) -> u64 {
    let low = eff.operands[0] as u64;
    let high = eff.operands[1] as u64;
    high << 32 | low
}

/// Check if a type is signed.
fn is_signed(ty: &CType) -> bool {
    matches!(ty, CType::I8 | CType::I16 | CType::I32 | CType::I64)
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use retent_ir::{Block, Effect, FunctionIr, Opcode};

    fn make_const(id: ValueId, value: i64, width: u16) -> Effect {
        Effect {
            opcode: Opcode::Const,
            width,
            result: id,
            operands: [value as u32, (value >> 32) as u32],
            origin: 0,
            ..Default::default()
        }
    }

    fn make_add(id: ValueId, left: ValueId, right: ValueId, width: u16) -> Effect {
        Effect {
            opcode: Opcode::Add,
            width,
            result: id,
            operands: [left, right],
            origin: 0,
            ..Default::default()
        }
    }

    fn make_load(id: ValueId, addr: ValueId, width: u16) -> Effect {
        Effect {
            opcode: Opcode::Load,
            width,
            result: id,
            operands: [addr, 0],
            origin: 0,
            ..Default::default()
        }
    }

    fn make_cmp(id: ValueId, op: Opcode, left: ValueId, right: ValueId) -> Effect {
        Effect {
            opcode: op,
            width: 1,
            result: id,
            operands: [left, right],
            origin: 0,
            ..Default::default()
        }
    }

    #[test]
    fn constant_type_inference() {
        let ir = FunctionIr {
            entry: 0x1000,
            blocks: vec![Block {
                id: 0,
                address: 0x1000,
                effects: vec![
                    make_const(0, 42, 32),
                    make_const(1, -1, 32),
                    make_const(2, 65, 8),
                ],
                successors: vec![],
                ..Default::default()
            }],
        };
        let config = TypeRecoveryConfig::default();
        let mut recovery = TypeRecovery::new(&ir, &config);
        let result = recovery.solve(&ir, &config, &|_| None);

        assert!(result.converged);
        assert_eq!(result.types[&0].ty, CType::U32);
        assert_eq!(result.types[&1].ty, CType::I32);
        assert_eq!(result.types[&2].ty, CType::Char);
    }

    #[test]
    fn comparison_produces_bool() {
        let ir = FunctionIr {
            entry: 0x1000,
            blocks: vec![Block {
                id: 0,
                address: 0x1000,
                effects: vec![
                    make_const(0, 1, 32),
                    make_const(1, 2, 32),
                    make_cmp(2, Opcode::CmpEq, 0, 1),
                ],
                successors: vec![],
                ..Default::default()
            }],
        };
        let config = TypeRecoveryConfig::default();
        let recovery = TypeRecovery::new(&ir, &config);
        assert_eq!(recovery.types[&2].ty, CType::Bool);
    }

    #[test]
    fn load_refines_address_to_pointer() {
        let ir = FunctionIr {
            entry: 0x1000,
            blocks: vec![Block {
                id: 0,
                address: 0x1000,
                effects: vec![
                    make_const(0, 0x601000, 64),
                    make_load(1, 0, 32),
                ],
                successors: vec![],
                ..Default::default()
            }],
        };
        let config = TypeRecoveryConfig::default();
        let mut recovery = TypeRecovery::new(&ir, &config);
        let result = recovery.solve(&ir, &config, &|_| None);

        assert!(result.converged);
        assert!(result.types[&0].ty.is_pointer());
    }

    #[test]
    fn signed_comparison_propagation() {
        let ir = FunctionIr {
            entry: 0x1000,
            blocks: vec![Block {
                id: 0,
                address: 0x1000,
                effects: vec![
                    make_const(0, 5, 32),
                    make_const(1, 10, 32),
                    make_cmp(2, Opcode::CmpLtS, 0, 1),
                ],
                successors: vec![],
                ..Default::default()
            }],
        };
        let config = TypeRecoveryConfig::default();
        let mut recovery = TypeRecovery::new(&ir, &config);
        let result = recovery.solve(&ir, &config, &|_| None);

        assert!(result.converged);
        assert_eq!(result.types[&0].ty, CType::I32);
        assert_eq!(result.types[&1].ty, CType::I32);
    }

    #[test]
    fn worklist_converges() {
        let ir = FunctionIr {
            entry: 0x1000,
            blocks: vec![Block {
                id: 0,
                address: 0x1000,
                effects: vec![
                    make_const(0, 1, 32),
                    make_add(1, 0, 0, 32),
                    make_add(2, 1, 0, 32),
                    make_add(3, 2, 1, 32),
                ],
                successors: vec![],
                ..Default::default()
            }],
        };
        let config = TypeRecoveryConfig::default();
        let mut recovery = TypeRecovery::new(&ir, &config);
        let result = recovery.solve(&ir, &config, &|_| None);
        assert!(result.converged);
    }
}
