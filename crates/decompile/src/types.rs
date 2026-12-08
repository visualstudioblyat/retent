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

use crate::calls;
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

    /// Try to refine this type via a lattice meet operation.
    ///
    /// Returns true if the type changed. Refinement rules:
    /// - Higher confidence always wins over lower.
    /// - `Unknown(N)` refines to any concrete N-bit type.
    /// - `Ptr(Void)` refines to `Ptr(T)` for any concrete T (void* is top of pointer lattice).
    /// - Unsigned → signed is a valid refinement at equal confidence (signedness is more info).
    /// - Otherwise, same-confidence won't overwrite an existing concrete type.
    pub fn refine(&mut self, new_ty: CType, confidence: TypeConfidence) -> bool {
        if self.ty == new_ty {
            return false;
        }
        // Don't go from a concrete type to Unknown.
        if matches!(new_ty, CType::Unknown(_)) && !matches!(self.ty, CType::Unknown(_)) {
            return false;
        }

        if confidence > self.confidence {
            // Higher confidence always wins.
            self.ty = new_ty;
            self.confidence = confidence;
            self.refined = true;
            return true;
        }

        if confidence < self.confidence {
            return false;
        }

        // Equal confidence: apply lattice meet rules.
        let accepted = match (&self.ty, &new_ty) {
            // Unknown → anything concrete is a refinement.
            (CType::Unknown(_), _) => true,
            // Ptr(Void) → Ptr(concrete) is a refinement (void* is the top of Ptr).
            (CType::Ptr(inner), CType::Ptr(new_inner))
                if **inner == CType::Void && **new_inner != CType::Void => true,
            // Unsigned → signed of the same width is a refinement (signedness is more info).
            (CType::U8, CType::I8) | (CType::U16, CType::I16)
            | (CType::U32, CType::I32) | (CType::U64, CType::I64) => true,
            _ => false,
        };

        if accepted {
            self.ty = new_ty;
            self.refined = true;
            true
        } else {
            false
        }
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
    pub param_names: Vec<&'static str>,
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
            param_names: vec![],
        },
        KnownSignature {
            name: "calloc",
            params: vec![CType::U64, CType::U64],
            ret: CType::Ptr(Box::new(CType::Void)),
            param_names: vec![],
        },
        KnownSignature {
            name: "realloc",
            params: vec![CType::Ptr(Box::new(CType::Void)), CType::U64],
            ret: CType::Ptr(Box::new(CType::Void)),
            param_names: vec![],
        },
        KnownSignature {
            name: "free",
            params: vec![CType::Ptr(Box::new(CType::Void))],
            ret: CType::Void,
            param_names: vec![],
        },
        // String functions
        KnownSignature {
            name: "strlen",
            params: vec![CType::Ptr(Box::new(CType::Char))],
            ret: CType::U64,
            param_names: vec![],
        },
        KnownSignature {
            name: "strcpy",
            params: vec![CType::Ptr(Box::new(CType::Char)), CType::Ptr(Box::new(CType::Char))],
            ret: CType::Ptr(Box::new(CType::Char)),
            param_names: vec![],
        },
        KnownSignature {
            name: "strncpy",
            params: vec![CType::Ptr(Box::new(CType::Char)), CType::Ptr(Box::new(CType::Char)), CType::U64],
            ret: CType::Ptr(Box::new(CType::Char)),
            param_names: vec![],
        },
        KnownSignature {
            name: "strcmp",
            params: vec![CType::Ptr(Box::new(CType::Char)), CType::Ptr(Box::new(CType::Char))],
            ret: CType::I32,
            param_names: vec![],
        },
        KnownSignature {
            name: "strncmp",
            params: vec![CType::Ptr(Box::new(CType::Char)), CType::Ptr(Box::new(CType::Char)), CType::U64],
            ret: CType::I32,
            param_names: vec![],
        },
        KnownSignature {
            name: "strcat",
            params: vec![CType::Ptr(Box::new(CType::Char)), CType::Ptr(Box::new(CType::Char))],
            ret: CType::Ptr(Box::new(CType::Char)),
            param_names: vec![],
        },
        KnownSignature {
            name: "strchr",
            params: vec![CType::Ptr(Box::new(CType::Char)), CType::I32],
            ret: CType::Ptr(Box::new(CType::Char)),
            param_names: vec![],
        },
        KnownSignature {
            name: "strstr",
            params: vec![CType::Ptr(Box::new(CType::Char)), CType::Ptr(Box::new(CType::Char))],
            ret: CType::Ptr(Box::new(CType::Char)),
            param_names: vec![],
        },
        // Memory functions
        KnownSignature {
            name: "memcpy",
            params: vec![CType::Ptr(Box::new(CType::Void)), CType::Ptr(Box::new(CType::Void)), CType::U64],
            ret: CType::Ptr(Box::new(CType::Void)),
            param_names: vec![],
        },
        KnownSignature {
            name: "memset",
            params: vec![CType::Ptr(Box::new(CType::Void)), CType::I32, CType::U64],
            ret: CType::Ptr(Box::new(CType::Void)),
            param_names: vec![],
        },
        KnownSignature {
            name: "memcmp",
            params: vec![CType::Ptr(Box::new(CType::Void)), CType::Ptr(Box::new(CType::Void)), CType::U64],
            ret: CType::I32,
            param_names: vec![],
        },
        KnownSignature {
            name: "memmove",
            params: vec![CType::Ptr(Box::new(CType::Void)), CType::Ptr(Box::new(CType::Void)), CType::U64],
            ret: CType::Ptr(Box::new(CType::Void)),
            param_names: vec![],
        },
        // I/O functions
        KnownSignature {
            name: "printf",
            params: vec![CType::Ptr(Box::new(CType::Char))],
            ret: CType::I32,
            param_names: vec![],
        },
        KnownSignature {
            name: "fprintf",
            params: vec![CType::Ptr(Box::new(CType::Void)), CType::Ptr(Box::new(CType::Char))],
            ret: CType::I32,
            param_names: vec![],
        },
        KnownSignature {
            name: "sprintf",
            params: vec![CType::Ptr(Box::new(CType::Char)), CType::Ptr(Box::new(CType::Char))],
            ret: CType::I32,
            param_names: vec![],
        },
        KnownSignature {
            name: "snprintf",
            params: vec![CType::Ptr(Box::new(CType::Char)), CType::U64, CType::Ptr(Box::new(CType::Char))],
            ret: CType::I32,
            param_names: vec![],
        },
        KnownSignature {
            name: "puts",
            params: vec![CType::Ptr(Box::new(CType::Char))],
            ret: CType::I32,
            param_names: vec![],
        },
        KnownSignature {
            name: "fputs",
            params: vec![CType::Ptr(Box::new(CType::Char)), CType::Ptr(Box::new(CType::Void))],
            ret: CType::I32,
            param_names: vec![],
        },
        KnownSignature {
            name: "fopen",
            params: vec![CType::Ptr(Box::new(CType::Char)), CType::Ptr(Box::new(CType::Char))],
            ret: CType::Ptr(Box::new(CType::Void)),
            param_names: vec![],
        },
        KnownSignature {
            name: "fclose",
            params: vec![CType::Ptr(Box::new(CType::Void))],
            ret: CType::I32,
            param_names: vec![],
        },
        KnownSignature {
            name: "fread",
            params: vec![CType::Ptr(Box::new(CType::Void)), CType::U64, CType::U64, CType::Ptr(Box::new(CType::Void))],
            ret: CType::U64,
            param_names: vec![],
        },
        KnownSignature {
            name: "fwrite",
            params: vec![CType::Ptr(Box::new(CType::Void)), CType::U64, CType::U64, CType::Ptr(Box::new(CType::Void))],
            ret: CType::U64,
            param_names: vec![],
        },
        // Process / OS
        KnownSignature {
            name: "exit",
            params: vec![CType::I32],
            ret: CType::Void,
            param_names: vec![],
        },
        KnownSignature {
            name: "abort",
            params: vec![],
            ret: CType::Void,
            param_names: vec![],
        },
        KnownSignature {
            name: "atoi",
            params: vec![CType::Ptr(Box::new(CType::Char))],
            ret: CType::I32,
            param_names: vec![],
        },
        KnownSignature {
            name: "atol",
            params: vec![CType::Ptr(Box::new(CType::Char))],
            ret: CType::I64,
            param_names: vec![],
        },
        KnownSignature {
            name: "getenv",
            params: vec![CType::Ptr(Box::new(CType::Char))],
            ret: CType::Ptr(Box::new(CType::Char)),
            param_names: vec![],
        },
        // Error / assertion
        KnownSignature { name: "__assert_fail", params: vec![CType::Ptr(Box::new(CType::Char)), CType::Ptr(Box::new(CType::Char)), CType::U32, CType::Ptr(Box::new(CType::Char))], ret: CType::Void, param_names: vec!["assertion", "file", "line", "function"] },
        KnownSignature { name: "error", params: vec![CType::I32, CType::I32, CType::Ptr(Box::new(CType::Char))], ret: CType::Void, param_names: vec!["status", "errnum", "format"] },
        KnownSignature { name: "perror", params: vec![CType::Ptr(Box::new(CType::Char))], ret: CType::Void, param_names: vec![] },
        KnownSignature { name: "strerror", params: vec![CType::I32], ret: CType::Ptr(Box::new(CType::Char)), param_names: vec![] },
        KnownSignature { name: "strerror_r", params: vec![CType::I32, CType::Ptr(Box::new(CType::Char)), CType::U64], ret: CType::Ptr(Box::new(CType::Char)), param_names: vec![] },
        // I/O
        KnownSignature { name: "open", params: vec![CType::Ptr(Box::new(CType::Char)), CType::I32], ret: CType::I32, param_names: vec!["path", "flags"] },
        KnownSignature { name: "close", params: vec![CType::I32], ret: CType::I32, param_names: vec!["fd"] },
        KnownSignature { name: "read", params: vec![CType::I32, CType::Ptr(Box::new(CType::Void)), CType::U64], ret: CType::I64, param_names: vec!["fd", "buf", "count"] },
        KnownSignature { name: "write", params: vec![CType::I32, CType::Ptr(Box::new(CType::Void)), CType::U64], ret: CType::I64, param_names: vec!["fd", "buf", "count"] },
        // Locale / i18n
        KnownSignature { name: "setlocale", params: vec![CType::I32, CType::Ptr(Box::new(CType::Char))], ret: CType::Ptr(Box::new(CType::Char)), param_names: vec![] },
        KnownSignature { name: "bindtextdomain", params: vec![CType::Ptr(Box::new(CType::Char)), CType::Ptr(Box::new(CType::Char))], ret: CType::Ptr(Box::new(CType::Char)), param_names: vec![] },
        KnownSignature { name: "textdomain", params: vec![CType::Ptr(Box::new(CType::Char))], ret: CType::Ptr(Box::new(CType::Char)), param_names: vec![] },
        KnownSignature { name: "dcgettext", params: vec![CType::Ptr(Box::new(CType::Char)), CType::Ptr(Box::new(CType::Char)), CType::I32], ret: CType::Ptr(Box::new(CType::Char)), param_names: vec![] },
        KnownSignature { name: "gettext", params: vec![CType::Ptr(Box::new(CType::Char))], ret: CType::Ptr(Box::new(CType::Char)), param_names: vec![] },
        // Network
        KnownSignature { name: "getnameinfo", params: vec![CType::Ptr(Box::new(CType::Void)), CType::U32, CType::Ptr(Box::new(CType::Char)), CType::U32, CType::Ptr(Box::new(CType::Char)), CType::U32, CType::I32], ret: CType::I32, param_names: vec![] },
        KnownSignature { name: "getopt_long", params: vec![CType::I32, CType::Ptr(Box::new(CType::Ptr(Box::new(CType::Char)))), CType::Ptr(Box::new(CType::Char)), CType::Ptr(Box::new(CType::Void)), CType::Ptr(Box::new(CType::I32))], ret: CType::I32, param_names: vec![] },
        // Checked variants
        KnownSignature { name: "__fprintf_chk", params: vec![CType::Ptr(Box::new(CType::Void)), CType::I32, CType::Ptr(Box::new(CType::Char))], ret: CType::I32, param_names: vec![] },
        KnownSignature { name: "__printf_chk", params: vec![CType::I32, CType::Ptr(Box::new(CType::Char))], ret: CType::I32, param_names: vec![] },
        KnownSignature { name: "__snprintf_chk", params: vec![CType::Ptr(Box::new(CType::Char)), CType::U64, CType::I32, CType::U64, CType::Ptr(Box::new(CType::Char))], ret: CType::I32, param_names: vec![] },
        KnownSignature { name: "__vfprintf_chk", params: vec![CType::Ptr(Box::new(CType::Void)), CType::I32, CType::Ptr(Box::new(CType::Char)), CType::Ptr(Box::new(CType::Void))], ret: CType::I32, param_names: vec![] },
        // Process
        KnownSignature { name: "_exit", params: vec![CType::I32], ret: CType::Void, param_names: vec![] },
        KnownSignature { name: "__stack_chk_fail", params: vec![], ret: CType::Void, param_names: vec![] },
        // String comparison / search
        KnownSignature { name: "strrchr", params: vec![CType::Ptr(Box::new(CType::Char)), CType::I32], ret: CType::Ptr(Box::new(CType::Char)), param_names: vec![] },
        KnownSignature { name: "strtol", params: vec![CType::Ptr(Box::new(CType::Char)), CType::Ptr(Box::new(CType::Ptr(Box::new(CType::Char)))), CType::I32], ret: CType::I64, param_names: vec![] },
        KnownSignature { name: "fnmatch", params: vec![CType::Ptr(Box::new(CType::Char)), CType::Ptr(Box::new(CType::Char)), CType::I32], ret: CType::I32, param_names: vec![] },
        KnownSignature { name: "wcwidth", params: vec![CType::I32], ret: CType::I32, param_names: vec![] },
        KnownSignature { name: "__ctype_get_mb_cur_max", params: vec![], ret: CType::U64, param_names: vec![] },
        // Directory functions
        KnownSignature { name: "opendir", params: vec![CType::Ptr(Box::new(CType::Char))], ret: CType::Ptr(Box::new(CType::Void)), param_names: vec![] },
        KnownSignature { name: "closedir", params: vec![CType::Ptr(Box::new(CType::Void))], ret: CType::I32, param_names: vec![] },
        KnownSignature { name: "readdir", params: vec![CType::Ptr(Box::new(CType::Void))], ret: CType::Ptr(Box::new(CType::Void)), param_names: vec![] },
        KnownSignature { name: "dirfd", params: vec![CType::Ptr(Box::new(CType::Void))], ret: CType::I32, param_names: vec![] },
        // Stat functions
        KnownSignature { name: "stat", params: vec![CType::Ptr(Box::new(CType::Char)), CType::Ptr(Box::new(CType::Void))], ret: CType::I32, param_names: vec![] },
        KnownSignature { name: "lstat", params: vec![CType::Ptr(Box::new(CType::Char)), CType::Ptr(Box::new(CType::Void))], ret: CType::I32, param_names: vec![] },
        KnownSignature { name: "fstat", params: vec![CType::I32, CType::Ptr(Box::new(CType::Void))], ret: CType::I32, param_names: vec![] },
        KnownSignature { name: "statx", params: vec![CType::I32, CType::Ptr(Box::new(CType::Char)), CType::I32, CType::U32, CType::Ptr(Box::new(CType::Void))], ret: CType::I32, param_names: vec![] },
        KnownSignature { name: "__xstat", params: vec![CType::I32, CType::Ptr(Box::new(CType::Char)), CType::Ptr(Box::new(CType::Void))], ret: CType::I32, param_names: vec![] },
        KnownSignature { name: "__lxstat", params: vec![CType::I32, CType::Ptr(Box::new(CType::Char)), CType::Ptr(Box::new(CType::Void))], ret: CType::I32, param_names: vec![] },
        // Stdio unlocked variants (glibc)
        KnownSignature { name: "fputs_unlocked", params: vec![CType::Ptr(Box::new(CType::Char)), CType::Ptr(Box::new(CType::Void))], ret: CType::I32, param_names: vec![] },
        KnownSignature { name: "fwrite_unlocked", params: vec![CType::Ptr(Box::new(CType::Void)), CType::U64, CType::U64, CType::Ptr(Box::new(CType::Void))], ret: CType::U64, param_names: vec![] },
        KnownSignature { name: "__overflow", params: vec![CType::Ptr(Box::new(CType::Void)), CType::I32], ret: CType::I32, param_names: vec![] },
        // Errno
        KnownSignature { name: "__errno_location", params: vec![], ret: CType::Ptr(Box::new(CType::I32)), param_names: vec![] },
        // Additional checked variants
        KnownSignature { name: "__memcpy_chk", params: vec![CType::Ptr(Box::new(CType::Void)), CType::Ptr(Box::new(CType::Void)), CType::U64, CType::U64], ret: CType::Ptr(Box::new(CType::Void)), param_names: vec![] },
        KnownSignature { name: "__strcpy_chk", params: vec![CType::Ptr(Box::new(CType::Char)), CType::Ptr(Box::new(CType::Char)), CType::U64], ret: CType::Ptr(Box::new(CType::Char)), param_names: vec![] },
        // Type queries
        KnownSignature { name: "isatty", params: vec![CType::I32], ret: CType::I32, param_names: vec![] },
        KnownSignature { name: "isprint", params: vec![CType::I32], ret: CType::I32, param_names: vec![] },
        KnownSignature { name: "isspace", params: vec![CType::I32], ret: CType::I32, param_names: vec![] },
        KnownSignature { name: "isdigit", params: vec![CType::I32], ret: CType::I32, param_names: vec![] },
        KnownSignature { name: "isalpha", params: vec![CType::I32], ret: CType::I32, param_names: vec![] },
        // Signal / time
        KnownSignature { name: "signal", params: vec![CType::I32, CType::Ptr(Box::new(CType::Void))], ret: CType::Ptr(Box::new(CType::Void)), param_names: vec![] },
        KnownSignature { name: "time", params: vec![CType::Ptr(Box::new(CType::I64))], ret: CType::I64, param_names: vec![] },
        KnownSignature { name: "localtime", params: vec![CType::Ptr(Box::new(CType::I64))], ret: CType::Ptr(Box::new(CType::Void)), param_names: vec![] },
        KnownSignature { name: "strftime", params: vec![CType::Ptr(Box::new(CType::Char)), CType::U64, CType::Ptr(Box::new(CType::Char)), CType::Ptr(Box::new(CType::Void))], ret: CType::U64, param_names: vec![] },
        // Additional string functions
        KnownSignature { name: "strdup", params: vec![CType::Ptr(Box::new(CType::Char))], ret: CType::Ptr(Box::new(CType::Char)), param_names: vec![] },
        KnownSignature { name: "strndup", params: vec![CType::Ptr(Box::new(CType::Char)), CType::U64], ret: CType::Ptr(Box::new(CType::Char)), param_names: vec![] },
        KnownSignature { name: "strtoul", params: vec![CType::Ptr(Box::new(CType::Char)), CType::Ptr(Box::new(CType::Ptr(Box::new(CType::Char)))), CType::I32], ret: CType::U64, param_names: vec![] },
        KnownSignature { name: "strtod", params: vec![CType::Ptr(Box::new(CType::Char)), CType::Ptr(Box::new(CType::Ptr(Box::new(CType::Char))))], ret: CType::F64, param_names: vec![] },
        // Additional I/O
        KnownSignature { name: "fflush", params: vec![CType::Ptr(Box::new(CType::Void))], ret: CType::I32, param_names: vec![] },
        KnownSignature { name: "fgetc", params: vec![CType::Ptr(Box::new(CType::Void))], ret: CType::I32, param_names: vec![] },
        KnownSignature { name: "fputc", params: vec![CType::I32, CType::Ptr(Box::new(CType::Void))], ret: CType::I32, param_names: vec![] },
        KnownSignature { name: "fgets", params: vec![CType::Ptr(Box::new(CType::Char)), CType::I32, CType::Ptr(Box::new(CType::Void))], ret: CType::Ptr(Box::new(CType::Char)), param_names: vec![] },
        KnownSignature { name: "fileno", params: vec![CType::Ptr(Box::new(CType::Void))], ret: CType::I32, param_names: vec![] },
        KnownSignature { name: "ferror", params: vec![CType::Ptr(Box::new(CType::Void))], ret: CType::I32, param_names: vec![] },
        KnownSignature { name: "feof", params: vec![CType::Ptr(Box::new(CType::Void))], ret: CType::I32, param_names: vec![] },
        KnownSignature { name: "fseek", params: vec![CType::Ptr(Box::new(CType::Void)), CType::I64, CType::I32], ret: CType::I32, param_names: vec![] },
        KnownSignature { name: "ftell", params: vec![CType::Ptr(Box::new(CType::Void))], ret: CType::I64, param_names: vec![] },
        // Program / environment
        KnownSignature { name: "setenv", params: vec![CType::Ptr(Box::new(CType::Char)), CType::Ptr(Box::new(CType::Char)), CType::I32], ret: CType::I32, param_names: vec![] },
        KnownSignature { name: "unsetenv", params: vec![CType::Ptr(Box::new(CType::Char))], ret: CType::I32, param_names: vec![] },
        KnownSignature { name: "atexit", params: vec![CType::Ptr(Box::new(CType::Void))], ret: CType::I32, param_names: vec![] },
        KnownSignature { name: "__cxa_atexit", params: vec![CType::Ptr(Box::new(CType::Void)), CType::Ptr(Box::new(CType::Void)), CType::Ptr(Box::new(CType::Void))], ret: CType::I32, param_names: vec![] },
        // Filesystem
        KnownSignature { name: "access", params: vec![CType::Ptr(Box::new(CType::Char)), CType::I32], ret: CType::I32, param_names: vec![] },
        KnownSignature { name: "unlink", params: vec![CType::Ptr(Box::new(CType::Char))], ret: CType::I32, param_names: vec![] },
        KnownSignature { name: "rename", params: vec![CType::Ptr(Box::new(CType::Char)), CType::Ptr(Box::new(CType::Char))], ret: CType::I32, param_names: vec![] },
        KnownSignature { name: "getcwd", params: vec![CType::Ptr(Box::new(CType::Char)), CType::U64], ret: CType::Ptr(Box::new(CType::Char)), param_names: vec![] },
        KnownSignature { name: "chdir", params: vec![CType::Ptr(Box::new(CType::Char))], ret: CType::I32, param_names: vec![] },
        KnownSignature { name: "ioctl", params: vec![CType::I32, CType::U64], ret: CType::I32, param_names: vec![] },
        // Builtin
        KnownSignature { name: "__builtin_unreachable", params: vec![], ret: CType::Void, param_names: vec![] },
    ]
}

/// Look up a known function signature by name.
/// Handles common glibc prefixes like `__GI_`, and version suffixes like `@@GLIBC_2.17`.
fn lookup_signature(name: &str) -> Option<KnownSignature> {
    // Strip common prefixes for variant matching.
    let clean = name
        .strip_prefix("__GI___")
        .or_else(|| name.strip_prefix("__GI_"))
        .unwrap_or(name);
    // Strip version suffixes like @GLIBC_2.17 or @@GLIBC_2.17.
    let clean = clean.split('@').next().unwrap_or(clean);

    known_signatures().into_iter().find(|s| s.name == clean)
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
// Constraint graph (Retypd-inspired)
// ---------------------------------------------------------------------------

/// A type constraint between SSA values.
///
/// Inspired by Retypd (arXiv 1603.05495): instead of ad-hoc propagation,
/// we generate explicit constraints from the IR, then solve them on the
/// type lattice via worklist propagation.
#[derive(Debug, Clone)]
pub enum TypeConstraint {
    /// Fixed type from a known signature, hint, or ABI.
    /// E.g., `strlen(x)` → x: Ptr(Char).
    Fixed {
        value: ValueId,
        ty: CType,
        confidence: TypeConfidence,
    },
    /// Two values must share the same type (phi operands, copy).
    Equal { a: ValueId, b: ValueId },
    /// If `pointer` is Ptr(T), then `pointee` is T (load/deref).
    Deref {
        pointer: ValueId,
        pointee: ValueId,
    },
    /// `pointer` is Ptr(typeof(`value`)) (store address / address-of).
    AddrOf {
        value: ValueId,
        pointer: ValueId,
    },
    /// Result of pointer arithmetic inherits the pointer's type.
    PtrArith {
        pointer: ValueId,
        result: ValueId,
    },
    /// Value is a signed integer (from signed cmp/div/sign-extend).
    Signed { value: ValueId },
    /// Value is an unsigned integer (from zero-extend, unsigned div).
    Unsigned { value: ValueId },
    /// Width-changing cast: source extends/truncates to target.
    WidthCast {
        source: ValueId,
        target: ValueId,
        target_width: u16,
        signed: bool,
    },
}

/// The constraint graph: a collection of type constraints over SSA values.
struct ConstraintGraph {
    constraints: Vec<TypeConstraint>,
    /// Index: for each value, which constraints mention it.
    value_constraints: HashMap<ValueId, Vec<usize>>,
}

impl ConstraintGraph {
    fn new() -> Self {
        Self {
            constraints: Vec::new(),
            value_constraints: HashMap::new(),
        }
    }

    fn add(&mut self, constraint: TypeConstraint) {
        let idx = self.constraints.len();
        // Index the constraint by all values it mentions.
        match &constraint {
            TypeConstraint::Fixed { value, .. } => {
                self.value_constraints.entry(*value).or_default().push(idx);
            }
            TypeConstraint::Equal { a, b } => {
                self.value_constraints.entry(*a).or_default().push(idx);
                self.value_constraints.entry(*b).or_default().push(idx);
            }
            TypeConstraint::Deref { pointer, pointee } => {
                self.value_constraints.entry(*pointer).or_default().push(idx);
                self.value_constraints.entry(*pointee).or_default().push(idx);
            }
            TypeConstraint::AddrOf { value, pointer } => {
                self.value_constraints.entry(*value).or_default().push(idx);
                self.value_constraints.entry(*pointer).or_default().push(idx);
            }
            TypeConstraint::PtrArith { pointer, result } => {
                self.value_constraints.entry(*pointer).or_default().push(idx);
                self.value_constraints.entry(*result).or_default().push(idx);
            }
            TypeConstraint::Signed { value } | TypeConstraint::Unsigned { value } => {
                self.value_constraints.entry(*value).or_default().push(idx);
            }
            TypeConstraint::WidthCast { source, target, .. } => {
                self.value_constraints.entry(*source).or_default().push(idx);
                self.value_constraints.entry(*target).or_default().push(idx);
            }
        }
        self.constraints.push(constraint);
    }

    /// Get all constraint indices that mention a given value.
    fn constraints_for(&self, value: ValueId) -> &[usize] {
        self.value_constraints.get(&value).map(|v| v.as_slice()).unwrap_or(&[])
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
    /// The constraint graph (Retypd-inspired).
    constraints: ConstraintGraph,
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
            max_iterations: 10_000,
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
            constraints: ConstraintGraph::new(),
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
            self.constraints.add(TypeConstraint::Fixed {
                value: hint.value_id,
                ty: hint.ty.clone(),
                confidence: hint.confidence,
            });
            if let Some(info) = self.types.get_mut(&hint.value_id) {
                if info.refine(hint.ty.clone(), hint.confidence) {
                    self.enqueue(hint.value_id);
                }
            }
        }

        // Phase 2: Resolve call targets and apply known signatures.
        // This generates Fixed constraints for return types AND argument types.
        if config.use_known_signatures {
            self.resolve_call_signatures(ir, symbol_lookup);
        }

        // Phase 3: Generate constraints from IR patterns.
        // Walks the IR once and builds typed constraints for load/store,
        // pointer arithmetic, comparisons, casts, phi nodes, etc.
        self.generate_constraints(ir, config);

        // Phase 4: Apply all constraints (initial pass).
        // This seeds the worklist with any immediate type refinements.
        self.apply_constraints();

        // Phase 5: Initial pass -- seed the worklist from width and usage
        // (legacy seeding, to be subsumed by constraints over time).
        self.initial_pass(ir, config);

        // Phase 6: Worklist propagation with constraint re-evaluation.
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

            // Propagate via use-def graph (existing).
            self.propagate_from(value_id, config);

            // Re-evaluate constraints that mention this value.
            let constraint_indices: Vec<usize> = self.constraints
                .constraints_for(value_id)
                .to_vec();
            for idx in constraint_indices {
                let constraint = self.constraints.constraints[idx].clone();
                self.apply_single_constraint(&constraint);
            }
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

    // -- Constraint-based type recovery (Retypd-inspired) -------------------

    /// Apply type constraints from resolved call sites.
    ///
    /// This is the key improvement over the old approach: when call analysis
    /// identifies that value V is passed as argument N to `strlen`, and we
    /// know `strlen` takes `char*` as parameter 0, we generate a Fixed
    /// constraint `V: Ptr(Char)` and propagate it through the graph.
    pub fn apply_call_constraints(&mut self, call_sites: &[calls::CallSite]) {
        for site in call_sites {
            let func_name = match &site.target {
                calls::CallTarget::Direct { name: Some(name), .. } => name.clone(),
                _ => continue,
            };

            let sig = match lookup_signature(&func_name) {
                Some(s) => s,
                None => continue,
            };

            // Constraint: return type.
            self.constraints.add(TypeConstraint::Fixed {
                value: site.call_id,
                ty: sig.ret.clone(),
                confidence: TypeConfidence::Convention,
            });
            if self.refine_value(site.call_id, sig.ret.clone(), TypeConfidence::Convention) {
                self.enqueue(site.call_id);
                self.enqueue_uses(site.call_id);
            }

            // Constraint: argument types from known signature.
            for arg in &site.arguments {
                if let Some(param_ty) = sig.params.get(arg.slot as usize) {
                    self.constraints.add(TypeConstraint::Fixed {
                        value: arg.value,
                        ty: param_ty.clone(),
                        confidence: TypeConfidence::Convention,
                    });
                    if self.refine_value(arg.value, param_ty.clone(), TypeConfidence::Convention) {
                        self.enqueue(arg.value);
                        self.enqueue_uses(arg.value);
                    }
                }
            }

            // Update our internal call_sites record.
            for cs in &mut self.call_sites {
                if cs.0 == site.call_id {
                    cs.1 = func_name.clone();
                }
            }
        }
    }

    /// Generate constraints from the IR.
    ///
    /// Walks the entire IR once and produces typed constraints for every
    /// instruction pattern that reveals type information. These constraints
    /// are then solved by the worklist propagation.
    fn generate_constraints(&mut self, ir: &FunctionIr, config: &TypeRecoveryConfig) {
        for block in &ir.blocks {
            for eff in &block.effects {
                match eff.opcode {
                    // Load: pointer → pointee relationship
                    Opcode::Load => {
                        self.constraints.add(TypeConstraint::Deref {
                            pointer: eff.operands[0],
                            pointee: eff.result,
                        });
                    }
                    // Store: address is Ptr(typeof(value))
                    Opcode::Store => {
                        self.constraints.add(TypeConstraint::AddrOf {
                            value: eff.operands[1],
                            pointer: eff.operands[0],
                        });
                    }
                    // Pointer arithmetic: ptr + int = ptr
                    Opcode::Add | Opcode::Sub => {
                        // We add PtrArith constraints for both operands;
                        // the solver will only fire the one where the operand
                        // is actually a pointer.
                        self.constraints.add(TypeConstraint::PtrArith {
                            pointer: eff.operands[0],
                            result: eff.result,
                        });
                        if eff.opcode == Opcode::Add {
                            self.constraints.add(TypeConstraint::PtrArith {
                                pointer: eff.operands[1],
                                result: eff.result,
                            });
                        }
                    }
                    // Phi nodes: all operands and result share a type
                    Opcode::Phi => {
                        for &operand in &eff.operands {
                            if operand != 0 || eff.operands[0] == 0 {
                                self.constraints.add(TypeConstraint::Equal {
                                    a: eff.result,
                                    b: operand,
                                });
                            }
                        }
                    }
                    // Signed comparisons → operands are signed
                    Opcode::CmpLtS | Opcode::CmpLeS if config.infer_signedness => {
                        self.constraints.add(TypeConstraint::Signed { value: eff.operands[0] });
                        self.constraints.add(TypeConstraint::Signed { value: eff.operands[1] });
                    }
                    // Signed division/remainder → operands and result are signed
                    Opcode::DivS | Opcode::RemS if config.infer_signedness => {
                        self.constraints.add(TypeConstraint::Signed { value: eff.operands[0] });
                        self.constraints.add(TypeConstraint::Signed { value: eff.operands[1] });
                        self.constraints.add(TypeConstraint::Signed { value: eff.result });
                    }
                    // Unsigned division/remainder → operands and result are unsigned
                    Opcode::DivU | Opcode::RemU => {
                        self.constraints.add(TypeConstraint::Unsigned { value: eff.operands[0] });
                        self.constraints.add(TypeConstraint::Unsigned { value: eff.operands[1] });
                        self.constraints.add(TypeConstraint::Unsigned { value: eff.result });
                    }
                    // Sign-extend → source is signed, result is signed at wider width
                    Opcode::SignExtend if config.infer_signedness => {
                        self.constraints.add(TypeConstraint::Signed { value: eff.operands[0] });
                        self.constraints.add(TypeConstraint::WidthCast {
                            source: eff.operands[0],
                            target: eff.result,
                            target_width: eff.width,
                            signed: true,
                        });
                    }
                    // Zero-extend → source is unsigned, result is unsigned at wider width
                    Opcode::ZeroExtend => {
                        self.constraints.add(TypeConstraint::Unsigned { value: eff.operands[0] });
                        self.constraints.add(TypeConstraint::WidthCast {
                            source: eff.operands[0],
                            target: eff.result,
                            target_width: eff.width,
                            signed: false,
                        });
                    }
                    // Truncate → result gets narrower width type
                    Opcode::Truncate => {
                        self.constraints.add(TypeConstraint::WidthCast {
                            source: eff.operands[0],
                            target: eff.result,
                            target_width: eff.width,
                            signed: false,
                        });
                    }
                    // Generic extend
                    Opcode::Extend => {
                        self.constraints.add(TypeConstraint::WidthCast {
                            source: eff.operands[0],
                            target: eff.result,
                            target_width: eff.width,
                            signed: false,
                        });
                    }
                    // Unsigned comparisons → operands are unsigned
                    Opcode::CmpLtU | Opcode::CmpLeU => {
                        self.constraints.add(TypeConstraint::Unsigned { value: eff.operands[0] });
                        self.constraints.add(TypeConstraint::Unsigned { value: eff.operands[1] });
                    }
                    _ => {}
                }
            }
        }
    }

    /// Process all constraints, applying any that can fire immediately.
    /// Returns the number of types that changed.
    fn apply_constraints(&mut self) -> usize {
        let mut changed = 0;
        for i in 0..self.constraints.constraints.len() {
            let constraint = self.constraints.constraints[i].clone();
            if self.apply_single_constraint(&constraint) {
                changed += 1;
            }
        }
        changed
    }

    /// Apply a single constraint. Returns true if any type changed.
    fn apply_single_constraint(&mut self, constraint: &TypeConstraint) -> bool {
        match constraint {
            TypeConstraint::Fixed { value, ty, confidence } => {
                if self.refine_value(*value, ty.clone(), *confidence) {
                    self.enqueue(*value);
                    self.enqueue_uses(*value);
                    true
                } else {
                    false
                }
            }
            TypeConstraint::Equal { a, b } => {
                let ty_a = self.types.get(a).map(|i| i.ty.clone());
                let ty_b = self.types.get(b).map(|i| i.ty.clone());
                let mut did_change = false;
                // Propagate concrete type from a to b and vice versa.
                if let Some(ref ty) = ty_a {
                    if !matches!(ty, CType::Unknown(_)) {
                        if self.refine_value(*b, ty.clone(), TypeConfidence::Usage) {
                            self.enqueue(*b);
                            self.enqueue_uses(*b);
                            did_change = true;
                        }
                    }
                }
                if let Some(ref ty) = ty_b {
                    if !matches!(ty, CType::Unknown(_)) {
                        if self.refine_value(*a, ty.clone(), TypeConfidence::Usage) {
                            self.enqueue(*a);
                            self.enqueue_uses(*a);
                            did_change = true;
                        }
                    }
                }
                did_change
            }
            TypeConstraint::Deref { pointer, pointee } => {
                let mut did_change = false;
                // Forward: if pointer is Ptr(T), pointee is T.
                if let Some(CType::Ptr(inner)) = self.types.get(pointer).map(|i| &i.ty) {
                    let inner = *inner.clone();
                    if self.refine_value(*pointee, inner, TypeConfidence::Usage) {
                        self.enqueue(*pointee);
                        self.enqueue_uses(*pointee);
                        did_change = true;
                    }
                }
                // Backward: if pointee is T (concrete), pointer is Ptr(T).
                if let Some(info) = self.types.get(pointee) {
                    if !matches!(info.ty, CType::Unknown(_)) {
                        let ptr_ty = CType::Ptr(Box::new(info.ty.clone()));
                        if self.refine_value(*pointer, ptr_ty, TypeConfidence::Usage) {
                            self.enqueue(*pointer);
                            self.enqueue_uses(*pointer);
                            did_change = true;
                        }
                    }
                }
                did_change
            }
            TypeConstraint::AddrOf { value, pointer } => {
                let mut did_change = false;
                // Forward: if value is T, pointer is Ptr(T).
                if let Some(info) = self.types.get(value) {
                    if !matches!(info.ty, CType::Unknown(_)) {
                        let ptr_ty = CType::Ptr(Box::new(info.ty.clone()));
                        if self.refine_value(*pointer, ptr_ty, TypeConfidence::Usage) {
                            self.enqueue(*pointer);
                            self.enqueue_uses(*pointer);
                            did_change = true;
                        }
                    }
                }
                // Backward: if pointer is Ptr(T), value is T.
                if let Some(CType::Ptr(inner)) = self.types.get(pointer).map(|i| &i.ty) {
                    let inner = *inner.clone();
                    if self.refine_value(*value, inner, TypeConfidence::Usage) {
                        self.enqueue(*value);
                        self.enqueue_uses(*value);
                        did_change = true;
                    }
                }
                did_change
            }
            TypeConstraint::PtrArith { pointer, result } => {
                // If pointer is Ptr(T), result is Ptr(T).
                if let Some(info) = self.types.get(pointer) {
                    if info.ty.is_pointer() {
                        // Check the other operand isn't also a pointer (ptr - ptr = int).
                        let ty = info.ty.clone();
                        if self.refine_value(*result, ty, TypeConfidence::Usage) {
                            self.enqueue(*result);
                            self.enqueue_uses(*result);
                            return true;
                        }
                    }
                }
                false
            }
            TypeConstraint::Signed { value } => {
                if let Some(info) = self.types.get(value).cloned() {
                    if let Some(w) = info.ty.width_bits() {
                        let signed_ty = CType::signed_from_width(w);
                        if self.refine_value(*value, signed_ty, TypeConfidence::Heuristic) {
                            self.enqueue(*value);
                            self.enqueue_uses(*value);
                            return true;
                        }
                    }
                }
                false
            }
            TypeConstraint::Unsigned { value } => {
                if let Some(info) = self.types.get(value).cloned() {
                    if matches!(info.ty, CType::Unknown(_)) {
                        if let Some(w) = info.ty.width_bits() {
                            let unsigned_ty = CType::from_width(w);
                            if self.refine_value(*value, unsigned_ty, TypeConfidence::Heuristic) {
                                self.enqueue(*value);
                                self.enqueue_uses(*value);
                                return true;
                            }
                        }
                    }
                }
                false
            }
            TypeConstraint::WidthCast { source, target, target_width, signed } => {
                let mut did_change = false;
                // Forward: propagate signedness from source to target.
                if let Some(info) = self.types.get(source).cloned() {
                    if is_signed(&info.ty) || *signed {
                        let target_ty = CType::signed_from_width(*target_width);
                        if self.refine_value(*target, target_ty, TypeConfidence::Heuristic) {
                            self.enqueue(*target);
                            self.enqueue_uses(*target);
                            did_change = true;
                        }
                    }
                }
                // Backward: if target is signed, source is signed.
                if let Some(info) = self.types.get(target).cloned() {
                    if is_signed(&info.ty) {
                        if let Some(src_info) = self.types.get(source).cloned() {
                            if let Some(w) = src_info.ty.width_bits() {
                                let signed_ty = CType::signed_from_width(w);
                                if self.refine_value(*source, signed_ty, TypeConfidence::Heuristic) {
                                    self.enqueue(*source);
                                    self.enqueue_uses(*source);
                                    did_change = true;
                                }
                            }
                        }
                    }
                }
                did_change
            }
        }
    }

    // -- Phase 2: Resolve call signatures ----------------------------------

    fn resolve_call_signatures(
        &mut self,
        ir: &FunctionIr,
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
            let name = self.resolve_call_target(target_value, symbol_lookup);

            if let Some(ref name) = name {
                // Update the call site name.
                for site in &mut self.call_sites {
                    if site.0 == *call_id {
                        site.1.clone_from(name);
                    }
                }
                // If we know this function's signature, refine the return type.
                if let Some(sig) = lookup_signature(name) {
                    self.constraints.add(TypeConstraint::Fixed {
                        value: *call_id,
                        ty: sig.ret.clone(),
                        confidence: TypeConfidence::Convention,
                    });
                    if let Some(info) = self.types.get_mut(call_id) {
                        if info.refine(sig.ret.clone(), TypeConfidence::Convention) {
                            self.enqueue(*call_id);
                        }
                    }
                    // Also propagate argument types if we can find them.
                    self.propagate_call_arg_types(ir, *call_id, &sig);
                }
            }
        }
    }

    /// Resolve a call target value to a function name.
    /// Handles both direct calls (Const) and GOT indirect calls (Load(Const)).
    fn resolve_call_target(
        &self,
        target_value: ValueId,
        symbol_lookup: &dyn Fn(Address) -> Option<String>,
    ) -> Option<String> {
        if let Some(def) = self.graph.defs.get(&target_value) {
            if def.opcode == Opcode::Const {
                let addr = extract_const_u64(def);
                return symbol_lookup(addr);
            }
            // GOT pattern: Load(Const(got_addr))
            if def.opcode == Opcode::Load {
                if let Some(addr_def) = self.graph.defs.get(&def.operands[0]) {
                    if addr_def.opcode == Opcode::Const {
                        let got_addr = extract_const_u64(addr_def);
                        return symbol_lookup(got_addr);
                    }
                }
            }
        }
        None
    }

    /// Propagate argument types from a known signature to the actual
    /// argument values at a call site. Scans backward from the call
    /// effect in the IR to find register-tagged argument setup.
    fn propagate_call_arg_types(
        &mut self,
        ir: &FunctionIr,
        call_id: ValueId,
        sig: &KnownSignature,
    ) {
        // SysV AMD64 register-to-slot mapping.
        let reg_to_slot: [(u8, u32); 6] = [
            (retent_ir::reg::RDI, 0), (retent_ir::reg::RSI, 1),
            (retent_ir::reg::RDX, 2), (retent_ir::reg::RCX, 3),
            (retent_ir::reg::R8, 4), (retent_ir::reg::R9, 5),
        ];

        // Find the block and position of this call.
        for block in &ir.blocks {
            let call_idx = block.effects.iter().position(|e| e.result == call_id);
            let call_idx = match call_idx {
                Some(i) => i,
                None => continue,
            };

            // Scan backward to find register-tagged argument setup.
            let mut seen_slots: HashSet<u32> = HashSet::new();
            for eff in block.effects[..call_idx].iter().rev() {
                if eff.opcode == Opcode::Call || eff.opcode == Opcode::Branch {
                    break;
                }
                for &(reg, slot) in &reg_to_slot {
                    if eff.reg == reg && !seen_slots.contains(&slot) {
                        seen_slots.insert(slot);
                        if let Some(param_ty) = sig.params.get(slot as usize) {
                            self.constraints.add(TypeConstraint::Fixed {
                                value: eff.result,
                                ty: param_ty.clone(),
                                confidence: TypeConfidence::Convention,
                            });
                            if self.refine_value(eff.result, param_ty.clone(), TypeConfidence::Convention) {
                                self.enqueue(eff.result);
                                self.enqueue_uses(eff.result);
                            }
                        }
                    }
                }
            }
            break; // Found the call, done.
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
            // Forward propagation through sign-extend: signed source → signed result.
            Opcode::SignExtend if usage.operand_pos == 0 => {
                if is_signed(ty) || !matches!(ty, CType::Unknown(_)) {
                    let target_ty = CType::signed_from_width(eff.width);
                    if self.refine_value(eff.result, target_ty, TypeConfidence::Heuristic) {
                        self.enqueue_uses(eff.result);
                    }
                }
            }
            // Forward propagation through zero-extend.
            Opcode::ZeroExtend if usage.operand_pos == 0 => {
                let target_ty = CType::from_width(eff.width);
                if self.refine_value(eff.result, target_ty, TypeConfidence::Heuristic) {
                    self.enqueue_uses(eff.result);
                }
            }
            // Forward propagation through truncate.
            Opcode::Truncate if usage.operand_pos == 0 => {
                // If source is signed, truncated result is signed at smaller width.
                if is_signed(ty) {
                    let target_ty = CType::signed_from_width(eff.width);
                    if self.refine_value(eff.result, target_ty, TypeConfidence::Heuristic) {
                        self.enqueue_uses(eff.result);
                    }
                } else if !matches!(ty, CType::Unknown(_)) && !ty.is_pointer() {
                    let target_ty = CType::from_width(eff.width);
                    if self.refine_value(eff.result, target_ty, TypeConfidence::Heuristic) {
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
                // Backward: if result is signed, source is signed at narrower width.
                if is_signed(ty) {
                    self.try_refine_signed(eff.operands[0]);
                }
            }
            Opcode::Truncate => {
                // Backward: if truncated result is signed, source is signed.
                if is_signed(ty) {
                    self.try_refine_signed(eff.operands[0]);
                }
            }
            Opcode::Add | Opcode::Sub => {
                // Backward: if result is a pointer, one operand should be a pointer.
                // This handles ptr = ptr_base + offset.
                if ty.is_pointer() {
                    // Try to refine whichever operand is not yet a pointer.
                    let op0_is_ptr = self.types.get(&eff.operands[0]).is_some_and(|i| i.ty.is_pointer());
                    let op1_is_ptr = self.types.get(&eff.operands[1]).is_some_and(|i| i.ty.is_pointer());
                    if !op0_is_ptr && !op1_is_ptr {
                        // Neither operand is known to be a pointer; try op0.
                        if self.refine_value(eff.operands[0], ty.clone(), TypeConfidence::Usage) {
                            self.enqueue_uses(eff.operands[0]);
                            self.enqueue(eff.operands[0]);
                        }
                    }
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
            jump_tables: vec![],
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
            jump_tables: vec![],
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
            jump_tables: vec![],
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
            jump_tables: vec![],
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
            jump_tables: vec![],
        };
        let config = TypeRecoveryConfig::default();
        let mut recovery = TypeRecovery::new(&ir, &config);
        let result = recovery.solve(&ir, &config, &|_| None);
        assert!(result.converged);
    }

    // -----------------------------------------------------------------------
    // Constraint-based type recovery tests
    // -----------------------------------------------------------------------

    fn make_store(id: ValueId, addr: ValueId, value: ValueId, width: u16) -> Effect {
        Effect {
            opcode: Opcode::Store,
            width,
            result: id,
            operands: [addr, value],
            origin: 0,
            ..Default::default()
        }
    }

    fn make_sign_extend(id: ValueId, source: ValueId, width: u16) -> Effect {
        Effect {
            opcode: Opcode::SignExtend,
            width,
            result: id,
            operands: [source, 0],
            origin: 0,
            ..Default::default()
        }
    }

    fn make_zero_extend(id: ValueId, source: ValueId, width: u16) -> Effect {
        Effect {
            opcode: Opcode::ZeroExtend,
            width,
            result: id,
            operands: [source, 0],
            origin: 0,
            ..Default::default()
        }
    }

    fn make_truncate(id: ValueId, source: ValueId, width: u16) -> Effect {
        Effect {
            opcode: Opcode::Truncate,
            width,
            result: id,
            operands: [source, 0],
            origin: 0,
            ..Default::default()
        }
    }

    fn make_call_with_reg(id: ValueId, target: ValueId, reg: u8) -> Effect {
        Effect {
            opcode: Opcode::Call,
            width: 64,
            result: id,
            operands: [target, 0],
            origin: 0,
            reg,
            ..Default::default()
        }
    }

    fn make_effect_with_reg(opcode: Opcode, id: ValueId, op0: ValueId, op1: ValueId, width: u16, reg: u8) -> Effect {
        Effect {
            opcode,
            width,
            result: id,
            operands: [op0, op1],
            origin: 0,
            reg,
            ..Default::default()
        }
    }

    #[test]
    fn lattice_meet_ptr_void_refines_to_ptr_concrete() {
        let mut info = TypeInfo {
            ty: CType::Ptr(Box::new(CType::Void)),
            confidence: TypeConfidence::Heuristic,
            refined: true,
        };
        assert!(info.refine(CType::Ptr(Box::new(CType::Char)), TypeConfidence::Heuristic));
        assert_eq!(info.ty, CType::Ptr(Box::new(CType::Char)));
    }

    #[test]
    fn lattice_meet_unsigned_refines_to_signed() {
        let mut info = TypeInfo {
            ty: CType::U32,
            confidence: TypeConfidence::Heuristic,
            refined: true,
        };
        assert!(info.refine(CType::I32, TypeConfidence::Heuristic));
        assert_eq!(info.ty, CType::I32);
    }

    #[test]
    fn lattice_meet_does_not_widen() {
        let mut info = TypeInfo {
            ty: CType::Ptr(Box::new(CType::Char)),
            confidence: TypeConfidence::Heuristic,
            refined: true,
        };
        // Trying to refine Ptr(Char) back to Ptr(Void) should fail.
        assert!(!info.refine(CType::Ptr(Box::new(CType::Void)), TypeConfidence::Heuristic));
        assert_eq!(info.ty, CType::Ptr(Box::new(CType::Char)));
    }

    #[test]
    fn constraint_deref_propagation() {
        // Ptr(Char) → Load → result should be Char.
        let ir = FunctionIr {
            entry: 0x1000,
            blocks: vec![Block {
                id: 0,
                address: 0x1000,
                effects: vec![
                    // v0 = Const(0x601000) — a pointer
                    make_const(0, 0x601000, 64),
                    // v1 = Load(v0, 8-bit)
                    make_load(1, 0, 8),
                ],
                successors: vec![],
                ..Default::default()
            }],
            jump_tables: vec![],
        };
        let config = TypeRecoveryConfig::default();
        let mut recovery = TypeRecovery::new(&ir, &config);
        let result = recovery.solve(&ir, &config, &|_| None);

        assert!(result.converged);
        // v0 should be Ptr(something).
        assert!(result.types[&0].ty.is_pointer());
    }

    #[test]
    fn constraint_store_addr_of() {
        // Store(addr, value) where value is I32 → addr should be Ptr(I32).
        let ir = FunctionIr {
            entry: 0x1000,
            blocks: vec![Block {
                id: 0,
                address: 0x1000,
                effects: vec![
                    // v0 = Const(0x601000)
                    make_const(0, 0x601000, 64),
                    // v1 = Const(-1) — signed 32-bit
                    make_const(1, -1, 32),
                    // Store(v0, v1, 32)
                    make_store(2, 0, 1, 32),
                ],
                successors: vec![],
                ..Default::default()
            }],
            jump_tables: vec![],
        };
        let config = TypeRecoveryConfig::default();
        let mut recovery = TypeRecovery::new(&ir, &config);
        let result = recovery.solve(&ir, &config, &|_| None);

        assert!(result.converged);
        // v0 (address) should be Ptr(I32) since we stored an I32 there.
        assert_eq!(result.types[&0].ty, CType::Ptr(Box::new(CType::I32)));
    }

    #[test]
    fn sign_extend_propagates_signedness() {
        // v0 = Const(5, 32)
        // v1 = SignExtend(v0, 64) → v0 should be I32, v1 should be I64.
        let ir = FunctionIr {
            entry: 0x1000,
            blocks: vec![Block {
                id: 0,
                address: 0x1000,
                effects: vec![
                    make_const(0, 5, 32),
                    make_sign_extend(1, 0, 64),
                ],
                successors: vec![],
                ..Default::default()
            }],
            jump_tables: vec![],
        };
        let config = TypeRecoveryConfig::default();
        let mut recovery = TypeRecovery::new(&ir, &config);
        let result = recovery.solve(&ir, &config, &|_| None);

        assert!(result.converged);
        assert_eq!(result.types[&0].ty, CType::I32);
        assert_eq!(result.types[&1].ty, CType::I64);
    }

    #[test]
    fn zero_extend_propagates_unsigned() {
        // v0 = Unknown(32)
        // v1 = ZeroExtend(v0, 64) → v0 should be U32.
        let ir = FunctionIr {
            entry: 0x1000,
            blocks: vec![Block {
                id: 0,
                address: 0x1000,
                effects: vec![
                    Effect {
                        opcode: Opcode::Arg,
                        width: 32,
                        result: 0,
                        operands: [0, 0],
                        origin: 0,
                        ..Default::default()
                    },
                    make_zero_extend(1, 0, 64),
                ],
                successors: vec![],
                ..Default::default()
            }],
            jump_tables: vec![],
        };
        let config = TypeRecoveryConfig::default();
        let mut recovery = TypeRecovery::new(&ir, &config);
        let result = recovery.solve(&ir, &config, &|_| None);

        assert!(result.converged);
        assert_eq!(result.types[&0].ty, CType::U32);
        assert_eq!(result.types[&1].ty, CType::U64);
    }

    #[test]
    fn pointer_arithmetic_forward_propagation() {
        // v0 = Ptr (from constant in pointer range)
        // v1 = Const(8)
        // v2 = Add(v0, v1) → v2 should be Ptr.
        let ir = FunctionIr {
            entry: 0x1000,
            blocks: vec![Block {
                id: 0,
                address: 0x1000,
                effects: vec![
                    make_const(0, 0x601000, 64),
                    make_const(1, 8, 64),
                    make_add(2, 0, 1, 64),
                ],
                successors: vec![],
                ..Default::default()
            }],
            jump_tables: vec![],
        };
        let config = TypeRecoveryConfig::default();
        let mut recovery = TypeRecovery::new(&ir, &config);
        let result = recovery.solve(&ir, &config, &|_| None);

        assert!(result.converged);
        assert!(result.types[&0].ty.is_pointer());
        assert!(result.types[&2].ty.is_pointer());
    }

    #[test]
    fn constraint_graph_indexed_lookup() {
        let mut graph = ConstraintGraph::new();
        graph.add(TypeConstraint::Signed { value: 42 });
        graph.add(TypeConstraint::Equal { a: 42, b: 99 });
        graph.add(TypeConstraint::Fixed { value: 99, ty: CType::I32, confidence: TypeConfidence::Convention });

        // Value 42 should be mentioned in 2 constraints.
        assert_eq!(graph.constraints_for(42).len(), 2);
        // Value 99 should be mentioned in 2 constraints.
        assert_eq!(graph.constraints_for(99).len(), 2);
        // Some other value should have no constraints.
        assert_eq!(graph.constraints_for(0).len(), 0);
    }

    #[test]
    fn call_arg_type_propagation_via_known_sig() {
        // Simulate: v0 = Const(0x401000); v1 (tagged RDI) = arg value; call strlen(v1)
        // → v1 should become Ptr(Char) from strlen's signature.
        let strlen_addr = 0x401000u64;
        let ir = FunctionIr {
            entry: 0x1000,
            blocks: vec![Block {
                id: 0,
                address: 0x1000,
                effects: vec![
                    // v0 = target address (strlen)
                    make_const(0, strlen_addr as i64, 64),
                    // v1 = some value tagged as RDI (argument 0)
                    make_effect_with_reg(Opcode::Arg, 1, 1, 0, 64, retent_ir::reg::RDI),
                    // v2 = call strlen
                    Effect {
                        opcode: Opcode::Call,
                        width: 64,
                        result: 2,
                        operands: [0, 0],
                        origin: 0,
                        ..Default::default()
                    },
                ],
                successors: vec![],
                ..Default::default()
            }],
            jump_tables: vec![],
        };
        let config = TypeRecoveryConfig::default();
        let mut recovery = TypeRecovery::new(&ir, &config);
        let result = recovery.solve(&ir, &config, &|addr| {
            if addr == strlen_addr {
                Some("strlen".to_owned())
            } else {
                None
            }
        });

        assert!(result.converged);
        // v1 (the argument) should be Ptr(Char) from strlen's signature.
        assert_eq!(result.types[&1].ty, CType::Ptr(Box::new(CType::Char)));
        // v2 (the return) should be U64 from strlen's return type.
        assert_eq!(result.types[&2].ty, CType::U64);
    }
}
