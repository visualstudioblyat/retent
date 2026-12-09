//! C pseudocode emission — clean output, no ABI noise.
//!
//! Takes a decompiled `SsaFunction` (after SSA construction + type recovery)
//! and emits readable C pseudocode. The dialect is C with fixed-width types
//! (`uint32_t`, `int64_t`, etc.) from `<stdint.h>`.
//!
//! Design principles:
//! - NO raw stack addresses — stack slots print as `local_N`
//! - NO register names as parameter names — use `arg0`, `arg1` or recovered names
//! - `main()` always prints as `int main(int argc, char **argv)`
//! - NO callee-save prologue/epilogue noise in the output
//! - Struct definitions before the function that uses them
//! - Clean indentation, proper C syntax
//!
//! For v1, control flow structuring is simple: if/else from conditional
//! branches, while from back-edges, goto for anything complex.
//! The T1-T2 structurer comes in a later crate.

mod types;
mod expr;
mod structure;

use std::fmt::Write as _;

use retent_types::{BlockId, VarId};

pub use types::*;
pub use expr::*;
pub use structure::*;

// ---------------------------------------------------------------------------
// Main entry point
// ---------------------------------------------------------------------------

/// Emit clean C pseudocode for a decompiled function.
///
/// Returns the complete C text: struct definitions, function signature,
/// local declarations, and the structured body.
pub fn emit_c(func: &SsaFunction) -> String {
    let mut ctx = EmitCtx::new(func);
    ctx.emit_function();
    ctx.output
}

// ---------------------------------------------------------------------------
// Emit context — carries state through the emission pass
// ---------------------------------------------------------------------------

struct EmitCtx<'a> {
    func: &'a SsaFunction,
    output: String,
    indent: usize,
    /// Nesting depth for region emission — prevents stack overflow.
    region_depth: u32,
    /// Which blocks we've already emitted (for goto-based fallback).
    #[allow(dead_code)]
    emitted: Vec<bool>,
    /// Reserved for future use: blocks that are actually targeted by a goto.
    #[allow(dead_code)]
    goto_targets: Vec<bool>,
}

impl<'a> EmitCtx<'a> {
    fn new(func: &'a SsaFunction) -> Self {
        let block_count = func.blocks.len();
        // Pre-scan to find which blocks are goto targets. A block is a
        // goto target if it has more than one predecessor or is jumped to
        // from a non-fallthrough (detected during structuring).
        let goto_targets = vec![false; block_count];
        Self {
            func,
            output: String::with_capacity(4096),
            indent: 0,
            region_depth: 0,
            emitted: vec![false; block_count],
            goto_targets,
        }
    }

    // -- Indentation helpers ------------------------------------------------

    fn write_indent(&mut self) {
        for _ in 0..self.indent {
            self.output.push_str("    ");
        }
    }

    fn line(&mut self, text: &str) {
        self.write_indent();
        self.output.push_str(text);
        self.output.push('\n');
    }

    fn blank(&mut self) {
        self.output.push('\n');
    }

    // -- Top-level emission -------------------------------------------------

    fn emit_function(&mut self) {
        // Standard includes for compilable output.
        self.line("#pragma GCC diagnostic ignored \"-Wint-conversion\"");
        self.line("#pragma GCC diagnostic ignored \"-Wincompatible-pointer-types\"");
        self.line("#pragma GCC diagnostic ignored \"-Wimplicit-function-declaration\"");
        self.line("#include <stdint.h>");
        self.line("#include <stdlib.h>");
        self.line("#include <string.h>");
        self.line("#include <stdio.h>");
        self.line("#include <errno.h>");
        self.line("#include <locale.h>");
        self.line("#include <wchar.h>");
        self.line("#include <wctype.h>");
        self.line("typedef __uint128_t uint128_t;");
        self.line("extern char *__progname;");
        self.blank();
        self.emit_extern_declarations();
        self.emit_struct_defs();
        self.emit_signature();
        self.line("{");
        self.indent += 1;
        self.emit_local_declarations();
        if !self.func.locals.is_empty() {
            self.blank();
        }
        self.emit_body();
        self.indent -= 1;
        self.line("}");
    }

    // -- 0. Extern declarations for called functions --------------------------

    fn emit_extern_declarations(&mut self) {
        let mut call_info: std::collections::HashMap<String, Vec<usize>> = std::collections::HashMap::new();
        let own_name = &self.func.name;

        // Collect all call sites and their arg counts.
        for block in &self.func.blocks {
            for stmt in &block.stmts {
                let (name, arg_count) = match stmt {
                    Statement::Call { target: CallTarget::Direct(name), args, .. } => {
                        (Some(name.clone()), args.len())
                    }
                    Statement::Call { target: CallTarget::Address(addr), args, .. } => {
                        (Some(format!("sub_{:x}", addr)), args.len())
                    }
                    _ => (None, 0),
                };
                if let Some(name) = name {
                    if name != *own_name {
                        call_info.entry(name).or_default().push(arg_count);
                    }
                }
            }
        }

        // Emit extern for each called function.
        let mut any = false;
        // Functions provided by standard includes — don't redeclare.
        let stdlib_funcs: std::collections::HashSet<&str> = [
            "malloc", "calloc", "realloc", "free", "exit", "_exit", "abort", "atoi", "atol",
            "getenv", "setenv", "qsort", "bsearch", "strtol", "strtoul", "strtod",
            "strlen", "strcmp", "strncmp", "strcpy", "strncpy", "strcat", "strchr",
            "strrchr", "strstr", "strdup", "strndup", "memcpy", "memset", "memcmp", "memmove",
            "printf", "fprintf", "sprintf", "snprintf", "vprintf", "vfprintf", "vsprintf",
            "puts", "fputs", "putchar", "fputc", "getchar", "fgetc", "fgets", "ungetc",
            "fopen", "fclose", "fread", "fwrite", "fflush", "fseek", "ftell", "rewind",
            "feof", "ferror", "clearerr", "fileno",
            "fwrite_unlocked", "fflush_unlocked", "fputs_unlocked", "fread_unlocked",
            "__overflow", "__underflow",
            "mempcpy", "memmem", "rawmemchr",
            "dcgettext", "gettext", "ngettext", "bindtextdomain", "textdomain",
            "__readlink_chk", "__xstat", "__lxstat", "__fxstat",
            "__errno_location", "__ctype_b_loc", "__ctype_tolower_loc",
            "__printf_chk", "__fprintf_chk", "__sprintf_chk", "__snprintf_chk",
            "__memcpy_chk", "__memmove_chk", "__strcpy_chk",
            "__progname", "__environ",
            "setlocale", "nl_langinfo", "mbrtowc", "wcwidth", "iswprint",
            "getpwnam", "getpwuid", "getgrnam", "getgrgid",
            "readlink", "readdir", "getcwd", "getopt_long",
            "fnmatch", "glob", "globfree",
            "acl_get_file", "acl_free", "acl_to_text", "acl_extended_file",
            "strspn", "strcspn", "stpcpy", "stpncpy", "memrchr",
            "__memcpy_chk", "__memmove_chk", "__memset_chk",
            "getxattr", "lgetxattr", "fgetxattr",
            "cap_get_file", "cap_free", "cap_to_text",
            "perror", "strerror", "strerror_r",
            "isatty", "isprint", "isspace", "isdigit", "isalpha", "isalnum", "toupper", "tolower",
            "open", "close", "read", "write", "lseek", "stat", "fstat", "lstat",
            "opendir", "closedir", "readdir",
            "signal", "raise", "sigaction", "sigprocmask",
            "time", "localtime", "localtime_r", "strftime", "mktime",
            "ioctl", "fcntl",
        ].into_iter().collect();

        // Known void functions — emit with void return type.
        let void_funcs: std::collections::HashSet<&str> = [
            "__assert_fail", "error", "error_at_line", "perror",
            "_exit", "__stack_chk_fail", "__fortify_fail",
        ].into_iter().collect();

        for (name, counts) in &call_info {
            if stdlib_funcs.contains(name.as_str()) { continue; }

            let ret_type = if void_funcs.contains(name.as_str()) { "void" } else { "uint64_t" };

            let min = counts.iter().copied().min().unwrap_or(0);
            let max = counts.iter().copied().max().unwrap_or(0);
            if min == max {
                let params: Vec<String> = (0..max).map(|_| "uint64_t".to_string()).collect();
                let param_str = if params.is_empty() { "void".to_string() } else { params.join(", ") };
                self.line(&format!("extern {} {}({});", ret_type, name, param_str));
            } else {
                // Varying arg count — emit variadic.
                let params: Vec<String> = (0..min).map(|_| "uint64_t".to_string()).collect();
                let param_str = if params.is_empty() { "...".to_string() } else { format!("{}, ...", params.join(", ")) };
                self.line(&format!("extern {} {}({});", ret_type, name, param_str));
            }
            any = true;
        }

        // Emit extern for global symbols used as Expr::Raw.
        let mut globals = std::collections::HashSet::new();
        for block in &self.func.blocks {
            for stmt in &block.stmts {
                self.collect_raw_globals(stmt, &mut globals);
            }
        }
        // Skip globals from standard headers.
        let skip_globals: std::collections::HashSet<&str> = [
            "stdout", "stderr", "stdin", "errno", "optarg", "optind", "opterr", "optopt",
            "environ", "program_invocation_name", "program_invocation_short_name",
            "__progname", "__progname_full",
        ].into_iter().collect();
        for name in &globals {
            if !skip_globals.contains(name.as_str()) && !stdlib_funcs.contains(name.as_str()) {
                self.line(&format!("extern uint64_t {};", name));
                any = true;
            }
        }

        if any { self.blank(); }
    }

    fn collect_raw_globals(&self, stmt: &Statement, globals: &mut std::collections::HashSet<String>) {
        match stmt {
            Statement::Assign { expr, .. } => self.collect_raw_globals_expr(expr, globals),
            Statement::Store { addr, value, .. } => {
                self.collect_raw_globals_expr(addr, globals);
                self.collect_raw_globals_expr(value, globals);
            }
            Statement::Call { args, .. } => {
                for a in args { self.collect_raw_globals_expr(a, globals); }
            }
            _ => {}
        }
    }

    fn collect_raw_globals_expr(&self, expr: &Expr, globals: &mut std::collections::HashSet<String>) {
        match expr {
            Expr::Raw(s) => {
                // Global names like "stdout", "stderr" — not strings, not numbers.
                if !s.starts_with('"') && !s.starts_with('0') && s.chars().all(|c| c.is_alphanumeric() || c == '_') {
                    globals.insert(s.clone());
                }
            }
            Expr::BinOp { lhs, rhs, .. } => {
                self.collect_raw_globals_expr(lhs, globals);
                self.collect_raw_globals_expr(rhs, globals);
            }
            Expr::UnOp { operand, .. } => self.collect_raw_globals_expr(operand, globals),
            Expr::Load { addr, .. } => self.collect_raw_globals_expr(addr, globals),
            _ => {}
        }
    }

    // -- 1. Struct definitions ----------------------------------------------

    fn emit_struct_defs(&mut self) {
        let mut seen = std::collections::HashSet::new();
        for s in &self.func.structs {
            if seen.insert(s.name.clone()) {
                self.emit_struct(s);
                self.blank();
            }
        }
    }

    fn emit_struct(&mut self, s: &StructDef) {
        let _ = writeln!(self.output, "struct {} {{", s.name);
        for field in &s.fields {
            // C array syntax: type name[size], not type[size] name
            if let CType::Array(inner, size) = &field.ty {
                let _ = writeln!(self.output, "    {} {}[{}];", format_ctype(inner), field.name, size);
            } else {
                let _ = writeln!(self.output, "    {} {};", format_ctype(&field.ty), field.name);
            }
        }
        self.output.push_str("};\n");
    }

    // -- 2. Function signature ----------------------------------------------

    fn emit_signature(&mut self) {
        // Special case: main() always gets the standard signature.
        if self.func.name == "main" {
            self.output
                .push_str("int main(int argc, char **argv)\n");
            return;
        }

        let ret = format_ctype(&self.func.return_type);
        let _ = write!(self.output, "{} {}(", ret, self.func.name);

        if self.func.params.is_empty() {
            self.output.push_str("void");
        } else {
            for (i, param) in self.func.params.iter().enumerate() {
                if i > 0 {
                    self.output.push_str(", ");
                }
                let name = if param.name.is_empty() {
                    format!("arg{}", i)
                } else {
                    param.name.clone()
                };
                let ty = if matches!(param.ty, CType::Void) { &CType::U64 } else { &param.ty };
                let _ = write!(self.output, "{} {}", format_ctype(ty), name);
            }
        }

        self.output.push_str(")\n");
    }

    // -- 3. Local variable declarations -------------------------------------

    fn emit_local_declarations(&mut self) {
        // Only declare locals that are actually used in the body.
        let mut used_ids: std::collections::HashSet<u32> = std::collections::HashSet::new();
        for block in &self.func.blocks {
            for stmt in &block.stmts {
                self.collect_var_ids_in_stmt(stmt, &mut used_ids);
            }
            self.collect_var_ids_in_terminator(&block.terminator, &mut used_ids);
        }

        for local in &self.func.locals {
            if !used_ids.contains(&local.id) { continue; }
            let name = local_name(local);
            let ty = format_ctype(&local.ty);
            if let Some(ref init) = local.initial_value {
                self.line(&format!("{} {} = {};", ty, name, self.fmt_expr(init)));
            } else {
                self.line(&format!("{} {};", ty, name));
            }
        }
    }

    fn collect_var_ids_in_stmt(&self, stmt: &Statement, ids: &mut std::collections::HashSet<u32>) {
        match stmt {
            Statement::Assign { dst, expr } => { ids.insert(*dst); self.collect_var_ids_in_expr(expr, ids); }
            Statement::Store { addr, value, .. } => { self.collect_var_ids_in_expr(addr, ids); self.collect_var_ids_in_expr(value, ids); }
            Statement::Call { result, args, target, .. } => {
                if let Some(r) = result { ids.insert(*r); }
                for a in args { self.collect_var_ids_in_expr(a, ids); }
                if let CallTarget::Indirect(e) = target { self.collect_var_ids_in_expr(e, ids); }
            }
            Statement::Return(Some(e)) => self.collect_var_ids_in_expr(e, ids),
            _ => {}
        }
    }

    fn collect_var_ids_in_expr(&self, expr: &Expr, ids: &mut std::collections::HashSet<u32>) {
        match expr {
            Expr::Var(id) => { ids.insert(*id); }
            Expr::BinOp { lhs, rhs, .. } => { self.collect_var_ids_in_expr(lhs, ids); self.collect_var_ids_in_expr(rhs, ids); }
            Expr::UnOp { operand, .. } => self.collect_var_ids_in_expr(operand, ids),
            Expr::Load { addr, .. } => self.collect_var_ids_in_expr(addr, ids),
            Expr::Cast { expr: e, .. } => self.collect_var_ids_in_expr(e, ids),
            _ => {}
        }
    }

    fn collect_var_ids_in_terminator(&self, term: &Terminator, ids: &mut std::collections::HashSet<u32>) {
        if let Terminator::CondBranch { condition, .. } = term {
            self.collect_var_ids_in_expr(condition, ids);
        }
    }

    // -- 4. Body emission (structured) --------------------------------------

    fn emit_body(&mut self) {
        if self.func.blocks.is_empty() {
            return;
        }

        // The structurer uses iterative DFS and iterative goto reduction.
        // Fall back to flat blocks only for very large functions where
        // structuring time would dominate.
        if self.func.blocks.len() > 150 {
            self.emit_flat_blocks();
        } else {
            // Try structured emit in a separate thread with bounded stack.
            // If structuring overflows (infinite recursion on complex CFGs),
            // the thread dies and we fall back to flat emit.
            let func_clone = self.func.clone();
            let structured = std::thread::Builder::new()
                .stack_size(8 * 1024 * 1024) // 8MB — enough for real cases, dies on infinite recursion
                .spawn(move || {
                    let regions = structure_cfg(&func_clone);
                    reduce_gotos(regions)
                })
                .ok()
                .and_then(|h| h.join().ok());

            if let Some(regions) = structured {
                self.emit_regions(&regions);
            } else {
                // Structuring failed (stack overflow or panic) — flat emit.
                self.emit_flat_blocks();
            }
        }
        // Fix undefined labels: scan output for goto LN; and ensure LN: exists.
        self.fix_undefined_labels();
    }

    fn fix_undefined_labels(&mut self) {
        use std::collections::HashSet;
        // Collect all "goto LN;" references and all "LN:" definitions.
        let mut gotos: HashSet<String> = HashSet::new();
        let mut labels: HashSet<String> = HashSet::new();
        for line in self.output.lines() {
            let trimmed = line.trim();
            if let Some(rest) = trimmed.strip_prefix("goto ") {
                if let Some(label) = rest.strip_suffix(';') {
                    gotos.insert(label.trim().to_string());
                }
            }
            // Also catch "if (...) goto LN; else goto LM;"
            for part in trimmed.split("goto ") {
                if let Some(label) = part.split(';').next() {
                    let label = label.trim().strip_suffix(" else").unwrap_or(label.trim());
                    if label.starts_with('L') && label[1..].chars().all(|c| c.is_ascii_digit()) {
                        gotos.insert(label.to_string());
                    }
                }
            }
            if trimmed.ends_with(':') && trimmed.starts_with('L') {
                let label = trimmed.strip_suffix(':').unwrap();
                labels.insert(label.to_string());
            }
        }
        // For any goto without a label, replace "goto LN;" with "/* goto LN; */"
        let missing: Vec<String> = gotos.difference(&labels).cloned().collect();
        for label in &missing {
            let goto_str = format!("goto {};", label);
            let comment = format!("/* goto {} (removed) */;", label);
            self.output = self.output.replace(&goto_str, &comment);
        }
    }

    fn emit_flat_blocks(&mut self) {
        for block in &self.func.blocks {
            self.line(&format!("L{}:", block.id));
            for stmt in &block.stmts {
                self.emit_statement(stmt);
            }
            match &block.terminator {
                Terminator::Return => {
                    self.line("return;");
                }
                Terminator::CondBranch { condition, true_block, false_block } => {
                    self.line(&format!("if ({}) goto L{}; else goto L{};",
                        self.fmt_expr(condition), true_block, false_block));
                }
                Terminator::Branch(target) => {
                    self.line(&format!("goto L{};", target));
                }
                Terminator::Unreachable => {
                    self.line("__builtin_unreachable();");
                }
            }
        }
    }

    fn emit_regions(&mut self, regions: &[Region]) {
        for region in regions {
            self.emit_region(region);
        }
    }

    fn emit_region(&mut self, region: &Region) {
        self.region_depth += 1;
        if self.region_depth > 150 {
            self.line("/* ... deeply nested ... */");
            self.region_depth -= 1;
            return;
        }
        match region {
            Region::Block(block_id) => {
                self.emit_block_body(*block_id);
            }
            Region::Seq(regions) => {
                self.emit_regions(regions);
            }
            Region::IfThenElse {
                condition,
                then_body,
                else_body,
            } => {
                self.emit_if_then_else(condition, then_body, else_body);
            }
            Region::WhileLoop {
                condition,
                body,
            } => {
                self.emit_while(condition, body);
            }
            Region::DoWhile {
                body,
                condition,
            } => {
                self.emit_do_while(body, condition);
            }
            Region::Switch {
                index,
                cases,
                default,
            } => {
                self.emit_switch(index, cases, default);
            }
            Region::Goto(block_id) => {
                self.line(&format!("goto L{};", block_id));
            }
            Region::Label(block_id) => {
                // Labels are outdented one level.
                if self.indent > 0 {
                    self.indent -= 1;
                }
                self.line(&format!("L{}:", block_id));
                self.indent += 1;
            }
            Region::Break => {
                self.line("break;");
            }
            Region::Continue => {
                self.line("continue;");
            }
        }
        self.region_depth -= 1;
    }

    fn emit_if_then_else(
        &mut self,
        condition: &Expr,
        then_body: &[Region],
        else_body: &[Region],
    ) {
        // Skip empty if blocks entirely
        if self.is_empty_body(then_body) && self.is_empty_body(else_body) {
            return;
        }
        self.line(&format!("if ({}) {{", self.fmt_expr(condition)));
        self.indent += 1;
        self.emit_regions(then_body);
        self.indent -= 1;
        if else_body.is_empty() || self.is_empty_body(else_body) {
            self.line("}");
        } else {
            self.line("} else {");
            self.indent += 1;
            self.emit_regions(else_body);
            self.indent -= 1;
            self.line("}");
        }
    }

    fn is_empty_body(&self, regions: &[Region]) -> bool {
        regions.is_empty() || regions.iter().all(|r| match r {
            Region::Block(id) => {
                let idx = *id as usize;
                idx >= self.func.blocks.len() || self.func.blocks[idx].stmts.is_empty()
            }
            Region::Seq(inner) => self.is_empty_body(inner),
            _ => false,
        })
    }

    fn emit_while(&mut self, condition: &Expr, body: &[Region]) {
        self.line(&format!("while ({}) {{", self.fmt_expr(condition)));
        self.indent += 1;
        self.emit_regions(body);
        self.indent -= 1;
        self.line("}");
    }

    fn emit_do_while(&mut self, body: &[Region], condition: &Expr) {
        self.line("do {");
        self.indent += 1;
        self.emit_regions(body);
        self.indent -= 1;
        self.line(&format!("}} while ({});", self.fmt_expr(condition)));
    }

    fn emit_switch(&mut self, index: &Expr, cases: &[(Vec<u64>, Vec<Region>)], default: &[Region]) {
        self.line(&format!("switch ({}) {{", self.fmt_expr(index)));
        for (values, body) in cases {
            for val in values {
                self.indent += 1;
                self.line(&format!("case {}:", val));
                self.indent -= 1;
            }
            self.indent += 2;
            self.emit_regions(body);
            self.line("break;");
            self.indent -= 2;
        }
        if !default.is_empty() {
            self.indent += 1;
            self.line("default:");
            self.indent += 1;
            self.emit_regions(default);
            self.line("break;");
            self.indent -= 2;
        }
        self.line("}");
    }

    /// Emit the statements of a single basic block (without its terminator,
    /// which is handled by the structuring layer).
    fn emit_block_body(&mut self, block_id: BlockId) {
        let idx = block_id as usize;
        if idx >= self.func.blocks.len() {
            return;
        }
        let block = &self.func.blocks[idx];
        for stmt in &block.stmts {
            self.emit_statement(stmt);
        }
    }

    // -- Statement emission -------------------------------------------------

    fn emit_statement(&mut self, stmt: &Statement) {
        match stmt {
            Statement::Assign { dst, expr } => {
                let dst_name = self.var_name(*dst);
                self.line(&format!("{} = {};", dst_name, self.fmt_expr(expr)));
            }
            Statement::Store { addr, value, width } => {
                let cast = width_to_ptr_type(*width);
                let addr_text = self.fmt_expr(addr);
                let needs_parens = matches!(addr, Expr::BinOp { .. } | Expr::UnOp { .. });
                let addr_wrapped = if needs_parens {
                    format!("({})", addr_text)
                } else {
                    addr_text
                };
                self.line(&format!(
                    "*({} *){} = {};",
                    cast,
                    addr_wrapped,
                    self.fmt_expr(value),
                ));
            }
            Statement::Call {
                result,
                target,
                args,
            } => {
                let call_text = self.fmt_call(target, args);
                match result {
                    Some(var_id) => {
                        let name = self.var_name(*var_id);
                        self.line(&format!("{} = {};", name, call_text));
                    }
                    None => {
                        self.line(&format!("{};", call_text));
                    }
                }
            }
            Statement::Return(None) => {
                self.line("return;");
            }
            Statement::Return(Some(expr)) => {
                self.line(&format!("return {};", self.fmt_expr(expr)));
            }
            Statement::Comment(text) => {
                self.line(&format!("// {}", text));
            }
            Statement::Nop => {}
        }
    }

    /// Produce the name for a variable reference. Parameters and locals
    /// get clean names — never raw register or stack addresses.
    fn var_name(&self, var_id: VarId) -> String {
        // Check if it's a parameter.
        for (i, param) in self.func.params.iter().enumerate() {
            if param.var_id == Some(var_id) {
                return if param.name.is_empty() {
                    format!("arg{}", i)
                } else {
                    param.name.clone()
                };
            }
        }
        // Check locals.
        for local in &self.func.locals {
            if local.id == var_id {
                return local_name(local);
            }
        }
        // Fallback: generic name.
        format!("v{}", var_id)
    }

    /// Format an expression with variable names resolved.
    fn fmt_expr(&self, expr: &Expr) -> String {
        substitute_names(expr, &|id| self.var_name(id))
    }

    /// Format a function call with variable names resolved.
    fn fmt_call(&self, target: &CallTarget, args: &[Expr]) -> String {
        let name = match target {
            CallTarget::Direct(name) => name.clone(),
            CallTarget::Indirect(expr) => {
                let nargs = args.len();
                let params = (0..nargs).map(|_| "uint64_t").collect::<Vec<_>>().join(", ");
                format!("((uint64_t (*)({}))({}))", params, self.fmt_expr(expr))
            }
            CallTarget::Address(addr) => format!("sub_{:x}", addr),
        };
        let arg_text: Vec<String> = args.iter().map(|a| self.fmt_expr(a)).collect();
        format!("{}({})", name, arg_text.join(", "))
    }
}

// ---------------------------------------------------------------------------
// Name formatting helpers
// ---------------------------------------------------------------------------

/// Produce a clean local variable name. Stack slots become `local_N`,
/// registers become `v_N`. Recovered names take priority.
fn local_name(local: &Local) -> String {
    if let Some(ref name) = local.name {
        return name.clone();
    }
    match local.source {
        LocalSource::StackSlot { offset, .. } => {
            // Use absolute offset for readability: local_8, local_16, ...
            let abs = offset.unsigned_abs();
            format!("local_{:x}", abs)
        }
        LocalSource::Register { .. } => {
            format!("var_{}", local.id)
        }
        LocalSource::Synthetic => {
            format!("tmp_{}", local.id)
        }
    }
}

/// Format a C type for printing.
pub fn format_ctype(ty: &CType) -> String {
    match ty {
        CType::Void => "void".to_owned(),
        CType::Bool => "bool".to_owned(),
        CType::U8 => "uint8_t".to_owned(),
        CType::I8 => "int8_t".to_owned(),
        CType::U16 => "uint16_t".to_owned(),
        CType::I16 => "int16_t".to_owned(),
        CType::U32 => "uint32_t".to_owned(),
        CType::I32 => "int32_t".to_owned(),
        CType::U64 => "uint64_t".to_owned(),
        CType::I64 => "int64_t".to_owned(),
        CType::F32 => "float".to_owned(),
        CType::F64 => "double".to_owned(),
        CType::Ptr(inner) => {
            if **inner == CType::Char {
                "const char *".to_owned()
            } else {
                format!("{} *", format_ctype(inner))
            }
        }
        CType::PtrToPtr(inner) => {
            format!("{} **", format_ctype(inner))
        }
        CType::Array(inner, size) => {
            format!("{}[{}]", format_ctype(inner), size)
        }
        CType::Struct(name) => format!("struct {}", name),
        CType::Char => "char".to_owned(),
        CType::Unknown(bits) => {
            // Fall back to fixed-width unsigned type.
            match bits {
                8 => "uint8_t".to_owned(),
                16 => "uint16_t".to_owned(),
                32 => "uint32_t".to_owned(),
                64 => "uint64_t".to_owned(),
                _ => format!("uint{}_t", bits),
            }
        }
    }
}

/// Map a width (in bits) to a pointer-cast type for store emission.
fn width_to_ptr_type(width: u16) -> &'static str {
    match width {
        8 => "uint8_t",
        16 => "uint16_t",
        32 => "uint32_t",
        64 => "uint64_t",
        // Also handle byte widths for backwards compat
        1 => "uint8_t",
        2 => "uint16_t",
        4 => "uint32_t",
        _ => "void",
    }
}


// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn make_simple_function() -> SsaFunction {
        // int add(int a, int b) { return a + b; }
        SsaFunction {
            name: "add".to_owned(),
            entry: 0x1000,
            return_type: CType::I32,
            params: vec![
                Param {
                    name: "a".to_owned(),
                    ty: CType::I32,
                    var_id: Some(0),
                },
                Param {
                    name: "b".to_owned(),
                    ty: CType::I32,
                    var_id: Some(1),
                },
            ],
            locals: vec![],
            blocks: vec![SsaBlock {
                id: 0,
                stmts: vec![Statement::Return(Some(Expr::BinOp {
                    op: BinOp::Add,
                    lhs: Box::new(Expr::Var(0)),
                    rhs: Box::new(Expr::Var(1)),
                }))],
                terminator: Terminator::Return,
            }],
            structs: vec![],
            switch_tables: vec![],
        }
    }

    #[test]
    fn simple_add() {
        let func = make_simple_function();
        let text = emit_c(&func);
        assert!(text.contains("int32_t add(int32_t a, int32_t b)"));
        assert!(text.contains("return a + b;"));
    }

    #[test]
    fn main_signature() {
        let func = SsaFunction {
            name: "main".to_owned(),
            entry: 0x1000,
            return_type: CType::I32,
            params: vec![
                Param {
                    name: "".to_owned(),
                    ty: CType::I32,
                    var_id: Some(0),
                },
                Param {
                    name: "".to_owned(),
                    ty: CType::PtrToPtr(Box::new(CType::Char)),
                    var_id: Some(1),
                },
            ],
            locals: vec![],
            blocks: vec![SsaBlock {
                id: 0,
                stmts: vec![Statement::Return(Some(Expr::Const(0, 32)))],
                terminator: Terminator::Return,
            }],
            structs: vec![],
            switch_tables: vec![],
        };
        let text = emit_c(&func);
        assert!(
            text.contains("int main(int argc, char **argv)"),
            "got: {}",
            text,
        );
    }

    #[test]
    fn stack_slot_names() {
        let func = SsaFunction {
            name: "foo".to_owned(),
            entry: 0x2000,
            return_type: CType::Void,
            params: vec![],
            locals: vec![
                Local {
                    id: 10,
                    name: None,
                    ty: CType::I32,
                    source: LocalSource::StackSlot {
                        offset: -8,
                        width: 4,
                    },
                    initial_value: None,
                },
                Local {
                    id: 11,
                    name: Some("count".to_owned()),
                    ty: CType::I32,
                    source: LocalSource::StackSlot {
                        offset: -16,
                        width: 4,
                    },
                    initial_value: None,
                },
            ],
            blocks: vec![SsaBlock {
                id: 0,
                stmts: vec![
                    Statement::Assign {
                        dst: 10,
                        expr: Expr::Const(42, 32),
                    },
                    Statement::Assign {
                        dst: 11,
                        expr: Expr::Const(0, 32),
                    },
                    Statement::Return(None),
                ],
                terminator: Terminator::Return,
            }],
            structs: vec![],
            switch_tables: vec![],
        };
        let text = emit_c(&func);
        // Stack slot at offset -8 should be local_8, not rbp-8 or stack_fff8.
        assert!(text.contains("local_8"), "got: {}", text);
        // Named local keeps its recovered name.
        assert!(text.contains("count"), "got: {}", text);
        // No register names should appear.
        assert!(!text.contains("rbp"), "got: {}", text);
        assert!(!text.contains("rsp"), "got: {}", text);
    }

    #[test]
    fn struct_before_function() {
        let func = SsaFunction {
            name: "use_point".to_owned(),
            entry: 0x3000,
            return_type: CType::Void,
            params: vec![],
            locals: vec![Local {
                id: 0,
                name: Some("pt".to_owned()),
                ty: CType::Struct("Point".to_owned()),
                source: LocalSource::StackSlot {
                    offset: -16,
                    width: 8,
                },
                initial_value: None,
            }],
            blocks: vec![SsaBlock {
                id: 0,
                stmts: vec![Statement::Return(None)],
                terminator: Terminator::Return,
            }],
            structs: vec![StructDef {
                name: "Point".to_owned(),
                fields: vec![
                    StructField {
                        name: "x".to_owned(),
                        ty: CType::I32,
                        offset: 0,
                    },
                    StructField {
                        name: "y".to_owned(),
                        ty: CType::I32,
                        offset: 4,
                    },
                ],
            }],
            switch_tables: vec![],
        };
        let text = emit_c(&func);
        let struct_pos = text.find("struct Point {").unwrap();
        let func_pos = text.find("void use_point(").unwrap();
        assert!(
            struct_pos < func_pos,
            "struct must come before function"
        );
    }

    #[test]
    fn if_else_emission() {
        // if (arg0 > 0) { return 1; } else { return 0; }
        let func = SsaFunction {
            name: "is_positive".to_owned(),
            entry: 0x4000,
            return_type: CType::I32,
            params: vec![Param {
                name: "x".to_owned(),
                ty: CType::I32,
                var_id: Some(0),
            }],
            locals: vec![],
            blocks: vec![
                SsaBlock {
                    id: 0,
                    stmts: vec![],
                    terminator: Terminator::CondBranch {
                        condition: Expr::BinOp {
                            op: BinOp::CmpGtS,
                            lhs: Box::new(Expr::Var(0)),
                            rhs: Box::new(Expr::Const(0, 32)),
                        },
                        true_block: 1,
                        false_block: 2,
                    },
                },
                SsaBlock {
                    id: 1,
                    stmts: vec![Statement::Return(Some(Expr::Const(1, 32)))],
                    terminator: Terminator::Return,
                },
                SsaBlock {
                    id: 2,
                    stmts: vec![Statement::Return(Some(Expr::Const(0, 32)))],
                    terminator: Terminator::Return,
                },
            ],
            structs: vec![],
            switch_tables: vec![],
        };
        let text = emit_c(&func);
        assert!(text.contains("if ("), "got: {}", text);
        assert!(text.contains("} else {"), "got: {}", text);
    }
}
