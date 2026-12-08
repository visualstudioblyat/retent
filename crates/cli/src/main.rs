use std::path::Path;

fn main() -> anyhow::Result<()> {
    std::thread::Builder::new()
        .stack_size(64 * 1024 * 1024)
        .spawn(real_main)
        .expect("spawn")
        .join()
        .unwrap()
}

fn real_main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 4 {
        eprintln!("usage: retent decompile <binary> <0xaddr|name>");
        std::process::exit(1);
    }

    let binary_path = Path::new(&args[2]);
    let target = &args[3];

    // 1. Load binary + FLIRT signatures
    let binary = retent_loader::load(binary_path)?;
    let file_bytes = std::fs::read(binary_path)?;

    let mut flirt_db = retent_flirt::SignatureDb::new();
    if let Ok(libc_bytes) = std::fs::read("/usr/lib/libc.a") {
        let sigs = retent_flirt::generate_from_archive(&libc_bytes);
        eprintln!("[flirt]     {} libc signatures loaded", sigs.len());
        flirt_db.load(sigs);
    }

    // 2. Find target address (may be mid-function)
    eprintln!("[eh_frame]  {} function boundaries", binary.functions.len());
    let user_addr = if target.starts_with("0x") {
        u64::from_str_radix(&target[2..], 16)?
    } else {
        binary.symbols.iter()
            .find(|s| s.name == *target || s.name.contains(target))
            .map(|s| s.address)
            .ok_or_else(|| anyhow::anyhow!("'{}' not found", target))?
    };

    // 3. Resolve to function entry via .eh_frame boundaries
    let entry = if let Some(func) = binary.containing_function(user_addr) {
        if func.address != user_addr {
            eprintln!("[eh_frame]  0x{:x} is mid-function, resolved to entry 0x{:x} (size 0x{:x})",
                user_addr, func.address, func.size);
        }
        func.address
    } else {
        eprintln!("[eh_frame]  0x{:x} not in any known function, using as-is", user_addr);
        user_addr
    };

    // 4. Get code bytes — pass from entry point to end of file.
    // This ensures jump tables in .rodata are accessible to the decoder.
    // For ELF with identity-mapped segments (vaddr == file_offset), this works directly.
    let code = &file_bytes[entry as usize..file_bytes.len().min(entry as usize + 0x100000)];

    // 5. Build known function starts for tail call detection
    let known_starts: std::collections::BTreeSet<u64> = binary.functions.iter()
        .map(|f| f.address)
        .chain(binary.plt_map.keys().copied())
        .collect();

    // 6. Decode to IR
    let ir = retent_decode::decode_function_with_imports(code, entry, &binary.plt_map, &known_starts);
    eprintln!("[decode]    {} blocks, {} effects", ir.block_count(), ir.effect_count());

    // 5. Stack discovery
    let layout = retent_ssa::stack_discovery::discover(&ir);
    eprintln!("[stack]     {} slots, {} rejected", layout.slots.len(), layout.rejected.len());

    // 6. Build SSA
    let ssa = retent_ssa::builder::build(&ir, &layout)
        .map_err(|e| anyhow::anyhow!("SSA failed: {}", e))?;
    eprintln!("[ssa]       {} vars, {} phis", ssa.variables.len(),
        ssa.phis.iter().map(|p| p.len()).sum::<usize>());

    // 7. Decompile (type recovery + structuring)
    let config = retent_decompile::DecompileConfig::default();
    let mut symbols: std::collections::HashMap<u64, String> = binary.symbols.iter()
        .map(|s| (s.address, s.name.clone()))
        .collect();
    // Merge PLT entries so call targets resolve to import names
    for (addr, name) in &binary.plt_map {
        symbols.insert(*addr, name.clone());
    }
    eprintln!("[plt]       {} import stubs mapped", binary.plt_map.len());

    // Symbol lookup: try symbol table first, then FLIRT matching on function bytes.
    let text_section = binary.sections.iter().find(|s| s.name == ".text");
    let mut result = retent_decompile::decompile_with_strings(
        &ir, &ssa, &config,
        &|addr| {
            // 1. Known symbols (dynamic + PLT)
            if let Some(name) = symbols.get(&addr) {
                return Some(name.clone());
            }
            // 2. FLIRT signature matching
            if let Some(text) = text_section {
                if addr >= text.address && addr < text.address + text.file_size {
                    let offset = text.file_offset as usize + (addr - text.address) as usize;
                    if let Some(func_bytes) = file_bytes.get(offset..file_bytes.len().min(offset + 64)) {
                        if let Some(name) = flirt_db.match_function(func_bytes) {
                            return Some(name.to_string());
                        }
                    }
                }
            }
            None
        },
        &|addr| binary.read_cstring(addr, &file_bytes),
    );
    eprintln!("[decompile] {} params, {} locals, {} blocks",
        result.inner.params.len(), result.inner.locals.len(), result.inner.blocks.len());

    // 7b. Resolve global data symbols (stdout, stderr, optarg, etc.)
    // The plt_map contains both PLT stubs (functions) and GOT/COPY entries (data).
    // When a Load from a known address appears, replace it with the symbol name.
    let plt_map = &binary.plt_map;
    retent_decompile::condense::resolve_global_names(&mut result.inner, &|addr| {
        plt_map.get(&addr).cloned()
    });

    // 8. Emit C
    let c_output = retent_emit::emit_c(&result.inner);
    println!("{}", c_output);

    Ok(())
}

fn resolve_strings(func: &mut retent_emit::SsaFunction, binary: &retent_loader::Binary, file_bytes: &[u8]) {
    for block in &mut func.blocks {
        for stmt in &mut block.stmts {
            resolve_strings_in_stmt(stmt, binary, file_bytes);
        }
    }
}

fn resolve_strings_in_stmt(stmt: &mut retent_emit::Statement, binary: &retent_loader::Binary, file_bytes: &[u8]) {
    match stmt {
        retent_emit::Statement::Call { args, .. } => {
            for arg in args.iter_mut() {
                resolve_strings_in_expr(arg, binary, file_bytes);
            }
        }
        retent_emit::Statement::Assign { expr, .. } => {
            resolve_strings_in_expr(expr, binary, file_bytes);
        }
        retent_emit::Statement::Store { value, .. } => {
            resolve_strings_in_expr(value, binary, file_bytes);
        }
        _ => {}
    }
}

fn resolve_strings_in_expr(expr: &mut retent_emit::Expr, binary: &retent_loader::Binary, file_bytes: &[u8]) {
    match expr {
        retent_emit::Expr::Const(val, _width) => {
            let addr = *val as u64;
            if addr > 0x1000 {
                if let Some(s) = binary.read_cstring(addr, file_bytes) {
                    *expr = retent_emit::Expr::Raw(format!("\"{}\"", s));
                }
            }
        }
        retent_emit::Expr::BinOp { lhs, rhs, .. } => {
            resolve_strings_in_expr(lhs, binary, file_bytes);
            resolve_strings_in_expr(rhs, binary, file_bytes);
        }
        retent_emit::Expr::UnOp { operand, .. } => {
            resolve_strings_in_expr(operand, binary, file_bytes);
        }
        retent_emit::Expr::Load { addr, .. } => {
            resolve_strings_in_expr(addr, binary, file_bytes);
        }
        _ => {}
    }
}
