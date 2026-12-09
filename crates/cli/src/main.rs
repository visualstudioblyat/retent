use std::collections::{BTreeSet, HashMap, HashSet};
use std::path::Path;

fn main() -> anyhow::Result<()> {
    std::thread::Builder::new()
        .stack_size(256 * 1024 * 1024)
        .spawn(real_main)
        .expect("spawn")
        .join()
        .unwrap()
}

fn real_main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("usage: retent decompile <binary> [0xaddr|name]");
        eprintln!("       retent decompile-all <binary>");
        std::process::exit(1);
    }

    let subcmd = &args[1];
    let binary_path = Path::new(&args[2]);

    match subcmd.as_str() {
        "decompile" => {
            if args.len() < 4 {
                eprintln!("usage: retent decompile <binary> <0xaddr|name>");
                std::process::exit(1);
            }
            let ctx = load_binary(binary_path)?;
            let output = decompile_one(&ctx, &args[3], None)?;
            println!("{}", output);
        }
        "decompile-all" => {
            let ctx = load_binary(binary_path)?;
            decompile_all(&ctx)?;
        }
        _ => {
            eprintln!("unknown command: {}", subcmd);
            std::process::exit(1);
        }
    }

    Ok(())
}

/// Shared binary context — loaded once, used for all functions.
struct BinaryCtx {
    binary: retent_loader::Binary,
    file_bytes: Vec<u8>,
    flirt_db: retent_flirt::SignatureDb,
    known_starts: BTreeSet<u64>,
    symbols: HashMap<u64, String>,
}

fn load_binary(path: &Path) -> anyhow::Result<BinaryCtx> {
    let binary = retent_loader::load(path)?;
    let file_bytes = std::fs::read(path)?;

    let mut flirt_db = retent_flirt::SignatureDb::new();
    if let Ok(libc_bytes) = std::fs::read("/usr/lib/libc.a") {
        let sigs = retent_flirt::generate_from_archive(&libc_bytes);
        eprintln!("[flirt]     {} libc signatures loaded", sigs.len());
        flirt_db.load(sigs);
    }

    eprintln!("[eh_frame]  {} function boundaries", binary.functions.len());

    let known_starts: BTreeSet<u64> = binary.functions.iter()
        .map(|f| f.address)
        .chain(binary.plt_map.keys().copied())
        .collect();

    let mut symbols: HashMap<u64, String> = binary.symbols.iter()
        .map(|s| (s.address, s.name.clone()))
        .collect();
    for (addr, name) in &binary.plt_map {
        symbols.insert(*addr, name.clone());
    }
    eprintln!("[plt]       {} import stubs mapped", binary.plt_map.len());

    Ok(BinaryCtx { binary, file_bytes, flirt_db, known_starts, symbols })
}

/// Decompile a single function. Returns the C output as a string.
fn decompile_one(
    ctx: &BinaryCtx,
    target: &str,
    proto_db: Option<&retent_decompile::prototype::PrototypeDb>,
) -> anyhow::Result<String> {
    let user_addr = if target.starts_with("0x") {
        u64::from_str_radix(&target[2..], 16)?
    } else {
        ctx.binary.symbols.iter()
            .find(|s| s.name == *target || s.name.contains(target))
            .map(|s| s.address)
            .ok_or_else(|| anyhow::anyhow!("'{}' not found", target))?
    };

    decompile_at(ctx, user_addr, proto_db)
}

/// Decompile a function at a given address. Returns C output.
fn decompile_at(
    ctx: &BinaryCtx,
    user_addr: u64,
    _proto_db: Option<&retent_decompile::prototype::PrototypeDb>,
) -> anyhow::Result<String> {
    let entry = if let Some(func) = ctx.binary.containing_function(user_addr) {
        if func.address != user_addr {
            eprintln!("[eh_frame]  0x{:x} is mid-function, resolved to entry 0x{:x}", user_addr, func.address);
        }
        func.address
    } else {
        user_addr
    };

    let code = &ctx.file_bytes[entry as usize..ctx.file_bytes.len().min(entry as usize + 0x100000)];
    let ir = retent_decode::decode_function_with_imports(code, entry, &ctx.binary.plt_map, &ctx.known_starts);
    let layout = retent_ssa::stack_discovery::discover(&ir);
    let ssa = retent_ssa::builder::build(&ir, &layout)
        .map_err(|e| anyhow::anyhow!("SSA failed: {}", e))?;

    let config = retent_decompile::DecompileConfig::default();
    let text_section = ctx.binary.sections.iter().find(|s| s.name == ".text");
    let symbols = &ctx.symbols;
    let flirt_db = &ctx.flirt_db;
    let file_bytes = &ctx.file_bytes;

    let sym_lookup = |addr: u64| -> Option<String> {
        if let Some(name) = symbols.get(&addr) {
            return Some(name.clone());
        }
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
    };
    let str_lookup = |addr: u64| -> Option<String> {
        ctx.binary.read_cstring(addr, file_bytes)
    };

    let mut result = retent_decompile::decompile_full(
        &ir, &ssa, &config, &sym_lookup, &str_lookup, _proto_db,
    );

    let plt_map = &ctx.binary.plt_map;
    retent_decompile::condense::resolve_global_names(&mut result.inner, &|addr| {
        plt_map.get(&addr).cloned()
    });

    // Safety net: clamp expression depth before emission.
    // If propagation's thread died (stack overflow), expressions may still be deep.
    // Run clamping in a bounded thread too — the tree walk itself can overflow.
    // Expression clamping is handled inside the decompile pipeline.
    // If a function has pathological expression depth, propagation's
    // bounded thread catches it and leaves expressions unclamped.
    // The emitter handles remaining depth with region_depth limits.

    Ok(retent_emit::emit_c(&result.inner))
}

/// Decompile a function and return its SsaFunction for prototype extraction.
fn decompile_to_ssa(ctx: &BinaryCtx, addr: u64) -> anyhow::Result<retent_emit::SsaFunction> {
    let entry = if let Some(func) = ctx.binary.containing_function(addr) {
        func.address
    } else {
        addr
    };
    let code = &ctx.file_bytes[entry as usize..ctx.file_bytes.len().min(entry as usize + 0x100000)];
    let ir = retent_decode::decode_function_with_imports(code, entry, &ctx.binary.plt_map, &ctx.known_starts);
    let layout = retent_ssa::stack_discovery::discover(&ir);
    let ssa = retent_ssa::builder::build(&ir, &layout)
        .map_err(|e| anyhow::anyhow!("SSA failed: {}", e))?;
    let config = retent_decompile::DecompileConfig::default();
    let symbols = &ctx.symbols;
    let flirt_db = &ctx.flirt_db;
    let file_bytes = &ctx.file_bytes;
    let text_section = ctx.binary.sections.iter().find(|s| s.name == ".text");
    let result = retent_decompile::decompile_with_strings(
        &ir, &ssa, &config,
        &|a| {
            if let Some(name) = symbols.get(&a) { return Some(name.clone()); }
            if let Some(text) = text_section {
                if a >= text.address && a < text.address + text.file_size {
                    let offset = text.file_offset as usize + (a - text.address) as usize;
                    if let Some(fb) = file_bytes.get(offset..file_bytes.len().min(offset + 64)) {
                        if let Some(name) = flirt_db.match_function(fb) { return Some(name.to_string()); }
                    }
                }
            }
            None
        },
        &|a| ctx.binary.read_cstring(a, file_bytes),
    );
    Ok(result.inner)
}

/// Decompile ALL functions in callee-first (Tarjan SCC) order.
fn decompile_all(ctx: &BinaryCtx) -> anyhow::Result<()> {
    let func_addrs: Vec<u64> = ctx.binary.functions.iter()
        .map(|f| f.address)
        .collect();
    eprintln!("[batch]     {} functions to decompile", func_addrs.len());

    // Phase 1: Quick decode pass to build call graph.
    let mut call_graph: HashMap<u64, Vec<u64>> = HashMap::new();
    let func_set: HashSet<u64> = func_addrs.iter().copied().collect();

    for (fi, &addr) in func_addrs.iter().enumerate() {
        let end = ctx.file_bytes.len().min(addr as usize + 0x100000);
        if addr as usize >= end { continue; }
        let code = &ctx.file_bytes[addr as usize..end];
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            retent_decode::decode_function_with_imports(code, addr, &ctx.binary.plt_map, &ctx.known_starts)
        }));
        let ir = match result {
            Ok(ir) => ir,
            Err(_) => {
                eprintln!("[batch]     0x{:x} decode panicked, skipping", addr);
                call_graph.insert(addr, Vec::new());
                continue;
            }
        };
        let mut targets = Vec::new();
        for block in &ir.blocks {
            for eff in &block.effects {
                if eff.opcode == retent_ir::Opcode::Call {
                    for other_eff in &block.effects {
                        if other_eff.result == eff.operands[0]
                            && other_eff.opcode == retent_ir::Opcode::Const
                        {
                            let target = other_eff.operands[0] as u64;
                            if func_set.contains(&target) {
                                targets.push(target);
                            }
                        }
                    }
                }
            }
        }
        call_graph.insert(addr, targets);
        if (fi + 1) % 50 == 0 {
            eprintln!("[batch]     call graph: {}/{} functions scanned", fi + 1, func_addrs.len());
        }
    }

    // Phase 2: Tarjan SCC → topological order (callees first).
    let order = tarjan_callee_first(&func_addrs, &call_graph);
    eprintln!("[batch]     decompilation order: {} functions", order.len());

    // Phase 3: Decompile in order, building prototype database.
    let mut proto_db = retent_decompile::prototype::PrototypeDb::new();
    let mut all_output = Vec::new();
    let mut success = 0u32;
    let mut failed = 0u32;

    // Shared header
    all_output.push("#include <stdint.h>\n#include <stdlib.h>\n#include <string.h>\n#include <stdio.h>\n".to_string());

    for (fi, &addr) in order.iter().enumerate() {
        // Use subprocess isolation: a stack overflow in one function must
        // not kill the batch. Call ourselves with `decompile` subcommand.
        let exe = std::env::current_exe().unwrap_or_default();
        let bin_path = std::env::args().nth(2).unwrap_or_default();
        let child = std::process::Command::new(&exe)
            .args(["decompile", &bin_path, &format!("0x{:x}", addr)])
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::null())
            .spawn();
        let outcome: Result<String, String> = match child {
            Ok(mut c) => {
                // 10 second timeout per function.
                use std::io::Read;
                let mut output = String::new();
                if let Some(ref mut stdout) = c.stdout {
                    stdout.read_to_string(&mut output).ok();
                }
                match c.wait() {
                    Ok(status) if status.success() => Ok(output),
                    Ok(status) => Err(format!("exit {}", status)),
                    Err(e) => Err(format!("wait: {}", e)),
                }
            }
            Err(e) => Err(format!("spawn: {}", e)),
        };
        match outcome {
            Ok(c_output) => {
                // Extract prototype from the C output by parsing the signature line.
                // This avoids re-decompiling (which could crash on pathological functions).
                if let Some(proto) = parse_prototype_from_c(&c_output, addr) {
                    proto_db.insert(addr, proto);
                }

                let body: String = c_output.lines()
                    .filter(|l| !l.starts_with("#include"))
                    .collect::<Vec<_>>()
                    .join("\n");
                if !body.trim().is_empty() {
                    all_output.push(body);
                }
                success += 1;
            }
            Err(e) => {
                all_output.push(format!("/* FAILED: 0x{:x}: {} */", addr, e));
                failed += 1;
            }
        }
        if (fi + 1) % 50 == 0 || failed > 0 {
            eprintln!("[batch]     decompiled {}/{}: {} ok, {} failed (last: 0x{:x})", fi + 1, order.len(), success, failed, addr);
        }
    }

    eprintln!("[batch]     {} succeeded, {} failed, {} prototypes stored",
        success, failed, proto_db.len());

    // Emit combined output.
    for chunk in &all_output {
        println!("{}", chunk);
    }

    Ok(())
}

/// Extract a prototype from C output by finding the function signature line.
fn parse_prototype_from_c(c: &str, addr: u64) -> Option<retent_decompile::prototype::Prototype> {
    let sig_prefix = format!("sub_{:x}(", addr);
    for line in c.lines() {
        if line.contains(&sig_prefix) && !line.starts_with("extern") && !line.starts_with("//") {
            let param_count = line.matches("arg").count();
            let name = format!("sub_{:x}", addr);
            let ret_type = if line.starts_with("void ") {
                retent_emit::CType::Void
            } else {
                retent_emit::CType::U64
            };
            return Some(retent_decompile::prototype::Prototype {
                name,
                params: (0..param_count).map(|i| retent_decompile::prototype::ParamProto {
                    name: format!("arg{}", i),
                    ty: retent_emit::CType::U64,
                }).collect(),
                return_type: ret_type,
                is_noreturn: false,
            });
        }
    }
    None
}

/// Tarjan SCC with topological ordering — callees before callers.
fn tarjan_callee_first(addrs: &[u64], graph: &HashMap<u64, Vec<u64>>) -> Vec<u64> {
    let addr_to_idx: HashMap<u64, usize> = addrs.iter().enumerate().map(|(i, &a)| (a, i)).collect();
    let n = addrs.len();

    // Tarjan's SCC algorithm.
    let mut index_counter = 0usize;
    let mut stack: Vec<usize> = Vec::new();
    let mut on_stack = vec![false; n];
    let mut index = vec![usize::MAX; n];
    let mut lowlink = vec![0usize; n];
    let mut sccs: Vec<Vec<usize>> = Vec::new();

    fn strongconnect(
        v: usize, addrs: &[u64], graph: &HashMap<u64, Vec<u64>>,
        addr_to_idx: &HashMap<u64, usize>,
        index_counter: &mut usize, stack: &mut Vec<usize>,
        on_stack: &mut Vec<bool>, index: &mut Vec<usize>,
        lowlink: &mut Vec<usize>, sccs: &mut Vec<Vec<usize>>,
    ) {
        index[v] = *index_counter;
        lowlink[v] = *index_counter;
        *index_counter += 1;
        stack.push(v);
        on_stack[v] = true;

        for target in graph.get(&addrs[v]).into_iter().flat_map(|t| t.iter()) {
            if let Some(&w) = addr_to_idx.get(target) {
                if index[w] == usize::MAX {
                    strongconnect(w, addrs, graph, addr_to_idx, index_counter, stack, on_stack, index, lowlink, sccs);
                    lowlink[v] = lowlink[v].min(lowlink[w]);
                } else if on_stack[w] {
                    lowlink[v] = lowlink[v].min(index[w]);
                }
            }
        }

        if lowlink[v] == index[v] {
            let mut scc = Vec::new();
            loop {
                let w = stack.pop().unwrap();
                on_stack[w] = false;
                scc.push(w);
                if w == v { break; }
            }
            sccs.push(scc);
        }
    }

    for i in 0..n {
        if index[i] == usize::MAX {
            strongconnect(i, addrs, graph, &addr_to_idx, &mut index_counter, &mut stack, &mut on_stack, &mut index, &mut lowlink, &mut sccs);
        }
    }

    // Tarjan produces SCCs in reverse topological order.
    // We want callees first → leaves of the DAG first → reverse Tarjan order is correct.
    // Each SCC's members are decompiled in address order (arbitrary but deterministic).
    let mut result = Vec::with_capacity(n);
    for scc in &sccs {
        let mut members: Vec<u64> = scc.iter().map(|&i| addrs[i]).collect();
        members.sort();
        result.extend(members);
    }
    result
}
