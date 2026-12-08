use std::path::Path;

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("usage: retent decompile <binary> <function_name_or_0xaddr>");
        std::process::exit(1);
    }

    let binary_path = Path::new(&args[2]);
    let target = &args[3];

    // Step 1: Load
    eprintln!("[1/4] Loading {}...", binary_path.display());
    let binary = retent_loader::load(binary_path)?;
    eprintln!("       {} format, {} arch, {} symbols, {} sections",
        format!("{:?}", binary.format), format!("{:?}", binary.architecture),
        binary.symbols.len(), binary.sections.len());

    // Step 2: Find the function
    let entry = if target.starts_with("0x") {
        u64::from_str_radix(&target[2..], 16)?
    } else {
        // Search symbols for the name
        binary.symbols.iter()
            .find(|s| s.name == *target)
            .map(|s| s.address)
            .or_else(|| {
                // Try matching partial names
                binary.symbols.iter()
                    .find(|s| s.name.contains(target))
                    .map(|s| s.address)
            })
            .ok_or_else(|| anyhow::anyhow!("function '{}' not found in {} symbols", target, binary.symbols.len()))?
    };
    eprintln!("[2/4] Function at 0x{:x}", entry);

    // Step 3: Find the code section containing this address
    let section = binary.sections.iter()
        .find(|s| entry >= s.address && entry < s.address + s.mem_size)
        .ok_or_else(|| anyhow::anyhow!("no section contains address 0x{:x}", entry))?;
    
    // Read the section bytes from the file
    let file_bytes = std::fs::read(binary_path)?;
    let code_start = section.file_offset as usize;
    let code_end = code_start + section.file_size as usize;
    if code_end > file_bytes.len() {
        anyhow::bail!("section extends beyond file");
    }
    let code = &file_bytes[code_start..code_end];
    let base = section.address;

    eprintln!("[3/4] Decoding from section '{}' (0x{:x}, {} bytes)...", section.name, base, code.len());

    // Step 4: Decode
    let ir = retent_decode::decode_function(code, base, entry);
    eprintln!("       {} blocks, {} effects", ir.block_count(), ir.effect_count());

    // Print raw IR for now — full pipeline comes when decompile crate is wired
    println!("// retent decompile {} @ 0x{:x}", target, entry);
    println!("// {} blocks, {} effects", ir.block_count(), ir.effect_count());
    println!();
    for block in &ir.blocks {
        println!("block_{} (0x{:x}):", block.id, block.address);
        for eff in &block.effects {
            println!("  v{} = {:?} [{}bit] (v{}, v{})",
                eff.result, eff.opcode, eff.width, eff.operands[0], eff.operands[1]);
        }
        if !block.successors.is_empty() {
            println!("  -> {:?}", block.successors);
        }
        println!();
    }

    Ok(())
}
