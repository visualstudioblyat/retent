use std::path::Path;
use retent_emit::{SsaFunction, SsaBlock, Param, Local, Statement, Terminator, CallTarget, CType, Expr, BinOp, emit_c};
use retent_ir::Opcode;

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 4 {
        eprintln!("usage: retent decompile <binary> <0xaddr>");
        std::process::exit(1);
    }

    let binary_path = Path::new(&args[2]);
    let target = &args[3];

    // Step 1: Load
    let binary = retent_loader::load(binary_path)?;

    // Step 2: Find entry address
    let entry = if target.starts_with("0x") {
        u64::from_str_radix(&target[2..], 16)?
    } else {
        binary.symbols.iter()
            .find(|s| s.name == *target || s.name.contains(target))
            .map(|s| s.address)
            .ok_or_else(|| anyhow::anyhow!("'{}' not found", target))?
    };

    // Step 3: Get code bytes
    let section = binary.sections.iter()
        .find(|s| entry >= s.address && entry < s.address + s.mem_size)
        .ok_or_else(|| anyhow::anyhow!("no section at 0x{:x}", entry))?;
    let file_bytes = std::fs::read(binary_path)?;
    let code = &file_bytes[section.file_offset as usize..(section.file_offset + section.file_size) as usize];

    // Step 4: Decode to IR
    let ir = retent_decode::decode_function(code, section.address);
    eprintln!("[decode] {} blocks, {} effects", ir.block_count(), ir.effect_count());

    // Step 5: Stack discovery
    let layout = retent_ssa::stack_discovery::discover(&ir);
    eprintln!("[stack]  {} slots discovered, {} rejected", layout.slots.len(), layout.rejected.len());

    // Step 6: SSA construction
    let ssa = retent_ssa::builder::build(&ir, &layout);
    match &ssa {
        Ok(out) => eprintln!("[ssa]    {} vars, {} phi nodes total",
            out.variables.len(),
            out.phis.iter().map(|p| p.len()).sum::<usize>()),
        Err(e) => eprintln!("[ssa]    FAILED: {}", e),
    }

    // Step 7: Convert to SsaFunction for emit
    let func_name = binary.symbols.iter()
        .find(|s| s.address == entry)
        .map(|s| s.name.clone())
        .unwrap_or_else(|| format!("sub_{:x}", entry));

    let ssa_func = ir_to_ssa_function(&ir, &func_name, entry);

    // Step 8: Emit C
    let c_output = retent_emit::emit_c(&ssa_func);
    println!("{}", c_output);

    Ok(())
}

/// Quick conversion from IR to SsaFunction for emit.
/// This is a simplified bridge — the decompile crate will do this properly
/// with type recovery and control flow structuring.
fn ir_to_ssa_function(ir: &retent_ir::FunctionIr, name: &str, entry: u64) -> SsaFunction {
    let is_main = name == "main";

    let params = if is_main {
        vec![
            Param { name: "argc".into(), ty: CType::I32, var: None },
            Param { name: "argv".into(), ty: CType::PtrToPtr(Box::new(CType::Char)), var: None },
        ]
    } else {
        (0..6).map(|i| Param {
            name: String::new(), // auto-names to arg0..arg5
            ty: CType::U64, var: None,
        }).collect()
    };

    let return_type = if is_main {
        CType::I32
    } else {
        CType::U64
    };

    // Convert IR blocks to SsaBlocks with Statements
    let blocks: Vec<SsaBlock> = ir.blocks.iter().map(|block| {
        let mut stmts = Vec::new();
        let mut terminator = Terminator::Return(None);

        for eff in &block.effects {
            match eff.opcode {
                Opcode::Return => {
                    terminator = Terminator::Return(None);
                }
                Opcode::Branch => {
                    if !block.successors.is_empty() {
                        terminator = Terminator::Goto(block.successors[0]);
                    }
                }
                Opcode::CondBranch => {
                    if block.successors.len() >= 2 {
                        terminator = Terminator::Branch {
                            cond: Expr::Var(format!("v{}", eff.operands[0])),
                            then_block: block.successors[0],
                            else_block: block.successors[1],
                        };
                    }
                }
                Opcode::Call => {
                    let target_addr = (eff.operands[0] as u64) | ((eff.operands[1] as u64) << 32);
                    let target_name = if target_addr != 0 {
                        CallTarget::Direct(format!("sub_{:x}", target_addr))
                    } else {
                        CallTarget::Indirect(Expr::Var(format!("v{}", eff.operands[0])))
                    };
                    stmts.push(Statement::Call {
                        result: Some(format!("v{}", eff.result)),
                        target: target_name,
                        args: Vec::new(),
                    });
                }
                Opcode::Store => {
                    stmts.push(Statement::Assign {
                        dst: format!("*(uint{}_t*)(v{})", eff.width, eff.operands[0]),
                        src: Expr::Var(format!("v{}", eff.operands[1])),
                    });
                }
                Opcode::Load => {
                    stmts.push(Statement::Assign {
                        dst: format!("v{}", eff.result),
                        src: Expr::Var(format!("*(uint{}_t*)(v{})", eff.width, eff.operands[0])),
                    });
                }
                Opcode::Opaque => {
                    stmts.push(Statement::Assign {
                        dst: format!("v{}", eff.result),
                        src: Expr::Var("__opaque()".into()),
                    });
                }
                _ => {
                    let op_str = format!("{:?}", eff.opcode).to_lowercase();
                    stmts.push(Statement::Assign {
                        dst: format!("v{}", eff.result),
                        src: Expr::BinOp {
                            op: BinOp::Add, // simplified
                            left: Box::new(Expr::Var(format!("v{}", eff.operands[0]))),
                            right: Box::new(Expr::Var(format!("v{}", eff.operands[1]))),
                        },
                    });
                }
            }
        }

        SsaBlock {
            id: block.id,
            phis: Vec::new(),
            stmts,
            terminator,
        }
    }).collect();

    SsaFunction {
        name: name.to_string(),
        entry,
        return_type,
        params,
        locals: Vec::new(),
        blocks,
        structs: Vec::new(),
    }
}

