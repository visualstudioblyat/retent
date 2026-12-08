use clap::Parser;

#[derive(Parser)]
#[command(name = "retent", about = "A decompiler that retains what the compiler destroyed")]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(clap::Subcommand)]
enum Commands {
    /// Decompile a function by name or address
    Decompile {
        /// Path to the binary
        binary: String,
        /// Function name or 0xAddress
        target: String,
    },
    /// Discover and decompile all functions
    Sweep {
        /// Path to the binary
        binary: String,
    },
    /// Show binary metadata
    Inspect {
        /// Path to the binary
        binary: String,
    },
}

fn main() -> anyhow::Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Commands::Decompile { binary, target } => {
            println!("retent: decompile {} in {}", target, binary);
            todo!("wire up the pipeline")
        }
        Commands::Sweep { binary } => {
            println!("retent: sweep {}", binary);
            todo!("wire up the sweep")
        }
        Commands::Inspect { binary } => {
            println!("retent: inspect {}", binary);
            todo!("wire up inspect")
        }
    }
}
