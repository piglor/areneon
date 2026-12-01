//! The `bit-equality` command (see `areneon_observe::cli`).

use std::path::PathBuf;
use std::process::ExitCode;

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let root = std::env::var_os("ARENEON_ROOT").map_or_else(|| PathBuf::from("."), PathBuf::from);
    ExitCode::from(areneon_observe::cli::run(
        &args,
        &root,
        &mut std::io::stdout(),
        &mut std::io::stderr(),
    ))
}
