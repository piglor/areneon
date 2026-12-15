//! The Python-free game worker process (ADR-034 section 1). All of it is `areneon_loop_py::worker`.

fn main() {
    std::process::exit(areneon_loop_py::worker::run_process());
}
