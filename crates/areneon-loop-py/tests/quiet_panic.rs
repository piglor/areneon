//! A panic in the worker says one fixed sentence on stderr: the engine's own message can hold a set.

use std::process::Command;

use areneon_loop_py::worker::{PANICKED, quiet_panics};

const CHILD: &str = "ARENEON_QUIET_PANIC_CHILD";
const SET: &str = "Pikachu @ Light Ball";

#[test]
fn a_panic_prints_no_word_of_its_message() {
    if std::env::var_os(CHILD).is_some() {
        quiet_panics();
        assert!(
            std::thread::spawn(|| panic!("no such set: {SET}"))
                .join()
                .is_err()
        );
        return;
    }
    let child = Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "a_panic_prints_no_word_of_its_message",
            "--nocapture",
        ])
        .env(CHILD, "1")
        .output()
        .unwrap();
    assert!(child.status.success());
    let said = String::from_utf8_lossy(&child.stderr);
    assert!(said.contains(PANICKED), "{said}");
    assert!(!said.contains(SET), "{said}");
}
