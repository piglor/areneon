//! The pool a host plays on gives its workers a stack that holds the observation readers.

use std::hint::black_box;

use areneon_loop_py::core::{WORKER_STACK, worker_pool};

/// Touches `bytes` of stack, page by page, so a stack that is too small overflows.
#[allow(clippy::large_stack_arrays)] // the array is the point: it needs more than the default stack
fn use_stack(bytes: usize) -> usize {
    let mut block = [0u8; 6 << 20];
    for at in (0..bytes.min(block.len())).step_by(4096) {
        block[at] = 1;
    }
    black_box(&mut block)
        .iter()
        .step_by(4096)
        .map(|b| usize::from(*b))
        .sum()
}

#[test]
fn a_pool_worker_holds_more_than_the_default_two_megabytes() {
    const { assert!(WORKER_STACK >= 16 << 20) };
    let pool = worker_pool(2).expect("a pool");
    let touched = pool.install(|| use_stack(6 << 20));
    assert_eq!(touched, (6 << 20) / 4096);
}
