//! Throwaway instrumentation of the belief (spike branch only).
#![allow(clippy::all, clippy::pedantic)]
use std::cell::{Cell, RefCell};
use std::time::Instant;

pub const NAMES: [&str; 24] = [
    "trap_input", "read_evidence", "context", "species", "trap_exclusions", "probe_scenario", "slot_work", "move_model",
    "move_odds_integerise", "move_draws", "slot_items", "solve", "cells_integerise", "clause_columns", "clause_tables",
    "clause_marginals", "over_z", "forme_p", "marginals", "block_json", "gcd", "believe", "block_total", "unmodelled",
];
pub const fn id(name: &str) -> usize {
    let mut i = 0;
    while i < NAMES.len() {
        let (a, b) = (NAMES[i].as_bytes(), name.as_bytes());
        if a.len() == b.len() {
            let mut j = 0;
            while j < a.len() && a[j] == b[j] { j += 1; }
            if j == a.len() { return i; }
        }
        i += 1;
    }
    panic!("unknown span")
}
thread_local! {
    pub static ON: Cell<bool> = const { Cell::new(false) };
    pub static NS: [Cell<u64>; 24] = const { [const { Cell::new(0) }; 24] };
    pub static CALLS: [Cell<u64>; 24] = const { [const { Cell::new(0) }; 24] };
    pub static BITS: RefCell<std::collections::BTreeMap<&'static str, Vec<u64>>> = const { RefCell::new(std::collections::BTreeMap::new()) };
    pub static SLOTS: RefCell<Vec<String>> = const { RefCell::new(Vec::new()) };
}
pub struct Span(usize, Option<Instant>);
#[must_use]
pub fn span(at: usize) -> Span { Span(at, ON.get().then(Instant::now)) }
impl Drop for Span {
    fn drop(&mut self) {
        if let Some(t) = self.1 {
            let ns = t.elapsed().as_nanos() as u64;
            NS.with(|n| n[self.0].set(n[self.0].get() + ns));
            CALLS.with(|n| n[self.0].set(n[self.0].get() + 1));
        }
    }
}
pub fn bits(name: &'static str, value: u64) {
    if ON.get() { BITS.with(|b| b.borrow_mut().entry(name).or_default().push(value)); }
}
pub fn slot(text: impl FnOnce() -> String) {
    if ON.get() { SLOTS.with(|s| s.borrow_mut().push(text())); }
}
#[macro_export]
macro_rules! prof { ($name:literal) => { let _span = $crate::belief::prof::span(const { $crate::belief::prof::id($name) }); }; }
