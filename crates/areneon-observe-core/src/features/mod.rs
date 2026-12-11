//! The pure part of the native feature builders `probe-damage/1` and `/2` (ADR-033 section 6, step A5a, #1598): the joint
//! choice syntax the builders read, the target types of a move, and the integer arithmetic that turns a probe's damage answer
//! into a row. Ports of `damage-aware-choice.ts`, `foeTargetKind` and `rollsValue` (`damage-aware-score.ts`), `damageValues`
//! (`candidate-features.ts`). No allocation and no panic path; the query rounds themselves are the std shell's
//! (`areneon-observe::rows_driver`), which holds the JSON, the memo and the answers.

pub mod choice;
pub mod damage;
pub mod target;
