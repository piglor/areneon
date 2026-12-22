//! The fork's declared-state layer called in this process, as the loop's native probe.
//!
//! The layer serves the same frames as the `ninjask-probe` process (`declared::wire::serve`), so everything above the link, the set
//! numbers and the ledger's gate included, is one code for both ([`InProcess`]). In this process a query costs no pipe and no other
//! process, which is what the feature rows of every policy seat need. The layers share only the format's tables, which they never write.

use std::sync::Arc;

use areneon_loop::native_probe::{Connect, Frames, InProcess, NativeProbeProcess};
use ninjask::Dex;
use ninjask::declared::{Prober, wire};

/// A native probe over layers in this process, each over the format's shared tables. `blockers` are the mechanics config's
/// `ko_blockers` (items, abilities).
#[must_use]
pub fn in_process_probe(dex: Arc<Dex>, blockers: (Vec<String>, Vec<String>)) -> NativeProbeProcess {
    let connect: Connect = Box::new(move || {
        let layer = InProcess::new(Prober::new(Arc::clone(&dex)), wire::serve);
        Ok(Box::new(layer) as Box<dyn Frames + Send>)
    });
    NativeProbeProcess::over(connect, blockers)
}
