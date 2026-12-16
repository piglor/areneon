//! The binding: the methods of `areneon_loop::host::EXPORTS` on a Python class, and nothing else. Every body is
//! a call into [`crate::core`] or the host; `tests/surface.rs` holds the method names to the allowlist.

use areneon_loop::host::{EXPORTS, Host};
use pyo3::create_exception;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;

use crate::core::{
    PlanRow, PortEngine, RowTuple, Setup, SetupError, TensorTuple, encoder_setup, row_tuple,
    stats_pairs, tensor_tuple,
};

create_exception!(
    areneon_loop_py,
    HostError,
    PyRuntimeError,
    "A call did not fit the half-wave's state, or the attempt failed as a whole."
);

fn failed(error: &areneon_loop::host::HostError) -> PyErr {
    HostError::new_err(error.to_string())
}

fn refused(error: &SetupError) -> PyErr {
    PyValueError::new_err(error.to_string())
}

/// Two half-waves over one plan on the Ninjask engine. Driven from one thread: `advance` and `apply` return at
/// once, `wait` releases the GIL.
///
/// `encoder` is `(root, config JSON, team sets JSON, candidate budget)`: with it every parked policy row is encoded
/// into the half-wave's row buffers (`row_tensors`, and each `rows` tuple's place) and the records carry the row's
/// whole-query digest; the record must be `closed` or `open`. Without it no rows are encoded.
///
/// `damage_aware` is the native `damage-aware@v3` seat's configuration (JSON text, `core::damage_maker`): the plan may then seat
/// it (seat kind 3). It fails closed without the seat's admission record: a `ValueError` naming the admission.
///
/// `priors_dir` is the attempt's `rescore-priors/<attempt>/` directory: the host then leaves the probabilities its policy played with
/// for a deterministic sample of its policy decisions in a file of its own there (`native-priors/1`, read by the re-score). Without
/// it no sidecar is written.
#[pyclass(name = "Host", module = "areneon_loop_py", unsendable)]
struct PyHost {
    host: Host<PortEngine>,
}

#[pymethods]
impl PyHost {
    #[new]
    #[pyo3(signature = (dex_path, teams, plan, slots, threads, max_turns, policy_id, record="null", argmax=true, truncation_min_ppm=None, buckets=None, encoder=None, damage_aware=None, priors_dir=None))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        dex_path: String,
        teams: Vec<String>,
        plan: Vec<PlanRow>,
        slots: usize,
        threads: usize,
        max_turns: u32,
        policy_id: String,
        record: &str,
        argmax: bool,
        truncation_min_ppm: Option<u32>,
        buckets: Option<Vec<(u32, u32)>>,
        encoder: Option<(String, String, String, usize)>,
        damage_aware: Option<&str>,
        priors_dir: Option<String>,
    ) -> PyResult<Self> {
        let host = Setup {
            dex_path,
            teams,
            plan,
            slots,
            threads,
            max_turns,
            policy_id,
            record: record.to_owned(),
            argmax,
            truncation_min_ppm,
            buckets,
            encoder: encoder.map(encoder_setup),
            priors_dir,
        }
        .build_with(damage_aware)
        .map_err(|e| refused(&e))?;
        Ok(Self { host })
    }

    fn advance(&mut self, half: usize) -> PyResult<bool> {
        self.host.advance(half).map_err(|e| failed(&e))
    }

    fn wait(&mut self, py: Python<'_>, half: usize) -> PyResult<(usize, usize, usize)> {
        let waited = py.detach(|| self.host.wait(half)).map_err(|e| failed(&e))?;
        Ok((waited.rows, waited.answer_len, waited.live))
    }

    fn rows(&self, half: usize) -> PyResult<Vec<RowTuple>> {
        let rows = self.host.rows(half).map_err(|e| failed(&e))?;
        Ok(rows.iter().map(row_tuple).collect())
    }

    /// The address and length of the first values of the pinned buffer to fill with the rows' probabilities.
    fn answers(&mut self, half: usize) -> PyResult<(usize, usize)> {
        let answers = self.host.answers(half).map_err(|e| failed(&e))?;
        Ok((answers.as_ptr() as usize, answers.len()))
    }

    /// The address and capacity (in float32 values) of the half-wave's buffer, fixed for the host's life.
    fn buffer(&self, half: usize) -> PyResult<(usize, usize)> {
        let handle = self.host.buffer(half).map_err(|e| failed(&e))?;
        Ok((handle.address, handle.capacity))
    }

    /// The row buffers of the half-wave (address, capacity, stride, indexing): fixed for the host's life; an error
    /// when the configuration encodes no rows.
    fn row_tensors(&self, half: usize) -> PyResult<Vec<TensorTuple>> {
        let tensors = self.host.row_tensors(half).map_err(|e| failed(&e))?;
        Ok(tensors.iter().map(tensor_tuple).collect())
    }

    fn apply(&mut self, half: usize) -> PyResult<()> {
        self.host.apply(half).map_err(|e| failed(&e))
    }

    /// The finished games' records as JCS JSON text, emptying the list.
    fn take_records(&mut self) -> Vec<String> {
        self.host
            .take_records()
            .iter()
            .map(|r| r.to_json().jcs())
            .collect()
    }

    fn stats(&self) -> Vec<(&'static str, u64)> {
        stats_pairs(self.host.stats())
    }

    /// The damage-aware seats of the finished games as JCS JSON text, by plan index and seat: the scorer's counts, the probe routing
    /// and the shadow check. Integers and words only; complete once both half-waves have retired.
    fn seat_reports(&self) -> Vec<String> {
        self.host
            .seat_reports()
            .iter()
            .map(|r| r.to_json().jcs())
            .collect()
    }
}

#[pymodule]
fn areneon_loop_py(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyHost>()?;
    m.add("HostError", m.py().get_type::<HostError>())?;
    m.add("EXPORTS", EXPORTS.to_vec())?;
    Ok(())
}
