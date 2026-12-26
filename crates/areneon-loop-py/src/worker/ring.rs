//! The ring client: a [`PolicyPort`] over the `ring/1` shared-memory object (ADR-034 section 2,
//! `docs/architecture/native-inference-ring.md`).
//!
//! The client writes a parked half-wave's rows into the ring's sections, one copy per section for the row table and the
//! eight tensor blocks, publishes them (`live_rows`, then `req_seq` with a Release store), wakes the service once, waits
//! for each section's `done_seq` in the order of the spec (load with Acquire; else `poll`; on a wake drain, then
//! re-read), and reads each section's probabilities with one copy. The object is reached through [`Backing`] (the real
//! one is the `MAP_SHARED` mapping of `ring_sys.rs`, with atomic control words) and the eventfds through [`Wakeups`];
//! `ring_sys.rs` holds the only `unsafe` code and `ring_layout.rs` the byte layout.
//!
//! Fail closed: any header difference, row that does not fit its section, non-finite or out-of-range probability,
//! sequence that moves wrongly, `status` of 1, stopped service, vanished service or wake timeout fails the attempt of
//! the worker with a rule, never a value. The ring carries only what `RowArena::tensors` holds.
//!
//! Temperature: `ring/1` carries none; the service samples at 1.0. A request at any other `temperature_ppm` is refused
//! by [`PolicyPort::accepts_temperature`] before the first game (and again in `infer`), never played at the service's.

use std::collections::BTreeMap;
use std::io;
use std::time::{Duration, Instant};

/// A monotonic clock: the time since some fixed start. Production reads `Instant`; tests inject a fake one.
pub type Clock = Box<dyn Fn() -> Duration>;

/// The real clock.
#[must_use]
pub fn real_clock() -> Clock {
    let start = Instant::now();
    Box::new(move || start.elapsed())
}

use areneon_loop::encode::RowTensor;
use areneon_loop::engine::Role;
use areneon_loop::host::RowInfo;
use areneon_loop::json::Json;

use super::policy::{Batch, PolicyPort, PortError};
use super::ring_layout::{
    C_DONE_SEQ, C_LIVE_ROWS, C_REQ_SEQ, C_STATUS, G_SERVICE_STATE, G_WORKER_STATE, Layout,
    MAX_TENSORS, MON_TENSORS, N_TENSORS, ROW_META_SIZE, RingParams, SERVICE_READY, SERVICE_STOPPED,
    STATUS_OK, Section, TENSOR_DTYPE, TENSOR_NAMES, TENSOR_PER_CANDIDATE, dtype_bytes,
};
use super::ring_sys::{ArenaView, views};

/// How long a wait may go without progress (the spec's wake timeout).
pub const WAKE_TIMEOUT: Duration = Duration::from_secs(30);

/// The shared object: bytes, and the control words as atomics (Release stores, Acquire loads).
pub trait Backing {
    fn size(&self) -> u64;
    /// # Errors
    /// The range lies outside the object.
    fn read_bytes(&self, offset: u64, buf: &mut [u8]) -> io::Result<()>;
    /// # Errors
    /// The range lies outside the object.
    fn write_bytes(&self, offset: u64, buf: &[u8]) -> io::Result<()>;
    /// An Acquire load of the 8-byte word at `offset`.
    ///
    /// # Errors
    /// The word lies outside the object or is misaligned.
    fn load_u64(&self, offset: u64) -> io::Result<u64>;
    /// A Release store of the 8-byte word at `offset`.
    ///
    /// # Errors
    /// The word lies outside the object or is misaligned.
    fn store_u64(&self, offset: u64, value: u64) -> io::Result<()>;
    /// An Acquire load of the 4-byte word at `offset`.
    ///
    /// # Errors
    /// The word lies outside the object or is misaligned.
    fn load_u32(&self, offset: u64) -> io::Result<u32>;
    /// A Release store of the 4-byte word at `offset`.
    ///
    /// # Errors
    /// The word lies outside the object or is misaligned.
    fn store_u32(&self, offset: u64, value: u32) -> io::Result<()>;
}

/// What a wait found.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WaitEvent {
    /// The `done` eventfd was readable and has been drained: re-read the control words.
    Woken,
    Timeout,
    /// The service's pidfd is readable: it exited.
    ServiceGone,
}

/// The two eventfds (and the liveness descriptor): a wake is a hint, the control words are the truth.
pub trait Wakeups {
    /// Write 1 to the `req` eventfd (after the control words were stored).
    ///
    /// # Errors
    /// The write failed.
    fn wake_req(&mut self) -> io::Result<()>;
    /// Block until the `done` eventfd or the service's pidfd is readable, or `timeout`; a readable `done` is drained.
    ///
    /// # Errors
    /// The wait failed.
    fn wait(&mut self, timeout: Duration) -> io::Result<WaitEvent>;
}

fn refuse<T>(rule: &str) -> Result<T, PortError> {
    Err(PortError(rule.to_owned()))
}

/// `ring/1` carries no temperature: the service samples its softmax at 1.0, so a request at any other temperature
/// cannot be honoured and is refused rather than played at the service's.
const TEMPERATURE_RULE: &str = "the ring policy plays at temperature 1.0 only: ring/1 carries no temperature, so a tempered request is refused";

fn check_temperature(temperature_ppm: u32) -> Result<(), PortError> {
    if temperature_ppm == 1_000_000 {
        Ok(())
    } else {
        refuse(TEMPERATURE_RULE)
    }
}

fn io_error(_: io::Error) -> PortError {
    PortError("the ring object cannot be read or written".to_owned())
}

/// The ring-backed policy of one worker.
pub struct RingPolicy<B: Backing, W: Wakeups> {
    backing: B,
    wakes: W,
    params: RingParams,
    layout: Option<Layout>,
    /// Per section, the last published `req_seq`.
    seq: Vec<u64>,
    environment: Json,
    replays: u64,
    timeout: Duration,
    clock: Clock,
}

/// One section's request of a round: the rows it holds.
struct Request<'a> {
    section: usize,
    /// Each row with the place of its batch.
    rows: &'a [(usize, &'a RowInfo)],
}

impl<B: Backing, W: Wakeups> RingPolicy<B, W> {
    /// A client for a ring of `params` (its strides are filled in by [`PolicyPort::ready`] from the arena). The object
    /// is not touched until then.
    #[must_use]
    pub fn new(backing: B, wakes: W, params: RingParams, environment: Json) -> Self {
        Self {
            backing,
            wakes,
            params,
            layout: None,
            seq: Vec::new(),
            environment,
            replays: 0,
            timeout: WAKE_TIMEOUT,
            clock: real_clock(),
        }
    }

    /// The clock the timeouts are measured with (tests inject a fake one).
    #[must_use]
    pub fn with_clock(mut self, clock: Clock) -> Self {
        self.clock = clock;
        self
    }

    /// The wake timeout (tests shorten it).
    #[must_use]
    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }

    fn layout(&self) -> Result<&Layout, PortError> {
        self.layout.as_ref().map_or_else(
            || refuse("the ring was not opened before the first batch"),
            Ok,
        )
    }

    /// Validate the whole static region against the parameters, then wait for the service to be ready.
    fn open(&mut self) -> Result<(), PortError> {
        let layout = self
            .params
            .layout()
            .map_err(|e| PortError(e.0.to_owned()))?;
        let expected = self
            .params
            .static_image()
            .map_err(|e| PortError(e.0.to_owned()))?;
        if self.backing.size() != layout.file_size {
            return refuse("the ring object's size differs from the one computed for this worker");
        }
        let mut found = vec![0_u8; expected.len()];
        self.backing.read_bytes(0, &mut found).map_err(io_error)?;
        if found != expected {
            return refuse(
                "the ring header differs from the one computed for this worker (encoder, layout, strides, buckets or offsets)",
            );
        }
        let mut seq = Vec::new();
        for s in &layout.sections {
            let req = self
                .backing
                .load_u64(s.control_offset + C_REQ_SEQ)
                .map_err(io_error)?;
            let done = self
                .backing
                .load_u64(s.control_offset + C_DONE_SEQ)
                .map_err(io_error)?;
            if req != done {
                return refuse("a ring section has a request pending at start-up");
            }
            seq.push(req);
        }
        self.seq = seq;
        self.wait_ready(&layout)?;
        self.layout = Some(layout);
        Ok(())
    }

    fn service_state(&self, layout: &Layout) -> Result<u32, PortError> {
        self.backing
            .load_u32(layout.control_offset + G_SERVICE_STATE)
            .map_err(io_error)
    }

    fn wait_ready(&mut self, layout: &Layout) -> Result<(), PortError> {
        let started = (self.clock)();
        loop {
            match self.service_state(layout)? {
                SERVICE_READY => return Ok(()),
                SERVICE_STOPPED => return refuse("the inference service stopped"),
                _ => {}
            }
            let left = self
                .timeout
                .saturating_sub((self.clock)().saturating_sub(started));
            if left.is_zero() {
                return refuse("the inference service was not ready in time");
            }
            // the service has no wake for its own start-up: a short wait, then the word is read again
            match self
                .wakes
                .wait(left.min(Duration::from_millis(10)))
                .map_err(io_error)?
            {
                WaitEvent::ServiceGone => return refuse("the inference service exited"),
                WaitEvent::Woken | WaitEvent::Timeout => {}
            }
        }
    }

    /// Fill a section's row table and tensor blocks (from `meta_offset` to `probs_offset`) for its rows.
    fn pack(
        &self,
        section: &Section,
        rows: &[(usize, &RowInfo)],
        views: &[Vec<ArenaView<'_>>],
    ) -> Result<Vec<u8>, PortError> {
        let max_rows = self.params.max_rows as usize;
        let size = usize::try_from(section.probs_offset - section.meta_offset)
            .map_err(|_| PortError("a section is too large".to_owned()))?;
        let mut buf = vec![0_u8; size];
        let meta_size = usize::try_from(ROW_META_SIZE)
            .map_err(|_| PortError("a row table entry is too large".to_owned()))?;
        for (r, (batch, row)) in rows.iter().enumerate() {
            let arena = views
                .get(*batch)
                .ok_or_else(|| PortError("a row belongs to no batch".to_owned()))?;
            let place = row
                .row
                .ok_or_else(|| PortError("a policy row has no encoder place".to_owned()))?;
            if place.mon_rows > max_rows
                || place.n_own > place.mon_rows
                || row.candidates > section.max_candidates as usize
            {
                return refuse("a row does not fit its ring section");
            }
            let meta = r * meta_size;
            let words = [
                u32::try_from(row.candidates).unwrap_or(u32::MAX),
                u32::try_from(place.mon_rows).unwrap_or(u32::MAX),
                u32::try_from(place.n_own).unwrap_or(u32::MAX),
                u32::from(place.preview),
            ];
            for (i, w) in words.iter().enumerate() {
                put(&mut buf, meta + 4 * i, &w.to_le_bytes())?;
            }
            for (t, view) in arena.iter().enumerate() {
                let es = usize::try_from(dtype_bytes(t))
                    .map_err(|_| PortError("a tensor element is too large".to_owned()))?;
                let stride = view.stride;
                let (src, dst, count) = if TENSOR_PER_CANDIDATE[t] {
                    (
                        row.offset * stride,
                        r * section.max_candidates as usize * stride,
                        row.candidates * stride,
                    )
                } else {
                    let count = if t < MON_TENSORS {
                        place.mon_rows * (stride / max_rows.max(1))
                    } else {
                        stride
                    };
                    (place.ordinal * stride, r * stride, count)
                };
                let from = view
                    .bytes
                    .get(src * es..(src + count) * es)
                    .ok_or_else(|| PortError("a row lies outside the arena".to_owned()))?;
                let base = usize::try_from(section.tensor_offsets[t] - section.meta_offset)
                    .map_err(|_| PortError("a section is too large".to_owned()))?;
                put(&mut buf, base + dst * es, from)?;
            }
        }
        Ok(buf)
    }

    fn publish(
        &mut self,
        request: &Request<'_>,
        views: &[Vec<ArenaView<'_>>],
    ) -> Result<(), PortError> {
        let section = self
            .layout()?
            .sections
            .get(request.section)
            .ok_or_else(|| PortError("a row names a ring section that does not exist".to_owned()))?
            .clone();
        let image = self.pack(&section, request.rows, views)?;
        let next = self.seq.get(request.section).copied().unwrap_or(0) + 1;
        let live =
            u32::try_from(request.rows.len()).map_err(|_| PortError("too many rows".to_owned()))?;
        // data first, then `live_rows`, then the Release store of `req_seq` that publishes them
        self.backing
            .write_bytes(section.meta_offset, &image)
            .map_err(io_error)?;
        self.backing
            .store_u32(section.control_offset + C_LIVE_ROWS, live)
            .map_err(io_error)?;
        self.backing
            .store_u64(section.control_offset + C_REQ_SEQ, next)
            .map_err(io_error)?;
        if let Some(slot) = self.seq.get_mut(request.section) {
            *slot = next;
        }
        Ok(())
    }

    /// Drop from `left` the sections that are answered; fail on a sequence that moved wrongly or a stopped service.
    fn settle(&self, layout: &Layout, left: &mut Vec<usize>) -> Result<(), PortError> {
        if self.service_state(layout)? == SERVICE_STOPPED {
            return refuse("the inference service stopped");
        }
        let mut pending = Vec::new();
        for &i in left.iter() {
            let control = layout
                .sections
                .get(i)
                .ok_or_else(|| PortError("a ring section does not exist".to_owned()))?
                .control_offset;
            // `done_seq` first (Acquire): it makes the probabilities and `status` visible
            let done = self
                .backing
                .load_u64(control + C_DONE_SEQ)
                .map_err(io_error)?;
            let req = self
                .backing
                .load_u64(control + C_REQ_SEQ)
                .map_err(io_error)?;
            if done > req || req != self.seq.get(i).copied().unwrap_or(u64::MAX) {
                return refuse("a ring sequence word moved by more than one");
            }
            if done != req {
                pending.push(i);
            }
        }
        *left = pending;
        Ok(())
    }

    /// Wait until every section of `pending` is answered, in the order of the spec: load, else poll, drain, re-load.
    /// The timeout is one wait with no progress; a wake that leaves every word unchanged does not restart it. After a
    /// timeout the words are read once more before the wait fails.
    fn wait_done(&mut self, pending: &[usize]) -> Result<(), PortError> {
        let layout = self.layout()?.clone();
        let mut left: Vec<usize> = pending.to_vec();
        let mut since = (self.clock)();
        let mut timed_out = false;
        loop {
            let before = left.len();
            self.settle(&layout, &mut left)?;
            if left.is_empty() {
                return Ok(());
            }
            if timed_out {
                return refuse("the inference service did not answer in time");
            }
            if left.len() < before {
                since = (self.clock)();
            }
            let remaining = self
                .timeout
                .saturating_sub((self.clock)().saturating_sub(since));
            if remaining.is_zero() {
                timed_out = true;
                continue;
            }
            match self.wakes.wait(remaining).map_err(io_error)? {
                WaitEvent::Woken => {}
                WaitEvent::Timeout => timed_out = true,
                WaitEvent::ServiceGone => return refuse("the inference service exited"),
            }
        }
    }

    /// Read one answered section's probabilities into the answers of each row's batch, checking them.
    fn collect(&self, request: &Request<'_>, batches: &mut [Batch<'_>]) -> Result<(), PortError> {
        let section = self
            .layout()?
            .sections
            .get(request.section)
            .ok_or_else(|| {
                PortError("a row names a ring section that does not exist".to_owned())
            })?;
        let status = self
            .backing
            .load_u32(section.control_offset + C_STATUS)
            .map_err(io_error)?;
        if status != STATUS_OK {
            return refuse("the inference service reported an error for a section");
        }
        let width = section.max_candidates as usize;
        let mut bytes = vec![0_u8; request.rows.len() * width * 4];
        self.backing
            .read_bytes(section.probs_offset, &mut bytes)
            .map_err(io_error)?;
        for (r, (batch, row)) in request.rows.iter().enumerate() {
            let probs: Vec<f32> = bytes
                .get(r * width * 4..(r + 1) * width * 4)
                .unwrap_or(&[])
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            if probs
                .iter()
                .any(|p| !p.is_finite() || !(0.0..=1.0).contains(p))
            {
                return refuse("a probability is not finite or not in 0 to 1");
            }
            if probs.iter().skip(row.candidates).any(|p| *p != 0.0) {
                return refuse("a row has a probability past its candidates");
            }
            batches
                .get_mut(*batch)
                .and_then(|b| b.answers.get_mut(row.offset..row.offset + row.candidates))
                .ok_or_else(|| PortError("a row lies outside the answer buffer".to_owned()))?
                .copy_from_slice(probs.get(..row.candidates).unwrap_or(&[]));
        }
        Ok(())
    }
}

fn put(buf: &mut [u8], at: usize, bytes: &[u8]) -> Result<(), PortError> {
    buf.get_mut(at..at + bytes.len())
        .ok_or_else(|| PortError("a row lies outside its ring section".to_owned()))?
        .copy_from_slice(bytes);
    Ok(())
}

/// The arena's strides in tensor order, checked against the ring's tensor table.
fn strides_of(tensors: &[RowTensor]) -> Result<Vec<u32>, PortError> {
    let mut strides = vec![0_u32; tensors.len()];
    if tensors.len() != N_TENSORS && tensors.len() != MAX_TENSORS {
        return refuse("the arena does not hold the ring's tensors");
    }
    for (t, tensor) in tensors.iter().enumerate() {
        let per_candidate = matches!(tensor.per, areneon_loop::encode::Per::Candidate);
        let dtype = if tensor.dtype == "int64" { 1 } else { 2 };
        if tensor.name != TENSOR_NAMES[t]
            || per_candidate != TENSOR_PER_CANDIDATE[t]
            || dtype != TENSOR_DTYPE[t]
        {
            return refuse("an arena tensor is not the ring's tensor at its position");
        }
        strides[t] = u32::try_from(tensor.stride)
            .map_err(|_| PortError("a stride is too large".to_owned()))?;
    }
    Ok(strides)
}

impl<B: Backing, W: Wakeups> PolicyPort for RingPolicy<B, W> {
    fn environment(&mut self) -> Result<Json, PortError> {
        Ok(self.environment.clone())
    }

    fn accepts_temperature(&self, temperature_ppm: u32) -> Result<(), PortError> {
        check_temperature(temperature_ppm)
    }

    fn set_environment(&mut self, environment: Json) {
        self.environment = environment;
    }

    fn ready(&mut self, tensors: &[RowTensor]) -> Result<(), PortError> {
        let strides = strides_of(tensors)?;
        // an object already validated for these strides stays validated: the sequence words go on from where they are
        if self.layout.is_some() && self.params.strides == strides {
            return Ok(());
        }
        self.params.strides = strides;
        self.open()
    }

    fn infer(&mut self, batch: &mut Batch<'_>) -> Result<(), PortError> {
        self.infer_together(std::slice::from_mut(batch))
    }

    /// The rows of every batch that belong to one section are published together, so the batches share its forward pass.
    fn infer_together(&mut self, batches: &mut [Batch<'_>]) -> Result<(), PortError> {
        let mut arenas = Vec::with_capacity(batches.len());
        for batch in batches.iter() {
            check_temperature(batch.temperature_ppm)?;
            let arena = views(batch).map_err(|e| PortError(e.to_string()))?;
            if arena.len() != self.params.strides.len() {
                return refuse("the arena does not hold the ring's tensors");
            }
            arenas.push(arena);
        }
        let layout = self.layout()?.clone();
        if batches
            .iter()
            .any(|batch| batch.half >= self.params.halves as usize)
        {
            return refuse("a half-wave beyond the ring's");
        }
        let mut by_section: BTreeMap<usize, Vec<(usize, &RowInfo)>> = BTreeMap::new();
        let every: Vec<(usize, usize, &RowInfo)> = batches
            .iter()
            .enumerate()
            .flat_map(|(place, batch)| {
                let (rows, half) = (batch.rows, batch.half);
                rows.iter().map(move |row| (place, half, row))
            })
            .collect();
        for (place, half, row) in every {
            let role = match row.role {
                Role::Battle => 0,
                Role::Preview => 1,
            };
            let bucket = self
                .params
                .buckets
                .iter()
                .position(|&(width, _)| width == row.bucket)
                .ok_or_else(|| {
                    PortError("a row names a bucket the ring does not hold".to_owned())
                })?;
            by_section
                .entry(self.params.section_index(half, role, bucket))
                .or_default()
                .push((place, row));
        }
        let mut round = 0;
        loop {
            let requests: Vec<Request<'_>> = by_section
                .iter()
                .filter_map(|(&section, rows)| {
                    let capacity = layout.sections.get(section)?.rows as usize;
                    let chunk = rows
                        .get(round * capacity..)
                        .map(|rest| &rest[..rest.len().min(capacity)])?;
                    (!chunk.is_empty()).then_some(Request {
                        section,
                        rows: chunk,
                    })
                })
                .collect();
            if requests.is_empty() {
                return Ok(());
            }
            for request in &requests {
                self.publish(request, &arenas)?;
            }
            self.wakes.wake_req().map_err(io_error)?;
            let pending: Vec<usize> = requests.iter().map(|r| r.section).collect();
            self.wait_done(&pending)?;
            for request in &requests {
                self.collect(request, batches)?;
            }
            self.replays += requests.len() as u64;
            round += 1;
        }
    }

    fn replays(&self) -> u64 {
        self.replays
    }
}

impl<B: Backing, W: Wakeups> Drop for RingPolicy<B, W> {
    fn drop(&mut self) {
        if let Some(layout) = &self.layout {
            let _ = self
                .backing
                .store_u32(layout.control_offset + G_WORKER_STATE, 1);
        }
    }
}

#[cfg(test)]
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    clippy::cast_lossless
)]
mod tests {
    use std::cell::{Cell, RefCell};
    use std::rc::Rc;

    use areneon_loop::encode::{Per, RowRef};
    use areneon_loop::sampler::Player;

    use super::super::ring_layout::tests::{golden, golden_params};
    use super::*;

    fn at(offset: u64) -> usize {
        usize::try_from(offset).unwrap()
    }

    /// The shared object in memory (single-threaded tests: plain loads and stores).
    #[derive(Clone)]
    struct Mem(Rc<RefCell<Vec<u8>>>);

    impl Backing for Mem {
        fn size(&self) -> u64 {
            self.0.borrow().len() as u64
        }

        fn read_bytes(&self, offset: u64, buf: &mut [u8]) -> io::Result<()> {
            let data = self.0.borrow();
            let from = at(offset);
            buf.copy_from_slice(
                data.get(from..from + buf.len())
                    .ok_or(io::ErrorKind::UnexpectedEof)?,
            );
            Ok(())
        }

        fn write_bytes(&self, offset: u64, buf: &[u8]) -> io::Result<()> {
            let to = at(offset);
            self.0
                .borrow_mut()
                .get_mut(to..to + buf.len())
                .ok_or(io::ErrorKind::UnexpectedEof)?
                .copy_from_slice(buf);
            Ok(())
        }

        fn load_u64(&self, offset: u64) -> io::Result<u64> {
            let mut b = [0_u8; 8];
            self.read_bytes(offset, &mut b)?;
            Ok(u64::from_le_bytes(b))
        }

        fn store_u64(&self, offset: u64, value: u64) -> io::Result<()> {
            self.write_bytes(offset, &value.to_le_bytes())
        }

        fn load_u32(&self, offset: u64) -> io::Result<u32> {
            let mut b = [0_u8; 4];
            self.read_bytes(offset, &mut b)?;
            Ok(u32::from_le_bytes(b))
        }

        fn store_u32(&self, offset: u64, value: u32) -> io::Result<()> {
            self.write_bytes(offset, &value.to_le_bytes())
        }
    }

    #[derive(Clone, Copy, PartialEq)]
    enum Mode {
        Normal,
        StatusError,
        NotFinite,
        OutOfRange,
        PastCandidates,
        Silent,
        Gone,
        Stopped,
        Skips,
        /// Each wait takes `pause` and answers one pending section.
        Trickle,
        /// Each wait takes `pause` and answers nothing.
        IdleWake,
        /// Answers every section, then reports a timeout.
        AnswerThenTimeout,
    }

    /// The service, run synchronously inside `wait`: it answers every pending section, as the Python service does
    /// (probabilities `1 / candidates` over a row's candidates), or misbehaves as `mode` says.
    struct Fake {
        mem: Mem,
        layout: Layout,
        mode: Mode,
        waits: Rc<Cell<u32>>,
        wakes: Rc<Cell<u32>>,
        timeouts: Rc<RefCell<Vec<Duration>>>,
        ready_on_wait: bool,
        /// How long a `Trickle` or `IdleWake` wait takes, on the fake clock or (with `real_time`) on the wall clock.
        pause: Duration,
        real_time: bool,
        clock: Rc<Cell<Duration>>,
    }

    impl Fake {
        fn pass(&self) {
            if self.real_time {
                std::thread::sleep(self.pause);
            } else {
                self.clock.set(self.clock.get() + self.pause);
            }
        }

        fn answer(&self, only_first: bool) {
            for s in &self.layout.sections {
                let req = self.mem.load_u64(s.control_offset + C_REQ_SEQ).unwrap();
                let done = self.mem.load_u64(s.control_offset + C_DONE_SEQ).unwrap();
                if req == done {
                    continue;
                }
                let live = self.mem.load_u32(s.control_offset + C_LIVE_ROWS).unwrap();
                let width = s.max_candidates as usize;
                for r in 0..u64::from(live) {
                    let n = self
                        .mem
                        .load_u32(s.meta_offset + ROW_META_SIZE * r)
                        .unwrap() as usize;
                    let mut row = vec![0.0_f32; width];
                    row.iter_mut().take(n).for_each(|p| *p = 1.0 / n as f32);
                    match self.mode {
                        Mode::NotFinite => row[0] = f32::NAN,
                        Mode::OutOfRange => row[0] = 2.0,
                        Mode::PastCandidates if n < width => row[width - 1] = 0.5,
                        _ => {}
                    }
                    let bytes: Vec<u8> = row.iter().flat_map(|p| p.to_le_bytes()).collect();
                    self.mem
                        .write_bytes(s.probs_offset + r * width as u64 * 4, &bytes)
                        .unwrap();
                }
                let status = u32::from(self.mode == Mode::StatusError);
                self.mem
                    .store_u32(s.control_offset + C_STATUS, status)
                    .unwrap();
                let done = if self.mode == Mode::Skips {
                    req + 1
                } else {
                    req
                };
                self.mem
                    .store_u64(s.control_offset + C_DONE_SEQ, done)
                    .unwrap();
                if only_first {
                    return;
                }
            }
        }
    }

    impl Wakeups for Fake {
        fn wake_req(&mut self) -> io::Result<()> {
            self.wakes.set(self.wakes.get() + 1);
            Ok(())
        }

        fn wait(&mut self, timeout: Duration) -> io::Result<WaitEvent> {
            self.waits.set(self.waits.get() + 1);
            self.timeouts.borrow_mut().push(timeout);
            if self.ready_on_wait {
                self.mem
                    .store_u32(self.layout.control_offset + G_SERVICE_STATE, 1)
                    .unwrap();
            }
            match self.mode {
                Mode::Silent => return Ok(WaitEvent::Timeout),
                Mode::Gone => return Ok(WaitEvent::ServiceGone),
                Mode::Stopped => {
                    self.mem
                        .store_u32(self.layout.control_offset + G_SERVICE_STATE, 2)
                        .unwrap();
                    return Ok(WaitEvent::Woken);
                }
                Mode::Trickle => {
                    self.pass();
                    self.answer(true);
                }
                Mode::IdleWake => self.pass(),
                Mode::AnswerThenTimeout => {
                    self.answer(false);
                    return Ok(WaitEvent::Timeout);
                }
                _ => {
                    // an ordinary wait takes a little time on the fake clock, so a start-up wait can run out
                    if !self.real_time {
                        self.clock.set(self.clock.get() + Duration::from_millis(10));
                    }
                    self.answer(false);
                }
            }
            Ok(WaitEvent::Woken)
        }
    }

    /// The arena's buffers for tests: each value is `(tensor + 1) * 1000 + index`.
    struct Arena {
        ints: Vec<Vec<i64>>,
        floats: Vec<Vec<f32>>,
    }

    const STRIDES: [usize; 8] = [6, 3, 2, 1, 2, 4, 2, 1];

    fn arena() -> (Arena, Vec<RowTensor>) {
        let values = |t: usize| 40 * STRIDES[t] * if TENSOR_PER_CANDIDATE[t] { 4 } else { 1 };
        let mut a = Arena {
            ints: Vec::new(),
            floats: Vec::new(),
        };
        let mut tensors = Vec::new();
        for t in 0..8 {
            let n = values(t);
            let (address, capacity) = if TENSOR_DTYPE[t] == 1 {
                a.ints
                    .push((0..n).map(|i| (t as i64 + 1) * 1000 + i as i64).collect());
                let v = a.ints.last().unwrap();
                (v.as_ptr() as usize, v.len())
            } else {
                a.floats.push(
                    (0..n)
                        .map(|i| (t as f32 + 1.0) * 1000.0 + i as f32)
                        .collect(),
                );
                let v = a.floats.last().unwrap();
                (v.as_ptr() as usize, v.len())
            };
            tensors.push(RowTensor {
                name: TENSOR_NAMES[t],
                dtype: if TENSOR_DTYPE[t] == 1 {
                    "int64"
                } else {
                    "float32"
                },
                address,
                capacity,
                stride: STRIDES[t],
                per: if TENSOR_PER_CANDIDATE[t] {
                    Per::Candidate
                } else {
                    Per::Row
                },
            });
        }
        (a, tensors)
    }

    fn row(slot: usize, ordinal: usize, offset: usize, candidates: usize, bucket: u32) -> RowInfo {
        RowInfo {
            role: Role::Battle,
            bucket,
            slot,
            seat: Player::P1,
            request_seq: 1,
            candidates,
            offset,
            row: Some(RowRef {
                ordinal,
                offset,
                candidates,
                mon_rows: 2,
                n_own: 1,
                preview: false,
            }),
        }
    }

    struct Rig {
        policy: RingPolicy<Mem, Fake>,
        mem: Mem,
        waits: Rc<Cell<u32>>,
        wakes: Rc<Cell<u32>>,
        timeouts: Rc<RefCell<Vec<Duration>>>,
    }

    fn rig(mode: Mode, image: Vec<u8>, timeout: Duration) -> Rig {
        rig_with(mode, image, timeout, Duration::from_millis(250), false)
    }

    fn rig_with(
        mode: Mode,
        image: Vec<u8>,
        timeout: Duration,
        pause: Duration,
        real_time: bool,
    ) -> Rig {
        let clock = Rc::new(Cell::new(Duration::ZERO));
        let params = golden_params();
        let mem = Mem(Rc::new(RefCell::new(image)));
        let (waits, wakes) = (Rc::new(Cell::new(0)), Rc::new(Cell::new(0)));
        let timeouts = Rc::new(RefCell::new(Vec::new()));
        let fake = Fake {
            mem: mem.clone(),
            layout: params.layout().unwrap(),
            mode,
            waits: waits.clone(),
            wakes: wakes.clone(),
            timeouts: timeouts.clone(),
            ready_on_wait: false,
            pause,
            real_time,
            clock: clock.clone(),
        };
        let mut policy =
            RingPolicy::new(mem.clone(), fake, params, Json::Null).with_timeout(timeout);
        if !real_time {
            policy = policy.with_clock(Box::new(move || clock.get()));
        }
        Rig {
            policy,
            mem,
            waits,
            wakes,
            timeouts,
        }
    }

    fn quick(mode: Mode, image: Vec<u8>) -> Rig {
        rig(mode, image, Duration::from_millis(50))
    }

    fn infer(
        rig: &mut Rig,
        tensors: &[RowTensor],
        rows: &[RowInfo],
        answers: &mut [f32],
    ) -> Result<(), PortError> {
        rig.policy
            .infer(&mut Batch::new(0, 1_000_000, rows, tensors, answers))
    }

    fn message(r: Result<(), PortError>) -> String {
        r.unwrap_err().0
    }

    #[test]
    fn a_tempered_request_is_refused_before_and_during_play() {
        let (_arena, tensors) = arena();
        let mut rig = quick(Mode::Normal, golden());
        assert!(rig.policy.accepts_temperature(1_000_000).is_ok());
        for t in [1, 500_000, 999_999] {
            assert!(message(rig.policy.accepts_temperature(t)).contains("temperature 1.0 only"));
        }
        rig.policy.ready(&tensors).unwrap();
        let rows = [row(0, 5, 0, 2, 2)];
        let mut answers = [0.0_f32; 2];
        let tempered = rig
            .policy
            .infer(&mut Batch::new(0, 500_000, &rows, &tensors, &mut answers));
        assert!(message(tempered).contains("temperature 1.0 only"));
        assert_eq!(rig.wakes.get(), 0, "nothing was published");
        infer(&mut rig, &tensors, &rows, &mut answers).unwrap();
    }

    #[test]
    fn the_golden_ring_opens_and_a_round_trip_continues_its_sequence() {
        let (_arena, tensors) = arena();
        let mut rig = quick(Mode::Normal, golden());
        rig.policy.ready(&tensors).unwrap();
        // golden: section (half 0, battle, bucket 0) is answered once (req = done = 1)
        let rows = [row(0, 5, 0, 2, 2), row(1, 7, 2, 1, 2)];
        let mut answers = [0.0_f32; 3];
        infer(&mut rig, &tensors, &rows, &mut answers).unwrap();
        assert_eq!(
            answers.map(f32::to_bits),
            [0.5_f32, 0.5, 1.0].map(f32::to_bits)
        );
        assert_eq!(rig.policy.replays(), 1);
        assert_eq!(rig.wakes.get(), 1);
        let layout = golden_params().layout().unwrap();
        let s = &layout.sections[0];
        assert_eq!(rig.mem.load_u64(s.control_offset).unwrap(), 2);
        assert_eq!(rig.mem.load_u64(s.control_offset + 8).unwrap(), 2);
        // the row table of row 0: candidates, mon_rows, n_own, flags
        let mut meta = [0_u8; 16];
        rig.mem.read_bytes(s.meta_offset, &mut meta).unwrap();
        assert_eq!(meta, [2, 0, 0, 0, 2, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0]);
        // tensor 0 (mon_cat, stride 6, per row): row 0 holds the arena's ordinal 5, its first 2 token rows of 2
        // values and zeros after; row 1 starts at the next stride (6) with the arena's ordinal 7
        let mut block = [0_u8; 8 * 8];
        rig.mem.read_bytes(s.tensor_offsets[0], &mut block).unwrap();
        let got: Vec<i64> = block
            .chunks_exact(8)
            .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(got, [1030, 1031, 1032, 1033, 0, 0, 1042, 1043]);
        // tensor 7 (pending, per candidate, stride 1): row 1 (arena offset 2) at r * max_candidates
        let mut pending = [0_u8; 4 * 4];
        rig.mem
            .read_bytes(s.tensor_offsets[7], &mut pending)
            .unwrap();
        let got: Vec<f32> = pending
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(got, [8000.0, 8001.0, 8002.0, 0.0]);
    }

    #[test]
    fn more_rows_than_a_section_holds_go_in_rounds() {
        let (_arena, tensors) = arena();
        let mut rig = quick(Mode::Normal, golden());
        rig.policy.ready(&tensors).unwrap();
        // the width-2 bucket has 3 rows per graph: 5 rows are two rounds on one section; a width-4 row rides in round 0
        let mut rows: Vec<RowInfo> = (0..5).map(|i| row(i, i, i * 2, 2, 2)).collect();
        rows.push(row(9, 9, 10, 4, 4));
        let mut answers = [0.0_f32; 14];
        infer(&mut rig, &tensors, &rows, &mut answers).unwrap();
        assert_eq!(rig.policy.replays(), 3);
        assert_eq!(rig.wakes.get(), 2);
        assert!(
            answers[..10]
                .iter()
                .all(|p| p.to_bits() == 0.5_f32.to_bits())
        );
        assert!(
            answers[10..]
                .iter()
                .all(|p| p.to_bits() == 0.25_f32.to_bits())
        );
    }

    #[test]
    fn batches_answered_together_share_the_sections_and_get_their_own_answers() {
        let (_arena, tensors) = arena();
        let mut rig = quick(Mode::Normal, golden());
        rig.policy.ready(&tensors).unwrap();
        // one width-2 row each, in one section; the second batch has a width-4 row besides
        let (first, second) = (
            [row(0, 5, 0, 2, 2)],
            [row(0, 5, 0, 1, 2), row(1, 7, 1, 4, 4)],
        );
        let (mut a, mut b) = ([0.0_f32; 2], [0.0_f32; 5]);
        rig.policy
            .infer_together(&mut [
                Batch::new(0, 1_000_000, &first, &tensors, &mut a),
                Batch::new(0, 1_000_000, &second, &tensors, &mut b),
            ])
            .unwrap();
        assert_eq!(a.map(f32::to_bits), [0.5_f32; 2].map(f32::to_bits));
        assert_eq!(
            b.map(f32::to_bits),
            [1.0_f32, 0.25, 0.25, 0.25, 0.25].map(f32::to_bits)
        );
        assert_eq!((rig.policy.replays(), rig.wakes.get()), (2, 1));
    }

    #[test]
    fn a_wake_that_is_already_answered_is_not_waited_for() {
        let (_arena, tensors) = arena();
        let mut rig = quick(Mode::Normal, golden());
        rig.policy.ready(&tensors).unwrap();
        // the first load finds nothing; one wait answers it, and the re-read after the wake finishes without another wait
        infer(&mut rig, &tensors, &[row(0, 0, 0, 2, 2)], &mut [0.0; 2]).unwrap();
        assert_eq!(rig.waits.get(), 1);
    }

    #[test]
    fn the_service_is_waited_for_at_start_up_and_a_stopped_or_absent_one_fails() {
        let (_arena, tensors) = arena();
        let mut starting = golden();
        let control = at(golden_params().layout().unwrap().control_offset);
        starting[control..control + 4].copy_from_slice(&0_u32.to_le_bytes());
        let mut rig1 = quick(Mode::Normal, starting.clone());
        rig1.policy.wakes.ready_on_wait = true;
        rig1.policy.ready(&tensors).unwrap();
        assert!(rig1.waits.get() >= 1);
        let mut rig2 = quick(Mode::Normal, starting.clone());
        assert!(message(rig2.policy.ready(&tensors)).contains("not ready in time"));
        let mut rig3 = quick(Mode::Gone, starting.clone());
        assert!(message(rig3.policy.ready(&tensors)).contains("exited"));
        starting[control..control + 4].copy_from_slice(&2_u32.to_le_bytes());
        let mut rig4 = quick(Mode::Normal, starting);
        assert!(message(rig4.policy.ready(&tensors)).contains("stopped"));
    }

    #[test]
    fn any_difference_from_the_header_the_worker_computed_fails_closed() {
        let (_arena, tensors) = arena();
        let control = at(golden_params().layout().unwrap().control_offset);
        // format, encoder_format, encoder_digest, layout_hash, max_picks, a stride, a dtype, a section entry
        for byte in [9, 16, 30, 60, 104, 147, 180, 300] {
            let mut image = golden();
            image[byte] ^= 1;
            let mut rig = quick(Mode::Normal, image);
            assert!(
                message(rig.policy.ready(&tensors)).contains("header differs"),
                "{byte}"
            );
        }
        let mut short = golden();
        short.truncate(short.len() - 64);
        assert!(
            message(quick(Mode::Normal, short).policy.ready(&tensors)).contains("size differs")
        );
        // a request pending at start-up
        let mut image = golden();
        image[control + 64 + 8..control + 64 + 16].copy_from_slice(&0_u64.to_le_bytes());
        assert!(
            message(quick(Mode::Normal, image).policy.ready(&tensors))
                .contains("pending at start-up")
        );
        // arena tensors that are not the ring's
        let (_other, mut wrong) = arena();
        wrong[3].name = "seed";
        assert!(
            message(quick(Mode::Normal, golden()).policy.ready(&wrong))
                .contains("not the ring's tensor")
        );
        assert!(
            message(quick(Mode::Normal, golden()).policy.ready(&tensors[..7]))
                .contains("the ring's tensors")
        );
        // an infer before the ring was opened
        let mut unopened = quick(Mode::Normal, golden());
        assert!(message(infer(&mut unopened, &tensors, &[], &mut [])).contains("not opened"));
    }

    #[test]
    fn a_bad_answer_fails_the_attempt_with_a_rule() {
        let (_arena, tensors) = arena();
        let cases = [
            (Mode::StatusError, "reported an error"),
            (Mode::NotFinite, "not finite"),
            (Mode::OutOfRange, "not finite or not in 0 to 1"),
            (Mode::PastCandidates, "past its candidates"),
            (Mode::Silent, "in time"),
            (Mode::Gone, "exited"),
            (Mode::Stopped, "stopped"),
            (Mode::Skips, "moved by more than one"),
        ];
        for (mode, rule) in cases {
            let mut rig = quick(mode, golden());
            rig.policy.ready(&tensors).unwrap();
            let rows = [row(0, 0, 0, 1, 2)];
            let e = message(infer(&mut rig, &tensors, &rows, &mut [0.0; 1]));
            assert!(e.contains(rule), "{e}");
        }
    }

    #[test]
    fn a_timeout_is_followed_by_one_more_read_of_the_control_words() {
        let (_arena, tensors) = arena();
        // the service answered during the wait that reported the timeout: the re-read finds it
        let mut rig = quick(Mode::AnswerThenTimeout, golden());
        rig.policy.ready(&tensors).unwrap();
        let mut answers = [0.0_f32; 2];
        infer(&mut rig, &tensors, &[row(0, 0, 0, 2, 2)], &mut answers).unwrap();
        assert_eq!(answers.map(f32::to_bits), [0.5_f32, 0.5].map(f32::to_bits));
        // and with no answer the re-read finds nothing and the wait fails, after a single wait
        let mut silent = quick(Mode::Silent, golden());
        silent.policy.ready(&tensors).unwrap();
        let before = silent.waits.get();
        assert!(
            message(infer(
                &mut silent,
                &tensors,
                &[row(0, 0, 0, 2, 2)],
                &mut [0.0; 2]
            ))
            .contains("in time")
        );
        assert_eq!(silent.waits.get() - before, 1);
    }

    #[test]
    fn progress_restarts_the_timeout_and_a_wake_without_progress_does_not() {
        let (_arena, tensors) = arena();
        // two sections pending (widths 2 and 4); each wait takes 250 ms of the fake clock, the timeout is 400 ms
        let rows = [row(0, 0, 0, 2, 2), row(1, 1, 2, 4, 4)];
        let ms = Duration::from_millis;
        let mut trickle = rig(Mode::Trickle, golden(), ms(400));
        trickle.policy.ready(&tensors).unwrap();
        trickle.timeouts.borrow_mut().clear();
        infer(&mut trickle, &tensors, &rows, &mut [0.0; 6]).unwrap();
        // one section was answered during the first wait: the second wait gets the whole timeout again, not 150 ms
        assert_eq!(*trickle.timeouts.borrow(), [ms(400), ms(400)]);
        let mut idle = rig(Mode::IdleWake, golden(), ms(400));
        idle.policy.ready(&tensors).unwrap();
        idle.timeouts.borrow_mut().clear();
        assert!(message(infer(&mut idle, &tensors, &rows, &mut [0.0; 6])).contains("in time"));
        // no progress: the second wait gets what is left of the first one's timeout, then the timeout is spent
        assert_eq!(*idle.timeouts.borrow(), [ms(400), ms(150)]);
    }

    #[test]
    fn the_real_clock_smoke_progress_at_a_fifth_of_a_second_restarts_a_two_second_timeout() {
        let (_arena, tensors) = arena();
        let rows = [row(0, 0, 0, 2, 2), row(1, 1, 2, 4, 4)];
        let mut smoke = rig_with(
            Mode::Trickle,
            golden(),
            Duration::from_secs(2),
            Duration::from_millis(200),
            true,
        );
        smoke.policy.ready(&tensors).unwrap();
        smoke.timeouts.borrow_mut().clear();
        infer(&mut smoke, &tensors, &rows, &mut [0.0; 6]).unwrap();
        let t = smoke.timeouts.borrow().clone();
        assert_eq!(t.len(), 2);
        // generous margins: the restart gives back nearly the whole 2 s, never the 1.8 s that is left without it
        assert!(t[1] > Duration::from_millis(1900), "{t:?}");
    }

    #[test]
    fn rows_that_do_not_fit_are_refused_before_anything_is_published() {
        let (_arena, tensors) = arena();
        let mut rig = quick(Mode::Normal, golden());
        rig.policy.ready(&tensors).unwrap();
        let mut bad = row(0, 0, 0, 2, 2);
        bad.row = None;
        assert!(
            message(infer(&mut rig, &tensors, &[bad], &mut [0.0; 2])).contains("no encoder place")
        );
        let mut bad = row(0, 0, 0, 2, 2);
        bad.row.as_mut().unwrap().mon_rows = 4;
        assert!(message(infer(&mut rig, &tensors, &[bad], &mut [0.0; 2])).contains("does not fit"));
        let mut bad = row(0, 0, 0, 2, 2);
        bad.row.as_mut().unwrap().n_own = 3;
        assert!(message(infer(&mut rig, &tensors, &[bad], &mut [0.0; 2])).contains("does not fit"));
        assert!(
            message(infer(
                &mut rig,
                &tensors,
                &[row(0, 0, 0, 2, 8)],
                &mut [0.0; 2]
            ))
            .contains("bucket the ring does not hold")
        );
        assert!(
            message(infer(
                &mut rig,
                &tensors,
                &[row(0, 99, 0, 2, 2)],
                &mut [0.0; 2]
            ))
            .contains("outside the arena")
        );
        let out = rig
            .policy
            .infer(&mut Batch::new(2, 1_000_000, &[], &tensors, &mut []));
        assert!(message(out).contains("beyond the ring's"));
        assert!(
            message(infer(
                &mut rig,
                &tensors,
                &[row(0, 0, 0, 2, 2)],
                &mut [0.0; 1]
            ))
            .contains("outside the answer buffer")
        );
        assert_eq!(
            rig.wakes.get(),
            1,
            "only the last, well-formed request was published"
        );
    }

    #[test]
    fn a_second_play_on_the_same_client_continues_the_sequence_without_reopening() {
        let (_arena, tensors) = arena();
        let mut rig = quick(Mode::Normal, golden());
        let layout = golden_params().layout().unwrap();
        let control = layout.sections[0].control_offset;
        let rows = [row(0, 5, 0, 2, 2)];
        let mut answers = [0.0_f32; 2];
        let mut seen = Vec::new();
        for _ in 0..3 {
            rig.policy.ready(&tensors).unwrap();
            infer(&mut rig, &tensors, &rows, &mut answers).unwrap();
            seen.push((
                rig.mem.load_u64(control + C_REQ_SEQ).unwrap(),
                rig.mem.load_u64(control + C_DONE_SEQ).unwrap(),
            ));
        }
        assert_eq!(seen, [(2, 2), (3, 3), (4, 4)]);
        assert_eq!(rig.policy.replays(), 3);
        // strides that differ from the validated ones are checked against the header again, and refused
        let mut other = tensors.clone();
        other[0].stride += 1;
        assert!(message(rig.policy.ready(&other)).contains("header differs"));
    }

    #[test]
    fn the_environment_can_be_replaced_between_plays() {
        let mut rig = quick(Mode::Normal, golden());
        assert_eq!(rig.policy.environment().unwrap(), Json::Null);
        rig.policy.set_environment(Json::Int(7));
        assert_eq!(rig.policy.environment().unwrap(), Json::Int(7));
    }

    #[test]
    fn the_environment_and_the_worker_state_word() {
        let (_arena, tensors) = arena();
        let mut rig = quick(Mode::Normal, golden());
        assert_eq!(rig.policy.environment().unwrap(), Json::Null);
        rig.policy.ready(&tensors).unwrap();
        let control = golden_params().layout().unwrap().control_offset;
        let mem = rig.mem.clone();
        drop(rig);
        assert_eq!(
            mem.load_u32(control + G_WORKER_STATE).unwrap(),
            1,
            "a worker exit sets worker_state"
        );
    }
}
