//! The ring client: a [`PolicyPort`] over the `ring/1` shared-memory object (ADR-034 section 2,
//! `docs/architecture/native-inference-ring.md`).
//!
//! The client writes a parked half-wave's rows into the ring's sections, one write per section for the row table and
//! the eight tensor blocks, publishes them (`live_rows`, then `req_seq`), wakes the service once, waits for each
//! section's `done_seq` in the order of the spec (load the word; else `poll`; on a wake drain, then re-read), and reads
//! each section's probabilities with one read. The object is reached through [`Backing`] (positional reads and writes
//! of the shared file: no mapping, so no `unsafe`) and the eventfds through [`Wakeups`]; `ring_sys.rs` holds the only
//! `unsafe` code and `ring_layout.rs` the byte layout.
//!
//! Fail closed: any header difference, row that does not fit its section, non-finite or out-of-range probability,
//! sequence that moves wrongly, `status` of 1, stopped service, vanished service or wake timeout fails the attempt of
//! the worker with a rule, never a value. The ring carries only what `RowArena::tensors` holds.

use std::collections::BTreeMap;
use std::fs::File;
use std::io;
use std::os::unix::fs::FileExt;
use std::time::{Duration, Instant};

use areneon_loop::encode::RowTensor;
use areneon_loop::engine::Role;
use areneon_loop::host::RowInfo;
use areneon_loop::json::Json;

use super::policy::{Batch, PolicyPort, PortError};
use super::ring_layout::{
    C_DONE_SEQ, C_LIVE_ROWS, C_REQ_SEQ, C_STATUS, CONTROL_SIZE, G_SERVICE_STATE, G_WORKER_STATE,
    Layout, MON_TENSORS, N_TENSORS, ROW_META_SIZE, RingParams, SERVICE_READY, SERVICE_STOPPED,
    STATUS_OK, Section, TENSOR_DTYPE, TENSOR_NAMES, TENSOR_PER_CANDIDATE, dtype_bytes,
};
use super::ring_sys::{ArenaView, arena_views};

/// How long a wait may go without progress (the spec's wake timeout).
pub const WAKE_TIMEOUT: Duration = Duration::from_secs(30);

/// Positional reads and writes of the shared object.
pub trait Backing {
    /// # Errors
    /// The read failed or ran past the end.
    fn read_at(&self, buf: &mut [u8], offset: u64) -> io::Result<()>;
    /// # Errors
    /// The write failed.
    fn write_at(&self, buf: &[u8], offset: u64) -> io::Result<()>;
    /// # Errors
    /// The size cannot be read.
    fn size(&self) -> io::Result<u64>;
}

impl Backing for File {
    fn read_at(&self, buf: &mut [u8], offset: u64) -> io::Result<()> {
        self.read_exact_at(buf, offset)
    }

    fn write_at(&self, buf: &[u8], offset: u64) -> io::Result<()> {
        self.write_all_at(buf, offset)
    }

    fn size(&self) -> io::Result<u64> {
        self.metadata().map(|m| m.len())
    }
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

fn io_error(_: io::Error) -> PortError {
    PortError("the ring object cannot be read or written".to_owned())
}

fn le32(bytes: &[u8], at: usize) -> u32 {
    bytes
        .get(at..at + 4)
        .and_then(|b| b.try_into().ok())
        .map_or(0, u32::from_le_bytes)
}

fn le64(bytes: &[u8], at: usize) -> u64 {
    bytes
        .get(at..at + 8)
        .and_then(|b| b.try_into().ok())
        .map_or(0, u64::from_le_bytes)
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
}

/// One section's request of a round: the rows it holds.
struct Request<'a> {
    section: usize,
    rows: &'a [&'a RowInfo],
}

impl<B: Backing, W: Wakeups> RingPolicy<B, W> {
    /// A client for a ring of `params` (its strides are filled in by [`PolicyPort::ready`] from the arena). The object
    /// is not touched until then.
    #[must_use]
    pub const fn new(backing: B, wakes: W, params: RingParams, environment: Json) -> Self {
        Self {
            backing,
            wakes,
            params,
            layout: None,
            seq: Vec::new(),
            environment,
            replays: 0,
            timeout: WAKE_TIMEOUT,
        }
    }

    /// The wake timeout (tests shorten it).
    #[must_use]
    pub const fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }

    fn layout(&self) -> Result<&Layout, PortError> {
        self.layout.as_ref().map_or_else(
            || refuse("the ring was not opened before the first batch"),
            Ok,
        )
    }

    fn read_control(&self, layout: &Layout) -> Result<Vec<u8>, PortError> {
        let len = CONTROL_SIZE * (1 + layout.sections.len() as u64);
        let mut block =
            vec![0_u8; usize::try_from(len).map_err(|_| PortError("too large".to_owned()))?];
        self.backing
            .read_at(&mut block, layout.control_offset)
            .map_err(io_error)?;
        Ok(block)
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
        let mut found = vec![0_u8; expected.len()];
        if self.backing.size().map_err(io_error)? != layout.file_size {
            return refuse("the ring object's size differs from the one computed for this worker");
        }
        self.backing.read_at(&mut found, 0).map_err(io_error)?;
        if found != expected {
            return refuse(
                "the ring header differs from the one computed for this worker (encoder, layout, strides, buckets or offsets)",
            );
        }
        let control = self.read_control(&layout)?;
        let mut seq = Vec::new();
        for s in &layout.sections {
            let line = usize::try_from(s.control_offset - layout.control_offset).unwrap_or(0);
            let (req, done) = (le64(&control, line), le64(&control, line + 8));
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
        let mut word = [0_u8; 4];
        self.backing
            .read_at(&mut word, layout.control_offset + G_SERVICE_STATE)
            .map_err(io_error)?;
        Ok(u32::from_le_bytes(word))
    }

    fn wait_ready(&mut self, layout: &Layout) -> Result<(), PortError> {
        let started = Instant::now();
        loop {
            match self.service_state(layout)? {
                SERVICE_READY => return Ok(()),
                SERVICE_STOPPED => return refuse("the inference service stopped"),
                _ => {}
            }
            let left = self.timeout.saturating_sub(started.elapsed());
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
        rows: &[&RowInfo],
        views: &[ArenaView<'_>],
    ) -> Result<Vec<u8>, PortError> {
        let max_rows = self.params.max_rows as usize;
        let mut buf =
            vec![0_u8; usize::try_from(section.probs_offset - section.meta_offset).unwrap_or(0)];
        for (r, row) in rows.iter().enumerate() {
            let place = row
                .row
                .ok_or_else(|| PortError("a policy row has no encoder place".to_owned()))?;
            if place.mon_rows > max_rows
                || place.n_own > place.mon_rows
                || row.candidates > section.max_candidates as usize
            {
                return refuse("a row does not fit its ring section");
            }
            let meta = r * ROW_META_SIZE as usize;
            let words = [
                u32::try_from(row.candidates).unwrap_or(u32::MAX),
                u32::try_from(place.mon_rows).unwrap_or(u32::MAX),
                u32::try_from(place.n_own).unwrap_or(u32::MAX),
                u32::from(place.preview),
            ];
            for (i, w) in words.iter().enumerate() {
                put(&mut buf, meta + 4 * i, &w.to_le_bytes())?;
            }
            for (t, view) in views.iter().enumerate() {
                let es = dtype_bytes(t) as usize;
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
                let at = usize::try_from(section.tensor_offsets[t] - section.meta_offset)
                    .unwrap_or(0)
                    + dst * es;
                put(&mut buf, at, from)?;
            }
        }
        Ok(buf)
    }

    fn publish(&mut self, request: &Request<'_>, views: &[ArenaView<'_>]) -> Result<(), PortError> {
        let layout = self.layout()?;
        let section = layout
            .sections
            .get(request.section)
            .ok_or_else(|| PortError("a row names a ring section that does not exist".to_owned()))?
            .clone();
        let image = self.pack(&section, request.rows, views)?;
        let next = self.seq.get(request.section).copied().unwrap_or(0) + 1;
        let live =
            u32::try_from(request.rows.len()).map_err(|_| PortError("too many rows".to_owned()))?;
        self.backing
            .write_at(&image, section.meta_offset)
            .map_err(io_error)?;
        self.backing
            .write_at(&live.to_le_bytes(), section.control_offset + C_LIVE_ROWS)
            .map_err(io_error)?;
        self.backing
            .write_at(&next.to_le_bytes(), section.control_offset + C_REQ_SEQ)
            .map_err(io_error)?;
        if let Some(slot) = self.seq.get_mut(request.section) {
            *slot = next;
        }
        Ok(())
    }

    /// Wait until every section of `pending` is answered, in the order of the spec: load, else poll, drain, re-load.
    /// The timeout is one wait with no progress; a wake that leaves every word unchanged does not restart it.
    fn wait_done(&mut self, pending: &[usize]) -> Result<(), PortError> {
        let layout = self.layout()?.clone();
        let mut left: Vec<usize> = pending.to_vec();
        let mut since = Instant::now();
        loop {
            let control = self.read_control(&layout)?;
            if le32(&control, usize::try_from(G_SERVICE_STATE).unwrap_or(0)) == SERVICE_STOPPED {
                return refuse("the inference service stopped");
            }
            let before = left.len();
            let mut failure = None;
            left.retain(|&i| {
                let line = usize::try_from(CONTROL_SIZE).unwrap_or(0) * (1 + i);
                let (req, done) = (
                    le64(&control, line + C_REQ_SEQ as usize),
                    le64(&control, line + C_DONE_SEQ as usize),
                );
                if done > req || req != self.seq.get(i).copied().unwrap_or(u64::MAX) {
                    failure = Some("a ring sequence word moved by more than one");
                    return false;
                }
                done != req
            });
            if let Some(rule) = failure {
                return refuse(rule);
            }
            if left.is_empty() {
                return Ok(());
            }
            if left.len() < before {
                since = Instant::now();
            }
            let remaining = self.timeout.saturating_sub(since.elapsed());
            if remaining.is_zero() {
                return refuse("the inference service did not answer in time");
            }
            match self.wakes.wait(remaining).map_err(io_error)? {
                WaitEvent::Woken => {}
                WaitEvent::Timeout => {
                    return refuse("the inference service did not answer in time");
                }
                WaitEvent::ServiceGone => return refuse("the inference service exited"),
            }
        }
    }

    /// Read one answered section's probabilities into `answers`, checking them.
    fn collect(&self, request: &Request<'_>, answers: &mut [f32]) -> Result<(), PortError> {
        let layout = self.layout()?;
        let section = layout.sections.get(request.section).ok_or_else(|| {
            PortError("a row names a ring section that does not exist".to_owned())
        })?;
        let mut line = [0_u8; CONTROL_SIZE as usize];
        self.backing
            .read_at(&mut line, section.control_offset)
            .map_err(io_error)?;
        if le32(&line, C_STATUS as usize) != STATUS_OK {
            return refuse("the inference service reported an error for a section");
        }
        let width = section.max_candidates as usize;
        let mut bytes = vec![0_u8; request.rows.len() * width * 4];
        self.backing
            .read_at(&mut bytes, section.probs_offset)
            .map_err(io_error)?;
        for (r, row) in request.rows.iter().enumerate() {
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
            answers
                .get_mut(row.offset..row.offset + row.candidates)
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
fn strides_of(tensors: &[RowTensor]) -> Result<[u32; N_TENSORS], PortError> {
    let mut strides = [0_u32; N_TENSORS];
    if tensors.len() != N_TENSORS {
        return refuse("the arena does not hold the eight ring tensors");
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

    fn ready(&mut self, tensors: &[RowTensor]) -> Result<(), PortError> {
        self.params.strides = strides_of(tensors)?;
        self.open()
    }

    fn infer(&mut self, batch: &Batch<'_>, answers: &mut [f32]) -> Result<(), PortError> {
        let views = arena_views(batch.tensors).map_err(|e| PortError(e.to_string()))?;
        if views.len() != N_TENSORS {
            return refuse("the arena does not hold the eight ring tensors");
        }
        let layout = self.layout()?.clone();
        if batch.half >= self.params.halves as usize {
            return refuse("a half-wave beyond the ring's");
        }
        let mut by_section: BTreeMap<usize, Vec<&RowInfo>> = BTreeMap::new();
        for row in batch.rows {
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
                .entry(self.params.section_index(batch.half, role, bucket))
                .or_default()
                .push(row);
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
                self.publish(request, &views)?;
            }
            self.wakes.wake_req().map_err(io_error)?;
            let pending: Vec<usize> = requests.iter().map(|r| r.section).collect();
            self.wait_done(&pending)?;
            for request in &requests {
                self.collect(request, answers)?;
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
                .write_at(&1_u32.to_le_bytes(), layout.control_offset + G_WORKER_STATE);
        }
    }
}

#[cfg(test)]
mod tests {
    use std::cell::{Cell, RefCell};
    use std::rc::Rc;

    use areneon_loop::encode::{Per, RowRef};
    use areneon_loop::sampler::Player;

    use super::super::ring_layout::tests::{golden, golden_params};
    use super::*;

    /// The shared object in memory.
    #[derive(Clone)]
    struct Mem(Rc<RefCell<Vec<u8>>>);

    impl Backing for Mem {
        fn read_at(&self, buf: &mut [u8], offset: u64) -> io::Result<()> {
            let data = self.0.borrow();
            let at = offset as usize;
            buf.copy_from_slice(
                data.get(at..at + buf.len())
                    .ok_or(io::ErrorKind::UnexpectedEof)?,
            );
            Ok(())
        }

        fn write_at(&self, buf: &[u8], offset: u64) -> io::Result<()> {
            let at = offset as usize;
            self.0.borrow_mut()[at..at + buf.len()].copy_from_slice(buf);
            Ok(())
        }

        fn size(&self) -> io::Result<u64> {
            Ok(self.0.borrow().len() as u64)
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
    }

    /// The service, run synchronously inside `wait`: it answers every pending section, as the Python service does
    /// (probabilities `1 / candidates` over a row's candidates), or misbehaves as `mode` says.
    struct Fake {
        mem: Mem,
        layout: Layout,
        mode: Mode,
        waits: Rc<Cell<u32>>,
        wakes: Rc<Cell<u32>>,
        ready_on_wait: bool,
    }

    fn u64_at(mem: &Mem, at: u64) -> u64 {
        let mut b = [0_u8; 8];
        mem.read_at(&mut b, at).unwrap();
        u64::from_le_bytes(b)
    }

    impl Wakeups for Fake {
        fn wake_req(&mut self) -> io::Result<()> {
            self.wakes.set(self.wakes.get() + 1);
            Ok(())
        }

        fn wait(&mut self, _timeout: Duration) -> io::Result<WaitEvent> {
            self.waits.set(self.waits.get() + 1);
            if self.ready_on_wait {
                self.mem
                    .write_at(&1_u32.to_le_bytes(), self.layout.control_offset)
                    .unwrap();
            }
            match self.mode {
                Mode::Silent => return Ok(WaitEvent::Timeout),
                Mode::Gone => return Ok(WaitEvent::ServiceGone),
                Mode::Stopped => {
                    self.mem
                        .write_at(&2_u32.to_le_bytes(), self.layout.control_offset)
                        .unwrap();
                    return Ok(WaitEvent::Woken);
                }
                _ => {}
            }
            for s in &self.layout.sections {
                let (req, done) = (
                    u64_at(&self.mem, s.control_offset),
                    u64_at(&self.mem, s.control_offset + 8),
                );
                if req == done {
                    continue;
                }
                let mut word = [0_u8; 4];
                self.mem.read_at(&mut word, s.control_offset + 16).unwrap();
                let live = u64::from(u32::from_le_bytes(word));
                let width = s.max_candidates as usize;
                for r in 0..live as usize {
                    let mut meta = [0_u8; 4];
                    self.mem
                        .read_at(&mut meta, s.meta_offset + 16 * r as u64)
                        .unwrap();
                    let n = u32::from_le_bytes(meta) as usize;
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
                        .write_at(&bytes, s.probs_offset + (r * width * 4) as u64)
                        .unwrap();
                }
                let status = u32::from(self.mode == Mode::StatusError);
                self.mem
                    .write_at(&status.to_le_bytes(), s.control_offset + 20)
                    .unwrap();
                let done = if self.mode == Mode::Skips {
                    req + 1
                } else {
                    req
                };
                self.mem
                    .write_at(&done.to_le_bytes(), s.control_offset + 8)
                    .unwrap();
            }
            Ok(WaitEvent::Woken)
        }
    }

    /// The arena's buffers for tests: each value is `(tensor + 1) * 1000 + index`.
    struct Arena {
        int: Vec<Vec<i64>>,
        float: Vec<Vec<f32>>,
    }

    const STRIDES: [usize; 8] = [6, 3, 2, 1, 2, 4, 2, 1];

    fn arena() -> (Arena, Vec<RowTensor>) {
        let values =
            |t: usize| 40 * STRIDES[t].max(1) * if TENSOR_PER_CANDIDATE[t] { 4 } else { 1 };
        let mut a = Arena {
            int: Vec::new(),
            float: Vec::new(),
        };
        let mut order = Vec::new();
        for t in 0..8 {
            let n = values(t);
            if TENSOR_DTYPE[t] == 1 {
                a.int
                    .push((0..n).map(|i| (t as i64 + 1) * 1000 + i as i64).collect());
                order.push((t, a.int.len() - 1));
            } else {
                a.float.push(
                    (0..n)
                        .map(|i| (t as f32 + 1.0) * 1000.0 + i as f32)
                        .collect(),
                );
                order.push((t, a.float.len() - 1));
            }
        }
        let tensors = order
            .iter()
            .map(|&(t, i)| {
                let (address, capacity) = if TENSOR_DTYPE[t] == 1 {
                    (a.int[i].as_ptr() as usize, a.int[i].len())
                } else {
                    (a.float[i].as_ptr() as usize, a.float[i].len())
                };
                RowTensor {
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
                }
            })
            .collect();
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
    }

    fn rig(mode: Mode, image: Vec<u8>) -> Rig {
        let params = golden_params();
        let mem = Mem(Rc::new(RefCell::new(image)));
        let (waits, wakes) = (Rc::new(Cell::new(0)), Rc::new(Cell::new(0)));
        let fake = Fake {
            mem: mem.clone(),
            layout: params.layout().unwrap(),
            mode,
            waits: waits.clone(),
            wakes: wakes.clone(),
            ready_on_wait: false,
        };
        let policy = RingPolicy::new(mem.clone(), fake, params, Json::Null)
            .with_timeout(Duration::from_millis(50));
        Rig {
            policy,
            mem,
            waits,
            wakes,
        }
    }

    fn ready(rig: &mut Rig, tensors: &[RowTensor]) -> Result<(), PortError> {
        rig.policy.ready(tensors)
    }

    fn infer(
        rig: &mut Rig,
        tensors: &[RowTensor],
        rows: &[RowInfo],
        answers: &mut [f32],
    ) -> Result<(), PortError> {
        rig.policy.infer(
            &Batch {
                half: 0,
                temperature_ppm: 1_000_000,
                rows,
                tensors,
            },
            answers,
        )
    }

    fn message(r: Result<(), PortError>) -> String {
        r.unwrap_err().0
    }

    #[test]
    fn the_golden_ring_opens_and_a_round_trip_continues_its_sequence() {
        let (_arena, tensors) = arena();
        let mut rig = rig(Mode::Normal, golden());
        ready(&mut rig, &tensors).unwrap();
        // golden: section (half 0, battle, bucket 0) is answered once (req = done = 1)
        let rows = [row(0, 5, 0, 2, 2), row(1, 7, 2, 1, 2)];
        let mut answers = [0.0_f32; 3];
        infer(&mut rig, &tensors, &rows, &mut answers).unwrap();
        assert_eq!(answers, [0.5, 0.5, 1.0]);
        assert_eq!(rig.policy.replays(), 1);
        assert_eq!(rig.wakes.get(), 1);
        let layout = golden_params().layout().unwrap();
        let s = &layout.sections[0];
        assert_eq!(u64_at(&rig.mem, s.control_offset), 2);
        assert_eq!(u64_at(&rig.mem, s.control_offset + 8), 2);
        // the row table of row 0: candidates, mon_rows, n_own, flags
        let mut meta = [0_u8; 16];
        rig.mem.read_at(&mut meta, s.meta_offset).unwrap();
        assert_eq!(meta, [2, 0, 0, 0, 2, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0]);
        // tensor 0 (mon_cat, stride 6, per row): row 0 holds the arena's ordinal 5, its first 2 token rows of 2 values
        let mut block = [0_u8; 8 * 8];
        rig.mem.read_at(&mut block, s.tensor_offsets[0]).unwrap();
        let got: Vec<i64> = block
            .chunks_exact(8)
            .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(got, [1030, 1031, 1032, 1033, 0, 0, 0, 0]);
        // tensor 7 (pending, per candidate, stride 1): row 1 (arena offset 2) at r * max_candidates
        let mut pending = [0_u8; 4 * 4];
        rig.mem.read_at(&mut pending, s.tensor_offsets[7]).unwrap();
        let got: Vec<f32> = pending
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(got, [8000.0, 8001.0, 8002.0, 0.0]);
    }

    #[test]
    fn more_rows_than_a_section_holds_go_in_rounds() {
        let (_arena, tensors) = arena();
        let mut rig = rig(Mode::Normal, golden());
        ready(&mut rig, &tensors).unwrap();
        // the width-2 bucket has 3 rows per graph: 5 rows are two rounds on one section; a width-4 row rides in round 0
        let mut rows: Vec<RowInfo> = (0..5).map(|i| row(i, i, i * 2, 2, 2)).collect();
        rows.push(row(9, 9, 10, 4, 4));
        let mut answers = [0.0_f32; 14];
        infer(&mut rig, &tensors, &rows, &mut answers).unwrap();
        assert_eq!(rig.policy.replays(), 3);
        assert_eq!(rig.wakes.get(), 2);
        assert!(answers[..10].iter().all(|p| *p == 0.5));
        assert!(answers[10..].iter().all(|p| *p == 0.25));
    }

    #[test]
    fn a_wake_that_is_already_answered_is_not_waited_for() {
        let (_arena, tensors) = arena();
        let mut rig = rig(Mode::Normal, golden());
        ready(&mut rig, &tensors).unwrap();
        // the first load finds nothing; one wait answers it, and the re-read after the wake finishes without another wait
        infer(&mut rig, &tensors, &[row(0, 0, 0, 2, 2)], &mut [0.0; 2]).unwrap();
        assert_eq!(rig.waits.get(), 1);
    }

    #[test]
    fn the_service_is_waited_for_at_start_up_and_a_stopped_or_absent_one_fails() {
        let (_arena, tensors) = arena();
        let mut starting = golden();
        let control = golden_params().layout().unwrap().control_offset as usize;
        starting[control..control + 4].copy_from_slice(&0_u32.to_le_bytes());
        let mut rig1 = rig(Mode::Normal, starting.clone());
        rig1.policy.wakes.ready_on_wait = true;
        ready(&mut rig1, &tensors).unwrap();
        assert!(rig1.waits.get() >= 1);
        let mut rig2 = rig(Mode::Normal, starting.clone());
        assert!(message(ready(&mut rig2, &tensors)).contains("not ready in time"));
        let mut rig3 = rig(Mode::Gone, starting.clone());
        assert!(message(ready(&mut rig3, &tensors)).contains("exited"));
        starting[control..control + 4].copy_from_slice(&2_u32.to_le_bytes());
        let mut rig4 = rig(Mode::Normal, starting);
        assert!(message(ready(&mut rig4, &tensors)).contains("stopped"));
    }

    #[test]
    fn any_difference_from_the_header_the_worker_computed_fails_closed() {
        let (_arena, tensors) = arena();
        let control = golden_params().layout().unwrap().control_offset as usize;
        let flips = [
            9,   // format
            16,  // encoder_format
            30,  // encoder_digest
            60,  // layout_hash
            104, // max_picks
            147, // a stride
            180, // a dtype
            300, // a section entry
        ];
        for at in flips {
            let mut image = golden();
            image[at] ^= 1;
            let mut rig = rig(Mode::Normal, image);
            assert!(
                message(ready(&mut rig, &tensors)).contains("header differs"),
                "{at}"
            );
        }
        let mut short = golden();
        short.truncate(short.len() - 64);
        assert!(message(ready(&mut rig(Mode::Normal, short), &tensors)).contains("size differs"));
        // a request pending at start-up
        let mut image = golden();
        image[control + 64 + 8..control + 64 + 16].copy_from_slice(&0_u64.to_le_bytes());
        assert!(
            message(ready(&mut rig(Mode::Normal, image), &tensors)).contains("pending at start-up")
        );
        // arena tensors that are not the ring's
        let mut wrong = arena().1;
        wrong[3].name = "seed";
        assert!(
            message(ready(&mut rig(Mode::Normal, golden()), &wrong))
                .contains("not the ring's tensor")
        );
        assert!(message(ready(&mut rig(Mode::Normal, golden()), &tensors[..7])).contains("eight"));
        // an infer before the ring was opened
        let mut unopened = rig(Mode::Normal, golden());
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
            let mut rig = rig(mode, golden());
            ready(&mut rig, &tensors).unwrap();
            let rows = [row(0, 0, 0, 1, 2)];
            let e = message(infer(&mut rig, &tensors, &rows, &mut [0.0; 1]));
            assert!(e.contains(rule), "{e}");
        }
    }

    #[test]
    fn rows_that_do_not_fit_are_refused_before_anything_is_published() {
        let (_arena, tensors) = arena();
        let mut rig = rig(Mode::Normal, golden());
        ready(&mut rig, &tensors).unwrap();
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
        let out = rig.policy.infer(
            &Batch {
                half: 2,
                temperature_ppm: 1,
                rows: &[],
                tensors: &tensors,
            },
            &mut [],
        );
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
    fn the_environment_and_the_worker_state_word() {
        let (_arena, tensors) = arena();
        let mut rig = rig(Mode::Normal, golden());
        assert_eq!(rig.policy.environment().unwrap(), Json::Null);
        ready(&mut rig, &tensors).unwrap();
        let control = golden_params().layout().unwrap().control_offset;
        let mem = rig.mem.clone();
        drop(rig);
        let mut word = [0_u8; 4];
        mem.read_at(&mut word, control + 4).unwrap();
        assert_eq!(
            u32::from_le_bytes(word),
            1,
            "a worker exit sets worker_state"
        );
    }
}
