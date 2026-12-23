//! The only module of the worker with `unsafe` code (ADR-034 section 2, risk C-5): the mapping of the ring and what the
//! standard library does not offer for it.
//!
//! - [`Mapping`]: the shared object mapped `MAP_SHARED`; the control words are accessed with `AtomicU64::from_ptr` and
//!   `AtomicU32::from_ptr` (Release stores, Acquire loads, as the spec says) and the section data with
//!   `copy_nonoverlapping`. Every access is bounds-checked against the mapping, and the mapping is unmapped on drop.
//! - [`Eventfds`]: the two eventfds the service inherited to the worker, `poll(2)` on the `done` eventfd and the
//!   service's pidfd, and the liveness rule (`PR_SET_PDEATHSIG`, `getppid`, `pidfd_open`).
//! - [`views`]: read-only byte views of the arena buffers of a parked half-wave.
//!
//! The protocol is in `ring.rs` and is tested on a fake; the tests here use real descriptors.

#![allow(unsafe_code)]

use std::fs::File;
use std::io::{self, Read, Write};
use std::os::fd::{AsRawFd, FromRawFd};
use std::ptr;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::time::Duration;

use areneon_loop::encode::Per;

use super::policy::Batch;
use super::ring::{Backing, WaitEvent, Wakeups};

fn invalid(rule: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, rule)
}

/// The seals the service puts on a ring's memfd before it hands the descriptor on: no shrinking, no growing, no more
/// seals. A ring descriptor without all three is refused.
const RING_SEALS: libc::c_int = libc::F_SEAL_SHRINK | libc::F_SEAL_GROW | libc::F_SEAL_SEAL;

/// The ring object mapped into this process.
///
/// The ring is an anonymous memfd sealed against resizing ([`Mapping::map_sealed`]): shrinking a file under a live
/// `MAP_SHARED` mapping makes an access past the new end raise `SIGBUS` in this process, and the bounds checks cannot
/// see it, so a descriptor that could still shrink is never mapped.
pub struct Mapping {
    base: *mut u8,
    len: usize,
}

impl Mapping {
    /// Map the whole of `file`, shared and writable.
    ///
    /// # Errors
    /// An empty file or a refused `mmap`.
    pub fn map(file: &File) -> io::Result<Self> {
        let len = usize::try_from(file.metadata()?.len())
            .map_err(|_| invalid("the ring is too large"))?;
        if len == 0 {
            return Err(invalid("the ring object is empty"));
        }
        // SAFETY: a fresh shared mapping of an open descriptor at a kernel-chosen address (no `MAP_FIXED`); the result is
        // checked against `MAP_FAILED` before use.
        let base = unsafe {
            libc::mmap(
                ptr::null_mut(),
                len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED,
                file.as_raw_fd(),
                0,
            )
        };
        if base == libc::MAP_FAILED {
            return Err(io::Error::last_os_error());
        }
        Ok(Self {
            base: base.cast(),
            len,
        })
    }

    /// Map the ring descriptor the service passed: the memfd, refused unless it carries the shrink, grow and seal seals.
    ///
    /// # Errors
    /// A descriptor that is not a memfd or lacks a seal, an empty object or a refused `mmap`.
    pub fn map_sealed(file: &File) -> io::Result<Self> {
        let target = std::fs::read_link(format!("/proc/self/fd/{}", file.as_raw_fd()))?;
        if !target.to_string_lossy().starts_with("/memfd:") {
            return Err(invalid("the ring descriptor is not a memfd"));
        }
        // SAFETY: `fcntl(F_GET_SEALS)` only reads the seals of an open descriptor.
        let seals = unsafe { libc::fcntl(file.as_raw_fd(), libc::F_GET_SEALS) };
        if seals < 0 || seals & RING_SEALS != RING_SEALS {
            return Err(invalid(
                "the ring descriptor is not a memfd sealed against resizing",
            ));
        }
        Self::map(file)
    }

    /// The pointer of `bytes` bytes at `offset`, checked against the mapping and (for words) the alignment.
    fn at(&self, offset: u64, bytes: usize, align: usize) -> io::Result<*mut u8> {
        let offset =
            usize::try_from(offset).map_err(|_| invalid("an offset lies outside the ring"))?;
        let end = offset
            .checked_add(bytes)
            .ok_or_else(|| invalid("an offset lies outside the ring"))?;
        if end > self.len || offset % align != 0 {
            return Err(invalid("an access lies outside the ring or is misaligned"));
        }
        // SAFETY: `offset + bytes <= len`, so the pointer stays inside the mapping.
        Ok(unsafe { self.base.add(offset) })
    }
}

impl Drop for Mapping {
    fn drop(&mut self) {
        // SAFETY: `base` and `len` are those of the mapping made in `map`, unmapped once, here; no view outlives `self`
        // (every access borrows it).
        unsafe {
            libc::munmap(self.base.cast(), self.len);
        }
    }
}

impl Backing for Mapping {
    fn size(&self) -> u64 {
        self.len as u64
    }

    fn read_bytes(&self, offset: u64, buf: &mut [u8]) -> io::Result<()> {
        let src = self.at(offset, buf.len(), 1)?;
        // SAFETY: `src` is valid for `buf.len()` bytes of the mapping (checked in `at`) and `buf` is a distinct
        // allocation, so the ranges do not overlap. The protocol gives the reader this range after an Acquire load.
        unsafe { ptr::copy_nonoverlapping(src, buf.as_mut_ptr(), buf.len()) };
        Ok(())
    }

    fn write_bytes(&self, offset: u64, buf: &[u8]) -> io::Result<()> {
        let dst = self.at(offset, buf.len(), 1)?;
        // SAFETY: as in `read_bytes`, in the other direction; the protocol gives the writer this range until it
        // publishes it with a Release store.
        unsafe { ptr::copy_nonoverlapping(buf.as_ptr(), dst, buf.len()) };
        Ok(())
    }

    fn load_u64(&self, offset: u64) -> io::Result<u64> {
        let word = self.at(offset, 8, 8)?;
        // SAFETY: the word is 8-byte aligned and inside the mapping (checked in `at`), which is live while `self` is.
        Ok(unsafe { AtomicU64::from_ptr(word.cast()) }.load(Ordering::Acquire))
    }

    fn store_u64(&self, offset: u64, value: u64) -> io::Result<()> {
        let word = self.at(offset, 8, 8)?;
        // SAFETY: as in `load_u64`.
        unsafe { AtomicU64::from_ptr(word.cast()) }.store(value, Ordering::Release);
        Ok(())
    }

    fn load_u32(&self, offset: u64) -> io::Result<u32> {
        let word = self.at(offset, 4, 4)?;
        // SAFETY: the word is 4-byte aligned and inside the mapping (checked in `at`).
        Ok(unsafe { AtomicU32::from_ptr(word.cast()) }.load(Ordering::Acquire))
    }

    fn store_u32(&self, offset: u64, value: u32) -> io::Result<()> {
        let word = self.at(offset, 4, 4)?;
        // SAFETY: as in `load_u32`.
        unsafe { AtomicU32::from_ptr(word.cast()) }.store(value, Ordering::Release);
        Ok(())
    }
}

/// A descriptor number the process inherited, as an owned file. Refuses the standard streams and a number that is not
/// open, so a wrong command line cannot adopt a descriptor the process does not own.
fn adopt(fd: i32) -> io::Result<File> {
    // SAFETY: `fcntl(F_GETFD)` only reads the descriptor's flags.
    let open = fd > 2 && unsafe { libc::fcntl(fd, libc::F_GETFD) } >= 0;
    if !open {
        return Err(invalid(
            "a ring descriptor is an inherited descriptor above 2",
        ));
    }
    // SAFETY: the descriptor is open (checked above) and the service passed it to this process only for this
    // worker (`pass_fds`); nothing else in the process owns it, so this file is its single owner.
    Ok(unsafe { File::from_raw_fd(fd) })
}

/// The ring's memfd the service passed at descriptor number `fd`, mapped. The descriptor is closed again: the mapping
/// keeps the object alive.
///
/// # Errors
/// A descriptor that is not an inherited open descriptor above 2, or not a sealed memfd (see [`Mapping::map_sealed`]).
pub fn adopt_ring(fd: i32) -> io::Result<Mapping> {
    Mapping::map_sealed(&adopt(fd)?)
}

/// A pidfd of `pid`.
fn pidfd_open(pid: i32) -> io::Result<File> {
    // SAFETY: `pidfd_open(pid, 0)` takes two integers and returns a new descriptor or -1.
    let fd = unsafe { libc::syscall(libc::SYS_pidfd_open, i64::from(pid), 0_i64) };
    let fd = i32::try_from(fd)
        .ok()
        .filter(|fd| *fd >= 0)
        .ok_or_else(io::Error::last_os_error)?;
    // SAFETY: the descriptor was just returned to this process and nothing else owns it.
    Ok(unsafe { File::from_raw_fd(fd) })
}

/// The `req` and `done` eventfds and the liveness pidfd of the service.
pub struct Eventfds {
    req: File,
    done: File,
    service: Option<File>,
}

impl Eventfds {
    /// Adopt the descriptors of the command line.
    ///
    /// # Errors
    /// A descriptor that is not an inherited open descriptor, or the same descriptor twice.
    pub fn adopt(req: i32, done: i32) -> io::Result<Self> {
        if req == done {
            return Err(invalid("the req and done descriptors are two descriptors"));
        }
        Ok(Self {
            req: adopt(req)?,
            done: adopt(done)?,
            service: None,
        })
    }

    /// The liveness rule of the spec: die with the parent, check the parent is the service, and watch its pidfd on
    /// every wait.
    ///
    /// # Errors
    /// The parent is not the service, or the kernel refuses the calls.
    pub fn watch_service(&mut self, service_pid: i32) -> io::Result<()> {
        // SAFETY: `prctl(PR_SET_PDEATHSIG, SIGKILL)` takes two integers and changes only this process's own signal setting.
        let set = unsafe {
            libc::prctl(
                libc::PR_SET_PDEATHSIG,
                libc::c_ulong::try_from(libc::SIGKILL).unwrap_or(9),
            )
        };
        if set != 0 {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: `getppid` takes no argument and has no effect.
        if unsafe { libc::getppid() } != service_pid {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                "the parent is not the inference service",
            ));
        }
        self.service = Some(pidfd_open(service_pid)?);
        Ok(())
    }

    #[cfg(test)]
    fn watch_pidfd(&mut self, pidfd: File) {
        self.service = Some(pidfd);
    }
}

impl Wakeups for Eventfds {
    fn wake_req(&mut self) -> io::Result<()> {
        match self.req.write_all(&1_u64.to_ne_bytes()) {
            // a full counter is a wake that is already pending
            Err(e) if e.kind() == io::ErrorKind::WouldBlock => Ok(()),
            other => other,
        }
    }

    fn wait(&mut self, timeout: Duration) -> io::Result<WaitEvent> {
        let mut fds = vec![libc::pollfd {
            fd: self.done.as_raw_fd(),
            events: libc::POLLIN,
            revents: 0,
        }];
        if let Some(service) = &self.service {
            fds.push(libc::pollfd {
                fd: service.as_raw_fd(),
                events: libc::POLLIN,
                revents: 0,
            });
        }
        let millis = i32::try_from(timeout.as_millis()).unwrap_or(i32::MAX);
        // SAFETY: `fds` is a live array of `fds.len()` `pollfd` structures, which `poll` reads and writes in place.
        let ready = unsafe { libc::poll(fds.as_mut_ptr(), fds.len() as libc::nfds_t, millis) };
        if ready < 0 {
            let e = io::Error::last_os_error();
            return if e.kind() == io::ErrorKind::Interrupted {
                Ok(WaitEvent::Woken)
            } else {
                Err(e)
            };
        }
        if ready == 0 {
            return Ok(WaitEvent::Timeout);
        }
        if fds.get(1).is_some_and(|f| f.revents != 0) {
            return Ok(WaitEvent::ServiceGone);
        }
        // drain, then the caller re-reads the control words (the wake order of the spec)
        let mut counter = [0_u8; 8];
        match (&self.done).read(&mut counter) {
            Ok(_) => Ok(WaitEvent::Woken),
            Err(e) if e.kind() == io::ErrorKind::WouldBlock => Ok(WaitEvent::Woken),
            Err(e) => Err(e),
        }
    }
}

/// A read-only view of one arena buffer: its bytes, as the row encoder wrote them.
pub struct ArenaView<'a> {
    pub name: &'static str,
    pub stride: usize,
    pub per_candidate: bool,
    pub bytes: &'a [u8],
}

/// The arena's buffers of a parked half-wave as byte views, valid for the batch's lifetime `'h`.
///
/// The invariant that makes this sound is the batch's: a [`Batch<'h>`] is built only by the issuing loop
/// (`driver::answer`, whose constructor is private to the worker) from `Host::row_tensors` of a half-wave that is parked,
/// and it holds the host's mutable borrow of the answer buffer for `'h`, so the arena outlives every view.
/// The addresses are those of `RowArena::tensors`: the buffers are allocated once for the host's life and never
/// reallocated (`host.rs`), and while the half-wave is parked no job writes its arena, so the bytes are stable for the
/// call. The views are valid no longer than the batch's borrow, and the loop holds the host borrowed meanwhile.
///
/// # Errors
/// A buffer with a null or misaligned address, or with an unknown dtype.
pub fn views<'h>(batch: &Batch<'h>) -> io::Result<Vec<ArenaView<'h>>> {
    batch
        .tensors
        .iter()
        .map(|t| {
            let size = match t.dtype {
                "int64" => 8,
                "float32" => 4,
                _ => return Err(invalid("an arena buffer has an unknown dtype")),
            };
            if (t.address == 0 && t.capacity > 0) || t.address % size != 0 {
                return Err(invalid("an arena buffer's address is null or misaligned"));
            }
            let bytes_len = t
                .capacity
                .checked_mul(size)
                .filter(|n| isize::try_from(*n).is_ok())
                .ok_or_else(|| invalid("an arena buffer's size overflows"))?;
            let bytes: &[u8] = if t.capacity == 0 {
                &[]
            } else {
                // SAFETY: the address and capacity (in values of `size` bytes) are those of a live, aligned `Vec` of the
                // row arena, valid for reads of `capacity * size` bytes for the batch's borrow (see above).
                unsafe { std::slice::from_raw_parts(t.address as *const u8, bytes_len) }
            };
            Ok(ArenaView {
                name: t.name,
                stride: t.stride,
                per_candidate: matches!(t.per, Per::Candidate),
                bytes,
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use std::os::fd::IntoRawFd;
    use std::process::Command;

    use areneon_loop::encode::RowTensor;

    use super::*;

    /// Tensors as the arena lists them, for the tests of the views.
    fn tensor(
        name: &'static str,
        dtype: &'static str,
        address: usize,
        capacity: usize,
    ) -> RowTensor {
        RowTensor {
            name,
            dtype,
            address,
            capacity,
            stride: 1,
            per: Per::Row,
        }
    }

    fn eventfd() -> File {
        // SAFETY: `eventfd(0, EFD_NONBLOCK)` returns a new descriptor or -1; the descriptor is owned by the returned file.
        let fd = unsafe { libc::eventfd(0, libc::EFD_NONBLOCK) };
        assert!(fd > 2, "an eventfd");
        unsafe { File::from_raw_fd(fd) }
    }

    fn dup(file: &File) -> File {
        file.try_clone().unwrap()
    }

    /// Eventfds over fresh descriptors, with handles on the peer ends of both.
    fn pair() -> (Eventfds, File, File) {
        let (req, done) = (eventfd(), eventfd());
        let (req_peer, done_peer) = (dup(&req), dup(&done));
        let wakes = Eventfds::adopt(req.into_raw_fd(), done.into_raw_fd()).unwrap();
        (wakes, req_peer, done_peer)
    }

    #[test]
    fn adopting_refuses_a_closed_or_standard_or_repeated_descriptor() {
        assert!(Eventfds::adopt(0, 1).is_err());
        assert!(Eventfds::adopt(987, 988).is_err());
        let e = eventfd();
        let fd = e.as_raw_fd();
        assert!(Eventfds::adopt(fd, fd).is_err());
        let spare = e.try_clone().unwrap();
        assert!(Eventfds::adopt(spare.into_raw_fd(), 989).is_err());
    }

    #[test]
    fn a_wake_is_a_write_to_req_and_done_is_polled_and_drained() {
        let (mut wakes, req_peer, done_peer) = pair();
        wakes.wake_req().unwrap();
        let mut counter = [0_u8; 8];
        (&req_peer).read_exact(&mut counter).unwrap();
        assert_eq!(u64::from_ne_bytes(counter), 1);
        // nothing on done: a timeout
        assert_eq!(
            wakes.wait(Duration::from_millis(20)).unwrap(),
            WaitEvent::Timeout
        );
        // a wake on done returns at once and is drained, so the next wait times out again
        (&done_peer).write_all(&1_u64.to_ne_bytes()).unwrap();
        assert_eq!(
            wakes.wait(Duration::from_secs(5)).unwrap(),
            WaitEvent::Woken
        );
        assert_eq!(
            wakes.wait(Duration::from_millis(20)).unwrap(),
            WaitEvent::Timeout
        );
    }

    #[test]
    fn a_full_req_counter_is_a_wake_already_pending() {
        let (mut wakes, req_peer, _done) = pair();
        (&req_peer)
            .write_all(&(u64::MAX - 1).to_ne_bytes())
            .unwrap();
        wakes.wake_req().unwrap();
    }

    #[test]
    fn an_exited_service_wakes_the_wait_through_its_pidfd() {
        let (mut wakes, _req, _done) = pair();
        let mut child = Command::new("sleep").arg("30").spawn().unwrap();
        let pid = i32::try_from(child.id()).unwrap();
        wakes.watch_pidfd(pidfd_open(pid).unwrap());
        assert_eq!(
            wakes.wait(Duration::from_millis(20)).unwrap(),
            WaitEvent::Timeout
        );
        child.kill().unwrap();
        child.wait().unwrap();
        assert_eq!(
            wakes.wait(Duration::from_secs(5)).unwrap(),
            WaitEvent::ServiceGone
        );
    }

    #[test]
    fn the_liveness_rule_checks_the_parent_and_opens_the_pidfd() {
        let (mut wakes, _req, _done) = pair();
        // SAFETY: `getppid` takes no argument and has no effect.
        let parent = unsafe { libc::getppid() };
        let wrong = wakes.watch_service(parent + 1).unwrap_err();
        assert_eq!(wrong.kind(), io::ErrorKind::PermissionDenied);
        wakes.watch_service(parent).unwrap();
        assert!(wakes.service.is_some());
        assert!(pidfd_open(i32::MAX).is_err());
    }

    /// A file of `len` bytes that no other test of this process holds: the tests run in parallel and each deletes its own.
    fn temp_file(len: usize) -> (File, std::path::PathBuf) {
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!("areneon-map-{}-{n}", std::process::id()));
        let file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .open(&path)
            .unwrap();
        file.set_len(len as u64).unwrap();
        (file, path)
    }

    #[test]
    fn the_mapping_reads_writes_and_publishes_words_and_refuses_what_is_outside() {
        let (file, path) = temp_file(4096);
        let map = Mapping::map(&file).unwrap();
        assert_eq!(map.size(), 4096);
        map.write_bytes(100, b"hello").unwrap();
        let mut buf = [0_u8; 5];
        map.read_bytes(100, &mut buf).unwrap();
        assert_eq!(&buf, b"hello");
        map.store_u64(64, 7).unwrap();
        map.store_u32(80, 9).unwrap();
        assert_eq!(
            (map.load_u64(64).unwrap(), map.load_u32(80).unwrap()),
            (7, 9)
        );
        // a second mapping of the same object sees the stores: the memory is shared
        let other = Mapping::map(&file).unwrap();
        assert_eq!(other.load_u64(64).unwrap(), 7);
        // outside, misaligned, overflowing
        assert!(map.load_u64(4096).is_err());
        assert!(map.read_bytes(4095, &mut [0_u8; 2]).is_err());
        assert!(map.load_u64(4).is_err());
        assert!(map.store_u32(2, 1).is_err());
        assert!(map.write_bytes(u64::MAX, &[1]).is_err());
        drop(map);
        drop(other);
        let (empty, empty_path) = temp_file(0);
        assert!(Mapping::map(&empty).is_err());
        std::fs::remove_file(path).unwrap();
        std::fs::remove_file(empty_path).unwrap();
    }

    /// A memfd of `len` bytes carrying `seals` (as the service makes the ring).
    fn memfd(len: usize, seals: libc::c_int) -> File {
        // SAFETY: `memfd_create` takes a NUL-terminated name and flags and returns a new descriptor or -1.
        let fd = unsafe {
            libc::memfd_create(
                c"ring".as_ptr(),
                libc::MFD_CLOEXEC | libc::MFD_ALLOW_SEALING,
            )
        };
        assert!(fd > 2, "a memfd");
        // SAFETY: the descriptor was just returned to this process and nothing else owns it.
        let file = unsafe { File::from_raw_fd(fd) };
        file.set_len(len as u64).unwrap();
        if seals != 0 {
            // SAFETY: `fcntl(F_ADD_SEALS)` takes the descriptor and a bit mask.
            let added = unsafe { libc::fcntl(fd, libc::F_ADD_SEALS, seals) };
            assert_eq!(added, 0, "the seals");
        }
        file
    }

    #[test]
    fn a_sealed_memfd_is_mapped_and_cannot_be_resized_under_the_mapping() {
        let file = memfd(4096, RING_SEALS);
        let map = Mapping::map_sealed(&file).unwrap();
        assert_eq!(map.size(), 4096);
        map.store_u64(64, 11).unwrap();
        assert_eq!(map.load_u64(64).unwrap(), 11);
        assert!(file.set_len(1).is_err(), "a sealed memfd does not shrink");
        assert!(file.set_len(8192).is_err(), "a sealed memfd does not grow");
    }

    #[test]
    fn a_descriptor_that_is_not_a_fully_sealed_memfd_is_refused() {
        for seals in [
            0,
            libc::F_SEAL_SHRINK,
            libc::F_SEAL_SHRINK | libc::F_SEAL_GROW,
            libc::F_SEAL_GROW | libc::F_SEAL_SEAL,
        ] {
            let file = memfd(4096, seals);
            assert!(Mapping::map_sealed(&file).is_err(), "seals {seals}");
        }
        let (plain, path) = temp_file(4096);
        let refused = Mapping::map_sealed(&plain).err().unwrap();
        assert!(refused.to_string().contains("not a memfd"), "a plain file");
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn the_ring_descriptor_is_adopted_and_mapped_or_refused() {
        let file = memfd(4096, RING_SEALS);
        let mapping = adopt_ring(file.into_raw_fd()).unwrap();
        assert_eq!(mapping.size(), 4096);
        let unsealed = memfd(4096, 0);
        assert!(adopt_ring(unsealed.into_raw_fd()).is_err());
        assert!(adopt_ring(987).is_err());
        assert!(adopt_ring(0).is_err());
    }

    #[test]
    fn the_views_are_the_arenas_bytes_and_refuse_a_bad_buffer() {
        let ints: Vec<i64> = vec![1, 2, 3];
        let floats: Vec<f32> = vec![1.5];
        let good = [
            tensor("a", "int64", ints.as_ptr() as usize, 3),
            tensor("b", "float32", floats.as_ptr() as usize, 1),
            tensor("c", "int64", 0, 0),
        ];
        let batch = Batch::new(0, 1_000_000, &[], &good, &mut []);
        let found = views(&batch).unwrap();
        assert_eq!(found[0].bytes.len(), 24);
        assert_eq!(found[0].bytes[..8], 1_i64.to_ne_bytes());
        assert_eq!(found[1].bytes, 1.5_f32.to_ne_bytes());
        assert!(found[2].bytes.is_empty());
        for bad in [
            tensor("x", "int32", ints.as_ptr() as usize, 3),
            tensor("x", "int64", 0, 3),
            tensor("x", "int64", ints.as_ptr() as usize + 1, 1),
            tensor("x", "int64", ints.as_ptr() as usize, usize::MAX / 4),
        ] {
            let tensors = [bad];
            assert!(views(&Batch::new(0, 1, &[], &tensors, &mut [])).is_err());
        }
    }
}
