//! The only module of the worker with `unsafe` code (ADR-034 section 2, risk C-5): what the standard library does not
//! offer for the ring, with no dependency beyond the C library `std` already links.
//!
//! - adopting the two eventfds the service inherited to the worker (`File::from_raw_fd`);
//! - `poll(2)` on the `done` eventfd and the service's pidfd, with a timeout;
//! - `prctl(PR_SET_PDEATHSIG, SIGKILL)`, `getppid` and `pidfd_open` for the liveness rule of the spec;
//! - read-only byte views of the arena's buffers (the row encoder owns them; see [`arena_views`]).
//!
//! Everything here is a thin, checked wrapper; the protocol is in `ring.rs` and is tested on a fake.

#![allow(unsafe_code)]

use std::fs::File;
use std::io::{self, Read, Write};
use std::os::fd::{AsRawFd, FromRawFd};
use std::time::Duration;

use areneon_loop::encode::RowTensor;

use super::ring::{WaitEvent, Wakeups};

#[repr(C)]
struct PollFd {
    fd: i32,
    events: i16,
    revents: i16,
}

const POLLIN: i16 = 1;
const PR_SET_PDEATHSIG: i32 = 1;
const SIGKILL: u64 = 9;
const SYS_PIDFD_OPEN: i64 = 434;
const F_GETFD: i32 = 1;

unsafe extern "C" {
    fn poll(fds: *mut PollFd, nfds: u64, timeout: i32) -> i32;
    fn prctl(option: i32, arg2: u64, ...) -> i32;
    fn getppid() -> i32;
    fn syscall(number: i64, ...) -> i64;
    fn fcntl(fd: i32, cmd: i32, ...) -> i32;
}

/// A descriptor number the process inherited, as an owned file. Refuses the standard streams and a number that is not
/// open, so a wrong command line cannot adopt a descriptor the process does not own.
fn adopt(fd: i32) -> io::Result<File> {
    // SAFETY: `fcntl(F_GETFD)` only reads the descriptor's flags.
    let open = fd > 2 && unsafe { fcntl(fd, F_GETFD) } >= 0;
    if !open {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "a ring descriptor is an inherited descriptor above 2",
        ));
    }
    // SAFETY: the descriptor is open (checked above) and the service passed it to this process only for this
    // worker (`pass_fds`); nothing else in the process owns it, so this file is its single owner.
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
    /// A descriptor that is not an inherited open descriptor.
    pub fn adopt(req: i32, done: i32) -> io::Result<Self> {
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
        if unsafe { prctl(PR_SET_PDEATHSIG, SIGKILL) } != 0 {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: `getppid` takes no argument and has no effect.
        if unsafe { getppid() } != service_pid {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                "the parent is not the inference service",
            ));
        }
        // SAFETY: `pidfd_open(pid, 0)` takes two integers and returns a new descriptor or -1.
        let fd = unsafe { syscall(SYS_PIDFD_OPEN, i64::from(service_pid), 0_i64) };
        let fd = i32::try_from(fd)
            .ok()
            .filter(|fd| *fd >= 0)
            .ok_or_else(io::Error::last_os_error)?;
        // SAFETY: the descriptor was just returned to this process and nothing else owns it.
        self.service = Some(unsafe { File::from_raw_fd(fd) });
        Ok(())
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
        let mut fds = vec![PollFd {
            fd: self.done.as_raw_fd(),
            events: POLLIN,
            revents: 0,
        }];
        if let Some(service) = &self.service {
            fds.push(PollFd {
                fd: service.as_raw_fd(),
                events: POLLIN,
                revents: 0,
            });
        }
        let millis = i32::try_from(timeout.as_millis()).unwrap_or(i32::MAX);
        // SAFETY: `fds` is a live array of `fds.len()` `pollfd` structures, which `poll` reads and writes in place.
        let ready = unsafe { poll(fds.as_mut_ptr(), fds.len() as u64, millis) };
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

/// The arena's buffers as byte views, for the rows of a parked half-wave.
///
/// # Errors
/// A buffer with a null address, a misaligned one or one with an unknown dtype.
///
/// # Safety contract
/// The addresses come from `RowArena::tensors`: the buffers are allocated once for the host's life and never
/// reallocated (`host.rs`), and during the call the half-wave is parked, so no job writes this half-wave's arena
/// while the views are read. The caller keeps the views no longer than the `infer` call.
pub fn arena_views(tensors: &[RowTensor]) -> io::Result<Vec<ArenaView<'_>>> {
    tensors
        .iter()
        .map(|t| {
            let size = match t.dtype {
                "int64" => 8,
                "float32" => 4,
                _ => {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "an arena buffer has an unknown dtype",
                    ));
                }
            };
            if (t.address == 0 && t.capacity > 0) || t.address % size != 0 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "an arena buffer's address is null or misaligned",
                ));
            }
            let bytes: &[u8] = if t.capacity == 0 {
                &[]
            } else {
                // SAFETY: the address and capacity (in values of `size` bytes) are those of a live, aligned `Vec` of the
                // row arena, valid for reads of `capacity * size` bytes for the host's life (see the safety contract above).
                unsafe { std::slice::from_raw_parts(t.address as *const u8, t.capacity * size) }
            };
            Ok(ArenaView {
                name: t.name,
                stride: t.stride,
                per_candidate: matches!(t.per, areneon_loop::encode::Per::Candidate),
                bytes,
            })
        })
        .collect()
}
