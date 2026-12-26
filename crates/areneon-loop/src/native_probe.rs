//! The native probe and its routing (ADR-032 step L4b-2b-ii, #1588): the fork's declared-state layer behind a process, the ledger's
//! admission of what it may answer, and the pieces that make [`crate::native_port::Routed`] a probe the loop can use.
//!
//! * [`ProbeProcess`] is one `ninjask-probe` child behind two named pipes: frames of `[u32 little-endian length][JSON]`, one request
//!   and one response at a time. A child that dies or stays silent ends the call (a watchdog kills a child that holds one request
//!   too long), never the game process.
//! * [`NativeProbeProcess`] is the [`NativeProbe`] over it. It registers each set by number (a set is the canonical paste the
//!   engine's validator accepted, read back into the names the layer wants by [`wire_set`]), sends the query with the sets replaced by
//!   their numbers and reads the outcome. What the layer does not model comes back as an abstention, a process that is not running as
//!   `native:process`, and the pinned probe answers it: nothing is guessed. The process is started again after a death, up to
//!   [`MAX_DEATHS`] times in a row, as the TypeScript backend does.
//! * [`LedgerAdmission`] is the differential ledger's verdict ([`Admission`]): the entities of a query (its kind, each Pokemon's species,
//!   ability, item, status and moves, the used moves and the declared field), routed by the rule of `admissionRouter`
//!   (`packages/differential/src/admission.ts`). A declared Mega Evolution names the Mega forme the engine's own forme table gives for
//!   the held stone ([`LedgerAdmission::with_form_table`]); without the table, or for a stone or species it lacks, the query is not
//!   admitted and the pinned probe answers it.
//!
//! No game rule is written here: names and ids come from the pastes and the ledger, every number from the probe.

#![allow(clippy::pedantic)]

use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::os::unix::fs::OpenOptionsExt;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::thread;
use std::time::{Duration, Instant};

use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use crate::native_port::{
    Admission, Fighter, NativeFailure, NativeProbe, ProbeFailure, ProbeQuery, ProbeResult,
};
use crate::observed::to_id;
use crate::wire::{probe_result, query_value};

/// Consecutive deaths after which the process is not started again (everything abstains `native:process`).
pub const MAX_DEATHS: u32 = 3;

/// How long a child may take to open its pipes.
/// How long a child may take to connect.
pub const START_TIMEOUT: Duration = Duration::from_secs(30);

/// The suffix of the native ledgers of the live pins (`config/backends/<format>.native-probe.admission.<suffix>.jsonl`): the Showdown
/// commit then the fork's, eight hex digits each. A pin bump moves this one line (a TypeScript test holds it to the pins).
pub const LEDGER_SUFFIX: &str = "a2eddd7d-47f9a778";
/// Linux's `O_NONBLOCK`, for opening a pipe's write end before its reader exists.
const O_NONBLOCK: i32 = 0o4000;

/// The stat order of a paste's `EVs:` line and of the layer's `points`.
fn stat_index(name: &str) -> Option<usize> {
    match name {
        "HP" => Some(0),
        "Atk" => Some(1),
        "Def" => Some(2),
        "SpA" => Some(3),
        "SpD" => Some(4),
        "Spe" => Some(5),
        _ => None,
    }
}

/// Lines of the engine's export that carry nothing the layer reads (the Champions mod fixes them).
const IGNORED_LINES: [&str; 6] = [
    "IVs: ",
    "Shiny: ",
    "Happiness: ",
    "Tera Type: ",
    "Hidden Power: ",
    "Pokeball: ",
];

/// One validated set in the layer's form, read from the engine's canonical paste: engine names, Stat Points in the stat order
/// (HP, Atk, Def, SpA, SpD, Spe), level 100 when the paste has no `Level:` line (what the engine's import gives), the other lines
/// the engine writes ignored. A line of another kind fails (the set is then left to the pinned probe).
///
/// # Errors
/// The paste is not in the engine's export form.
pub fn wire_set(paste: &str) -> Result<Value, String> {
    let mut lines = paste.lines().map(str::trim_end).filter(|l| !l.is_empty());
    let head = lines.next().ok_or("an empty paste")?;
    let (name, item) = match head.split_once(" @ ") {
        Some((name, item)) => (name.trim_end(), item.trim()),
        None => (head.trim(), ""),
    };
    let (name, gender) = if let Some(name) = name.strip_suffix(" (M)") {
        (name, "M")
    } else if let Some(name) = name.strip_suffix(" (F)") {
        (name, "F")
    } else {
        (name, "")
    };
    let species = match (name.ends_with(')'), name.rfind(" (")) {
        (true, Some(at)) => &name[at + 2..name.len() - 1],
        _ => name,
    };
    let (mut ability, mut level, mut nature) = (String::new(), 100_u64, String::new());
    let (mut points, mut moves) = ([0_u64; 6], Vec::new());
    for line in lines {
        if let Some(rest) = line.strip_prefix("Ability: ") {
            ability = rest.trim().to_string();
        } else if let Some(rest) = line.strip_prefix("Level: ") {
            level = rest
                .trim()
                .parse()
                .map_err(|_| "a level that is not a number".to_string())?;
        } else if let Some(rest) = line.strip_prefix("EVs: ") {
            for part in rest.split(" / ") {
                let (value, stat) = part
                    .trim()
                    .split_once(' ')
                    .ok_or("a stat point entry without a stat")?;
                let at = stat_index(stat.trim()).ok_or("a stat the layer does not know")?;
                points[at] = value
                    .parse()
                    .map_err(|_| "stat points that are not a number".to_string())?;
            }
        } else if let Some(rest) = line.strip_prefix("- ") {
            moves.push(rest.trim().to_string());
        } else if let Some(rest) = line.strip_suffix(" Nature") {
            nature = rest.trim().to_string();
        } else if !IGNORED_LINES.iter().any(|p| line.starts_with(p)) {
            return Err("a paste line the layer does not read".to_string());
        }
    }
    Ok(json!({
        "species": species,
        "item": item,
        "ability": ability,
        "moves": moves,
        "nature": nature,
        "gender": gender,
        "points": points,
        "level": level,
    }))
}

/// A paste as the layer and the ledger read it: [`wire_set`]'s object, the key a link registers it under, and its entities' ids.
struct ReadSet {
    wire: Value,
    key: String,
    species: String,
    item: String,
    ability: String,
}

impl ReadSet {
    fn of(paste: &str) -> Option<Self> {
        let wire = wire_set(paste).ok()?;
        let id = |part: &str| wire[part].as_str().map(to_id);
        Some(Self {
            species: id("species")?,
            item: id("item")?,
            ability: id("ability")?,
            key: wire.to_string(),
            wire,
        })
    }
}

/// The pastes a thread keeps read. A game asks about the same few sets again and again; when the store is full it starts anew.
const READ_SETS: usize = 4_096;

thread_local! {
    static READ: RefCell<HashMap<String, Option<Rc<ReadSet>>>> = RefCell::new(HashMap::new());
}

/// `paste` read, from this thread's store when it was read before; `None` when [`wire_set`] refuses it. Reading is a function of the
/// paste alone, so the store changes no answer.
fn read_set(paste: &str) -> Option<Rc<ReadSet>> {
    READ.with_borrow_mut(|read| {
        if let Some(set) = read.get(paste) {
            return set.clone();
        }
        if read.len() >= READ_SETS {
            read.clear();
        }
        let set = ReadSet::of(paste).map(Rc::new);
        read.insert(paste.to_owned(), set.clone());
        set
    })
}

/// The two ids lists of the mechanics config's `ko_blockers`, which the layer needs before the first batch.
///
/// # Errors
/// The file is missing or has no `ko_blockers`.
pub fn read_ko_blockers(config: &Path) -> Result<(Vec<String>, Vec<String>), String> {
    let text = fs::read(config).map_err(|e| format!("the mechanics config is unreadable: {e}"))?;
    let value: Value = serde_json::from_slice(&text)
        .map_err(|e| format!("the mechanics config is not JSON: {e}"))?;
    let list = |name: &str| -> Result<Vec<String>, String> {
        value["ko_blockers"][name]
            .as_array()
            .ok_or_else(|| format!("the mechanics config has no ko_blockers.{name}"))?
            .iter()
            .map(|v| {
                v.as_str()
                    .map(ToString::to_string)
                    .ok_or_else(|| "a ko blocker that is not a string".to_string())
            })
            .collect()
    };
    Ok((list("items")?, list("abilities")?))
}

static SEQUENCE: AtomicU64 = AtomicU64::new(0);

/// Wake a parent blocked opening one of the probe's pipes, without ever blocking itself. On the output pipe a non-blocking write open
/// succeeds exactly when a reader is waiting and fails at once otherwise.
fn release_pending_opens(inp: &Path, outp: &Path) {
    // a non-blocking read open always succeeds, and it wakes a writer blocked opening the input pipe
    let _ = OpenOptions::new()
        .read(true)
        .custom_flags(O_NONBLOCK)
        .open(inp);
    let _ = OpenOptions::new()
        .write(true)
        .custom_flags(O_NONBLOCK)
        .open(outp);
}

/// Kill the child through its handle (never by pid: a recycled pid could be another process).
fn kill(child: &Mutex<Child>) {
    if let Ok(mut child) = child.lock() {
        let _ = child.kill();
    }
}

/// What starts a probe process: the binary (and any arguments before the pipes), the format export it reads, and how long it may
/// hold one request.
#[derive(Clone, Debug)]
pub struct ProcessSpec {
    pub bin: PathBuf,
    /// Arguments before `--dex` (an interpreter's script path).
    pub prefix: Vec<String>,
    pub dex: PathBuf,
    /// A request that has not been answered after this long ends the process.
    pub timeout: Duration,
    /// A child that has not connected after this long is killed ([`START_TIMEOUT`] in practice).
    pub start: Duration,
}

/// One probe child behind named pipes.
#[derive(Debug)]
pub struct ProbeProcess {
    to: Option<File>,
    from: Option<File>,
    dir: PathBuf,
    epoch: Instant,
    /// Milliseconds since `epoch` plus one while a request is out, 0 when idle.
    busy: Arc<AtomicU64>,
    stop: Arc<AtomicBool>,
    child: Arc<Mutex<Child>>,
}

impl ProbeProcess {
    /// Start the child and connect to it.
    ///
    /// # Errors
    /// The pipes could not be made or the child did not start or connect in time.
    pub fn start(spec: &ProcessSpec) -> Result<Self, String> {
        let dir = std::env::temp_dir().join(format!(
            "areneon-probe-{}-{}",
            std::process::id(),
            SEQUENCE.fetch_add(1, Ordering::SeqCst)
        ));
        fs::create_dir_all(&dir).map_err(|e| format!("no directory for the pipes: {e}"))?;
        let started = Self::connect(spec, &dir);
        if started.is_err() {
            let _ = fs::remove_dir_all(&dir);
        }
        started
    }

    fn connect(spec: &ProcessSpec, dir: &Path) -> Result<Self, String> {
        let (inp, outp) = (dir.join("in"), dir.join("out"));
        let made = Command::new("mkfifo")
            .arg(&inp)
            .arg(&outp)
            .status()
            .map_err(|e| format!("mkfifo could not run: {e}"))?;
        if !made.success() {
            return Err("mkfifo failed".to_string());
        }
        let child = Command::new(&spec.bin)
            .args(&spec.prefix)
            .arg("--dex")
            .arg(&spec.dex)
            .arg("--in")
            .arg(&inp)
            .arg("--out")
            .arg(&outp)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::inherit())
            .spawn()
            .map_err(|e| format!("the native probe could not start: {e}"))?;
        let child = Arc::new(Mutex::new(child));
        let mut process = Self {
            to: None,
            from: None,
            dir: dir.to_path_buf(),
            epoch: Instant::now(),
            busy: Arc::new(AtomicU64::new(0)),
            stop: Arc::new(AtomicBool::new(false)),
            child: Arc::clone(&child),
        };
        // a child that never connects must not hang the open of its pipes: the guard kills it and opens the other ends itself
        let (done, waiting) = mpsc::channel::<()>();
        let (guarded_in, guarded_out, doomed, start) =
            (inp.clone(), outp.clone(), Arc::clone(&child), spec.start);
        let expired = Arc::new(AtomicBool::new(false));
        let lapsed = Arc::clone(&expired);
        let guard = thread::spawn(move || {
            if waiting.recv_timeout(start) == Err(mpsc::RecvTimeoutError::Timeout) {
                lapsed.store(true, Ordering::SeqCst);
                kill(&doomed);
                // The parent may be blocked opening a pipe, which returns only when the other end opens; retry until it has
                // moved on.
                while waiting.recv_timeout(Duration::from_millis(20))
                    == Err(mpsc::RecvTimeoutError::Timeout)
                {
                    release_pending_opens(&guarded_in, &guarded_out);
                }
            }
        });
        let opened = Self::open_pipes(&inp, &outp, &child, spec.start);
        let _ = done.send(());
        let _ = guard.join();
        let (to, from) = opened?;
        // the guard killed the child at the deadline and may have released the opens itself: that is not a start
        if expired.load(Ordering::SeqCst) {
            return Err("the native probe did not start in time".to_string());
        }
        process.to = Some(to);
        process.from = Some(from);
        process.watch(spec.timeout);
        Ok(process)
    }

    fn open_pipes(
        inp: &Path,
        outp: &Path,
        child: &Mutex<Child>,
        start: Duration,
    ) -> Result<(File, File), String> {
        let deadline = Instant::now() + start;
        // the child opens its input first: our write end opens (non-blocking) only once its read end exists
        let probe = loop {
            match OpenOptions::new()
                .write(true)
                .custom_flags(O_NONBLOCK)
                .open(inp)
            {
                Ok(file) => break file,
                Err(_)
                    if child
                        .lock()
                        .is_ok_and(|mut c| matches!(c.try_wait(), Ok(Some(_)))) =>
                {
                    return Err("the native probe ended before it connected".to_string());
                }
                Err(_) if Instant::now() < deadline => thread::sleep(Duration::from_millis(1)),
                Err(e) => return Err(format!("the native probe did not start in time ({e})")),
            }
        };
        let to = OpenOptions::new()
            .write(true)
            .open(inp)
            .map_err(|e| format!("the native probe's input could not be opened: {e}"))?;
        drop(probe);
        let from =
            File::open(outp).map_err(|e| format!("the native probe's output did not open: {e}"))?;
        Ok((to, from))
    }

    fn watch(&self, timeout: Duration) {
        let (busy, stop, epoch, child) = (
            Arc::clone(&self.busy),
            Arc::clone(&self.stop),
            self.epoch,
            Arc::clone(&self.child),
        );
        let limit = u64::try_from(timeout.as_millis()).unwrap_or(u64::MAX);
        thread::spawn(move || {
            while !stop.load(Ordering::SeqCst) {
                thread::sleep(Duration::from_millis(100));
                let since = busy.load(Ordering::SeqCst);
                let now = u64::try_from(epoch.elapsed().as_millis()).unwrap_or(u64::MAX);
                if since != 0 && now.saturating_add(1).saturating_sub(since) > limit {
                    kill(&child);
                    break;
                }
            }
        });
    }

    fn exchange(&mut self, body: &[u8]) -> Result<Vec<u8>, String> {
        let broke = |e: std::io::Error| format!("the native probe's pipe broke ({e})");
        let len = u32::try_from(body.len()).map_err(|_| "a request frame is too long")?;
        let to = self.to.as_mut().ok_or("the native probe is closed")?;
        to.write_all(&len.to_le_bytes()).map_err(broke)?;
        to.write_all(body).map_err(broke)?;
        to.flush().map_err(broke)?;
        let from = self.from.as_mut().ok_or("the native probe is closed")?;
        let mut head = [0_u8; 4];
        from.read_exact(&mut head).map_err(broke)?;
        let mut frame = vec![0_u8; u32::from_le_bytes(head) as usize];
        from.read_exact(&mut frame).map_err(broke)?;
        Ok(frame)
    }

    /// One request frame out, one response frame in.
    ///
    /// # Errors
    /// The child is dead, silent too long or sent something that is not a response (an `error` member included).
    pub fn request(&mut self, frame: &Value) -> Result<Value, String> {
        let body = serde_json::to_vec(frame).map_err(|e| e.to_string())?;
        let now = u64::try_from(self.epoch.elapsed().as_millis()).unwrap_or(u64::MAX);
        self.busy.store(now.saturating_add(1), Ordering::SeqCst);
        let answered = self.exchange(&body);
        self.busy.store(0, Ordering::SeqCst);
        response_of(&answered?)
    }
}

impl Drop for ProbeProcess {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        self.to = None;
        self.from = None;
        kill(&self.child);
        if let Ok(mut child) = self.child.lock() {
            let _ = child.wait();
        }
        let _ = fs::remove_dir_all(&self.dir);
    }
}

/// A link to a declared-state layer: one request frame out, one response frame in. A child process ([`ProbeProcess`]), or the layer
/// called in this process.
pub trait Frames {
    /// The response to `frame`.
    ///
    /// # Errors
    /// The layer is gone or sent something that is not a response. The words start with `the native probe`.
    fn request(&mut self, frame: &Value) -> Result<Value, String>;
}

impl Frames for ProbeProcess {
    fn request(&mut self, frame: &Value) -> Result<Value, String> {
        ProbeProcess::request(self, frame)
    }
}

/// The response a layer wrote.
///
/// # Errors
/// The bytes are not JSON, or are the layer's own refusal of the frame.
pub fn response_of(bytes: &[u8]) -> Result<Value, String> {
    let value: Value = serde_json::from_slice(bytes)
        .map_err(|_| "the native probe sent a frame that is not JSON".to_string())?;
    match value.get("error") {
        Some(error) => Err(format!("the native probe refused the frame: {error}")),
        None => Ok(value),
    }
}

/// A layer called in this process: its state and the function that serves one frame on it.
///
/// A panic of the engine is caught: the link reports itself gone and drops the layer with whatever state it was left in, the pinned
/// probe answers the query, and the next query makes a new link.
pub struct InProcess<S> {
    /// `None` after a panic.
    layer: Option<S>,
    serve: fn(&mut S, &[u8]) -> Vec<u8>,
}

impl<S> InProcess<S> {
    #[must_use]
    pub const fn new(layer: S, serve: fn(&mut S, &[u8]) -> Vec<u8>) -> Self {
        Self {
            layer: Some(layer),
            serve,
        }
    }
}

impl<S> Frames for InProcess<S> {
    fn request(&mut self, frame: &Value) -> Result<Value, String> {
        let body = serde_json::to_vec(frame).map_err(|e| format!("the native probe: {e}"))?;
        let mut layer = self.layer.take().ok_or("the native probe is gone")?;
        let serve = self.serve;
        let served = catch_unwind(AssertUnwindSafe(move || {
            let bytes = serve(&mut layer, &body);
            (layer, bytes)
        }));
        let (layer, bytes) = served.map_err(|_| "the native probe's engine panicked")?;
        self.layer = Some(layer);
        response_of(&bytes)
    }
}

/// Makes a new link: at the first query, after a death and after [`SETS_LIMIT`] sets.
pub type Connect = Box<dyn Fn() -> Result<Box<dyn Frames + Send>, String> + Send>;

/// The sets one link holds before it is made anew: a set is registered once and never forgotten, so a link that serves a whole run
/// would grow with every set it meets. A new link changes no answer.
pub const SETS_LIMIT: usize = 8_192;

/// What the native probe did, for a run's report: frames served, restarts after a death, queries answered and left to the pinned probe.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct NativeCounts {
    pub frames: u64,
    pub restarts: u64,
    pub answered: u64,
    pub unsupported: u64,
    /// `entity` -> abstentions (`native:process` when the child could not answer).
    pub abstained: BTreeMap<String, u64>,
}

/// The [`NativeProbe`] over a link to the layer.
pub struct NativeProbeProcess {
    connect: Connect,
    blockers: (Vec<String>, Vec<String>),
    process: Option<Box<dyn Frames + Send>>,
    deaths: u32,
    started: bool,
    registered: HashMap<String, u64>,
    refused: HashSet<u64>,
    counts: NativeCounts,
}

impl NativeProbeProcess {
    /// A probe that starts its process on the first query. `blockers` are the mechanics config's `ko_blockers` (items, abilities).
    #[must_use]
    pub fn new(spec: ProcessSpec, blockers: (Vec<String>, Vec<String>)) -> Self {
        Self::over(
            Box::new(move || {
                let process = ProbeProcess::start(&spec)?;
                Ok(Box::new(process) as Box<dyn Frames + Send>)
            }),
            blockers,
        )
    }

    /// A probe over the links `connect` makes, the first on the first query.
    #[must_use]
    pub fn over(connect: Connect, blockers: (Vec<String>, Vec<String>)) -> Self {
        Self {
            connect,
            blockers,
            process: None,
            deaths: 0,
            started: false,
            registered: HashMap::new(),
            refused: HashSet::new(),
            counts: NativeCounts::default(),
        }
    }

    #[must_use]
    pub const fn counts(&self) -> &NativeCounts {
        &self.counts
    }

    fn abstain(&mut self, entity: &str) -> NativeFailure {
        *self.counts.abstained.entry(entity.to_string()).or_default() += 1;
        NativeFailure::Abstain(entity.to_string())
    }

    fn lost(&mut self) -> NativeFailure {
        self.deaths += 1;
        self.process = None;
        self.abstain("native:process")
    }

    /// The running process, started (again) when there is none; `None` once it has died too often.
    fn running(&mut self) -> Option<&mut Box<dyn Frames + Send>> {
        if self.registered.len() >= SETS_LIMIT {
            self.process = None;
            self.started = false; // a planned renewal, not a restart after a death
        }
        if self.process.is_none() {
            if self.deaths > MAX_DEATHS {
                return None;
            }
            if self.started {
                self.counts.restarts += 1;
            }
            self.started = true;
            let blockers =
                json!({"op": "blockers", "items": self.blockers.0, "abilities": self.blockers.1});
            let ready = (self.connect)().and_then(|mut process| {
                process.request(&blockers)?;
                Ok(process)
            });
            let Ok(process) = ready else {
                self.deaths += 1;
                return None;
            };
            self.registered.clear();
            self.refused.clear();
            self.process = Some(process);
        }
        self.process.as_mut()
    }

    /// The number of a set, registered with the process when it is new. `Ok(None)` for a set the layer's dex refused.
    fn number(&mut self, paste: &str) -> Result<Option<u64>, String> {
        let set = read_set(paste).ok_or("a paste the layer does not read")?;
        if let Some(id) = self.registered.get(&set.key) {
            return Ok(Some(*id));
        }
        let id = self.registered.len() as u64;
        let response = self
            .process
            .as_mut()
            .ok_or("the native probe is not running")?
            .request(&json!({"op": "sets", "sets": [[id, set.wire]]}))?;
        self.counts.frames += 1;
        self.registered.insert(set.key.clone(), id);
        if response["failed"]
            .as_array()
            .is_some_and(|failed| !failed.is_empty())
        {
            self.refused.insert(id);
        }
        Ok((!self.refused.contains(&id)).then_some(id))
    }
}

fn pastes_of(query: &ProbeQuery) -> Vec<&str> {
    match query {
        ProbeQuery::Stats { set } => vec![set.as_str()],
        ProbeQuery::Damage {
            attacker, defender, ..
        } => vec![attacker.paste.as_str(), defender.paste.as_str()],
        ProbeQuery::Speed { own, foe, .. } => vec![own.paste.as_str(), foe.paste.as_str()],
    }
}

/// The query's wire object with each set replaced by its number.
fn numbered(query: &ProbeQuery, ids: &[u64]) -> Value {
    let mut value = query_value(query);
    match query {
        ProbeQuery::Stats { .. } => value["set"] = json!(ids[0]),
        ProbeQuery::Damage { .. } => {
            value["attacker"]["set"] = json!(ids[0]);
            value["defender"]["set"] = json!(ids[1]);
        }
        ProbeQuery::Speed { .. } => {
            value["sides"][0][0]["set"] = json!(ids[0]);
            value["sides"][1][0]["set"] = json!(ids[1]);
        }
    }
    value
}

impl NativeProbeProcess {
    /// The layer's outcome of one query as it wrote it: `computed` with the whole answer, or `unsupported` with its reason.
    ///
    /// # Errors
    /// An abstention, or a defect for an outcome of a kind the port does not know.
    pub fn outcome(&mut self, query: &ProbeQuery) -> Result<Value, NativeFailure> {
        if self.running().is_none() {
            return Err(self.abstain("native:process"));
        }
        let mut ids = Vec::new();
        for paste in pastes_of(query) {
            match self.number(paste) {
                Ok(Some(id)) => ids.push(id),
                Ok(None) => return Err(self.abstain("state:set")),
                Err(why) if why.starts_with("the native probe") => return Err(self.lost()),
                Err(_) => return Err(self.abstain("state:set")),
            }
        }
        let frame = json!({"op": "batch", "queries": [numbered(query, &ids)]});
        let mut response = match self.process.as_mut().map(|p| p.request(&frame)) {
            Some(Ok(response)) => response,
            _ => return Err(self.lost()),
        };
        self.counts.frames += 1;
        self.deaths = 0;
        let outcome = response
            .pointer_mut("/results/0")
            .map_or(Value::Null, Value::take);
        match outcome["kind"].as_str() {
            Some("abstain") => {
                let entity = outcome["entity"].as_str().unwrap_or("native:unknown");
                Err(self.abstain(entity))
            }
            Some("computed") => {
                self.counts.answered += 1;
                Ok(outcome)
            }
            Some("unsupported") => {
                self.counts.unsupported += 1;
                Ok(outcome)
            }
            _ => Err(NativeFailure::Failure(ProbeFailure::Defect(
                "a native outcome of a kind the port does not know".to_string(),
            ))),
        }
    }
}

impl NativeProbe for NativeProbeProcess {
    fn ask(&mut self, query: &ProbeQuery) -> Result<ProbeResult, NativeFailure> {
        probe_result(&self.outcome(query)?).map_err(NativeFailure::Failure)
    }
}

const SIDE_CONDITIONS: [&str; 4] = ["aurora_veil", "light_screen", "reflect", "tailwind"];

fn valid_id(id: &str) -> bool {
    !id.is_empty()
        && id
            .chars()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_')
}

/// The fresh corpus of a ledger must hold at least this many items (`MIN_FRESH_ITEMS` of the mechanics-query level).
const MIN_FRESH_ITEMS: u64 = 200_000;
/// Fresh exercising items an entity needs, all equal (`N_EXERCISED`).
const N_EXERCISED: u64 = 20;

/// The ledger's verdict, read from its lines form (`config/backends/<format>.native-probe.admission.<LEDGER_SUFFIX>.jsonl`).
#[derive(Debug, Default)]
pub struct LedgerAdmission {
    admitted: HashSet<String>,
    /// Kind to each entity co-exercised with it at least five times, always equal.
    with_kind: HashMap<String, HashSet<String>>,
    /// The listed unadmitted pairs, `a` to each `b`, in the order the ledger names them.
    blocked: HashMap<String, HashSet<String>>,
    /// SHA-256 of the file's bytes (a record binds the ledger it was made under by this).
    sha256: String,
    /// The engine's forme table, held stone to species to Mega forme (empty without one: a declared Mega Evolution is then not named).
    forms: HashMap<String, HashMap<String, String>>,
    /// SHA-256 of the form table's bytes; empty without one.
    forms_sha256: String,
}

impl LedgerAdmission {
    /// Read the ledger of the backend commit `expected_commit`, made against the pinned engine `expected_showdown`, and recompute
    /// what `readBackendAdmission` recomputes: the evidence floor (one fresh corpus of at least 200,000 items, no count mismatch
    /// anywhere) and each entity's `admitted` flag from its counts (at least 20 fresh exercising items, all equal, no difference
    /// anywhere, not revoked). A ledger whose flags do not follow from its counts is refused.
    ///
    /// # Errors
    /// The file is unreadable, a line is not JSON, the ledger is for another commit or engine, its evidence does not hold, or a flag
    /// is not what its counts say.
    pub fn read(
        path: &Path,
        expected_commit: &str,
        expected_showdown: &str,
    ) -> Result<Self, String> {
        let bytes = fs::read(path).map_err(|e| format!("the ledger is unreadable: {e}"))?;
        let text =
            String::from_utf8(bytes.clone()).map_err(|_| "the ledger is not UTF-8".to_string())?;
        let mut ledger = Self {
            sha256: Sha256::digest(&bytes)
                .iter()
                .fold(String::new(), |mut out, b| {
                    out.push_str(&format!("{b:02x}"));
                    out
                }),
            ..Self::default()
        };
        let (mut header, mut entities, mut revoked) = (None, Vec::new(), HashSet::new());
        for line in text.lines().filter(|l| !l.is_empty()) {
            let value: Value = serde_json::from_str(line)
                .map_err(|e| format!("a ledger line is not JSON: {e}"))?;
            if let Some(head) = value.get("header") {
                header = Some(head.clone());
            } else if let Some(entity) = value.get("entity") {
                entities.push(entity.clone());
            } else if let Some(r) = value.get("revoked") {
                if let Some(id) = r["id"].as_str() {
                    revoked.insert(id.to_string());
                }
            } else if let Some(pair) = value.get("pair")
                && pair["admitted"].as_bool() != Some(true)
                && let (Some(a), Some(b)) = (pair["a"].as_str(), pair["b"].as_str())
            {
                ledger
                    .blocked
                    .entry(a.to_string())
                    .or_default()
                    .insert(b.to_string());
            }
        }
        let header = header.ok_or("the ledger has no header")?;
        if header["backend"]["backend_commit"].as_str() != Some(expected_commit) {
            return Err("the ledger is for another backend commit".to_string());
        }
        if header["showdown_commit"].as_str() != Some(expected_showdown) {
            return Err("the ledger is for another pinned engine".to_string());
        }
        let corpora = header["corpora"]
            .as_array()
            .ok_or("the ledger has no corpora")?;
        let fresh: Vec<&Value> = corpora.iter().filter(|c| c["kind"] == "fresh").collect();
        let [fresh] = fresh.as_slice() else {
            return Err("a ledger holds exactly one fresh corpus".to_string());
        };
        let evidence = fresh["distinct_items"].as_u64().unwrap_or(0) >= MIN_FRESH_ITEMS
            && corpora
                .iter()
                .all(|c| c["count_mismatches"].as_u64() == Some(0));
        let fresh_id = fresh["id"].as_str().unwrap_or_default();
        for entity in &entities {
            ledger.add_entity(entity, fresh_id, evidence, &revoked)?;
        }
        Ok(ledger)
    }

    /// Read the engine's forme table (`fixtures/showdown/<format>/form-table.json`, exported by the bridge from the pinned engine's own
    /// `megaStone` data) so that a declared Mega Evolution names the Mega forme the held stone makes of the species. Nothing here
    /// knows a forme: a stone or species the table lacks leaves the query unnamed (the pinned probe answers it).
    ///
    /// # Errors
    /// The file is unreadable, not a form table, or of another pinned engine.
    pub fn with_form_table(mut self, path: &Path, expected_showdown: &str) -> Result<Self, String> {
        let text = fs::read(path).map_err(|e| format!("the form table is unreadable: {e}"))?;
        let value: Value = serde_json::from_slice(&text)
            .map_err(|e| format!("the form table is not JSON: {e}"))?;
        if value["showdown_commit"].as_str() != Some(expected_showdown) {
            return Err("the form table is for another pinned engine".to_string());
        }
        let items = value["item_formes"]
            .as_object()
            .ok_or("the form table has no item_formes")?;
        let mut forms = HashMap::new();
        for (item, formes) in items {
            let formes = formes
                .as_object()
                .ok_or("a form table item does not map species to formes")?;
            let mut by_species = HashMap::new();
            for (species, forme) in formes {
                let forme = forme.as_str().ok_or("a form table forme is not a string")?;
                by_species.insert(species.clone(), forme.to_string());
            }
            forms.insert(item.clone(), by_species);
        }
        self.forms = forms;
        self.forms_sha256 = Sha256::digest(&text)
            .iter()
            .fold(String::new(), |mut out, b| {
                out.push_str(&format!("{b:02x}"));
                out
            });
        Ok(self)
    }

    /// SHA-256 of the form table's bytes, hex; empty when none was read (a record binds the table it was made under by this).
    #[must_use]
    pub fn forms_sha256(&self) -> &str {
        &self.forms_sha256
    }

    /// SHA-256 of the ledger file's bytes, hex.
    #[must_use]
    pub fn sha256(&self) -> &str {
        &self.sha256
    }

    fn add_entity(
        &mut self,
        entity: &Value,
        fresh_id: &str,
        evidence: bool,
        revoked: &HashSet<String>,
    ) -> Result<(), String> {
        let id = entity["id"].as_str().ok_or("a ledger entity has no id")?;
        let counts = entity["counts"].as_array().cloned().unwrap_or_default();
        let differing: u64 = counts
            .iter()
            .map(|c| c["differing"].as_u64().unwrap_or(0))
            .sum();
        let fresh = counts
            .iter()
            .find(|c| c["corpus"].as_str() == Some(fresh_id));
        let (exercised, equal) = fresh.map_or((0, 1), |c| {
            (
                c["exercised"].as_u64().unwrap_or(0),
                c["equal"].as_u64().unwrap_or(u64::MAX),
            )
        });
        let admits = evidence
            && fresh.is_some()
            && exercised >= N_EXERCISED
            && equal == exercised
            && differing == 0
            && !revoked.contains(id);
        if entity["admitted"].as_bool() != Some(admits) {
            return Err("a ledger entity's admitted flag is not what its counts say".to_string());
        }
        if admits {
            self.admitted.insert(id.to_string());
        }
        for kind in entity["kinds"].as_array().into_iter().flatten() {
            let (exercised, equal) = (
                kind["co_exercised"].as_u64().unwrap_or(0),
                kind["co_equal"].as_u64().unwrap_or(1),
            );
            if exercised >= 5
                && exercised == equal
                && let Some(name) = kind["kind"].as_str()
            {
                self.with_kind
                    .entry(name.to_string())
                    .or_default()
                    .insert(id.to_string());
            }
        }
        Ok(())
    }

    /// The entities of a query with no form table: a declared Mega Evolution is never named.
    #[must_use]
    pub fn entities(query: &ProbeQuery) -> Option<Vec<String>> {
        Self::name(&HashMap::new(), query)
    }

    /// The entities of a query under this ledger's form table, sorted and unique; `None` when one cannot be named (a Mega
    /// Evolution the table has no forme for, a paste the layer's wire does not read, an id outside the ledger's alphabet): such a
    /// query is not admitted. A declared Mega Evolution names the Mega forme of the fighter's species and held stone, as the
    /// TypeScript rule does (`queryFacts`); the own action's declared Mega Evolution of a speed order names no entity of its own.
    #[must_use]
    pub fn entities_of(&self, query: &ProbeQuery) -> Option<Vec<String>> {
        Self::name(&self.forms, query)
    }

    fn name(
        forms: &HashMap<String, HashMap<String, String>>,
        query: &ProbeQuery,
    ) -> Option<Vec<String>> {
        let mut out = Vec::new();
        // without a form table a declared Mega Evolution of the own action (a speed order's) is not named either
        let own_mega = matches!(query, ProbeQuery::Speed { own_mega: true, .. });
        if own_mega && forms.is_empty() {
            return None;
        }
        // The entities are what the answer can depend on (#1614, `mechanics-level.ts`): the other moves of a set are not entities,
        // because the probe runs only the declared move (damage) or reads the actions' speed and priority (speed order), and a
        // stats answer reads the species forme alone.
        let mut mon = |paste: &str, fighter: Option<&Fighter>| -> Option<()> {
            // the set must be one the wire reads in full, as the probe's envelope validates every move
            let set = read_set(paste)?;
            // the forme the held stone makes of the species, from the engine's own data
            let species = if fighter.is_some_and(|f| f.mega) {
                forms.get(&set.item)?.get(&set.species)?
            } else {
                &set.species
            };
            out.push(format!("species:{species}"));
            let Some(fighter) = fighter else {
                return Some(());
            };
            // the ability in force: the set's own is written over when the query declares another
            let ability = fighter.ability.as_ref().unwrap_or(&set.ability);
            out.push(format!("ability:{ability}"));
            if !set.item.is_empty() {
                out.push(format!("item:{}", set.item));
            }
            if let Some(status) = fighter.status.as_deref() {
                out.push(format!("status:{status}"));
            }
            Some(())
        };
        let field = match query {
            ProbeQuery::Stats { set } => {
                mon(set, None)?;
                None
            }
            ProbeQuery::Damage {
                attacker,
                defender,
                field,
                ..
            } => {
                mon(&attacker.paste, Some(attacker))?;
                mon(&defender.paste, Some(defender))?;
                Some(field)
            }
            ProbeQuery::Speed {
                own, foe, field, ..
            } => {
                mon(&own.paste, Some(own))?;
                mon(&foe.paste, Some(foe))?;
                Some(field)
            }
        };
        let (kind, moves): (&str, Vec<&str>) = match query {
            ProbeQuery::Stats { .. } => ("stats", Vec::new()),
            // a kind of its own: a ledger without it admits none of these queries
            ProbeQuery::Damage {
                mv,
                hit_steps: true,
                ..
            } => ("damage_hit_steps", vec![mv.as_str()]),
            ProbeQuery::Damage { mv, .. } => ("damage", vec![mv.as_str()]),
            ProbeQuery::Speed {
                own_move, foe_move, ..
            } => ("speed_order", vec![own_move.as_str(), foe_move.as_str()]),
        };
        out.push(format!("kind:{kind}"));
        out.extend(moves.into_iter().map(|m| format!("move:{m}")));
        if let Some(field) = field {
            if let Some(weather) = &field.weather {
                out.push(format!("weather:{weather}"));
            }
            if let Some(terrain) = &field.terrain {
                out.push(format!("terrain:{terrain}"));
            }
            if field.trick_room {
                out.push("field:trickroom".to_string());
            }
            for (at, name) in SIDE_CONDITIONS.iter().enumerate() {
                if field.sides.iter().any(|side| side[at]) {
                    out.push(format!("side:{name}"));
                }
            }
        }
        out.sort();
        out.dedup();
        out.iter()
            .all(|id| id.split_once(':').is_some_and(|(_, v)| valid_id(v)))
            .then_some(out)
    }

    /// The routing rule of `admissionRouter`: every entity admitted, exactly one kind, each entity co-exercised with that kind, and no
    /// listed unadmitted pair among them.
    #[must_use]
    pub fn routes(&self, entities: &[String]) -> bool {
        self.refusal_of(entities).is_none()
    }

    /// The first reason `routes` refuses `entities`, in the router's order (an entity the ledger does not admit, the number of kinds,
    /// an entity not co-exercised with the kind, a listed unadmitted pair); `None` when it routes them.
    #[must_use]
    pub fn refusal_of(&self, entities: &[String]) -> Option<String> {
        if let Some(id) = entities.iter().find(|id| !self.admitted.contains(*id)) {
            return Some(format!("entity:{id}"));
        }
        let kinds: Vec<&String> = entities
            .iter()
            .filter(|id| id.starts_with("kind:"))
            .collect();
        let [kind] = kinds.as_slice() else {
            return Some(format!("kinds:{}", kinds.len()));
        };
        let with_kind = self.with_kind.get(*kind);
        for id in entities.iter().filter(|id| !id.starts_with("kind:")) {
            if !with_kind.is_some_and(|with| with.contains(id)) {
                return Some(format!("pair:{kind}|{id}"));
            }
        }
        for (at, a) in entities.iter().enumerate() {
            let Some(blocked) = self.blocked.get(a) else {
                continue;
            };
            if let Some(b) = entities[at + 1..].iter().find(|b| blocked.contains(*b)) {
                return Some(format!("pair:{a}|{b}"));
            }
        }
        None
    }
}

/// Whether a query declares a Mega Evolution (a fighter's, or the own action's of a speed order).
fn declares_mega(query: &ProbeQuery) -> bool {
    match query {
        ProbeQuery::Stats { .. } => false,
        ProbeQuery::Damage {
            attacker, defender, ..
        } => attacker.mega || defender.mega,
        ProbeQuery::Speed {
            own, foe, own_mega, ..
        } => *own_mega || own.mega || foe.mega,
    }
}

/// A native probe that answers only what the ledger admits: any other query is an abstention (`ledger:unadmitted`), so a comparison
/// that asks it the whole record's queries counts only admitted content.
#[derive(Debug)]
pub struct Gated<N, A> {
    inner: N,
    admission: A,
}

impl<N, A> Gated<N, A> {
    #[must_use]
    pub const fn new(inner: N, admission: A) -> Self {
        Self { inner, admission }
    }

    #[must_use]
    pub const fn inner(&self) -> &N {
        &self.inner
    }
}

impl<N: NativeProbe, A: Admission> NativeProbe for Gated<N, A> {
    fn ask(&mut self, query: &ProbeQuery) -> Result<ProbeResult, NativeFailure> {
        if self.admission.admitted(query) {
            self.inner.ask(query)
        } else {
            Err(NativeFailure::Abstain("ledger:unadmitted".to_string()))
        }
    }
}

impl<A: Admission + ?Sized> Admission for &A {
    fn admitted(&self, query: &ProbeQuery) -> bool {
        (**self).admitted(query)
    }

    fn refusal(&self, query: &ProbeQuery) -> String {
        (**self).refusal(query)
    }
}

impl Admission for LedgerAdmission {
    fn admitted(&self, query: &ProbeQuery) -> bool {
        self.entities_of(query)
            .is_some_and(|entities| self.routes(&entities))
    }

    fn refusal(&self, query: &ProbeQuery) -> String {
        match self.entities_of(query) {
            None if declares_mega(query) => "mega".to_string(),
            None => "unnamed".to_string(),
            Some(entities) => self
                .refusal_of(&entities)
                .unwrap_or_else(|| "admitted".to_string()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::native_port::{Field, Fighter};

    const PASTE: &str = "Nick (Glimmora) (F) @ Glimmoranite  \nAbility: Corrosion  \nLevel: 50  \nEVs: 11 HP / 2 Atk / 28 Spe  \nHardy Nature  \n- Toxic  \n- Earth Power  \n\n";

    fn field() -> Field {
        Field {
            weather: Some("raindance".to_string()),
            terrain: None,
            trick_room: true,
            sides: [[false, true, false, false], [false, false, false, true]],
        }
    }

    fn fighter(paste: &str, mega: bool, status: Option<&str>) -> Fighter {
        Fighter {
            paste: paste.to_string(),
            hp: None,
            status: status.map(ToString::to_string),
            boosts: [0; 5],
            mega,
            ability: None,
        }
    }

    #[test]
    fn a_paste_is_read_into_the_layers_set() {
        let set = wire_set(PASTE).unwrap();
        assert_eq!(set["species"], "Glimmora");
        assert_eq!(set["item"], "Glimmoranite");
        assert_eq!(set["gender"], "F");
        assert_eq!(set["ability"], "Corrosion");
        assert_eq!(set["level"], 50);
        assert_eq!(set["nature"], "Hardy");
        assert_eq!(set["points"], json!([11, 2, 0, 0, 0, 28]));
        assert_eq!(set["moves"], json!(["Toxic", "Earth Power"]));
        // no item, no gender, no nickname, the default level, ignored lines
        let plain = wire_set("Hatterene  \nAbility: Healer  \nIVs: 0 Atk  \nShiny: Yes  \nBold Nature  \n- Facade  \n").unwrap();
        assert_eq!(plain["species"], "Hatterene");
        assert_eq!(plain["item"], "");
        assert_eq!(plain["gender"], "");
        assert_eq!(plain["level"], 100);
        assert_eq!(plain["points"], json!([0, 0, 0, 0, 0, 0]));
        let male = wire_set("Rillaboom (M) @ Sitrus Berry\nAbility: Grassy Surge\n").unwrap();
        assert_eq!(male["gender"], "M");
        assert_eq!(male["species"], "Rillaboom");
    }

    #[test]
    fn a_paste_the_layer_does_not_read_fails() {
        for bad in [
            "",
            "A\nUnknown: 1\n",
            "A\nLevel: x\n",
            "A\nEVs: 4\n",
            "A\nEVs: 4 Speed\n",
            "A\nEVs: x HP\n",
        ] {
            assert!(wire_set(bad).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn the_blockers_come_from_the_mechanics_config() {
        let dir = std::env::temp_dir().join(format!("areneon-blockers-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let good = dir.join("good.json");
        fs::write(
            &good,
            r#"{"ko_blockers":{"items":["focussash"],"abilities":["sturdy","disguise"]}}"#,
        )
        .unwrap();
        assert_eq!(
            read_ko_blockers(&good).unwrap(),
            (
                vec!["focussash".to_string()],
                vec!["sturdy".to_string(), "disguise".to_string()]
            )
        );
        let bad = dir.join("bad.json");
        fs::write(&bad, r#"{"ko_blockers":{"items":[1],"abilities":[]}}"#).unwrap();
        assert!(read_ko_blockers(&bad).is_err());
        fs::write(&bad, r#"{"ko_blockers":{"items":[]}}"#).unwrap();
        assert!(read_ko_blockers(&bad).is_err());
        fs::write(&bad, "not json").unwrap();
        assert!(read_ko_blockers(&bad).is_err());
        assert!(read_ko_blockers(&dir.join("missing.json")).is_err());
        let _ = fs::remove_dir_all(&dir);
    }

    fn damage(mega: bool, status: Option<&str>) -> ProbeQuery {
        ProbeQuery::Damage {
            attacker: fighter(PASTE, mega, status),
            defender: fighter("Hatterene  \nAbility: Healer  \n- Facade  \n", false, None),
            mv: "toxic".to_string(),
            field: field(),
            hit_steps: false,
        }
    }

    #[test]
    fn a_query_names_its_entities() {
        let entities = LedgerAdmission::entities(&damage(false, Some("par"))).unwrap();
        for id in [
            "kind:damage",
            "species:glimmora",
            "ability:corrosion",
            "item:glimmoranite",
            "move:toxic",
            "status:par",
            "weather:raindance",
            "field:trickroom",
            "side:light_screen",
            "side:tailwind",
            "species:hatterene",
        ] {
            assert!(entities.contains(&id.to_string()), "{id}");
        }
        // the unused moves of both sets are not entities: the answer cannot read them
        for id in ["move:earthpower", "move:facade"] {
            assert!(!entities.contains(&id.to_string()), "{id}");
        }
        assert!(entities.windows(2).all(|w| w[0] < w[1]), "sorted, unique");
        // an ability in force stands in the place of the set's own
        let mut query = damage(false, None);
        if let ProbeQuery::Damage { attacker, .. } = &mut query {
            attacker.ability = Some("noability".to_string());
        }
        let entities = LedgerAdmission::entities(&query).unwrap();
        assert!(entities.contains(&"ability:noability".to_string()));
        assert!(!entities.contains(&"ability:corrosion".to_string()));
        // the hit steps are a kind of their own, and change no other entity
        let mut steps = damage(false, Some("par"));
        if let ProbeQuery::Damage { hit_steps, .. } = &mut steps {
            *hit_steps = true;
        }
        let mut own: Vec<String> = LedgerAdmission::entities(&damage(false, Some("par")))
            .unwrap()
            .iter()
            .map(|id| id.replace("kind:damage", "kind:damage_hit_steps"))
            .collect();
        own.sort();
        assert_eq!(LedgerAdmission::entities(&steps).unwrap(), own);
        // a declared Mega Evolution names a forme the loop has no table for
        assert_eq!(LedgerAdmission::entities(&damage(true, None)), None);
        let stats = ProbeQuery::Stats {
            set: PASTE.to_string(),
        };
        let entities = LedgerAdmission::entities(&stats).unwrap();
        // stats: the kind and the species forme alone
        assert_eq!(entities, ["kind:stats", "species:glimmora"]);
        let speed = ProbeQuery::Speed {
            own: fighter(PASTE, false, None),
            foe: fighter("Hatterene\nAbility: Healer\n", false, None),
            own_move: "toxic".to_string(),
            own_mega: false,
            foe_move: "facade".to_string(),
            field: Field {
                weather: None,
                terrain: Some("psychicterrain".to_string()),
                trick_room: false,
                sides: [[false; 4], [false; 4]],
            },
        };
        let entities = LedgerAdmission::entities(&speed).unwrap();
        // the own action's declared Mega Evolution is not admitted either
        let ProbeQuery::Speed {
            own,
            foe,
            own_move,
            foe_move,
            field: declared,
            ..
        } = speed.clone()
        else {
            unreachable!()
        };
        let mega = ProbeQuery::Speed {
            own,
            foe,
            own_move,
            own_mega: true,
            foe_move,
            field: declared,
        };
        assert_eq!(LedgerAdmission::entities(&mega), None);
        assert!(entities.contains(&"kind:speed_order".to_string()));
        assert!(entities.contains(&"terrain:psychicterrain".to_string()));
        assert!(entities.contains(&"move:facade".to_string()));
        // a paste the wire does not read, and an id outside the alphabet
        assert_eq!(
            LedgerAdmission::entities(&ProbeQuery::Stats {
                set: "A\nWat: 1\n".to_string()
            }),
            None
        );
        let odd = ProbeQuery::Damage {
            attacker: fighter(PASTE, false, None),
            defender: fighter(PASTE, false, None),
            mv: "Not An Id".to_string(),
            field: field(),
            hit_steps: false,
        };
        assert_eq!(LedgerAdmission::entities(&odd), None);
    }

    const ENGINE: &str = "7244fe8e28fa8bc4d0809ae30d183c608b62bb2b";

    fn entity(id: &str, admitted: bool, exercised: u64, kind_equal: u64) -> Value {
        json!({"entity": {
            "id": id, "admitted": admitted,
            "counts": [{"corpus": "fresh-a", "present": 30, "exercised": exercised, "equal": exercised, "differing": 0}],
            "kinds": [{"kind": "kind:stats", "co_exercised": 9, "co_equal": kind_equal}],
        }})
    }

    fn ledger_lines(commit: &str, pair_ok: bool, fresh_items: u64) -> Vec<Value> {
        let mut lines = vec![json!({"header": {
            "backend": {"backend_commit": commit},
            "showdown_commit": ENGINE,
            "corpora": [
                {"id": "fresh-a", "kind": "fresh", "distinct_items": fresh_items, "items": fresh_items, "count_mismatches": 0},
                {"id": "regression-b", "kind": "regression", "distinct_items": 5, "items": 5, "count_mismatches": 0},
            ],
        }})];
        lines.push(entity("kind:stats", true, 30, 9));
        lines.push(entity("species:glimmora", true, 30, 9));
        lines.push(entity("ability:corrosion", true, 30, 9));
        lines.push(entity("item:glimmoranite", true, 30, 9));
        lines.push(entity("move:toxic", true, 30, 9));
        // co-exercised with the kind only four times: admitted, but not with `kind:stats`
        lines.push(entity("species:hatterene", true, 30, 4));
        lines.push(
            json!({"pair": {"a": "kind:stats", "b": "species:glimmora", "admitted": pair_ok}}),
        );
        lines
    }

    fn text(lines: &[Value]) -> String {
        lines
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join("\n")
    }

    fn ledger_text(commit: &str, pair_ok: bool) -> String {
        text(&ledger_lines(commit, pair_ok, 200_000))
    }

    #[test]
    fn a_ledger_that_does_not_follow_from_its_counts_is_refused() {
        let dir =
            std::env::temp_dir().join(format!("areneon-ledger-doctored-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("ledger.jsonl");
        let commit = "a".repeat(40);
        let read = |lines: &[Value]| {
            fs::write(&path, text(lines)).unwrap();
            LedgerAdmission::read(&path, &commit, ENGINE)
        };
        let good = ledger_lines(&commit, true, 200_000);
        let ledger = read(&good).unwrap();
        assert_eq!(ledger.sha256().len(), 64);
        // a flag set where the counts do not admit (too few exercising items)
        let mut few = good.clone();
        few[2] = entity("species:glimmora", true, 19, 9);
        assert!(read(&few).unwrap_err().contains("admitted flag"));
        // a flag cleared where they do
        let mut cleared = good.clone();
        cleared[2] = entity("species:glimmora", false, 30, 9);
        assert!(read(&cleared).unwrap_err().contains("admitted flag"));
        // a revocation, a difference
        let mut revoked = good.clone();
        revoked.push(json!({"revoked": {"id": "species:glimmora"}}));
        assert!(read(&revoked).is_err());
        let mut differing = good.clone();
        differing[2]["entity"]["counts"][0]["differing"] = json!(1);
        assert!(read(&differing).is_err());
        // a fresh corpus under the floor admits nothing, whatever the flags say
        assert!(read(&ledger_lines(&commit, true, 199_999)).is_err());
        // a count mismatch in any corpus
        let mut mismatch = good.clone();
        mismatch[0]["header"]["corpora"][1]["count_mismatches"] = json!(1);
        assert!(read(&mismatch).is_err());
        // no fresh corpus, two, another engine
        let mut none = good.clone();
        none[0]["header"]["corpora"][0]["kind"] = json!("regression");
        assert!(read(&none).unwrap_err().contains("exactly one fresh"));
        fs::write(&path, text(&good)).unwrap();
        assert!(LedgerAdmission::read(&path, &commit, &"9".repeat(40)).is_err());
        let mut other = good;
        other[0]["header"]["corpora"][1]["kind"] = json!("fresh");
        assert!(read(&other).is_err());
        // a changed file has another hash
        let first = read(&ledger_lines(&commit, true, 200_000)).unwrap();
        let second = read(&ledger_lines(&commit, false, 200_000)).unwrap();
        assert_ne!(first.sha256(), second.sha256());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_ledger_routes_as_the_typescript_router_does() {
        let dir = std::env::temp_dir().join(format!("areneon-ledger-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("ledger.jsonl");
        let commit = "a".repeat(40);
        fs::write(&path, ledger_text(&commit, true)).unwrap();
        let ledger = LedgerAdmission::read(&path, &commit, ENGINE).unwrap();
        // Since #1614 a stats query's entities are `kind:stats` and its species forme alone (the abilities, item and moves of the set are
        // not read by the six stats), so the router's rule on the same ledger is: `kind:stats` admitted, `species:glimmora` admitted and
        // co-exercised with the kind nine times, no listed unadmitted pair: admitted, whatever the set's other moves are.
        let stats = ProbeQuery::Stats {
            set: PASTE.to_string(),
        };
        assert!(ledger.admitted(&stats));
        let without = "Glimmora (F) @ Glimmoranite\nAbility: Corrosion\n- Toxic\n";
        let stats = ProbeQuery::Stats {
            set: without.to_string(),
        };
        assert!(ledger.admitted(&stats));
        // a species co-exercised with the kind only four times is admitted as an entity but not with `kind:stats`: refused
        let rare = ProbeQuery::Stats {
            set: "Hatterene\nAbility: Healer\n- Facade\n".to_string(),
        };
        assert!(!ledger.admitted(&rare));
        assert!(!ledger.routes(&["kind:stats".to_string(), "species:hatterene".to_string()]));
        assert_eq!(
            ledger.refusal(&rare),
            "pair:kind:stats|species:hatterene".to_string()
        );
        // an entity the ledger does not list, a query of a kind the ledger lacks, a Mega Evolution
        let unlisted = ProbeQuery::Stats {
            set: "Rotom\nAbility: Levitate\n- Facade\n".to_string(),
        };
        assert!(!ledger.admitted(&unlisted));
        assert_eq!(ledger.refusal(&unlisted), "entity:species:rotom");
        assert!(!ledger.routes(&["kind:stats".to_string(), "kind:damage".to_string()]));
        // `kind:damage` is not in this ledger, so the unadmitted entity is named before the number of kinds, as in the router
        assert_eq!(
            ledger.refusal_of(&["kind:stats".to_string(), "kind:damage".to_string()]),
            Some("entity:kind:damage".to_string())
        );
        assert_eq!(
            ledger.refusal_of(&["species:glimmora".to_string()]),
            Some("kinds:0".to_string())
        );
        // with both kinds admitted, two kinds are refused as `kinds:2`
        let mut both = ledger_lines(&commit, true, 200_000);
        both.insert(1, entity("kind:damage", true, 30, 9));
        fs::write(&path, text(&both)).unwrap();
        let both = LedgerAdmission::read(&path, &commit, ENGINE).unwrap();
        assert_eq!(
            both.refusal_of(&["kind:stats".to_string(), "kind:damage".to_string()]),
            Some("kinds:2".to_string())
        );
        assert!(!ledger.routes(&[]));
        assert!(!ledger.admitted(&damage(true, None)));
        // the reasons a query is refused for: a declared Mega Evolution, entities the wire cannot name
        assert_eq!(ledger.refusal(&damage(true, None)), "mega");
        let unnamed = ProbeQuery::Stats {
            set: "Not A Set\nSomething odd\n".to_string(),
        };
        assert_eq!(ledger.refusal(&unnamed), "unnamed");
        // a query the rule admits has no reason (never asked in a run)
        assert_eq!(
            ledger.refusal(&ProbeQuery::Stats {
                set: without.to_string()
            }),
            "admitted"
        );
        assert!(declares_mega(&damage(true, None)));
        assert!(!declares_mega(&unnamed));
        // a listed unadmitted pair blocks the query
        fs::write(&path, ledger_text(&commit, false)).unwrap();
        let ledger = LedgerAdmission::read(&path, &commit, ENGINE).unwrap();
        assert!(!ledger.admitted(&ProbeQuery::Stats {
            set: without.to_string()
        }));
        // another commit, no header, unreadable, not JSON
        assert!(LedgerAdmission::read(&path, &"b".repeat(40), ENGINE).is_err());
        fs::write(&path, "{\"pair\":{}}\n").unwrap();
        assert!(LedgerAdmission::read(&path, &commit, ENGINE).is_err());
        fs::write(&path, "nope\n").unwrap();
        assert!(LedgerAdmission::read(&path, &commit, ENGINE).is_err());
        assert!(LedgerAdmission::read(&dir.join("missing"), &commit, ENGINE).is_err());
        let _ = fs::remove_dir_all(&dir);
    }

    /// The ledger's rule as it was first written, with a string for each pair, against the one in use: every pair of entities of the
    /// committed ledger, listed or not, in both orders, and entities it does not hold. A pair wrongly admitted would change who
    /// answers, which no comparison of rows shows.
    #[test]
    fn the_pair_check_admits_what_the_written_out_rule_admits() {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
        let format = crate::active::format_id().unwrap();
        let path = root.join(format!(
            "config/backends/{format}.native-probe.admission.a2eddd7d-44618a3a.jsonl"
        ));
        let text = fs::read_to_string(&path).unwrap();
        let lines: Vec<Value> = text
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        let header = &lines[0]["header"];
        let commit = header["backend"]["backend_commit"].as_str().unwrap();
        let engine = header["showdown_commit"].as_str().unwrap();
        let ledger = LedgerAdmission::read(&path, commit, engine).unwrap();
        let (mut with_kind, mut blocked) = (HashSet::new(), HashSet::new());
        let mut ids = vec![
            "species:none_such".to_string(),
            "move:none_such".to_string(),
        ];
        for line in &lines {
            let (entity, pair) = (&line["entity"], &line["pair"]);
            if let Some(id) = entity["id"].as_str() {
                ids.push(id.to_string());
                for kind in entity["kinds"].as_array().into_iter().flatten() {
                    let n = kind["co_exercised"].as_u64().unwrap();
                    if n >= 5 && kind["co_equal"].as_u64() == Some(n) {
                        with_kind.insert(format!("{}|{id}", kind["kind"].as_str().unwrap()));
                    }
                }
            }
            if pair.is_object() && pair["admitted"] != Value::Bool(true) {
                let of = |side: &str| pair[side].as_str().unwrap().to_owned();
                blocked.insert(format!("{}|{}", of("a"), of("b")));
            }
        }
        assert!(!blocked.is_empty());
        let written = |entities: &[String]| -> bool {
            let kinds: Vec<&String> = entities.iter().filter(|e| e.starts_with("kind:")).collect();
            let [kind] = kinds.as_slice() else {
                return false;
            };
            entities.iter().all(|e| ledger.admitted.contains(e))
                && entities
                    .iter()
                    .all(|e| e == *kind || with_kind.contains(&format!("{kind}|{e}")))
                && entities.iter().enumerate().all(|(at, a)| {
                    entities[at + 1..]
                        .iter()
                        .all(|b| !blocked.contains(&format!("{a}|{b}")))
                })
        };
        let kinds: Vec<String> = ids
            .iter()
            .filter(|id| id.starts_with("kind:"))
            .cloned()
            .collect();
        assert!(kinds.len() > 1);
        let (mut admitted, mut refused_pairs) = (0_u64, 0_u64);
        for a in &ids {
            for b in &ids {
                // the pair rule alone, over every ordered pair
                let listed = ledger.blocked.get(a).is_some_and(|with| with.contains(b));
                assert_eq!(listed, blocked.contains(&format!("{a}|{b}")), "{a} {b}");
                refused_pairs += u64::from(listed);
            }
        }
        // the whole rule: each listed pair, and every other pair of a stride over the entities, under each kind
        let listed = blocked.iter().filter_map(|pair| pair.split_once('|'));
        let some: Vec<&String> = ids.iter().step_by(7).collect();
        let others = some
            .iter()
            .flat_map(|a| some.iter().map(|b| (a.as_str(), b.as_str())));
        for (a, b) in listed.chain(others) {
            for kind in &kinds {
                let entities = [kind.clone(), a.to_owned(), b.to_owned()];
                assert_eq!(ledger.routes(&entities), written(&entities), "{entities:?}");
                admitted += u64::from(ledger.routes(&entities));
            }
        }
        assert_eq!(refused_pairs, u64::try_from(blocked.len()).unwrap());
        assert!(admitted > 0);
    }

    #[test]
    fn a_paste_is_read_once_and_the_store_starts_anew_when_it_is_full() {
        let first = read_set(PASTE).unwrap();
        assert!(Rc::ptr_eq(&first, &read_set(PASTE).unwrap()));
        assert_eq!(first.wire, wire_set(PASTE).unwrap());
        assert_eq!(first.key, first.wire.to_string());
        assert_eq!(
            (first.species.as_str(), first.item.as_str()),
            ("glimmora", "glimmoranite")
        );
        assert!(read_set("Not A Set\nSomething odd\n").is_none());
        for n in 0..READ_SETS {
            assert!(read_set(&format!("Hatterene\nAbility: Healer\nLevel: {n}\n")).is_some());
        }
        assert!(READ.with_borrow(HashMap::len) <= READ_SETS);
        let again = read_set(PASTE).unwrap();
        assert!(!Rc::ptr_eq(&first, &again));
        assert_eq!(first.wire, again.wire);
    }

    /// The committed ledger and the recorded games: the entities `entities()` names are the spelling the ledger uses, so a recorded
    /// query the ledger admits (by the TypeScript router's rule) is admitted here, with no process. `admission-entities.json` (held by
    /// the TypeScript test over the real `queryFacts`) names the entities of each query, and a ledger of earlier pins, which never
    /// changes, with the count it admits: this side reproduces both. What the live ledger admits depends on its size, so it is only
    /// held to admit most of them.
    #[test]
    fn the_committed_ledger_admits_recorded_queries_by_the_entities_it_spells() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let format = crate::active::format_id().unwrap();
        let read = |file: String| {
            let path = root.join(file);
            let text = fs::read_to_string(&path).unwrap();
            let header: Value = serde_json::from_str(text.lines().next().unwrap()).unwrap();
            let header = &header["header"];
            let engine = header["showdown_commit"].as_str().unwrap();
            LedgerAdmission::read(
                &path,
                header["backend"]["backend_commit"].as_str().unwrap(),
                engine,
            )
            .expect("a committed ledger reads under its own commits")
            .with_form_table(
                &root.join(format!("fixtures/showdown/{format}/form-table.json")),
                engine,
            )
            .expect("the engine's form table")
        };
        let ledger = read(format!(
            "config/backends/{format}.native-probe.admission.{LEDGER_SUFFIX}.jsonl"
        ));
        let games: Value = serde_json::from_str(
            &fs::read_to_string(
                root.join(format!("fixtures/loop/{format}/damage-aware-v3/games.json")),
            )
            .unwrap(),
        )
        .unwrap();
        let expected: Value = serde_json::from_str(
            &fs::read_to_string(root.join(format!(
                "fixtures/loop/{format}/damage-aware-v3/admission-entities.json"
            )))
            .unwrap(),
        )
        .unwrap();
        let counted = read(expected["counted"]["ledger"].as_str().unwrap().to_string());
        let (mut queries, mut named, mut declared_mega) = (0, 0, 0);
        let (mut admitted, mut admitted_by_counted) = (0, 0);
        let mut reasons: std::collections::BTreeMap<String, u64> =
            std::collections::BTreeMap::new();
        for key in games["probe"].as_object().unwrap().keys() {
            let hash = Sha256::digest(key.as_bytes())
                .iter()
                .fold(String::new(), |mut out, b| {
                    out.push_str(&format!("{b:02x}"));
                    out
                });
            let query = crate::wire::query_from_value(&serde_json::from_str(key).unwrap())
                .expect("a recorded query");
            queries += 1;
            // every recorded query has nameable entities, in the ledger's alphabet, and they are the very ones the TypeScript rule
            // names (a declared Mega Evolution names the Mega forme)
            let names = ledger.entities_of(&query);
            assert_eq!(
                serde_json::to_value(&names).unwrap(),
                expected["entities"][&hash],
                "{key}"
            );
            if key.contains("\"mega\":true") {
                declared_mega += 1;
                assert!(names.is_some(), "{key}");
            } else if names.is_some() {
                named += 1;
            }
            admitted_by_counted += u64::from(counted.admitted(&query));
            if ledger.admitted(&query) {
                admitted += 1;
            } else {
                let reason = ledger.refusal(&query);
                let kind = reason.split(':').next().unwrap_or_default().to_string();
                *reasons.entry(kind).or_default() += 1;
            }
        }
        // the recorded queries the ledger refuses name an entity or pair it lacks; none is refused for want of a name
        let total = expected["queries"].as_u64().unwrap();
        assert_eq!(
            reasons.values().sum::<u64>(),
            total - admitted,
            "{reasons:?}"
        );
        assert!(!reasons.contains_key("mega") && !reasons.contains_key("unnamed"));
        assert!(!reasons.contains_key("admitted"));
        assert_eq!((queries, named + declared_mega), (total, total));
        assert!(declared_mega > 0);
        assert!(admitted > total / 2, "{admitted} of {total}");
        assert_eq!(
            admitted_by_counted,
            expected["counted"]["admitted"].as_u64().unwrap(),
            "the router's rule admits the count the fixture names of the recorded queries"
        );
    }

    #[test]
    fn a_declared_mega_evolution_names_the_forme_the_engines_table_gives() {
        let dir = std::env::temp_dir().join(format!("areneon-forms-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("form-table.json");
        let table = |engine: &str, items: &str| {
            fs::write(
                &path,
                format!(r#"{{"showdown_commit":"{engine}","item_formes":{items}}}"#),
            )
            .unwrap();
        };
        table(ENGINE, r#"{"glimmoranite":{"glimmora":"glimmoramega"}}"#);
        let ledger = LedgerAdmission::default()
            .with_form_table(&path, ENGINE)
            .unwrap();
        assert_eq!(ledger.forms_sha256().len(), 64);
        assert_eq!(LedgerAdmission::default().forms_sha256(), "");
        // the Mega forme replaces the species, the ability, the stone and the rest stay as declared
        let names = ledger.entities_of(&damage(true, None)).unwrap();
        assert!(names.contains(&"species:glimmoramega".to_string()));
        assert!(!names.contains(&"species:glimmora".to_string()));
        assert!(names.contains(&"item:glimmoranite".to_string()));
        assert!(names.contains(&"ability:corrosion".to_string()));
        // a fighter that did not Mega Evolve is named by its own species
        let plain = ledger.entities_of(&damage(false, None)).unwrap();
        assert!(plain.contains(&"species:glimmora".to_string()));
        // the own action's declared Mega Evolution of a speed order names no entity of its own once a table is held
        let speed = |own_mega: bool| ProbeQuery::Speed {
            own: fighter(PASTE, false, None),
            foe: fighter("Hatterene\nAbility: Healer\n", false, None),
            own_move: "toxic".to_string(),
            own_mega,
            foe_move: "facade".to_string(),
            field: field(),
        };
        assert_eq!(
            ledger.entities_of(&speed(true)),
            ledger.entities_of(&speed(false))
        );
        assert!(ledger.entities_of(&speed(true)).is_some());
        // a stone or species the table lacks is not named: the pinned probe answers it
        table(ENGINE, r#"{"other":{"glimmora":"glimmoramega"}}"#);
        let other = LedgerAdmission::default()
            .with_form_table(&path, ENGINE)
            .unwrap();
        assert_eq!(other.entities_of(&damage(true, None)), None);
        table(ENGINE, r#"{"glimmoranite":{"hatterene":"hatteremega"}}"#);
        let other = LedgerAdmission::default()
            .with_form_table(&path, ENGINE)
            .unwrap();
        assert_eq!(other.entities_of(&damage(true, None)), None);
        // no table: nothing Mega is named
        assert_eq!(
            LedgerAdmission::default().entities_of(&damage(true, None)),
            None
        );
        // a table of another engine, an unreadable one and a malformed one are refused
        table(&"9".repeat(40), "{}");
        assert!(
            LedgerAdmission::default()
                .with_form_table(&path, ENGINE)
                .is_err()
        );
        assert!(
            LedgerAdmission::default()
                .with_form_table(&dir.join("missing.json"), ENGINE)
                .is_err()
        );
        fs::write(&path, "not json").unwrap();
        assert!(
            LedgerAdmission::default()
                .with_form_table(&path, ENGINE)
                .is_err()
        );
        for bad in [
            r#"{"showdown_commit":"E"}"#,
            r#"{"showdown_commit":"E","item_formes":{"a":1}}"#,
            r#"{"showdown_commit":"E","item_formes":{"a":{"b":2}}}"#,
        ] {
            fs::write(&path, bad.replace('E', ENGINE)).unwrap();
            assert!(
                LedgerAdmission::default()
                    .with_form_table(&path, ENGINE)
                    .is_err(),
                "{bad}"
            );
        }
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_gated_probe_answers_only_what_the_ledger_admits() {
        struct Yes;
        impl NativeProbe for Yes {
            fn ask(&mut self, _query: &ProbeQuery) -> Result<ProbeResult, NativeFailure> {
                Ok(ProbeResult::Unsupported)
            }
        }
        struct Only(bool);
        impl Admission for Only {
            fn admitted(&self, _query: &ProbeQuery) -> bool {
                self.0
            }
        }
        let query = ProbeQuery::Stats {
            set: PASTE.to_string(),
        };
        let mut open = Gated::new(Yes, Only(true));
        assert_eq!(open.ask(&query), Ok(ProbeResult::Unsupported));
        let mut shut = Gated::new(Yes, Only(false));
        assert_eq!(
            shut.ask(&query),
            Err(NativeFailure::Abstain("ledger:unadmitted".to_string()))
        );
        let _yes: &Yes = shut.inner();
    }

    /// A layer that counts its batches, answers stats, and panics at its third batch.
    fn brittle(batches: &mut u32, body: &[u8]) -> Vec<u8> {
        let frame: Value = serde_json::from_slice(body).unwrap();
        let reply = match frame["op"].as_str() {
            Some("sets") => json!({"failed": []}),
            Some("batch") => {
                *batches += 1;
                assert!(*batches < 3, "planted");
                json!({"results": [{"kind": "computed", "answer": {"kind": "stats", "stats": {"hp": *batches}}}]})
            }
            _ => json!({"ok": true}),
        };
        serde_json::to_vec(&reply).unwrap()
    }

    fn in_process() -> NativeProbeProcess {
        NativeProbeProcess::over(
            Box::new(|| Ok(Box::new(InProcess::new(0_u32, brittle)) as Box<dyn Frames + Send>)),
            (Vec::new(), Vec::new()),
        )
    }

    #[test]
    fn a_panic_of_the_engine_is_an_abstention_and_the_next_query_has_a_new_layer() {
        let mut probe = in_process();
        let query = ProbeQuery::Stats {
            set: PASTE.to_string(),
        };
        let mut hp = || {
            probe
                .outcome(&query)
                .map(|o| o["answer"]["stats"]["hp"].as_i64())
        };
        assert_eq!(hp(), Ok(Some(1)));
        assert_eq!(hp(), Ok(Some(2)));
        assert_eq!(
            hp(),
            Err(NativeFailure::Abstain("native:process".to_string()))
        );
        assert_eq!(hp(), Ok(Some(1)));
        assert_eq!(probe.counts().restarts, 1);
        let mut gone = InProcess {
            layer: None::<u32>,
            serve: brittle,
        };
        assert!(gone.request(&json!({"op": "counts"})).is_err());
    }

    #[test]
    fn a_link_that_holds_too_many_sets_is_made_anew_without_a_death() {
        let mut probe = in_process();
        let query = ProbeQuery::Stats {
            set: PASTE.to_string(),
        };
        assert!(probe.outcome(&query).is_ok());
        for n in 1..SETS_LIMIT {
            probe.registered.insert(n.to_string(), n as u64);
        }
        // the third batch of one link would panic: a new one starts at its first
        assert!(probe.outcome(&query).is_ok());
        assert!(probe.outcome(&query).is_ok());
        assert_eq!((probe.counts().restarts, probe.registered.len()), (0, 1));
    }

    /// A probe server in Python that speaks the frame protocol over the two pipes: it answers `sets` with the sets it dislikes
    /// (any set named "Bad"), `blockers` with ok, and `batch` with what the first query says (`kind` of the damage move).
    const SERVER: &str = r#"
import json, struct, sys, os
args = sys.argv[1:]
inp = args[args.index("--in") + 1]
outp = args[args.index("--out") + 1]
fin = open(inp, "rb", buffering=0)
fout = open(outp, "wb", buffering=0)
def read(n):
    data = b""
    while len(data) < n:
        chunk = fin.read(n - len(data))
        if not chunk:
            sys.exit(0)
        data += chunk
    return data
def send(value):
    body = json.dumps(value).encode()
    fout.write(struct.pack("<I", len(body)) + body)
sets = {}
while True:
    request = json.loads(read(struct.unpack("<I", read(4))[0]))
    op = request["op"]
    if op == "blockers":
        send({"ok": True})
    elif op == "sets":
        failed = []
        for number, spec in request["sets"]:
            if spec["species"] == "Die":
                sys.exit(0)
            sets[number] = spec
            if spec["species"] == "Bad":
                failed.append([number, "unknown"])
        send({"failed": failed})
    elif op == "batch":
        move = request["queries"][0].get("move", "stats")
        if move == "die":
            sys.exit(0)
        if move == "garbage":
            fout.write(struct.pack("<I", 3) + b"not")
            continue
        if move == "error":
            send({"error": "no"})
            continue
        if move == "odd":
            send({"results": [{"kind": "wat"}]})
            continue
        if move == "abstain":
            out = {"kind": "abstain", "entity": "move:counter", "why": "x"}
        elif move == "unsupported":
            out = {"kind": "unsupported", "reason": "random_effect", "position": None}
        elif move == "slow":
            import time
            time.sleep(30)
            out = {"kind": "unsupported"}
        else:
            out = {"kind": "computed", "answer": {"kind": "stats", "stats": {"hp": 200 + len(sets)}}}
            if "attacker" in request["queries"][0]:
                out = {"kind": "computed", "answer": {"kind": "damage", "no_crit": [1], "crit": [2], "crit_chance": {"kind": "never"}, "hp_current": 5}}
        send({"results": [out]})
"#;

    fn server(tag: &str, timeout: Duration) -> (NativeProbeProcess, PathBuf) {
        let dir = std::env::temp_dir().join(format!("areneon-server-{tag}-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let script = dir.join("server.py");
        fs::write(&script, SERVER).unwrap();
        let spec = ProcessSpec {
            bin: PathBuf::from("python3"),
            prefix: vec![script.to_string_lossy().to_string()],
            dex: dir.join("dex.json"),
            timeout,
            start: START_TIMEOUT,
        };
        (
            NativeProbeProcess::new(spec, (vec!["focussash".to_string()], Vec::new())),
            dir,
        )
    }

    fn damage_with(mv: &str, defender: &str) -> ProbeQuery {
        ProbeQuery::Damage {
            attacker: fighter(PASTE, false, None),
            defender: fighter(defender, false, None),
            mv: mv.to_string(),
            field: field(),
            hit_steps: false,
        }
    }

    #[test]
    fn the_process_answers_registers_sets_once_and_abstains_where_it_must() {
        let (mut probe, dir) = server("a", Duration::from_secs(20));
        let stats = ProbeQuery::Stats {
            set: PASTE.to_string(),
        };
        let first = probe.ask(&stats).unwrap();
        assert!(matches!(first, ProbeResult::Computed(_)));
        // the same set again registers nothing: the answer names one registered set
        assert_eq!(probe.ask(&stats).unwrap(), first);
        let frames = probe.counts().frames;
        let defender = "Hatterene\nAbility: Healer\n- Facade\n";
        assert!(matches!(
            probe.ask(&damage_with("toxic", defender)),
            Ok(ProbeResult::Computed(_))
        ));
        assert!(probe.counts().frames > frames);
        assert_eq!(
            probe.ask(&damage_with("unsupported", defender)),
            Ok(ProbeResult::Unsupported)
        );
        assert_eq!(
            probe.ask(&damage_with("abstain", defender)),
            Err(NativeFailure::Abstain("move:counter".to_string()))
        );
        // a set the layer's dex refuses, and a paste it cannot read
        assert_eq!(
            probe.ask(&damage_with("toxic", "Bad\nAbility: X\n- Facade\n")),
            Err(NativeFailure::Abstain("state:set".to_string()))
        );
        assert_eq!(
            probe.ask(&ProbeQuery::Stats {
                set: "Z\nWat: 1\n".to_string()
            }),
            Err(NativeFailure::Abstain("state:set".to_string()))
        );
        // an outcome of a kind nobody knows is a defect
        assert!(matches!(
            probe.ask(&damage_with("odd", defender)),
            Err(NativeFailure::Failure(ProbeFailure::Defect(_)))
        ));
        let speed = ProbeQuery::Speed {
            own: fighter(PASTE, false, None),
            foe: fighter(defender, false, None),
            own_move: "toxic".to_string(),
            own_mega: false,
            foe_move: "facade".to_string(),
            field: field(),
        };
        assert!(probe.ask(&speed).is_ok());
        assert_eq!(probe.counts().abstained.get("move:counter"), Some(&1));
        assert!(probe.counts().answered >= 4);
        assert_eq!(probe.counts().unsupported, 1);
        drop(probe);
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn a_dead_or_broken_process_abstains_and_is_started_again() {
        let (mut probe, dir) = server("b", Duration::from_secs(20));
        let defender = "Hatterene\nAbility: Healer\n- Facade\n";
        for broken in ["die", "garbage", "error"] {
            assert_eq!(
                probe.ask(&damage_with(broken, defender)),
                Err(NativeFailure::Abstain("native:process".to_string())),
                "{broken}"
            );
            // the next query starts the process again and is answered
            assert!(
                matches!(
                    probe.ask(&damage_with("toxic", defender)),
                    Ok(ProbeResult::Computed(_))
                ),
                "{broken}"
            );
        }
        // a process that dies while its sets are registered is the same loss
        assert_eq!(
            probe.ask(&damage_with("toxic", "Die\nAbility: X\n- Facade\n")),
            Err(NativeFailure::Abstain("native:process".to_string()))
        );
        assert!(matches!(
            probe.ask(&damage_with("toxic", defender)),
            Ok(ProbeResult::Computed(_))
        ));
        assert_eq!(probe.counts().restarts, 4);
        // too many deaths in a row: it is not started again
        for _ in 0..=MAX_DEATHS + 1 {
            let _ = probe.ask(&damage_with("die", defender));
        }
        let before = probe.counts().restarts;
        assert_eq!(
            probe.ask(&damage_with("toxic", defender)),
            Err(NativeFailure::Abstain("native:process".to_string()))
        );
        assert_eq!(probe.counts().restarts, before);
        drop(probe);
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn a_silent_process_is_killed_by_the_watchdog() {
        let (mut probe, dir) = server("c", Duration::from_millis(300));
        let defender = "Hatterene\nAbility: Healer\n- Facade\n";
        assert_eq!(
            probe.ask(&damage_with("slow", defender)),
            Err(NativeFailure::Abstain("native:process".to_string()))
        );
        drop(probe);
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn a_binary_that_does_not_exist_abstains() {
        let spec = ProcessSpec {
            bin: PathBuf::from("/nonexistent/ninjask-probe"),
            prefix: Vec::new(),
            dex: PathBuf::from("dex.json"),
            timeout: Duration::from_secs(1),
            start: START_TIMEOUT,
        };
        let mut probe = NativeProbeProcess::new(spec, (Vec::new(), Vec::new()));
        let stats = ProbeQuery::Stats {
            set: PASTE.to_string(),
        };
        assert_eq!(
            probe.ask(&stats),
            Err(NativeFailure::Abstain("native:process".to_string()))
        );
    }

    #[test]
    fn a_child_that_never_connects_is_killed_at_the_start_deadline() {
        // `sh -c 'sleep 30' x --dex ...` stays alive and never opens a pipe. The body runs on a thread with a hard bound, so a
        // regression (a blocked FIFO open that no deadline interrupts) fails in seconds instead of hanging the job.
        let (done, finished) = mpsc::channel();
        thread::spawn(move || {
            let spec = ProcessSpec {
                bin: PathBuf::from("sh"),
                prefix: vec!["-c".to_string(), "sleep 30".to_string(), "x".to_string()],
                dex: PathBuf::from("dex.json"),
                timeout: Duration::from_secs(1),
                start: Duration::from_millis(300),
            };
            let began = Instant::now();
            let failed = ProbeProcess::start(&spec).is_err();
            let took = began.elapsed();
            let mut probe = NativeProbeProcess::new(spec, (Vec::new(), Vec::new()));
            let stats = ProbeQuery::Stats {
                set: PASTE.to_string(),
            };
            let answer = probe.ask(&stats);
            let _ = done.send((failed, took, answer));
        });
        let (failed, took, answer) = finished
            .recv_timeout(Duration::from_secs(20))
            .expect("a child that never connects was not abandoned at the start deadline");
        assert!(failed);
        assert!(took < Duration::from_secs(10), "{took:?}");
        assert_eq!(
            answer,
            Err(NativeFailure::Abstain("native:process".to_string()))
        );
    }

    #[test]
    fn a_child_that_ends_before_it_connects_fails_at_once() {
        let spec = ProcessSpec {
            bin: PathBuf::from("true"),
            prefix: Vec::new(),
            dex: PathBuf::from("dex.json"),
            timeout: Duration::from_secs(1),
            start: START_TIMEOUT,
        };
        let began = Instant::now();
        assert!(ProbeProcess::start(&spec).is_err());
        assert!(began.elapsed() < Duration::from_secs(10));
    }

    #[test]
    fn a_parent_blocked_opening_the_input_pipe_is_released() {
        // The window that remains after the child's read end has gone: a blocking write open of a FIFO with no reader waits forever.
        let dir = std::env::temp_dir().join(format!("areneon-release-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let (inp, outp) = (dir.join("in"), dir.join("out"));
        let made = Command::new("mkfifo")
            .arg(&inp)
            .arg(&outp)
            .status()
            .unwrap();
        assert!(made.success());
        let (opened, blocked) = mpsc::channel();
        let target = inp.clone();
        thread::spawn(move || {
            let _ = OpenOptions::new().write(true).open(&target);
            let _ = opened.send(());
        });
        let until = Instant::now() + Duration::from_secs(10);
        let mut released = false;
        while Instant::now() < until && !released {
            release_pending_opens(&inp, &outp);
            released = blocked.recv_timeout(Duration::from_millis(20)).is_ok();
        }
        let _ = fs::remove_dir_all(&dir);
        assert!(
            released,
            "a blocked open of the input pipe was never released"
        );
    }
}
