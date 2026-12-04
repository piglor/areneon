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
//!   (`packages/differential/src/admission.ts`). A declared Mega Evolution names a forme the loop has no table for, so such a query is
//!   not admitted here and the pinned probe answers it.
//!
//! No game rule is written here: names and ids come from the pastes and the ledger, every number from the probe.

#![allow(clippy::pedantic)]

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::os::unix::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, mpsc};
use std::thread;
use std::time::{Duration, Instant};

use serde_json::{Value, json};

use crate::native_port::{
    Admission, Fighter, NativeFailure, NativeProbe, ProbeFailure, ProbeQuery, ProbeResult,
};
use crate::observed::to_id;
use crate::wire::{probe_result, query_value};

/// Consecutive deaths after which the process is not started again (everything abstains `native:process`).
pub const MAX_DEATHS: u32 = 3;

/// How long a child may take to open its pipes.
const START_TIMEOUT: Duration = Duration::from_secs(30);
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

fn kill(pid: u32) {
    let _ = Command::new("kill")
        .arg("-9")
        .arg(pid.to_string())
        .stderr(Stdio::null())
        .status();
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
    pid: u32,
    child: Child,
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
        let pid = child.id();
        let mut process = Self {
            to: None,
            from: None,
            dir: dir.to_path_buf(),
            epoch: Instant::now(),
            busy: Arc::new(AtomicU64::new(0)),
            stop: Arc::new(AtomicBool::new(false)),
            pid,
            child,
        };
        // a child that never connects must not hang the open of its output pipe: the guard kills it and opens the write end itself
        let (done, waiting) = mpsc::channel::<()>();
        let guarded = outp.clone();
        let guard = thread::spawn(move || {
            if waiting.recv_timeout(START_TIMEOUT).is_err() {
                kill(pid);
                let _ = OpenOptions::new().write(true).open(&guarded);
            }
        });
        let opened = Self::open_pipes(&inp, &outp, &mut process.child);
        let _ = done.send(());
        let _ = guard.join();
        let (to, from) = opened?;
        process.to = Some(to);
        process.from = Some(from);
        process.watch(spec.timeout);
        Ok(process)
    }

    fn open_pipes(inp: &Path, outp: &Path, child: &mut Child) -> Result<(File, File), String> {
        let deadline = Instant::now() + START_TIMEOUT;
        // the child opens its input first: our write end opens (non-blocking) only once its read end exists
        let probe = loop {
            match OpenOptions::new()
                .write(true)
                .custom_flags(O_NONBLOCK)
                .open(inp)
            {
                Ok(file) => break file,
                Err(_) if matches!(child.try_wait(), Ok(Some(_))) => {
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
        let (busy, stop, epoch, pid) = (
            Arc::clone(&self.busy),
            Arc::clone(&self.stop),
            self.epoch,
            self.pid,
        );
        let limit = u64::try_from(timeout.as_millis()).unwrap_or(u64::MAX);
        thread::spawn(move || {
            while !stop.load(Ordering::SeqCst) {
                thread::sleep(Duration::from_millis(100));
                let since = busy.load(Ordering::SeqCst);
                let now = u64::try_from(epoch.elapsed().as_millis()).unwrap_or(u64::MAX);
                if since != 0 && now.saturating_add(1).saturating_sub(since) > limit {
                    kill(pid);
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
        let value: Value = serde_json::from_slice(&answered?)
            .map_err(|_| "the native probe sent a frame that is not JSON".to_string())?;
        match value.get("error") {
            Some(error) => Err(format!("the native probe refused the frame: {error}")),
            None => Ok(value),
        }
    }
}

impl Drop for ProbeProcess {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        self.to = None;
        self.from = None;
        let _ = self.child.kill();
        let _ = self.child.wait();
        let _ = fs::remove_dir_all(&self.dir);
    }
}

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

/// The [`NativeProbe`] over a probe process.
#[derive(Debug)]
pub struct NativeProbeProcess {
    spec: ProcessSpec,
    blockers: (Vec<String>, Vec<String>),
    process: Option<ProbeProcess>,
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
        Self {
            spec,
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
    fn running(&mut self) -> Option<&mut ProbeProcess> {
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
            let ready = ProbeProcess::start(&self.spec).and_then(|mut process| {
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
        let wire = wire_set(paste)?;
        let key = wire.to_string();
        if let Some(id) = self.registered.get(&key) {
            return Ok(Some(*id));
        }
        let id = self.registered.len() as u64;
        let response = self
            .process
            .as_mut()
            .ok_or("the native probe is not running")?
            .request(&json!({"op": "sets", "sets": [[id, wire]]}))?;
        self.counts.frames += 1;
        self.registered.insert(key, id);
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

impl NativeProbe for NativeProbeProcess {
    fn ask(&mut self, query: &ProbeQuery) -> Result<ProbeResult, NativeFailure> {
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
        let response = match self.process.as_mut().map(|p| p.request(&frame)) {
            Some(Ok(response)) => response,
            _ => return Err(self.lost()),
        };
        self.counts.frames += 1;
        self.deaths = 0;
        let outcome = &response["results"][0];
        match outcome["kind"].as_str() {
            Some("abstain") => {
                let entity = outcome["entity"].as_str().unwrap_or("native:unknown");
                Err(self.abstain(entity))
            }
            Some("computed") => {
                self.counts.answered += 1;
                probe_result(outcome).map_err(NativeFailure::Failure)
            }
            Some("unsupported") => {
                self.counts.unsupported += 1;
                probe_result(outcome).map_err(NativeFailure::Failure)
            }
            _ => Err(NativeFailure::Failure(ProbeFailure::Defect(
                "a native outcome of a kind the port does not know".to_string(),
            ))),
        }
    }
}

const SIDE_CONDITIONS: [&str; 4] = ["aurora_veil", "light_screen", "reflect", "tailwind"];

fn valid_id(id: &str) -> bool {
    !id.is_empty()
        && id
            .chars()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_')
}

/// The ledger's verdict, read from its lines form (`config/backends/<format>.native-probe.admission.jsonl`).
#[derive(Debug, Default)]
pub struct LedgerAdmission {
    admitted: HashSet<String>,
    /// `kind|entity` for each entity co-exercised with the kind at least five times, always equal.
    with_kind: HashSet<String>,
    /// `a|b` of each listed unadmitted pair.
    blocked: HashSet<String>,
}

impl LedgerAdmission {
    /// Read the ledger of the backend commit `expected_commit`.
    ///
    /// # Errors
    /// The file is unreadable, a line is not JSON, or the ledger is for another commit.
    pub fn read(path: &Path, expected_commit: &str) -> Result<Self, String> {
        let text =
            fs::read_to_string(path).map_err(|e| format!("the ledger is unreadable: {e}"))?;
        let mut ledger = Self::default();
        let mut header = false;
        for line in text.lines().filter(|l| !l.is_empty()) {
            let value: Value = serde_json::from_str(line)
                .map_err(|e| format!("a ledger line is not JSON: {e}"))?;
            if let Some(head) = value.get("header") {
                if head["backend"]["backend_commit"].as_str() != Some(expected_commit) {
                    return Err("the ledger is for another backend commit".to_string());
                }
                header = true;
            } else if let Some(entity) = value.get("entity") {
                ledger.add_entity(entity);
            } else if let Some(pair) = value.get("pair") {
                if pair["admitted"].as_bool() != Some(true) {
                    if let (Some(a), Some(b)) = (pair["a"].as_str(), pair["b"].as_str()) {
                        ledger.blocked.insert(format!("{a}|{b}"));
                    }
                }
            }
        }
        if header {
            Ok(ledger)
        } else {
            Err("the ledger has no header".to_string())
        }
    }

    fn add_entity(&mut self, entity: &Value) {
        let Some(id) = entity["id"].as_str() else {
            return;
        };
        if entity["admitted"].as_bool() == Some(true) {
            self.admitted.insert(id.to_string());
        }
        for kind in entity["kinds"].as_array().into_iter().flatten() {
            let (exercised, equal) = (
                kind["co_exercised"].as_u64().unwrap_or(0),
                kind["co_equal"].as_u64().unwrap_or(1),
            );
            if exercised >= 5 && exercised == equal {
                if let Some(name) = kind["kind"].as_str() {
                    self.with_kind.insert(format!("{name}|{id}"));
                }
            }
        }
    }

    /// The entities of a query, sorted and unique; `None` when one cannot be named (a declared Mega Evolution, a paste the layer's
    /// wire does not read, an id outside the ledger's alphabet): such a query is not admitted.
    #[must_use]
    pub fn entities(query: &ProbeQuery) -> Option<Vec<String>> {
        let mut out = Vec::new();
        let mut mon = |paste: &str, fighter: Option<&Fighter>| -> Option<()> {
            if fighter.is_some_and(|f| f.mega) {
                return None;
            }
            let set = wire_set(paste).ok()?;
            out.push(format!("species:{}", to_id(set["species"].as_str()?)));
            out.push(format!("ability:{}", to_id(set["ability"].as_str()?)));
            let item = to_id(set["item"].as_str()?);
            if !item.is_empty() {
                out.push(format!("item:{item}"));
            }
            for name in set["moves"].as_array()? {
                out.push(format!("move:{}", to_id(name.as_str()?)));
            }
            if let Some(status) = fighter.and_then(|f| f.status.as_deref()) {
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
        if entities.iter().any(|id| !self.admitted.contains(id)) {
            return false;
        }
        let kinds: Vec<&String> = entities
            .iter()
            .filter(|id| id.starts_with("kind:"))
            .collect();
        let [kind] = kinds.as_slice() else {
            return false;
        };
        for id in entities.iter().filter(|id| !id.starts_with("kind:")) {
            if !self.with_kind.contains(&format!("{kind}|{id}")) {
                return false;
            }
        }
        for (at, a) in entities.iter().enumerate() {
            for b in &entities[at + 1..] {
                if self.blocked.contains(&format!("{a}|{b}")) {
                    return false;
                }
            }
        }
        true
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
}

impl Admission for LedgerAdmission {
    fn admitted(&self, query: &ProbeQuery) -> bool {
        Self::entities(query).is_some_and(|entities| self.routes(&entities))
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
            "move:earthpower",
            "status:par",
            "weather:raindance",
            "field:trickroom",
            "side:light_screen",
            "side:tailwind",
            "species:hatterene",
        ] {
            assert!(entities.contains(&id.to_string()), "{id}");
        }
        assert!(entities.windows(2).all(|w| w[0] < w[1]), "sorted, unique");
        // a declared Mega Evolution names a forme the loop has no table for
        assert_eq!(LedgerAdmission::entities(&damage(true, None)), None);
        let stats = ProbeQuery::Stats {
            set: PASTE.to_string(),
        };
        let entities = LedgerAdmission::entities(&stats).unwrap();
        assert!(entities.contains(&"kind:stats".to_string()));
        assert!(!entities.iter().any(|e| e.starts_with("weather:")));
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
        };
        assert_eq!(LedgerAdmission::entities(&odd), None);
    }

    fn ledger_text(commit: &str, pair_ok: bool) -> String {
        let entity = |id: &str, admitted: bool, kind: &str, exercised: u64, equal: u64| json!({"entity": {"id": id, "admitted": admitted, "kinds": [{"kind": kind, "co_exercised": exercised, "co_equal": equal}]}});
        let mut lines = vec![json!({"header": {"backend": {"backend_commit": commit}}})];
        lines.push(entity("kind:stats", true, "kind:stats", 9, 9));
        lines.push(entity("species:glimmora", true, "kind:stats", 9, 9));
        lines.push(entity("ability:corrosion", true, "kind:stats", 9, 9));
        lines.push(entity("item:glimmoranite", true, "kind:stats", 9, 9));
        lines.push(entity("move:toxic", true, "kind:stats", 9, 9));
        lines.push(entity("move:earthpower", true, "kind:stats", 4, 4));
        lines.push(
            json!({"pair": {"a": "ability:corrosion", "b": "move:toxic", "admitted": pair_ok}}),
        );
        lines.push(json!({"entity": {"admitted": true}}));
        lines
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join("\n")
    }

    #[test]
    fn the_ledger_routes_as_the_typescript_router_does() {
        let dir = std::env::temp_dir().join(format!("areneon-ledger-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("ledger.jsonl");
        let commit = "a".repeat(40);
        fs::write(&path, ledger_text(&commit, true)).unwrap();
        let ledger = LedgerAdmission::read(&path, &commit).unwrap();
        let stats = ProbeQuery::Stats {
            set: PASTE.to_string(),
        };
        // earthpower was co-exercised with the kind only four times: not admitted with it
        assert!(!ledger.admitted(&stats));
        let without = "Glimmora (F) @ Glimmoranite\nAbility: Corrosion\n- Toxic\n";
        let stats = ProbeQuery::Stats {
            set: without.to_string(),
        };
        assert!(ledger.admitted(&stats));
        // an entity the ledger does not list, a query of a kind the ledger lacks, a Mega Evolution
        let unlisted = ProbeQuery::Stats {
            set: "Hatterene\nAbility: Healer\n- Facade\n".to_string(),
        };
        assert!(!ledger.admitted(&unlisted));
        assert!(!ledger.routes(&["kind:stats".to_string(), "kind:damage".to_string()]));
        assert!(!ledger.routes(&[]));
        assert!(!ledger.admitted(&damage(true, None)));
        // a listed unadmitted pair blocks the query
        fs::write(&path, ledger_text(&commit, false)).unwrap();
        let ledger = LedgerAdmission::read(&path, &commit).unwrap();
        assert!(!ledger.admitted(&ProbeQuery::Stats {
            set: without.to_string()
        }));
        // another commit, no header, unreadable, not JSON
        assert!(LedgerAdmission::read(&path, &"b".repeat(40)).is_err());
        fs::write(&path, "{\"pair\":{}}\n").unwrap();
        assert!(LedgerAdmission::read(&path, &commit).is_err());
        fs::write(&path, "nope\n").unwrap();
        assert!(LedgerAdmission::read(&path, &commit).is_err());
        assert!(LedgerAdmission::read(&dir.join("missing"), &commit).is_err());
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
}
