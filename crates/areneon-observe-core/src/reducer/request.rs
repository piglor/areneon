//! A `|request|` body as the std driver parsed it (the core has no JSON parser): only what the reducer reads, with
//! the object checks the reducer states itself already applied in the reference's order. Unknown keys are carried as
//! sorted lists so the core words the refusal.

/// The phase a request names (`_request_kind`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReqKind {
    Wait,
    Preview,
    ForceSwitch,
    Move,
}

impl ReqKind {
    /// The name the state carries.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            ReqKind::Wait => "wait",
            ReqKind::Preview => "preview",
            ReqKind::ForceSwitch => "forceSwitch",
            ReqKind::Move => "move",
        }
    }
}

/// One entry of `side.pokemon`.
#[derive(Clone, Copy, Debug)]
pub struct ReqMon<'a> {
    pub ident: &'a str,
    pub details: &'a str,
    pub condition: &'a str,
    /// `item`: `None` for JSON null.
    pub item: Option<&'a str>,
    /// `ability`: `None` for JSON null or an absent key.
    pub ability: Option<&'a str>,
    /// `baseAbility`: `None` when absent.
    pub base_ability: Option<&'a str>,
    /// `bool(entry.get("active"))`.
    pub active: bool,
    /// The `stats` object, sorted by key and unique.
    pub stats: &'a [(&'a str, i64)],
    pub moves: &'a [&'a str],
}

/// One entry of an active's `moves`.
#[derive(Clone, Copy, Debug)]
pub struct ReqMove<'a> {
    /// Whether the entry is an object (`_keys` refuses anything else).
    pub object: bool,
    /// The keys outside the move key set, sorted.
    pub extra: &'a [&'a str],
    pub id: Option<&'a str>,
    /// `pp` when it is an integer (not a boolean).
    pub pp: Option<i64>,
    /// Whether `maxpp` is a number (the history facts read it).
    pub maxpp_numeric: bool,
}

/// One entry of `active`, or what stopped the list.
#[derive(Clone, Copy, Debug)]
pub enum ReqActive<'a> {
    /// An entry that is not an object (`_keys` refuses it); the driver stops the list here.
    NotObject,
    Entry {
        /// The keys outside the active key set, sorted.
        extra: &'a [&'a str],
        moves: &'a [ReqMove<'a>],
        /// `any(active.get(k) for k in the three Mega flags)`.
        mega: bool,
    },
}

/// A request the reducer reads.
#[derive(Clone, Copy, Debug)]
pub struct RequestInput<'a> {
    pub kind: ReqKind,
    pub entries: &'a [ReqMon<'a>],
    /// The `active` list up to and including the first entry the reducer refuses.
    pub actives: &'a [ReqActive<'a>],
}
