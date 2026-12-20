//! The std driver of the native encoder (ADR-033 step A3): it loads the engine data the reference builds its game data
//! from, runs the core encoder over queries, and states the encoder's identity (`encoder_version`).
//!
//! A [`Session`] is `EncoderSession` of the reference: a query whose log extends the lines already fed feeds only the
//! new lines to the reducer, any other (another player, another team, a shorter or different log) starts a fresh
//! reducer, and a refusal leaves the session empty. A record is `{"index", "value": {"kind", "n_own", "tensors":
//! {name: {"dtype", "shape", "sha256"}}}}` with the SHA-256 over the tensor's exact bytes (little endian, row major),
//! or `{"index", "refusal": {"class", "message", "line"}}`; the gate (`scripts/native_encoder_gate.py`) states the
//! jobs and the refusal rules of the reference.

#![allow(clippy::too_many_lines)]

use std::collections::BTreeSet;
use std::path::Path;

use areneon_observe_core::encoder::features::{self, MAX_FOE_PRIORITIES, MAX_THREATS, Reason};
use areneon_observe_core::encoder::sheet as sheet_of;
use areneon_observe_core::encoder::{
    self, BadConfig, Candidate, Chart, Config, Encoder, Fail, FeatureSet, FeatureSetId, Input,
    Layout, MAX_CANDIDATES, MAX_ROWS, Out, Request, SLOTS,
};
use areneon_observe_core::history::{self, HistoryData};
use areneon_observe_core::reducer::vocab::PROTOCOL_VOLATILES;
use areneon_observe_core::reducer::{Reducer, Vocab};
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};

use crate::corpus::hex;
use crate::feature_rows;
use crate::history_driver::Record;
use crate::jcs::canonicalize;
use crate::query_digest::{self, Data, Tensor};
use crate::reducer_driver::{ReducerData, engine_file, feed_line, make_reducer};
use crate::sheet_block;

/// `ENCODER_FORMAT`: bumped when a value is computed differently with the same names and widths.
pub const ENCODER_FORMAT: i64 = 1;
const REQUEST: &str = "|request|";
/// The lists of the engine-data export whose ids the encoder indexes in export order.
const INDEXED: [&str; 7] = [
    "species",
    "moves",
    "items",
    "abilities",
    "statuses",
    "weathers",
    "terrains",
];

fn sha_hex(bytes: &[u8]) -> String {
    hex(&Sha256::digest(bytes))
}

fn list<'v>(table: &'v Value, key: &str) -> Result<&'v Vec<Value>, String> {
    table
        .get(key)
        .and_then(Value::as_array)
        .ok_or_else(|| format!("engine data: {key} is not a list"))
}

/// The ids of a list in export order: ASCII and strictly ascending, because the encoder's index is the position in the
/// export and the native vocabularies are sorted lists.
fn ascending_ids(table: &Value, key: &str) -> Result<Vec<String>, String> {
    let mut out: Vec<String> = Vec::new();
    for entry in list(table, key)? {
        let id = entry
            .get("id")
            .and_then(Value::as_str)
            .ok_or_else(|| format!("engine data: a {key} entry has no id"))?;
        if !id.is_ascii() {
            return Err(format!("engine data: a {key} id is not ASCII"));
        }
        if out.last().is_some_and(|last| last.as_str() >= id) {
            return Err(format!(
                "engine data: the {key} ids are not strictly ascending"
            ));
        }
        out.push(id.to_owned());
    }
    Ok(out)
}

fn number(value: &Value, what: &str) -> Result<f64, String> {
    match value {
        Value::Bool(b) => Ok(f64::from(u8::from(*b))),
        other => other
            .as_f64()
            .ok_or_else(|| format!("engine data: {what} is not a number")),
    }
}

fn field<'v>(entry: &'v Value, key: &str) -> Result<&'v Value, String> {
    entry
        .get(key)
        .ok_or_else(|| format!("engine data: an entry has no {key}"))
}

fn names(entry: &Value, key: &str) -> Result<Vec<String>, String> {
    field(entry, key)?
        .as_array()
        .ok_or_else(|| format!("engine data: {key} is not a list"))?
        .iter()
        .map(|v| {
            v.as_str()
                .map(str::to_owned)
                .ok_or_else(|| format!("engine data: a {key} entry is not a string"))
        })
        .collect()
}

fn text<'v>(entry: &'v Value, key: &str) -> Result<&'v str, String> {
    field(entry, key)?
        .as_str()
        .ok_or_else(|| format!("engine data: {key} is not a string"))
}

fn one_hot(position: usize, size: usize) -> Vec<f64> {
    (0..size)
        .map(|i| f64::from(u8::from(i == position)))
        .collect()
}

/// `_scaled` and the digest of its float32 table: two zero rows, then the rows; a column whose largest absolute
/// value exceeds one is divided by it (in binary64, as the reference does), then each value is stored as a float32.
fn scaled_digest(hash: &mut Sha256, rows: Vec<Vec<f64>>, width: usize) {
    let mut table: Vec<Vec<f64>> = vec![vec![0.0; width]; 2];
    table.extend(rows);
    for column in 0..width {
        let scale = table
            .iter()
            .filter_map(|row| row.get(column))
            .fold(0.0_f64, |best, v| best.max(v.abs()));
        if scale > 1.0 {
            for row in &mut table {
                if let Some(cell) = row.get_mut(column) {
                    *cell /= scale;
                }
            }
        }
    }
    hash.update(format!("({}, {})", table.len(), width).as_bytes());
    for row in &table {
        for cell in row {
            #[allow(clippy::cast_possible_truncation)]
            // rounds to nearest even, as the float32 tensor does
            let single = *cell as f32;
            hash.update(single.to_le_bytes());
        }
    }
}

/// `GameData.attribute_digest`: SHA-256 over the shapes and little-endian float32 bytes of the species, move and item
/// attribute tables built from the export.
///
/// # Errors
/// The table is not an engine-data export.
pub fn attribute_digest(table: &Value) -> Result<String, String> {
    let types: Vec<String> = list(table, "types")?
        .iter()
        .map(|t| text(t, "id").map(str::to_owned))
        .collect::<Result<_, _>>()?;
    let targets = names_of(table, "move_targets")?;
    let flags = names_of(table, "move_flags")?;
    let moves = list(table, "moves")?;
    let categories: BTreeSet<&str> = moves
        .iter()
        .map(|m| text(m, "category"))
        .collect::<Result<_, _>>()?;
    let categories: Vec<&str> = categories.into_iter().collect();
    let mut species_rows = Vec::new();
    for species in list(table, "species")? {
        let own = names(species, "types")?;
        let mut row: Vec<f64> = types
            .iter()
            .map(|t| f64::from(u8::from(own.contains(t))))
            .collect();
        let stats = field(species, "base_stats")?;
        for key in ["hp", "atk", "def", "spa", "spd", "spe"] {
            row.push(number(field(stats, key)?, key)?);
        }
        row.push(number(field(species, "weight_hg")?, "weight_hg")?);
        species_rows.push(row);
    }
    let mut move_rows = Vec::new();
    for entry in moves {
        let kind = text(entry, "type")?;
        let mut row: Vec<f64> = types
            .iter()
            .map(|t| f64::from(u8::from(t == kind)))
            .collect();
        let category = text(entry, "category")?;
        let at = categories
            .iter()
            .position(|c| *c == category)
            .ok_or("engine data: a category vanished")?;
        row.extend(one_hot(at, categories.len()));
        for key in [
            "base_power",
            "accuracy",
            "always_hits",
            "priority",
            "pp",
            "crit_ratio",
        ] {
            row.push(number(field(entry, key)?, key)?);
        }
        let target = text(entry, "target")?;
        let at = targets
            .iter()
            .position(|t| t == target)
            .ok_or("engine data: a move target is not in move_targets")?;
        row.extend(one_hot(at, targets.len()));
        let own = names(entry, "flags")?;
        row.extend(flags.iter().map(|f| f64::from(u8::from(own.contains(f)))));
        move_rows.push(row);
    }
    let mut item_rows = Vec::new();
    for item in list(table, "items")? {
        item_rows.push(vec![
            number(field(item, "is_berry")?, "is_berry")?,
            number(field(item, "fling_power")?, "fling_power")?,
        ]);
    }
    let mut hash = Sha256::new();
    scaled_digest(&mut hash, species_rows, types.len() + 7);
    scaled_digest(
        &mut hash,
        move_rows,
        types.len() + categories.len() + 6 + targets.len() + flags.len(),
    );
    scaled_digest(&mut hash, item_rows, 2);
    Ok(hex(&hash.finalize()))
}

fn names_of(table: &Value, key: &str) -> Result<Vec<String>, String> {
    table
        .get(key)
        .and_then(Value::as_array)
        .ok_or_else(|| format!("engine data: {key} is not a list"))?
        .iter()
        .map(|v| {
            v.as_str()
                .map(str::to_owned)
                .ok_or_else(|| format!("engine data: a {key} entry is not a string"))
        })
        .collect()
}

fn numbered(prefix: &str, count: usize) -> Vec<String> {
    (0..count).map(|i| format!("{prefix}{i}")).collect()
}

/// The ids of the pending slot conditions in the reference's sorted order (`slot_ids`).
fn slot_ids<'d>(data: &'d HistoryData<'d>) -> Vec<&'d str> {
    let mut ids: Vec<&str> = data.slot_conditions.iter().map(|c| c.id).collect();
    ids.sort_unstable();
    ids
}

/// `Layout.of(config).as_dict()`: the columns of each table, with the columns of the ported options. `history` is
/// the history data `history_facts` lays its slot columns out from.
fn layout(config: &Config, history: Option<&HistoryData<'_>>) -> Value {
    let options = &config.options;
    let mut mon_cat: Vec<Value> = Vec::new();
    for (name, kind) in [
        ("base_species", "species"),
        ("species", "species"),
        ("temp_species", "species"),
        ("item", "item"),
        ("mega_stone", "item"),
        ("ability", "ability"),
        ("status", "status"),
        ("gender", "gender"),
        ("active_slot", "slot"),
    ] {
        mon_cat.push(json!([name, kind]));
    }
    for i in 1..=config.max_moves {
        mon_cat.push(json!([format!("move_{i}"), "move"]));
    }
    if options.recent_history {
        mon_cat.push(json!(["last_move", "move"]));
    }
    if options.history_facts {
        for (name, kind) in [
            ("history_state", "history_state"),
            ("history_roster", "history_state"),
            ("history_last_item", "item"),
        ] {
            mon_cat.push(json!([name, kind]));
        }
    }
    if options.opponent_sheet.is_some() {
        mon_cat.extend(sheet_cat());
    }
    let named = options.candidate_features.map(|found| found.id);
    let arrays = named.is_some_and(FeatureSetId::reads_arrays);
    let outcomes = named.is_some_and(FeatureSetId::reads_outcomes);
    if arrays {
        for loc in 1..=SLOTS {
            mon_cat.push(json!([format!("speed_{loc}"), "speed_relation"]));
        }
    }
    let mut mon_num: Vec<String> = [
        "own",
        "hp_known",
        "hp_fraction",
        "fainted",
        "brought_known",
        "brought",
        "shiny",
        "mega",
        "item_known",
        "item_lost",
        "ability_suppressed",
        "can_mega_evo",
        "level",
        "stats_known",
        "hp_stat",
        "stat_atk",
        "stat_def",
        "stat_spa",
        "stat_spd",
        "stat_spe",
        "boost_atk",
        "boost_def",
        "boost_spa",
        "boost_spd",
        "boost_spe",
        "boost_accuracy",
        "boost_evasion",
    ]
    .iter()
    .map(|s| (*s).to_owned())
    .collect();
    mon_num.extend((1..=config.max_moves).map(|i| format!("pp_{i}")));
    mon_num.extend(numbered("volatile_", config.volatile_buckets));
    if options.recent_history {
        mon_num.extend(
            [
                "active_turns",
                "last_move_age",
                "last_action_known",
                "last_action_age",
                "last_action_order",
                "hp_taken_this_turn",
                "hp_taken_last_turn",
                "hp_dealt_this_turn",
                "hp_dealt_last_turn",
                "protect_streak",
            ]
            .iter()
            .map(|s| (*s).to_owned()),
        );
        for side in encoder::SIDES {
            for place in 0..encoder::MAX_SLOT_LETTERS {
                mon_num.push(format!("last_target_{side}_{}", letter(place)));
            }
        }
    }
    if options.history_facts {
        mon_num.extend(
            [
                "hist_move_actions",
                "hist_stall_active",
                "hist_stall_counter",
                "hist_times_attacked",
                "hist_hurt_this_turn",
            ]
            .iter()
            .map(|s| (*s).to_owned()),
        );
        for side in encoder::SIDES {
            for place in 0..history::LETTERS {
                mon_num.push(format!("hist_attacked_by_{side}_{}", letter(place)));
            }
        }
        mon_num.extend(
            [
                "hist_attackers_unknown",
                "hist_last_move_failed",
                "hist_last_move_failed_unknown",
                "hist_stats_raised",
                "hist_stats_lowered",
                "hist_moves_used_known",
            ]
            .iter()
            .map(|s| (*s).to_owned()),
        );
        mon_num.extend((1..=config.max_moves).map(|i| format!("hist_used_{i}")));
        mon_num.extend(
            [
                "hist_volatile_count",
                "hist_volatile_oldest_age",
                "hist_ate_berry",
            ]
            .iter()
            .map(|s| (*s).to_owned()),
        );
    }
    if options.opponent_sheet.is_some() {
        mon_num.extend(sheet_num());
    }
    let mut field_num: Vec<String> = vec!["turn".to_owned(), "started".to_owned()];
    for prefix in ["field_", "own_side_", "opponent_side_"] {
        field_num.extend(numbered(prefix, config.condition_buckets));
    }
    if options.recent_history {
        field_num.push("weather_elapsed".to_owned());
        field_num.push("terrain_elapsed".to_owned());
        for prefix in ["field_turns_", "own_side_turns_", "opponent_side_turns_"] {
            field_num.extend(numbered(prefix, config.condition_buckets));
        }
    }
    if options.history_facts {
        field_num.extend(
            ["hist_total_fainted_own", "hist_total_fainted_opponent"]
                .iter()
                .map(|s| (*s).to_owned()),
        );
        for side in encoder::SIDES {
            for place in 0..history::LETTERS {
                for id in history.map(slot_ids).unwrap_or_default() {
                    field_num.push(format!("hist_pending_{side}_{}_{id}", letter(place)));
                }
            }
        }
    }
    let mut cand_cat: Vec<Value> = vec![
        json!(["action", "action"]),
        json!(["move", "move"]),
        json!(["move_slot", "move_slot"]),
        json!(["target", "target"]),
        json!(["event", "event"]),
    ];
    if options.candidate_matchup {
        for place in (1..=SLOTS)
            .map(|i| format!("foe_{i}"))
            .chain(["ally".to_owned()])
        {
            for k in 1..=encoder::MATCHUP_TYPES {
                cand_cat.push(json!([format!("matchup_{place}_{k}"), "matchup"]));
            }
        }
        cand_cat.push(json!(["same_type", "same_type"]));
    }
    let mut cand_num: Vec<String> = Vec::new();
    if options.candidate_features.is_some() {
        for loc in 1..=SLOTS {
            cand_cat.push(json!([format!("feature_kind_{loc}"), "feature_kind"]));
        }
        if arrays {
            cand_cat.push(json!(["own_priority_kind", "probe_kind"]));
            for loc in 1..=SLOTS {
                cand_cat.push(json!([format!("speed_mega_{loc}"), "speed_relation"]));
            }
        }
        if outcomes {
            for loc in 1..=SLOTS {
                cand_cat.push(json!([format!("outcome_kind_{loc}"), "outcome_kind"]));
                cand_cat.push(json!([format!("outcome_pre_{loc}"), "outcome_pre"]));
            }
            for branch in 0..features::MAX_BRANCHES {
                cand_cat.push(json!([
                    format!("outcome_branch_kind_{branch}"),
                    "outcome_branch_kind"
                ]));
                cand_cat.push(json!([format!("outcome_branch_move_{branch}"), "move"]));
            }
        }
        for loc in 1..=SLOTS {
            for number in DAMAGE_NUMBERS {
                cand_num.push(format!("feature_{number}_{loc}"));
            }
        }
        if arrays {
            cand_num.push("own_priority".to_owned());
        }
        if outcomes {
            for loc in 1..=SLOTS {
                for number in ["mean", "min", "known"] {
                    cand_num.push(format!("outcome_{number}_{loc}"));
                }
            }
            for branch in 0..features::MAX_BRANCHES {
                for number in ["success", "assumed"] {
                    cand_num.push(format!("outcome_branch_{number}_{branch}"));
                }
            }
        }
    }
    let mut field_cat: Vec<Value> = vec![
        json!(["weather", "weather"]),
        json!(["terrain", "terrain"]),
        json!(["request", "request"]),
    ];
    if options.history_facts {
        field_cat.push(json!(["history_available", "history_state"]));
        field_cat.push(json!(["history_last_move", "move"]));
    }
    let mut out = json!({
        "mon_cat": mon_cat,
        "mon_num": mon_num,
        "field_cat": field_cat,
        "field_num": field_num,
        "cand_cat": cand_cat,
    });
    if options.candidate_target {
        set(
            &mut out,
            "cand_tok",
            json!(["actor", "switch_in", "target"]),
        );
    }
    if !cand_num.is_empty() {
        // Absent without the option, so the layout bytes of every other set stay.
        set(&mut out, "cand_num", json!(cand_num));
    }
    if arrays {
        // The rows of the threats and the foe priorities: only the sets with the four arrays have them.
        set(
            &mut out,
            "thr_cat",
            json!([
                ["move", "move"],
                ["kind", "probe_kind"],
                ["foe_priority_kind", "probe_kind"]
            ]),
        );
        let mut threat: Vec<&str> = DAMAGE_NUMBERS.to_vec();
        threat.push("foe_priority");
        set(&mut out, "thr_num", json!(threat));
        set(
            &mut out,
            "foe_cat",
            json!([["move", "move"], ["kind", "probe_kind"]]),
        );
        set(&mut out, "foe_num", json!(["priority"]));
    }
    out
}

/// The name of an entry column: `sheet_<field>_<j>`, the field `moves` named `move`.
fn entry_name(field: &str, j: usize) -> String {
    format!(
        "sheet_{}_{j}",
        if field == "moves" { "move" } else { field }
    )
}

/// The entry fields of a slot with their vocabulary kind, `k` and whether they have an `other` share
/// (`ENTRY_FIELDS`).
fn entry_fields() -> [(&'static str, &'static str, usize, bool); 4] {
    [
        ("item", "item", sheet_of::K_ITEM, true),
        ("ability", "ability", sheet_of::K_ABILITY, true),
        ("nature", "sheet_nature", sheet_of::K_NATURE, true),
        ("moves", "move", sheet_of::K_MOVES, false),
    ]
}

/// `CAT_COLUMNS`: the categorical columns `opponent_sheet` adds to a Pokemon token.
fn sheet_cat() -> Vec<Value> {
    let mut cat = vec![json!(["sheet_refusal", "sheet_refusal"])];
    for field in sheet_of::FIELDS {
        cat.push(json!([format!("sheet_{field}_source"), "sheet_source"]));
    }
    for (field, kind, k, _) in entry_fields() {
        for j in 0..k {
            cat.push(json!([entry_name(field, j), kind]));
        }
    }
    cat
}

/// `NUM_COLUMNS`: the numeric columns `opponent_sheet` adds to a Pokemon token.
fn sheet_num() -> Vec<String> {
    let mut num = vec!["sheet_brought".to_owned()];
    for (field, _, _, _) in entry_fields() {
        num.push(format!("sheet_{field}_top"));
    }
    for (field, _, k, other) in entry_fields() {
        for j in 0..k {
            num.push(format!("{}_ppm", entry_name(field, j)));
        }
        if other {
            num.push(format!("sheet_{field}_other"));
        }
    }
    num
}

/// `rows_of.NUMBERS`: the numbers of a damage row per foe location.
const DAMAGE_NUMBERS: [&str; 5] = ["mean", "max", "min", "ohko_known", "ohko"];

/// `"computed"` and `unsupported:<reason>` for each of `reasons` (`KINDS_OUTCOME` and its siblings).
fn kinds(reasons: &[Reason]) -> Vec<String> {
    let mut out = vec!["computed".to_owned()];
    out.extend(
        reasons
            .iter()
            .map(|r| format!("unsupported:{}", reason_name(*r))),
    );
    out
}

/// The reference's name of a reason.
fn reason_name(reason: Reason) -> &'static str {
    Reason::NAMES
        .iter()
        .copied()
        .find(|name| Reason::parse(name) == Some(reason))
        .unwrap_or("")
}

/// `sheet.CONSTANTS`: the words, `k` values and scales of the `opponent_sheet` columns.
fn sheet_constants() -> Value {
    json!({
        "encoding": "per field: sum of ppm/10^6 times the embedding of each entry id, plus other/10^6 times a learned per-field embedding (not for moves), concatenated to the token's categories; scalars: brought and the top probability of each field",
        "k": [sheet_of::K_ITEM, sheet_of::K_ABILITY, sheet_of::K_NATURE, sheet_of::K_MOVES],
        "sources": sheet_of::SOURCES,
        "refusals": sheet_of::REFUSALS,
        "ppm": sheet_of::PPM,
        "move_slots": 4,
        "nature": format!("sha256 first 4 bytes big-endian modulo {}, offset by RESERVED", sheet_of::NATURE_BUCKETS),
        "no_item": "an item entry with a null id is NONE",
    })
}

/// The words of the feature set the `encoder_version` hashes (`features` of the reference's constants): the damage
/// rows' kinds and numbers for every set, the arrays' kinds with `/2`, and with `probe-outcome/1` the extra reason
/// `history_unknown` in every kind and the outcomes' own words.
fn feature_constants(id: FeatureSetId) -> Value {
    let outcome = id.reads_outcomes();
    let damage: Vec<Reason> = [
        Reason::QueryKind,
        Reason::RandomEffect,
        Reason::ScenarioRuleTable,
    ]
    .into_iter()
    .chain(outcome.then_some(Reason::HistoryUnknown))
    .collect();
    let all: Vec<Reason> = [
        Reason::QueryKind,
        Reason::RandomEffect,
        Reason::ScenarioRuleTable,
        Reason::Unqueueable,
        Reason::FractionalPriority,
    ]
    .into_iter()
    .chain(outcome.then_some(Reason::HistoryUnknown))
    .collect();
    let mut speed: Vec<String> = ["own_first", "tie", "foe_first"]
        .iter()
        .map(|s| (*s).to_owned())
        .collect();
    speed.extend(
        all.iter()
            .map(|r| format!("unsupported:{}", reason_name(*r))),
    );
    let mut constants = json!({
        "reserved": encoder::RESERVED,
        "kinds": kinds(&damage),
        "numbers": DAMAGE_NUMBERS,
        "ppm": 1_000_000,
        "ohko_rolls": 16,
        "foe_locations": SLOTS,
    });
    if id.reads_arrays() {
        let mut arrays = json!({
            "probe_kinds": kinds(&all),
            "speed_kinds": speed,
            "priority_scale": features::PRIORITY_SCALE,
        });
        if outcome {
            let mut branch: Vec<String> = ["passes", "fails", "chance"]
                .iter()
                .map(|s| (*s).to_owned())
                .collect();
            branch.extend(
                damage
                    .iter()
                    .map(|r| format!("unsupported:{}", reason_name(*r))),
            );
            set(
                &mut arrays,
                "outcomes",
                json!({
                    "kinds": kinds(&damage),
                    "preconditions": ["passes", "fails", "chance"],
                    "branch_kinds": branch,
                    "max_branches": features::MAX_BRANCHES,
                    "pooled": ["mean", "min", "known"],
                    "branch_numbers": ["success", "assumed"],
                    "pooling": "over the computed branches of the part: mean and minimum of success_ppm / ppm and a known flag; precondition passes when all computed branches pass, fails when all fail, else chance, none without a computed branch; kind computed when every branch is, else the first unsupported reason; the foe is the part's target location, else the lowest living foe",
                }),
            );
        }
        set(&mut constants, "arrays", arrays);
    }
    constants
}

/// The `candidate_features` of a query with no candidates under `set`: no rows and every array the set carries empty
/// (what a channel job of the gate carries when the encoder reads a feature set): the rows alone under
/// `probe-damage/1`, with the four arrays under `/2`, and the outcomes under `probe-outcome/1`.
#[must_use]
pub fn empty_features(named: &FeatureSet) -> Value {
    let mut out = json!({
        "feature_set": named.id.name(),
        "feature_set_hash": std::str::from_utf8(&named.hash).unwrap_or(""),
        "rows": [],
    });
    if named.id.reads_arrays() {
        for name in ["threats", "speeds", "own_priorities", "foe_priorities"] {
            set(&mut out, name, json!([]));
        }
    }
    if named.id.reads_outcomes() {
        set(&mut out, "outcomes", json!([]));
    }
    out
}

/// `value[key] = item` of a JSON object.
fn set(value: &mut Value, key: &str, item: Value) {
    if let Some(map) = value.as_object_mut() {
        map.insert(key.to_owned(), item);
    }
}

/// `chr(97 + place)`: the position letter.
fn letter(place: usize) -> char {
    char::from(b'a'.saturating_add(u8::try_from(place).unwrap_or(0)))
}

/// `1 + max(code)`: the number of distinct codes the type chart can hold (`GameData.chart_codes`).
fn chart_codes(table: &Value) -> Result<i64, String> {
    let mut largest: i64 = -1;
    for entry in list(table, "types")? {
        for code in field(entry, "damage_taken")?
            .as_array()
            .ok_or("engine data: damage_taken is not a list")?
        {
            let code = code
                .as_i64()
                .ok_or("engine data: a damage_taken code is not an integer")?;
            largest = largest.max(code);
        }
    }
    Ok(largest + 1)
}

/// `encoder_version(game, config)`: `enc<format>:` and the SHA-256 of the JCS of the engine-data hash, the attribute
/// digest, the config (with its options), the layout and the index constants, with the constants of each ported option.
/// An option set this encoder does not lay out is refused by [`Layout::of`].
///
/// # Errors
/// The table is not an engine-data export, or the options are not an option set this encoder lays out
/// ([`Layout::of`]), or `history_facts` is set and `history` (the reviewed history data) is missing or disagrees with
/// the configuration's slot count.
pub fn encoder_version(
    table: &Value,
    config: &Config,
    history: Option<&HistoryData<'_>>,
) -> Result<String, String> {
    Layout::of(config).map_err(|BadConfig(why)| why.to_owned())?;
    let options = &config.options;
    let mut settings = json!({
        "volatile_buckets": config.volatile_buckets,
        "condition_buckets": config.condition_buckets,
        "max_moves": config.max_moves,
        "max_team": config.max_team,
        "max_picks": config.max_picks,
        "stat_scale": config.stat_scale,
        "turn_scale": config.turn_scale,
    });
    let mut chosen = json!({});
    if let Some(named) = &options.candidate_features {
        set(
            &mut chosen,
            "candidate_features",
            json!({
                "feature_set": named.id.name(),
                "feature_set_hash": std::str::from_utf8(&named.hash).map_err(|e| e.to_string())?,
            }),
        );
    }
    if let Some(hash) = &options.opponent_sheet {
        set(
            &mut chosen,
            "opponent_sheet",
            json!({
                "feature_set": encoder::options::SHEET_SET,
                "feature_set_hash": std::str::from_utf8(hash).map_err(|e| e.to_string())?,
            }),
        );
    }
    for (named, on) in [
        ("candidate_matchup", options.candidate_matchup),
        ("candidate_target", options.candidate_target),
        ("recent_history", options.recent_history),
        ("history_facts", options.history_facts),
    ] {
        if on {
            set(&mut chosen, named, json!(true));
        }
    }
    if chosen.as_object().is_some_and(|map| !map.is_empty()) {
        set(&mut settings, "options", chosen);
    }
    let mut constants = json!({
        "genders": [null, "M", "F", "N"],
        "request_kinds": encoder::REQUEST_KINDS,
        "events": areneon_observe_core::encoder::choice::EVENTS,
        "target_codes": encoder::TARGET_CODES,
        "target_offset": encoder::TARGET_OFFSET,
        "max_slot_letters": encoder::MAX_SLOT_LETTERS,
        "bucket": "sha256 first 4 bytes big-endian modulo buckets",
    });
    if options.candidate_matchup {
        // The cell categories are the engine's codes shifted by RESERVED: the count is data, the offsets and the
        // same-type indices are index constants.
        let matchup = json!({
            "types_shown": encoder::MATCHUP_TYPES,
            "reserved": encoder::RESERVED,
            "same_type": [encoder::SAME_TYPE_NOT, encoder::SAME_TYPE_YES],
            "chart_codes": chart_codes(table)?,
        });
        set(&mut constants, "matchup", matchup);
    }
    if options.candidate_target {
        let location = json!({
            "location": "foe in active slot L-1 for L>0; own active slot -L-1 for L<0",
        });
        set(&mut constants, "target", location);
    }
    if options.recent_history {
        let recent = json!({
            "percent_scale": encoder::PERCENT_SCALE,
            "action_order_scale": encoder::ACTION_ORDER_SCALE,
            "streak_scale": encoder::STREAK_SCALE,
            "slot_letters": encoder::MAX_SLOT_LETTERS,
            "units": "taken: own exact hp / stat_scale, opponent points / percent_scale; dealt: own actor points / percent_scale, opponent actor exact hp / stat_scale",
        });
        set(&mut constants, "recent_history", recent);
    }
    if options.history_facts {
        let data = history
            .filter(|data| config.history_slots == Some(data.slot_conditions.len()))
            .ok_or("history_facts needs the history facts data of this pin")?;
        let facts = json!({
            "history_facts_format": history::FORMAT,
            "count_scale": encoder::COUNT_SCALE,
            "stall_counter_max": data.stall_counter.max,
            "slot_conditions": slot_ids(data),
            "slot_letters": history::LETTERS,
            "states": "history_state: none (not in play, or no entry), unknown, known",
            "unknown": "a position or roster entry the channel cannot settle, or a tracker that refused a line, is the unknown category with zero numbers; attackers and last_move_failed unknown alone have their own flag",
            "units": "move actions, remaining turns, volatile age over turn_scale; hits taken and volatile count over count_scale; stall counter over its maximum; faints over max_team",
        });
        set(&mut constants, "history_facts", facts);
    }
    if options.opponent_sheet.is_some() {
        set(&mut constants, "opponent_sheet", sheet_constants());
    }
    if let Some(named) = &options.candidate_features {
        set(&mut constants, "features", feature_constants(named.id));
    }
    let body = json!({
        "encoder_format": ENCODER_FORMAT,
        "engine_data_hash": sha_hex(canonicalize(table).map_err(|e| e.to_string())?.as_bytes()),
        "attribute_digest": attribute_digest(table)?,
        "config": settings,
        "layout": layout(config, history),
        "constants": constants,
    });
    let bytes = canonicalize(&body).map_err(|e| e.to_string())?;
    Ok(format!("enc{ENCODER_FORMAT}:{}", sha_hex(bytes.as_bytes())))
}

// ---- the data ----

/// What `candidate_matchup` reads of the engine data, owned (`GameData.type_chart`, `species_types`, `move_type`,
/// `move_status`): the positions are those of the export's `types` list.
#[derive(Debug, Clone, Default)]
struct ChartData {
    damage_taken: Vec<Vec<i64>>,
    species_types: Vec<Vec<usize>>,
    move_type: Vec<usize>,
    move_status: Vec<bool>,
}

impl ChartData {
    fn load(table: &Value) -> Result<Self, String> {
        let mut positions: Vec<&str> = Vec::new();
        let mut damage_taken = Vec::new();
        for entry in list(table, "types")? {
            positions.push(text(entry, "id")?);
            let row = field(entry, "damage_taken")?
                .as_array()
                .ok_or("engine data: damage_taken is not a list")?
                .iter()
                .map(|code| {
                    code.as_i64().ok_or_else(|| {
                        "engine data: a damage_taken code is not an integer".to_owned()
                    })
                })
                .collect::<Result<Vec<_>, _>>()?;
            damage_taken.push(row);
        }
        let position = |id: &str| {
            positions
                .iter()
                .position(|known| *known == id)
                .ok_or_else(|| format!("engine data: {id:?} is not a type"))
        };
        let mut species_types = Vec::new();
        for entry in list(table, "species")? {
            species_types.push(
                names(entry, "types")?
                    .iter()
                    .map(|id| position(id))
                    .collect::<Result<Vec<_>, _>>()?,
            );
        }
        let mut move_type = Vec::new();
        let mut move_status = Vec::new();
        for entry in list(table, "moves")? {
            move_type.push(position(text(entry, "type")?)?);
            // "Status" is the export's own category name (the schema enum), not a rule value.
            move_status.push(text(entry, "category")? == "Status");
        }
        Ok(ChartData {
            damage_taken,
            species_types,
            move_type,
            move_status,
        })
    }
}

/// The engine data and the reducer data the encoder runs on.
#[derive(Debug, Clone)]
pub struct EncoderData {
    reducer: ReducerData,
    table: Value,
    config: Config,
    base_pp: Vec<i64>,
    buckets: Vec<(String, u32)>,
    chart: ChartData,
}

impl EncoderData {
    /// Load the reducer's data (which pins the engine-data digest), the table, `move_base_pp` and the id buckets.
    ///
    /// # Errors
    /// A file is missing or malformed, a list is not ascending ASCII, or the configuration is out of range.
    pub fn load(root: &Path, config: Config) -> Result<Self, String> {
        let reducer = ReducerData::load(root)?;
        let path = root.join(engine_file()?);
        let table_text =
            std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        let table: Value =
            serde_json::from_str(&table_text).map_err(|e| format!("{}: {e}", path.display()))?;
        let mut ids: BTreeSet<String> = BTreeSet::new();
        for key in INDEXED {
            let found = ascending_ids(&table, key)?;
            if matches!(key, "moves" | "items" | "abilities") {
                ids.extend(found);
            }
        }
        if table.get("conditions").is_some() {
            ids.extend(ascending_ids(&table, "conditions")?);
        }
        ids.extend(PROTOCOL_VOLATILES.iter().map(|s| (*s).to_owned()));
        let buckets = ids
            .into_iter()
            .map(|id| {
                encoder::sha256::first4(&id)
                    .map(|hash| (id, hash))
                    .ok_or_else(|| "engine data: an id is too long to hash".to_owned())
            })
            .collect::<Result<Vec<_>, _>>()?;
        let mut base_pp = Vec::new();
        for entry in list(&table, "moves")? {
            base_pp.push(
                field(entry, "pp")?
                    .as_i64()
                    .ok_or("engine data: a move pp is not an integer")?,
            );
        }
        let chart = ChartData::load(&table)?;
        // `history_facts` lays a column out per pending slot condition of the reviewed history data.
        let slots =
            reducer.with_vocab(|vocab| vocab.history.map(|data| data.slot_conditions.len()))?;
        let config = slots.map_or(config, |count| config.with_history_slots(count));
        Ok(EncoderData {
            reducer,
            table,
            config,
            base_pp,
            buckets,
            chart,
        })
    }

    /// The engine-data table.
    #[must_use]
    pub const fn table(&self) -> &Value {
        &self.table
    }

    /// The configuration, with the slot condition count of the history data.
    #[must_use]
    pub const fn config(&self) -> &Config {
        &self.config
    }

    /// `config` with the slot condition count of this data's history facts, as [`EncoderData::load`] makes it.
    #[must_use]
    pub fn complete(&self, config: Config) -> Config {
        self.config
            .history_slots
            .map_or(config, |count| config.with_history_slots(count))
    }

    /// The `encoder_version` of this table and configuration.
    ///
    /// # Errors
    /// The table is not an engine-data export, or the options are not an option set this encoder lays out.
    pub fn version(&self) -> Result<String, String> {
        self.version_of(&self.config)
    }

    /// The `encoder_version` of this table and another configuration (completed as [`EncoderData::complete`] does).
    ///
    /// # Errors
    /// The table is not an engine-data export, or the options are not an option set this encoder lays out.
    pub fn version_of(&self, config: &Config) -> Result<String, String> {
        let config = self.complete(*config);
        self.reducer
            .with_vocab(|vocab| encoder_version(&self.table, &config, vocab.history))?
    }

    /// Run `f` with an encoder over the borrowed vocabularies.
    ///
    /// # Errors
    /// The history data is malformed or the encoder cannot be built.
    pub fn run<R>(&self, f: impl FnOnce(&Encoder<'_>) -> R) -> Result<R, String> {
        let buckets: Vec<(&str, u32)> = self
            .buckets
            .iter()
            .map(|(id, hash)| (id.as_str(), *hash))
            .collect();
        let rows: Vec<&[i64]> = self.chart.damage_taken.iter().map(Vec::as_slice).collect();
        let species: Vec<&[usize]> = self.chart.species_types.iter().map(Vec::as_slice).collect();
        let chart = Chart {
            damage_taken: &rows,
            species_types: &species,
            move_type: &self.chart.move_type,
            move_status: &self.chart.move_status,
        };
        self.reducer.with_vocab(|vocab: &Vocab<'_>| {
            Encoder::new(vocab, self.config, &self.base_pp, &buckets, Some(&chart))
                .map(|encoder| f(&encoder))
                .map_err(|BadConfig(why)| why.to_owned())
        })?
    }
}

// ---- the session ----

/// One query: the player's own channel up to a request, the own team and the candidates.
#[derive(Clone, Copy, Debug)]
pub struct Query<'q> {
    pub player: &'q str,
    pub team: &'q [Value],
    pub kind: &'q str,
    pub log: &'q [String],
    pub candidates: &'q [(String, bool)],
    /// A non-null `candidate_features` is on the query.
    pub features_sent: bool,
    /// The query's `candidate_features` object, read only by an encoder with the option.
    pub features: Option<&'q Value>,
    /// A non-null `opponent_sheet` is on the query.
    pub sheet_sent: bool,
    /// The query's `opponent_sheet` object, read only by an encoder with the option.
    pub sheet: Option<&'q Value>,
}

/// A query that owns its data.
#[derive(Clone, Debug)]
pub struct OwnedQuery {
    pub player: String,
    pub team: Vec<Value>,
    pub kind: String,
    pub log: Vec<String>,
    pub candidates: Vec<(String, bool)>,
    pub features_sent: bool,
    /// The query's `candidate_features` object (`Some` exactly when `features_sent`).
    pub features: Option<Value>,
    pub sheet_sent: bool,
    /// The query's `opponent_sheet` object (`Some` exactly when `sheet_sent`).
    pub sheet: Option<Value>,
}

impl OwnedQuery {
    /// The borrowed form.
    #[must_use]
    pub fn query(&self) -> Query<'_> {
        Query {
            player: &self.player,
            team: &self.team,
            kind: &self.kind,
            log: &self.log,
            candidates: &self.candidates,
            features_sent: self.features_sent,
            features: self.features.as_ref(),
            sheet_sent: self.sheet_sent,
            sheet: self.sheet.as_ref(),
        }
    }
}

struct Buffers {
    mon_cat: Vec<i64>,
    mon_num: Vec<f32>,
    field_cat: Vec<i64>,
    field_num: Vec<f32>,
    cand_cat: Vec<i64>,
    cand_tok: Vec<i64>,
    team_tok: Vec<i64>,
    pending: Vec<f32>,
    cand_num: Vec<f32>,
    thr_idx: Vec<i64>,
    thr_cat: Vec<i64>,
    thr_num: Vec<f32>,
    foe_idx: Vec<i64>,
    foe_cat: Vec<i64>,
    foe_num: Vec<f32>,
}

impl Buffers {
    fn new(layout: &Layout, config: &Config) -> Self {
        Buffers {
            mon_cat: vec![0; MAX_ROWS * layout.mon_cat],
            mon_num: vec![0.0; MAX_ROWS * layout.mon_num],
            field_cat: vec![0; layout.field_cat],
            field_num: vec![0.0; layout.field_num],
            cand_cat: vec![0; MAX_CANDIDATES * SLOTS * layout.cand_cat],
            cand_tok: vec![0; MAX_CANDIDATES * SLOTS * layout.cand_tok],
            team_tok: vec![0; MAX_CANDIDATES * config.max_picks],
            pending: vec![0.0; MAX_CANDIDATES],
            cand_num: vec![0.0; MAX_CANDIDATES * SLOTS * layout.cand_num],
            thr_idx: vec![0; MAX_THREATS * 3],
            thr_cat: vec![0; MAX_THREATS * layout.thr_cat],
            thr_num: vec![0.0; MAX_THREATS * layout.thr_num],
            foe_idx: vec![0; MAX_FOE_PRIORITIES],
            foe_cat: vec![0; MAX_FOE_PRIORITIES * layout.foe_cat],
            foe_num: vec![0.0; MAX_FOE_PRIORITIES * layout.foe_num],
        }
    }
}

/// How a [`Session`] reads its queries and what its records hold.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Mode {
    /// Every query is read as `encode(query, value_only=True)`.
    pub value_only: bool,
    /// The `value` of a record also holds `query_sha256`, the whole-query digest ([`query_digest`]).
    pub query_digest: bool,
}

/// The reference's `EncoderSession` over the native reducer and encoder.
pub struct Session<'a> {
    encoder: &'a Encoder<'a>,
    reducer: Option<Box<Reducer<'a>>>,
    player: String,
    team: Vec<Value>,
    fed: Vec<String>,
    last: Option<String>,
    buffers: Buffers,
    mode: Mode,
}

fn record(position: usize, key: &str, value: Value) -> Record {
    let mut map = Map::new();
    map.insert("index".to_owned(), json!(position));
    map.insert(key.to_owned(), value);
    Record {
        index: position,
        jcs: canonicalize(&Value::Object(map)).unwrap_or_default(),
    }
}

fn refusal(class: &str, message: &str, line: Option<usize>) -> Value {
    json!({"class": class, "message": message, "line": line})
}

/// The refusal object of a reducer record.
fn refusal_of(rec: &Record) -> Value {
    serde_json::from_str::<Value>(&rec.jcs)
        .ok()
        .and_then(|v| v.get("refusal").cloned())
        .unwrap_or_else(|| refusal("Unsupported", encoder::CRASH, None))
}

fn failure(fail: &Fail) -> Value {
    match fail {
        Fail::Refuse(class, message) => refusal(class.name(), message.as_str(), None),
        Fail::Cap(field) => refusal(
            "CapacityOverflow",
            &format!("encoder: capacity {} exceeded", field.name()),
            None,
        ),
        Fail::Crash => refusal("Unsupported", encoder::CRASH, None),
    }
}

fn crash() -> Value {
    refusal("Unsupported", encoder::CRASH, None)
}

/// The ids of a request body the encoder reads: each `side.pokemon` ident, and per `active` entry its move ids and
/// the target type of each move.
type Parts<'v> = (Vec<&'v str>, Vec<Vec<&'v str>>, Vec<Vec<Option<&'v str>>>);

fn request_parts(body: &Value) -> Option<Parts<'_>> {
    let idents = body
        .get("side")?
        .get("pokemon")
        .and_then(Value::as_array)
        .map_or(Some(Vec::new()), |list| {
            list.iter()
                .map(|p| p.get("ident").and_then(Value::as_str))
                .collect::<Option<Vec<_>>>()
        })?;
    let moves = match body.get("active") {
        None => Vec::new(),
        Some(active) => active
            .as_array()?
            .iter()
            .map(|entry| {
                entry
                    .get("moves")?
                    .as_array()?
                    .iter()
                    .map(|m| m.get("id").and_then(Value::as_str))
                    .collect::<Option<Vec<_>>>()
            })
            .collect::<Option<Vec<_>>>()?,
    };
    let targets = match body.get("active") {
        None => Vec::new(),
        Some(active) => active
            .as_array()?
            .iter()
            .map(|entry| {
                Some(
                    entry
                        .get("moves")?
                        .as_array()?
                        .iter()
                        .map(|m| m.get("target").and_then(Value::as_str))
                        .collect::<Vec<_>>(),
                )
            })
            .collect::<Option<Vec<_>>>()?,
    };
    Some((idents, moves, targets))
}

fn i64_digest(data: &[i64], shape: &[usize]) -> Value {
    let mut hash = Sha256::new();
    for value in data {
        hash.update(value.to_le_bytes());
    }
    json!({"dtype": "torch.int64", "shape": shape, "sha256": hex(&hash.finalize())})
}

fn f32_digest(data: &[f32], shape: &[usize]) -> Value {
    let mut hash = Sha256::new();
    for value in data {
        hash.update(value.to_le_bytes());
    }
    json!({"dtype": "torch.float32", "shape": shape, "sha256": hex(&hash.finalize())})
}

impl<'a> Session<'a> {
    /// A session over `encoder`, reading queries as `encode` does and writing the per-tensor digests only.
    #[must_use]
    pub fn new(encoder: &'a Encoder<'a>) -> Self {
        Self::with_mode(encoder, Mode::default())
    }

    /// A session over `encoder` in `mode`.
    #[must_use]
    pub fn with_mode(encoder: &'a Encoder<'a>, mode: Mode) -> Self {
        Session {
            encoder,
            reducer: None,
            player: String::new(),
            team: Vec::new(),
            fed: Vec::new(),
            last: None,
            buffers: Buffers::new(encoder.layout(), encoder.config()),
            mode,
        }
    }

    /// The record of one query: the encoded tensors' digests, or the refusal (which empties the session).
    pub fn encode(&mut self, position: usize, query: &Query<'_>) -> Record {
        match self.try_encode(query) {
            Ok(value) => record(position, "value", value),
            Err(why) => {
                self.reducer = None;
                self.fed.clear();
                self.last = None;
                record(position, "refusal", why)
            }
        }
    }

    fn try_encode(&mut self, q: &Query<'_>) -> Result<Value, Value> {
        let extends = self.player == q.player
            && self.team == q.team
            && q.log
                .get(..self.fed.len())
                .is_some_and(|head| head == self.fed.as_slice());
        let kept = self.reducer.take().filter(|_| extends);
        let (mut reducer, from) = if let Some(reducer) = kept {
            (reducer, self.fed.len())
        } else {
            self.fed.clear();
            self.last = None;
            let fresh = make_reducer(q.player, q.team, self.encoder.vocab())
                .map_err(|rec| refusal_of(&rec))?;
            q.player.clone_into(&mut self.player);
            self.team = q.team.to_vec();
            (fresh, 0)
        };
        for (at, raw) in q.log.iter().enumerate().skip(from) {
            feed_line(&mut reducer, q.player, at, raw).map_err(|rec| refusal_of(&rec))?;
            self.fed.push(raw.clone());
            if raw.starts_with(REQUEST) {
                self.last = Some(raw.clone());
            }
        }
        let value = self.encode_state(&reducer, q)?;
        self.reducer = Some(reducer);
        Ok(value)
    }

    fn encode_state(&mut self, reducer: &Reducer<'a>, q: &Query<'_>) -> Result<Value, Value> {
        let body: Option<Value> = match self
            .last
            .as_deref()
            .and_then(|raw| raw.strip_prefix(REQUEST))
        {
            Some(text) => Some(serde_json::from_str(text).map_err(|_| crash())?),
            None => None,
        };
        let parts = match &body {
            Some(value) => Some(request_parts(value).ok_or_else(crash)?),
            None => None,
        };
        let move_slices: Vec<&[&str]> = parts
            .as_ref()
            .map(|(_, moves, _)| moves.iter().map(Vec::as_slice).collect())
            .unwrap_or_default();
        let target_slices: Vec<&[Option<&str>]> = parts
            .as_ref()
            .map(|(_, _, targets)| targets.iter().map(Vec::as_slice).collect())
            .unwrap_or_default();
        let request = parts.as_ref().map(|(idents, _, _)| Request {
            idents,
            moves: &move_slices,
            targets: &target_slices,
        });
        // An encoder with the option reads the rows in the closed shape of the contract; any other shape is the crash
        // refusal (the reference's subset states the same, before the capacities).
        let parsed = match q.features {
            Some(value) if self.encoder.config().options.candidate_features.is_some() => {
                Some(feature_rows::parse(value).map_err(|_| crash())?)
            }
            _ => None,
        };
        let features = parsed.as_ref().map(feature_rows::Parsed::features);
        // Likewise the block under `opponent_sheet`: any other shape is the crash refusal, after the rows' and before the
        // capacities.
        let block = match q.sheet {
            Some(value) if self.encoder.config().options.opponent_sheet.is_some() => {
                Some(sheet_block::parse(value).map_err(|_| crash())?)
            }
            _ => None,
        };
        let block_slots = block
            .as_ref()
            .map(sheet_block::Parsed::slots)
            .unwrap_or_default();
        let sheet = block.as_ref().map(|found| found.sheet(&block_slots));
        let candidates: Vec<Candidate<'_>> = q
            .candidates
            .iter()
            .map(|(choice, pending)| Candidate {
                choice,
                pending: *pending,
            })
            .collect();
        let (state, sides) = reducer.view();
        let input = Input {
            state,
            sides,
            request: request.as_ref(),
            kind: q.kind,
            candidates: &candidates,
            features_sent: q.features_sent,
            features: features.as_ref(),
            sheet_sent: q.sheet_sent,
            sheet: sheet.as_ref(),
            value_only: self.mode.value_only,
            history: reducer.history(),
        };
        let buffers = &mut self.buffers;
        let mut out = Out {
            mon_cat: buffers.mon_cat.as_mut_slice(),
            mon_num: buffers.mon_num.as_mut_slice(),
            field_cat: buffers.field_cat.as_mut_slice(),
            field_num: buffers.field_num.as_mut_slice(),
            cand_cat: buffers.cand_cat.as_mut_slice(),
            cand_tok: buffers.cand_tok.as_mut_slice(),
            team_tok: buffers.team_tok.as_mut_slice(),
            pending: buffers.pending.as_mut_slice(),
            cand_num: buffers.cand_num.as_mut_slice(),
            thr_idx: buffers.thr_idx.as_mut_slice(),
            thr_cat: buffers.thr_cat.as_mut_slice(),
            thr_num: buffers.thr_num.as_mut_slice(),
            foe_idx: buffers.foe_idx.as_mut_slice(),
            foe_cat: buffers.foe_cat.as_mut_slice(),
            foe_num: buffers.foe_num.as_mut_slice(),
        };
        let shape = self
            .encoder
            .encode(&input, &mut out)
            .map_err(|fail| failure(&fail))?;
        let config = self.encoder.config();
        let layout = self.encoder.layout();
        let (rows, n, picks) = (shape.rows, shape.candidates, config.max_picks);
        let (cat_w, num_w, field_w) = (layout.mon_cat, layout.mon_num, layout.field_num);
        let (cand_cat, cand_tok) = (layout.cand_cat, layout.cand_tok);
        let cand_cat_data = buffers.cand_cat.get(..n * SLOTS * cand_cat).unwrap_or(&[]);
        let cand_tok_data = buffers.cand_tok.get(..n * SLOTS * cand_tok).unwrap_or(&[]);
        let field_num_data = buffers.field_num.get(..field_w).unwrap_or(&[]);
        let mon_cat_data = buffers.mon_cat.get(..rows * cat_w).unwrap_or(&[]);
        let mon_num_data = buffers.mon_num.get(..rows * num_w).unwrap_or(&[]);
        let pending_data = buffers.pending.get(..n).unwrap_or(&[]);
        let team_tok_data = buffers.team_tok.get(..n * picks).unwrap_or(&[]);
        let field_cat_data = buffers.field_cat.as_slice();
        let mut found: Vec<(&str, Vec<usize>, Data<'_>)> = vec![
            (
                "cand_cat",
                vec![n, SLOTS, cand_cat],
                Data::I64(cand_cat_data),
            ),
            (
                "cand_tok",
                vec![n, SLOTS, cand_tok],
                Data::I64(cand_tok_data),
            ),
            (
                "field_cat",
                vec![layout.field_cat],
                Data::I64(field_cat_data),
            ),
            ("field_num", vec![field_w], Data::F32(field_num_data)),
            ("mon_cat", vec![rows, cat_w], Data::I64(mon_cat_data)),
            ("mon_num", vec![rows, num_w], Data::F32(mon_num_data)),
            ("pending", vec![n], Data::F32(pending_data)),
            ("team_tok", vec![n, picks], Data::I64(team_tok_data)),
        ];
        if let Some(named) = &config.options.candidate_features {
            // The tensors only a feature set has: the slots' numbers and, for the sets with the four arrays, the
            // threat and foe priority rows.
            let (threats, foes) = (shape.threats, shape.foes);
            let cand_num = layout.cand_num;
            found.push((
                "cand_num",
                vec![n, SLOTS, cand_num],
                Data::F32(buffers.cand_num.get(..n * SLOTS * cand_num).unwrap_or(&[])),
            ));
            if named.id.reads_arrays() {
                found.extend([
                    (
                        "thr_idx",
                        vec![threats, 3],
                        Data::I64(buffers.thr_idx.get(..threats * 3).unwrap_or(&[])),
                    ),
                    (
                        "thr_cat",
                        vec![threats, layout.thr_cat],
                        Data::I64(
                            buffers
                                .thr_cat
                                .get(..threats * layout.thr_cat)
                                .unwrap_or(&[]),
                        ),
                    ),
                    (
                        "thr_num",
                        vec![threats, layout.thr_num],
                        Data::F32(
                            buffers
                                .thr_num
                                .get(..threats * layout.thr_num)
                                .unwrap_or(&[]),
                        ),
                    ),
                    (
                        "foe_idx",
                        vec![foes, 1],
                        Data::I64(buffers.foe_idx.get(..foes).unwrap_or(&[])),
                    ),
                    (
                        "foe_cat",
                        vec![foes, layout.foe_cat],
                        Data::I64(buffers.foe_cat.get(..foes * layout.foe_cat).unwrap_or(&[])),
                    ),
                    (
                        "foe_num",
                        vec![foes, layout.foe_num],
                        Data::F32(buffers.foe_num.get(..foes * layout.foe_num).unwrap_or(&[])),
                    ),
                ]);
            }
        }
        let mut tensors = Map::new();
        for (name, dims, data) in &found {
            let digest = match data {
                Data::I64(values) => i64_digest(values, dims),
                Data::F32(values) => f32_digest(values, dims),
            };
            tensors.insert((*name).to_owned(), digest);
        }
        let mut value = json!({"kind": q.kind, "n_own": shape.n_own, "tensors": tensors});
        if self.mode.query_digest {
            let list: Vec<Tensor<'_>> = found
                .iter()
                .map(|(name, dims, data)| Tensor {
                    name,
                    shape: dims,
                    data: *data,
                })
                .collect();
            let digest = query_digest::query_digest(&list)
                .map_err(|error| refusal("EncodingError", &error.to_string(), None))?;
            if let Some(map) = value.as_object_mut() {
                map.insert("query_sha256".to_owned(), json!(digest));
            }
        }
        Ok(value)
    }
}

// ---- the jobs ----

/// Python truthiness of a parsed JSON value.
fn truthy(value: Option<&Value>) -> bool {
    match value {
        None | Some(Value::Null) => false,
        Some(Value::Bool(b)) => *b,
        Some(Value::Number(n)) => n.as_f64().is_some_and(|x| x != 0.0),
        Some(Value::String(s)) => !s.is_empty(),
        Some(Value::Array(a)) => !a.is_empty(),
        Some(Value::Object(o)) => !o.is_empty(),
    }
}

/// The observation kind a channel's `|request|` line is encoded as, `None` for a wait request.
#[must_use]
pub fn decision_kind(raw: &str) -> Option<&'static str> {
    let body = raw.strip_prefix(REQUEST)?;
    let Ok(Value::Object(map)) = serde_json::from_str::<Value>(body) else {
        return Some("battle");
    };
    if truthy(map.get("wait")) {
        None
    } else if truthy(map.get("teamPreview")) {
        Some("preview")
    } else {
        Some("battle")
    }
}

/// Every decision request of one channel, each as the query its prefix makes (no candidates); a refusal ends it.
#[must_use]
pub fn channel_records(
    encoder: &Encoder<'_>,
    player: &str,
    team: &[Value],
    lines: &[String],
    mode: Mode,
) -> Vec<Record> {
    let mut session = Session::with_mode(encoder, mode);
    let mut out = Vec::new();
    // Under a feature set a channel query carries the empty rows (it has no candidates to need any).
    let empty = encoder
        .config()
        .options
        .candidate_features
        .map(|set| empty_features(&set));
    for (index, raw) in lines.iter().enumerate() {
        let Some(kind) = decision_kind(raw) else {
            continue;
        };
        let log = lines.get(..=index).unwrap_or(&[]);
        let query = Query {
            player,
            team,
            kind,
            log,
            candidates: &[],
            features_sent: empty.is_some(),
            features: empty.as_ref(),
            sheet_sent: false,
            sheet: None,
        };
        let rec = session.encode(index, &query);
        let refused = rec.jcs.contains("\"refusal\"");
        out.push(rec);
        if refused {
            break;
        }
    }
    out
}

/// The queries of one job read by one session, each its own record.
#[must_use]
pub fn query_records(encoder: &Encoder<'_>, queries: &[OwnedQuery], mode: Mode) -> Vec<Record> {
    let mut session = Session::with_mode(encoder, mode);
    queries
        .iter()
        .enumerate()
        .map(|(position, query)| session.encode(position, &query.query()))
        .collect()
}

fn lines_of(value: &Value) -> Result<Vec<String>, String> {
    value
        .as_array()
        .ok_or("a log is not a list")?
        .iter()
        .map(|l| {
            l.as_str()
                .map(str::to_owned)
                .ok_or_else(|| "a line is not a string".to_owned())
        })
        .collect()
}

fn team_of(value: &Value) -> Result<Vec<Value>, String> {
    value
        .as_array()
        .cloned()
        .ok_or_else(|| "a team is not a list".to_owned())
}

fn pair_candidates(value: &Value) -> Result<Vec<(String, bool)>, String> {
    value
        .as_array()
        .ok_or("candidates are not a list")?
        .iter()
        .map(|c| {
            let choice = c
                .get(0)
                .and_then(Value::as_str)
                .ok_or("a candidate has no choice")?;
            let pending = c
                .get(1)
                .and_then(Value::as_bool)
                .ok_or("a candidate has no pending flag")?;
            Ok((choice.to_owned(), pending))
        })
        .collect()
}

/// Each decision of the pairs file (`a2-pairs.json`) as the A1 (`a1`) or A2 (`a2`) form of its query.
///
/// # Errors
/// The file is not a pairs file.
pub fn pair_queries(doc: &Value, side: &str) -> Result<Vec<OwnedQuery>, String> {
    let decisions = doc
        .get("decisions")
        .and_then(Value::as_array)
        .ok_or("no decisions")?;
    let mut out = Vec::new();
    for decision in decisions {
        let shown = decision.get(side).ok_or("a decision has no such form")?;
        let stream = usize::try_from(
            shown
                .get("stream")
                .and_then(Value::as_u64)
                .ok_or("no stream")?,
        )
        .map_err(|_| "a stream index is too large")?;
        let length = usize::try_from(
            shown
                .get("length")
                .and_then(Value::as_u64)
                .ok_or("no length")?,
        )
        .map_err(|_| "a length is too large")?;
        let lines = lines_of(
            doc.get("streams")
                .and_then(|s| s.get(side))
                .and_then(|s| s.get(stream))
                .ok_or("a stream is missing")?,
        )?;
        let team_at = usize::try_from(
            decision
                .get("team")
                .and_then(Value::as_u64)
                .ok_or("no team")?,
        )
        .map_err(|_| "a team index is too large")?;
        out.push(OwnedQuery {
            player: decision
                .get("seat")
                .and_then(Value::as_str)
                .ok_or("no seat")?
                .to_owned(),
            team: team_of(
                doc.get("teams")
                    .and_then(|t| t.get(team_at))
                    .ok_or("a team is missing")?,
            )?,
            kind: decision
                .get("kind")
                .and_then(Value::as_str)
                .ok_or("no kind")?
                .to_owned(),
            log: lines.into_iter().take(length).collect(),
            candidates: pair_candidates(decision.get("candidates").ok_or("no candidates")?)?,
            features_sent: false,
            features: None,
            sheet_sent: false,
            sheet: None,
        });
    }
    Ok(out)
}

/// The single query of a golden choice case: the player's channel and every candidate of the case.
///
/// # Errors
/// The case or its channel is malformed.
pub fn choice_query(case: &Value, lines: &Value) -> Result<OwnedQuery, String> {
    let player = case
        .get("player")
        .and_then(Value::as_str)
        .ok_or("no player")?;
    let phase = case
        .get("phase")
        .and_then(Value::as_str)
        .ok_or("no phase")?;
    let candidates = case
        .get("candidates")
        .and_then(Value::as_array)
        .ok_or("no candidates")?
        .iter()
        .map(|c| {
            let choice = c
                .get("choice")
                .and_then(Value::as_str)
                .ok_or("a candidate has no choice")?;
            let pending = c
                .get("pending")
                .and_then(Value::as_bool)
                .ok_or("a candidate has no pending flag")?;
            Ok((choice.to_owned(), pending))
        })
        .collect::<Result<Vec<_>, String>>()?;
    Ok(OwnedQuery {
        player: player.to_owned(),
        team: team_of(
            case.get("teams")
                .and_then(|t| t.get(player))
                .ok_or("no team")?,
        )?,
        kind: if phase == "preview" {
            "preview"
        } else {
            "battle"
        }
        .to_owned(),
        log: lines_of(lines)?,
        candidates,
        features_sent: false,
        features: None,
        sheet_sent: false,
        sheet: None,
    })
}

/// A key the query carries with a value other than null (`query.get(key) is not None`).
fn sent(query: &Value, key: &str) -> bool {
    query.get(key).is_some_and(|v| !v.is_null())
}

/// The queries of a hand-written case file.
///
/// # Errors
/// The file is not a case file.
pub fn case_queries(doc: &Value) -> Result<Vec<OwnedQuery>, String> {
    let teams = doc.get("teams").ok_or("no teams")?;
    doc.get("queries")
        .and_then(Value::as_array)
        .ok_or("no queries")?
        .iter()
        .map(|q| {
            let team_name = q.get("team").and_then(Value::as_str).ok_or("no team")?;
            Ok(OwnedQuery {
                player: q
                    .get("player")
                    .and_then(Value::as_str)
                    .ok_or("no player")?
                    .to_owned(),
                team: team_of(teams.get(team_name).ok_or("a team is missing")?)?,
                kind: q
                    .get("kind")
                    .and_then(Value::as_str)
                    .ok_or("no kind")?
                    .to_owned(),
                log: lines_of(q.get("log").ok_or("no log")?)?,
                candidates: pair_candidates(q.get("candidates").ok_or("no candidates")?)?,
                features_sent: sent(q, "candidate_features"),
                features: q
                    .get("candidate_features")
                    .filter(|v| !v.is_null())
                    .cloned(),
                sheet_sent: sent(q, "opponent_sheet"),
                sheet: q.get("opponent_sheet").filter(|v| !v.is_null()).cloned(),
            })
        })
        .collect()
}

/// The records of one channel of a battle file (a corpus job).
///
/// # Errors
/// The file is unreadable or has no such channel or team.
pub fn file_records(
    data: &EncoderData,
    path: &Path,
    seat: &str,
    mode: Mode,
) -> Result<Vec<Record>, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let value: Value =
        serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
    let lines = lines_of(
        value
            .get("channels")
            .and_then(|c| c.get(seat))
            .and_then(|c| c.get("lines"))
            .ok_or_else(|| format!("{}: no channel for seat {seat}", path.display()))?,
    )?;
    let team = team_of(
        value
            .get("teams")
            .and_then(|t| t.get(seat))
            .ok_or_else(|| format!("{}: no team for seat {seat}", path.display()))?,
    )?;
    let player = value
        .get("as_player")
        .and_then(|m| m.get(seat))
        .and_then(Value::as_str)
        .unwrap_or(seat);
    data.run(|encoder| channel_records(encoder, player, &team, &lines, mode))
}

/// The records of a job of queries (a pairs form, a choice case, a hand-written case file).
///
/// # Errors
/// The data cannot be loaded into an encoder.
pub fn queries_records(
    data: &EncoderData,
    queries: &[OwnedQuery],
    mode: Mode,
) -> Result<Vec<Record>, String> {
    data.run(|encoder| query_records(encoder, queries, mode))
}
