//! The `opponent_sheet` columns (`ml/areneon_ml/model/sheet.py` and `Encoder._sheet_columns` of `encoder.py`): the block a
//! query carries under the option, one slot per previewed opponent, becomes columns of that opponent's token. An own
//! token and a roster entry with no slot (an added Illusion entry) read nothing of the sheet: their categories are
//! `NONE` and their numbers `0`.
//!
//! The block is a value its builder made from the player's own channel (the engine-sent sheet in the open regime, the
//! belief's marginals in the closed one); this module only turns it into the columns the reference writes, with the
//! reference's refusals in its order, and guesses nothing: an id the engine data lacks is refused, a field with more
//! entries than its `k` is refused. No game rule is written here, and the ids are looked up in the engine data's
//! vocabularies.
//!
//! Every number is the reference's binary64 division of an integer share in parts per million by `10^6`, rounded once
//! into a `float32` by the write. A nature has no vocabulary in the engine data: it is the SHA-256 bucket of its id,
//! as the reference's `nature_category`.

use super::options::Hash;
use super::{Class, Encoder, Fail, Input, NONE, RESERVED, Res, flt, index_of, refuse, single};
use crate::capacity::ROSTER;

/// Parts per million in one.
pub const PPM: i64 = 1_000_000;
/// The entries kept of an item field (`K_ITEM`).
pub const K_ITEM: usize = 4;
/// The entries kept of an ability field.
pub const K_ABILITY: usize = 3;
/// The entries kept of a nature field.
pub const K_NATURE: usize = 3;
/// The entries kept of a move field.
pub const K_MOVES: usize = 8;
/// The buckets of a nature's SHA-256.
pub const NATURE_BUCKETS: usize = 4096;
/// The source of a field, in the reference's order (`SOURCES`).
pub const SOURCES: [&str; 4] = ["sheet", "revealed", "predicted", "unknown"];
/// The refusal codes of a block, in the reference's order (`REFUSALS`).
pub const REFUSALS: [&str; 10] = [
    "reader_flagged",
    "team_size",
    "species_not_in_prior",
    "forme_not_in_prior",
    "brought_exceeds_picked",
    "disguise_assignments_exceeded",
    "evidence_has_no_support",
    "legality_redraws_exhausted",
    "empty_distribution",
    "disguise_unsettled",
];
/// The fields of a slot (`FIELDS`).
pub const FIELDS: [&str; 5] = ["brought", "item", "ability", "nature", "moves"];
/// The categories a Pokémon token gets: the refusal, the five sources, then the entry ids of item, ability, nature and
/// moves.
pub const SHEET_CAT: usize = 24;
/// The numbers a Pokémon token gets: the brought share and each entry field's top share, then the entries' shares and
/// the `other` shares.
pub const SHEET_NUM: usize = 26;

const _: () = assert!(SHEET_CAT == 1 + 5 + K_ITEM + K_ABILITY + K_NATURE + K_MOVES);
const _: () = assert!(SHEET_NUM == 5 + (K_ITEM + 1) + (K_ABILITY + 1) + (K_NATURE + 1) + K_MOVES);

/// One entry of a field: an id (`None` for an item entry that holds no item) and its share in parts per million.
#[derive(Clone, Copy, Debug)]
pub struct SheetEntry<'a> {
    pub id: Option<&'a str>,
    pub ppm: i64,
}

/// One field of a slot: its source (an index into [`SOURCES`]), its entries and, for the fields that have one, the
/// `other` share (a move field has none: its entries' shares are inclusion shares).
#[derive(Clone, Copy, Debug)]
pub struct SheetField<'a> {
    pub source: usize,
    pub entries: &'a [SheetEntry<'a>],
    pub other_ppm: i64,
}

/// One opponent preview slot.
#[derive(Clone, Copy, Debug)]
pub struct SheetSlot<'a> {
    /// The preview species id, whose engine-data base species must be the roster entry's.
    pub species: &'a str,
    pub brought_ppm: i64,
    /// An index into [`SOURCES`].
    pub brought_source: usize,
    pub item: SheetField<'a>,
    pub ability: SheetField<'a>,
    pub nature: SheetField<'a>,
    pub moves: SheetField<'a>,
}

/// The `opponent_sheet` block of a query.
#[derive(Clone, Copy, Debug)]
pub struct Sheet<'a> {
    /// The block's identity (`source.hash`); it must be the option's.
    pub hash: &'a str,
    /// The refusal code of a refused block, an index into [`REFUSALS`].
    pub refusal: Option<usize>,
    /// One slot per previewed opponent, in preview order.
    pub slots: &'a [SheetSlot<'a>],
}

/// The columns of one token.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Columns {
    pub cat: [i64; SHEET_CAT],
    pub num: [f32; SHEET_NUM],
}

impl Columns {
    /// The columns of a token with nothing of the sheet (`none_columns`).
    pub const NOTHING: Columns = Columns {
        cat: [NONE; SHEET_CAT],
        num: [0.0; SHEET_NUM],
    };
}

/// The columns of each roster entry of the opponent side, by roster position.
pub(super) struct SheetColumns {
    rows: [Columns; ROSTER],
}

impl SheetColumns {
    /// The columns of the opponent's roster entry `position`.
    pub(super) fn of(&self, position: usize) -> Columns {
        self.rows.get(position).copied().unwrap_or(Columns::NOTHING)
    }
}

/// `RESERVED + index`, for an index the closed list of `limit` words holds.
fn code(index: usize, limit: usize) -> Res<i64> {
    if index >= limit {
        return Err(Fail::Crash);
    }
    i64::try_from(index)
        .ok()
        .and_then(|at| at.checked_add(RESERVED))
        .ok_or(Fail::Crash)
}

fn share(ppm: i64) -> f32 {
    single(flt(ppm) / flt(PPM))
}

/// A field's writer: the ids and weights of its entries, padded to its `k`.
struct Writer<'c> {
    cat: &'c mut [i64],
    num: &'c mut [f32],
}

impl Encoder<'_> {
    /// `Encoder._sheet_columns`: the columns of every opponent token, or `None` without the option. The block must be
    /// the option's, have one slot per previewed opponent, each of the species of its entry; the first slot that
    /// cannot be read is the refusal.
    pub(super) fn sheet_columns(&self, input: &Input<'_>) -> Res<Option<SheetColumns>> {
        let Some(wanted) = self.config.options.opponent_sheet else {
            if input.sheet_sent {
                return refuse(
                    Class::Encoding,
                    format_args!("the query carries opponent_sheet this encoder does not read"),
                );
            }
            return Ok(None);
        };
        let Some(sent) = input.sheet else {
            return refuse(
                Class::Encoding,
                format_args!("the query has no opponent_sheet, which this encoder needs"),
            );
        };
        if !same_hash(sent.hash, &wanted) {
            return refuse(
                Class::Encoding,
                format_args!("the query's opponent_sheet is of another feature set"),
            );
        }
        let opponent = input.sides.get(1).ok_or(Fail::Crash)?;
        let previewed = opponent.roster.as_slice().iter().filter(|m| !m.phantom);
        if sent.slots.len() != previewed.clone().count() {
            return refuse(
                Class::Encoding,
                format_args!("the opponent_sheet has not one slot per previewed opponent"),
            );
        }
        let mut found = SheetColumns {
            rows: [Columns::NOTHING; ROSTER],
        };
        let mut slots = sent.slots.iter();
        for (position, mon) in opponent
            .roster
            .as_slice()
            .iter()
            .enumerate()
            .filter(|(_, m)| !m.phantom)
        {
            let slot = slots.next().ok_or(Fail::Crash)?;
            let base = self
                .vocab
                .species
                .binary_search_by(|(key, _)| (*key).cmp(slot.species))
                .ok()
                .and_then(|at| self.vocab.species.get(at))
                .map(|(_, base)| *base);
            if base != Some(mon.base_species.as_str()) {
                return refuse(
                    Class::Encoding,
                    format_args!("an opponent_sheet slot is of another species than its entry"),
                );
            }
            let columns = self.slot_columns(sent, slot)?;
            *found.rows.get_mut(position).ok_or(Fail::Crash)? = columns;
        }
        Ok(Some(found))
    }

    /// `sheet.slot_columns`: the columns of one opponent token from its slot.
    pub(super) fn slot_columns(&self, block: &Sheet<'_>, slot: &SheetSlot<'_>) -> Res<Columns> {
        let mut columns = Columns::NOTHING;
        let (cat_head, cat_ids) = columns
            .cat
            .split_at_mut_checked(1 + FIELDS.len())
            .ok_or(Fail::Crash)?;
        let (num_head, num_weights) = columns.num.split_at_mut_checked(1 + 4).ok_or(Fail::Crash)?;
        let refusal = match block.refusal {
            None => NONE,
            Some(found) => code(found, REFUSALS.len())?,
        };
        let sources = [
            slot.brought_source,
            slot.item.source,
            slot.ability.source,
            slot.nature.source,
            slot.moves.source,
        ];
        for (place, source) in cat_head.iter_mut().skip(1).zip(sources) {
            *place = code(source, SOURCES.len())?;
        }
        *cat_head.first_mut().ok_or(Fail::Crash)? = refusal;
        let mut ids = Writer {
            cat: cat_ids,
            num: num_weights,
        };
        let tops = [
            self.write_field("item", K_ITEM, true, &slot.item, &mut ids)?,
            self.write_field("ability", K_ABILITY, true, &slot.ability, &mut ids)?,
            self.write_field("nature", K_NATURE, true, &slot.nature, &mut ids)?,
            self.write_field("moves", K_MOVES, false, &slot.moves, &mut ids)?,
        ];
        for (place, value) in num_head
            .iter_mut()
            .zip(core::iter::once(share(slot.brought_ppm)).chain(tops))
        {
            *place = value;
        }
        Ok(columns)
    }

    /// One entry field: its entry ids (padded with `NONE` to `k`), its entries' shares (padded with zeros) and, with
    /// `other`, the `other` share. The result is the field's top share.
    fn write_field(
        &self,
        name: &str,
        k: usize,
        other: bool,
        field: &SheetField<'_>,
        out: &mut Writer<'_>,
    ) -> Res<f32> {
        if field.entries.len() > k {
            return refuse(
                Class::Encoding,
                format_args!("the opponent_sheet {name} field has more entries than k"),
            );
        }
        let (ids, rest_ids) = core::mem::take(&mut out.cat)
            .split_at_mut_checked(k)
            .ok_or(Fail::Crash)?;
        out.cat = rest_ids;
        let (weights, rest_weights) = core::mem::take(&mut out.num)
            .split_at_mut_checked(k + usize::from(other))
            .ok_or(Fail::Crash)?;
        out.num = rest_weights;
        ids.fill(NONE);
        weights.fill(0.0);
        let mut top: i64 = 0;
        for (at, entry) in field.entries.iter().enumerate() {
            *ids.get_mut(at).ok_or(Fail::Crash)? = self.entry_id(name, entry.id)?;
            *weights.get_mut(at).ok_or(Fail::Crash)? = share(entry.ppm);
            top = top.max(entry.ppm);
        }
        if other {
            *weights.get_mut(k).ok_or(Fail::Crash)? = share(field.other_ppm);
        }
        Ok(share(top))
    }

    /// The index of an entry's id: an item entry with no id is `NONE`; a nature is its bucket; the rest are looked up
    /// in the engine data.
    pub(super) fn entry_id(&self, field: &str, id: Option<&str>) -> Res<i64> {
        let Some(id) = id else {
            return if field == "item" {
                Ok(NONE)
            } else {
                Err(Fail::Crash)
            };
        };
        let list = match field {
            "item" => self.vocab.items,
            "ability" => self.vocab.abilities,
            "moves" => self.vocab.moves,
            _ => {
                let bucket = self.bucket(id, NATURE_BUCKETS)?;
                return i64::try_from(bucket)
                    .ok()
                    .and_then(|at| at.checked_add(RESERVED))
                    .ok_or(Fail::Crash);
            }
        };
        match index_of(list, id) {
            Some(found) => Ok(found),
            None => {
                let kind = if field == "moves" { "move" } else { field };
                refuse(
                    Class::Encoding,
                    format_args!("the opponent_sheet names a {kind} the engine data lacks"),
                )
            }
        }
    }
}

fn same_hash(sent: &str, wanted: &Hash) -> bool {
    sent.as_bytes() == wanted.as_slice()
}

#[cfg(test)]
mod tests {
    extern crate std;

    use super::*;
    use crate::encoder::options::hash_of;
    use crate::encoder::{Config, Options};
    use crate::reducer::Vocab;

    const HASH: &str = "c0ba696100000000000000000000000000000000000000000000000000000000";

    fn vocab() -> Vocab<'static> {
        Vocab {
            species: &[("altaria", "altaria"), ("altariamega", "altaria")],
            moves: &["protect", "surf"],
            items: &["leftovers", "sitrusberry"],
            abilities: &["intimidate"],
            statuses: &[],
            weathers: &[],
            terrains: &[],
            types: &[],
            conditions: None,
            not_copied: None,
            shed_tail_copies: None,
            stall_moves: None,
            ally_side_moves: &[],
            history: None,
        }
    }

    fn encoder(vocab: &Vocab<'static>) -> Encoder<'_> {
        let options = Options {
            opponent_sheet: hash_of(HASH),
            ..Options::default()
        };
        let config = Config::new(4, 4, 4, 6, 4, 500.0, 100.0)
            .unwrap()
            .with_options(options)
            .unwrap();
        Encoder::new(vocab, config, &[0, 0], &[], None).unwrap()
    }

    fn field(
        source: usize,
        entries: &'static [SheetEntry<'static>],
        other_ppm: i64,
    ) -> SheetField<'static> {
        SheetField {
            source,
            entries,
            other_ppm,
        }
    }

    #[test]
    fn the_widths_are_the_column_lists() {
        assert_eq!(Columns::NOTHING.cat.len(), SHEET_CAT);
        assert_eq!(Columns::NOTHING.num.len(), SHEET_NUM);
        assert!(Columns::NOTHING.cat.iter().all(|c| *c == NONE));
        assert!(Columns::NOTHING.num.iter().all(|n| n.to_bits() == 0));
    }

    #[test]
    fn a_word_outside_its_list_is_a_crash() {
        assert!(matches!(code(0, 4), Ok(2)));
        assert!(matches!(code(3, 4), Ok(5)));
        assert!(matches!(code(4, 4), Err(Fail::Crash)));
    }

    #[test]
    fn a_roster_position_past_the_capacity_reads_nothing() {
        let found = SheetColumns {
            rows: [Columns::NOTHING; ROSTER],
        };
        assert_eq!(found.of(ROSTER), Columns::NOTHING);
        assert_eq!(found.of(0), Columns::NOTHING);
    }

    #[test]
    fn an_entry_id_is_looked_up_or_bucketed() {
        let vocab = vocab();
        let encoder = encoder(&vocab);
        assert!(matches!(encoder.entry_id("item", None), Ok(0)));
        assert!(matches!(
            encoder.entry_id("ability", None),
            Err(Fail::Crash)
        ));
        assert!(matches!(
            encoder.entry_id("item", Some("sitrusberry")),
            Ok(3)
        ));
        assert!(matches!(encoder.entry_id("moves", Some("protect")), Ok(2)));
        assert!(matches!(
            encoder.entry_id("ability", Some("intimidate")),
            Ok(2)
        ));
        let bucket = encoder.entry_id("nature", Some("adamant")).unwrap();
        assert!((RESERVED..RESERVED + 4096).contains(&bucket), "{bucket}");
        for (field, kind) in [("item", "item"), ("ability", "ability"), ("moves", "move")] {
            match encoder.entry_id(field, Some("nothing")) {
                Err(Fail::Refuse(Class::Encoding, message)) => assert_eq!(
                    message.as_str(),
                    std::format!("the opponent_sheet names a {kind} the engine data lacks")
                ),
                other => panic!("{other:?}"),
            }
        }
    }

    #[test]
    fn a_slot_is_written_field_by_field() {
        let vocab = vocab();
        let encoder = encoder(&vocab);
        static ITEMS: [SheetEntry<'static>; 2] = [
            SheetEntry {
                id: Some("leftovers"),
                ppm: 600_000,
            },
            SheetEntry {
                id: None,
                ppm: 300_000,
            },
        ];
        static MOVES: [SheetEntry<'static>; 1] = [SheetEntry {
            id: Some("surf"),
            ppm: 1_000_000,
        }];
        let slot = SheetSlot {
            species: "altaria",
            brought_ppm: 500_000,
            brought_source: 2,
            item: field(0, &ITEMS, 100_000),
            ability: field(3, &[], 0),
            nature: field(3, &[], 0),
            moves: field(1, &MOVES, 0),
        };
        let block = Sheet {
            hash: HASH,
            refusal: Some(1),
            slots: &[],
        };
        let columns = encoder.slot_columns(&block, &slot).unwrap();
        // The refusal, the five sources, then item, ability, nature and move ids.
        assert_eq!(columns.cat[0], RESERVED + 1);
        assert_eq!(
            columns.cat[1..6],
            [
                RESERVED + 2,
                RESERVED,
                RESERVED + 3,
                RESERVED + 3,
                RESERVED + 1
            ]
        );
        assert_eq!(columns.cat[6..10], [RESERVED, NONE, NONE, NONE]);
        assert_eq!(
            columns.cat[16..24],
            [RESERVED + 1, NONE, NONE, NONE, NONE, NONE, NONE, NONE]
        );
        // Brought, the tops, then the weights of item (and other), ability, nature and moves.
        assert_eq!(columns.num[..5], [0.5, 0.6, 0.0, 0.0, 1.0]);
        assert_eq!(columns.num[5..10], [0.6, 0.3, 0.0, 0.0, 0.1]);
        assert_eq!(columns.num[18..20], [1.0, 0.0]);
        let clean = Sheet {
            refusal: None,
            ..block
        };
        assert_eq!(encoder.slot_columns(&clean, &slot).unwrap().cat[0], NONE);
    }

    #[test]
    fn a_source_or_refusal_outside_its_list_is_a_crash() {
        let vocab = vocab();
        let encoder = encoder(&vocab);
        let slot = SheetSlot {
            species: "altaria",
            brought_ppm: 0,
            brought_source: 4,
            item: field(3, &[], 0),
            ability: field(3, &[], 0),
            nature: field(3, &[], 0),
            moves: field(3, &[], 0),
        };
        let block = Sheet {
            hash: HASH,
            refusal: None,
            slots: &[],
        };
        assert!(matches!(
            encoder.slot_columns(&block, &slot),
            Err(Fail::Crash)
        ));
        let slot = SheetSlot {
            brought_source: 3,
            ..slot
        };
        let refused = Sheet {
            refusal: Some(REFUSALS.len()),
            ..block
        };
        assert!(matches!(
            encoder.slot_columns(&refused, &slot),
            Err(Fail::Crash)
        ));
        assert!(encoder.slot_columns(&block, &slot).is_ok());
    }
}
