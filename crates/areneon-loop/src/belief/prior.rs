//! The usage prior and the belief configuration, read in the closed shapes of their contracts (`usage-prior` and
//! `belief-config` of `packages/schema/contracts/v1`). A shape that is not exactly the contract's (a missing or extra
//! field, a float, a number out of its range, an id that is not `^[a-z0-9]{1,64}$`) is a typed error that names the rule
//! and quotes no value. Every number is an integer and is read as one: the belief has no floating point.
//!
//! The belief config's evidence switches (`damage_evidence`, `speed_evidence`) need the engine's probe and so stay on the
//! Showdown path: a config that turns one on is refused ([`PriorError::Unserved`]).

use serde_json::{Map, Value, json};

/// Why a record was not read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PriorError {
    /// The record is not of the contract's shape; the text names the rule.
    Shape(&'static str),
    /// The record is valid but asks for something the native belief does not serve.
    Unserved(&'static str),
}

type Res<T> = Result<T, PriorError>;
type Obj = Map<String, Value>;

const WEIGHT_MAX: i64 = 1_000_000_000_000;

fn shape<T>(rule: &'static str) -> Res<T> {
    Err(PriorError::Shape(rule))
}

fn object<'v>(value: &'v Value, keys: &[&str], optional: &[&str]) -> Res<&'v Obj> {
    let Some(map) = value.as_object() else {
        return shape("a record is not an object");
    };
    if keys.iter().any(|k| !map.contains_key(*k))
        || map
            .keys()
            .any(|k| !keys.contains(&k.as_str()) && !optional.contains(&k.as_str()))
    {
        return shape("a record has a missing or an unknown field");
    }
    Ok(map)
}

fn get<'v>(map: &'v Obj, key: &str) -> Res<&'v Value> {
    map.get(key)
        .map_or_else(|| shape("a record has a missing or an unknown field"), Ok)
}

fn int(map: &Obj, key: &str, low: i64, high: i64) -> Res<i64> {
    match get(map, key)?.as_i64() {
        Some(n) if (low..=high).contains(&n) => Ok(n),
        _ => shape("a number is not an integer in its range"),
    }
}

fn id_text(value: &Value) -> Res<String> {
    match value.as_str() {
        Some(text)
            if (1..=64).contains(&text.len())
                && text
                    .bytes()
                    .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit()) =>
        {
            Ok(text.to_owned())
        }
        _ => shape("an id is not ^[a-z0-9]{1,64}$"),
    }
}

fn id(map: &Obj, key: &str) -> Res<String> {
    id_text(get(map, key)?)
}

fn array<'v>(map: &'v Obj, key: &str, min: usize, max: usize) -> Res<&'v Vec<Value>> {
    match get(map, key)?.as_array() {
        Some(list) if (min..=max).contains(&list.len()) => Ok(list),
        _ => shape("a list is not within its bounds"),
    }
}

fn hash(map: &Obj, key: &str) -> Res<String> {
    match get(map, key)?.as_str() {
        Some(text)
            if text.len() == 64
                && text
                    .bytes()
                    .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)) =>
        {
            Ok(text.to_owned())
        }
        _ => shape("a hash is not 64 lower-case hexadecimal digits"),
    }
}

/// An id with its integer weight (`weight` or `inclusion`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Weighted {
    pub id: String,
    pub weight: i64,
}

/// A list of weighted ids over a denominator: the ability and item lists.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IdList {
    pub denominator: i64,
    pub entries: Vec<Weighted>,
    /// `no_item` of an item list; `None` for an ability list.
    pub no_item: Option<i64>,
    pub residual: i64,
    pub unmapped: i64,
}

/// One named spread.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Spread {
    pub nature: String,
    /// `hp, atk, def, spa, spd, spe`.
    pub stat_points: [i64; 6],
    pub weight: i64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpreadList {
    pub denominator: i64,
    pub entries: Vec<Spread>,
    pub residual: i64,
    pub unmapped: i64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MoveList {
    pub denominator: i64,
    pub slots: i64,
    pub entries: Vec<Weighted>,
    pub empty_slots: i64,
    pub residual: i64,
    pub unmapped: i64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Forme {
    pub id: String,
    pub weight: i64,
    pub abilities: IdList,
    pub holder_abilities: Option<IdList>,
    pub items: IdList,
    pub spreads: SpreadList,
    pub moves: MoveList,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Species {
    pub id: String,
    pub denominator: i64,
    pub formes: Vec<Forme>,
}

/// A usage prior (`UsagePrior`): the species the belief draws a preview slot's forme, ability, item, spread and moves from.
#[derive(Clone, Debug, PartialEq)]
pub struct UsagePrior {
    pub format_id: String,
    pub engine_data_hash: String,
    pub vocabulary_hash: String,
    /// The `source` record as written (its kind is one of the three the contract names).
    pub source: Value,
    /// The `derivation` record as written.
    pub derivation: Value,
    pub species: Vec<Species>,
}

fn text<'v>(map: &'v Obj, key: &str) -> Res<&'v str> {
    get(map, key)?
        .as_str()
        .map_or_else(|| shape("a text field is not text"), Ok)
}

/// `^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$`.
fn label(map: &Obj, key: &str) -> Res<()> {
    let t = text(map, key)?;
    let mut bytes = t.bytes();
    let head = bytes.next().is_some_and(|b| b.is_ascii_alphanumeric());
    if head && t.len() <= 128 && bytes.all(|b| b.is_ascii_alphanumeric() || b"._:-".contains(&b)) {
        Ok(())
    } else {
        shape("a label is not ^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$")
    }
}

/// `^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z$`.
fn timestamp(map: &Obj, key: &str) -> Res<()> {
    let b = text(map, key)?.as_bytes();
    let digits = |from: usize, to: usize| {
        b.get(from..to)
            .is_some_and(|d| d.iter().all(u8::is_ascii_digit))
    };
    let marks = [
        (4, b'-'),
        (7, b'-'),
        (10, b'T'),
        (13, b':'),
        (16, b':'),
        (19, b'Z'),
    ];
    if b.len() == 20
        && digits(0, 4)
        && digits(5, 7)
        && digits(8, 10)
        && digits(11, 13)
        && digits(14, 16)
        && digits(17, 19)
        && marks.iter().all(|(at, c)| b.get(*at) == Some(c))
    {
        Ok(())
    } else {
        shape("a time is not YYYY-MM-DDThh:mm:ssZ")
    }
}

/// `^[0-9]{4}-(0[1-9]|1[0-2])$`.
fn month(map: &Obj, key: &str) -> Res<()> {
    let b = text(map, key)?.as_bytes();
    let year = b.get(..4).is_some_and(|d| d.iter().all(u8::is_ascii_digit));
    let number = b
        .get(5..7)
        .and_then(|d| std::str::from_utf8(d).ok())
        .and_then(|d| d.parse::<u8>().ok());
    if b.len() == 7
        && year
        && b.get(4) == Some(&b'-')
        && number.is_some_and(|n| (1..=12).contains(&n))
    {
        Ok(())
    } else {
        shape("a month is not YYYY-MM")
    }
}

fn source_input(value: &Value) -> Res<()> {
    let map = object(
        value,
        &["source_id", "url", "retrieved_at", "size", "sha256"],
        &[],
    )?;
    label(map, "source_id")?;
    let url = text(map, "url")?;
    if !(url.starts_with("https://") && url.len() > 8 && url.len() <= 2048 && !url.contains(' ')) {
        return shape("a url is not https and free of spaces");
    }
    timestamp(map, "retrieved_at")?;
    int(map, "size", 0, WEIGHT_MAX)?;
    hash(map, "sha256")?;
    Ok(())
}

/// The `source` record in one of the contract's three closed shapes.
fn check_source(value: &Value) -> Res<()> {
    let kind = value.get("kind").and_then(Value::as_str);
    match kind {
        Some("smogon-chaos") => {
            let map = object(
                value,
                &["kind", "month", "cutoff", "number_of_battles", "inputs"],
                &["fallback"],
            )?;
            month(map, "month")?;
            int(map, "cutoff", 0, 100_000)?;
            int(map, "number_of_battles", 0, WEIGHT_MAX)?;
            for input in array(map, "inputs", 1, 8)? {
                source_input(input)?;
            }
            if let Some(fallback) = map.get("fallback") {
                let f = object(fallback, &["kind", "prior_hash", "species"], &[])?;
                if text(f, "kind")? != "generator-matched" {
                    return shape("a fallback is not generator-matched");
                }
                hash(f, "prior_hash")?;
                for name in array(f, "species", 1, 1024)? {
                    id_text(name)?;
                }
            }
            Ok(())
        }
        Some("role-sets") => {
            let map = object(
                value,
                &["kind", "role_set_table_hash", "fill_prior_hash"],
                &[],
            )?;
            hash(map, "role_set_table_hash")?;
            hash(map, "fill_prior_hash")?;
            Ok(())
        }
        Some("generator-matched") => {
            let map = object(
                value,
                &["kind", "generator_config_hash", "generator_commit"],
                &[],
            )?;
            hash(map, "generator_config_hash")?;
            let commit = text(map, "generator_commit")?;
            if commit.len() == 40
                && commit
                    .bytes()
                    .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
            {
                Ok(())
            } else {
                shape("a commit is not 40 lower-case hexadecimal digits")
            }
        }
        _ => shape("the prior's source is not one of the three the contract names"),
    }
}

fn check_derivation(value: &Value) -> Res<()> {
    let map = object(
        value,
        &["script_version", "k_items", "k_moves", "k_spreads"],
        &[],
    )?;
    label(map, "script_version")?;
    int(map, "k_items", 1, 4096)?;
    int(map, "k_moves", 1, 1024)?;
    int(map, "k_spreads", 1, 256)?;
    Ok(())
}

fn weighted(value: &Value, weight: &str) -> Res<Weighted> {
    let map = object(value, &["id", weight], &[])?;
    Ok(Weighted {
        id: id(map, "id")?,
        weight: int(map, weight, 1, WEIGHT_MAX)?,
    })
}

fn id_list(value: &Value, item: bool, max: usize) -> Res<IdList> {
    let keys: &[&str] = if item {
        &["denominator", "entries", "no_item", "residual", "unmapped"]
    } else {
        &["denominator", "entries", "residual", "unmapped"]
    };
    let map = object(value, keys, &[])?;
    Ok(IdList {
        denominator: int(map, "denominator", 1, WEIGHT_MAX)?,
        entries: array(map, "entries", 0, max)?
            .iter()
            .map(|e| weighted(e, "weight"))
            .collect::<Res<_>>()?,
        no_item: if item {
            Some(int(map, "no_item", 0, WEIGHT_MAX)?)
        } else {
            None
        },
        residual: int(map, "residual", 0, WEIGHT_MAX)?,
        unmapped: int(map, "unmapped", 0, WEIGHT_MAX)?,
    })
}

const STATS: [&str; 6] = ["hp", "atk", "def", "spa", "spd", "spe"];

fn spread(value: &Value) -> Res<Spread> {
    let map = object(value, &["nature", "stat_points", "weight"], &[])?;
    let points = object(get(map, "stat_points")?, &STATS, &[])?;
    let mut stat_points = [0; 6];
    for (slot, name) in stat_points.iter_mut().zip(STATS) {
        *slot = int(points, name, 0, 255)?;
    }
    Ok(Spread {
        nature: id(map, "nature")?,
        stat_points,
        weight: int(map, "weight", 1, WEIGHT_MAX)?,
    })
}

fn spread_list(value: &Value) -> Res<SpreadList> {
    let map = object(
        value,
        &["denominator", "entries", "residual", "unmapped"],
        &[],
    )?;
    Ok(SpreadList {
        denominator: int(map, "denominator", 1, WEIGHT_MAX)?,
        entries: array(map, "entries", 0, 256)?
            .iter()
            .map(spread)
            .collect::<Res<_>>()?,
        residual: int(map, "residual", 0, WEIGHT_MAX)?,
        unmapped: int(map, "unmapped", 0, WEIGHT_MAX)?,
    })
}

fn move_list(value: &Value) -> Res<MoveList> {
    let map = object(
        value,
        &[
            "denominator",
            "slots",
            "entries",
            "empty_slots",
            "residual",
            "unmapped",
        ],
        &[],
    )?;
    Ok(MoveList {
        denominator: int(map, "denominator", 1, WEIGHT_MAX)?,
        slots: int(map, "slots", 1, 8)?,
        entries: array(map, "entries", 0, 1024)?
            .iter()
            .map(|e| weighted(e, "inclusion"))
            .collect::<Res<_>>()?,
        empty_slots: int(map, "empty_slots", 0, WEIGHT_MAX)?,
        residual: int(map, "residual", 0, WEIGHT_MAX)?,
        unmapped: int(map, "unmapped", 0, WEIGHT_MAX)?,
    })
}

fn forme(value: &Value) -> Res<Forme> {
    let map = object(
        value,
        &["id", "weight", "abilities", "items", "spreads", "moves"],
        &["holder_abilities"],
    )?;
    Ok(Forme {
        id: id(map, "id")?,
        weight: int(map, "weight", 1, WEIGHT_MAX)?,
        abilities: id_list(get(map, "abilities")?, false, 64)?,
        holder_abilities: map
            .get("holder_abilities")
            .map(|v| id_list(v, false, 64))
            .transpose()?,
        items: id_list(get(map, "items")?, true, 4096)?,
        spreads: spread_list(get(map, "spreads")?)?,
        moves: move_list(get(map, "moves")?)?,
    })
}

fn species(value: &Value) -> Res<Species> {
    let map = object(value, &["id", "denominator", "formes"], &[])?;
    Ok(Species {
        id: id(map, "id")?,
        denominator: int(map, "denominator", 1, WEIGHT_MAX)?,
        formes: array(map, "formes", 1, 8)?
            .iter()
            .map(forme)
            .collect::<Res<_>>()?,
    })
}

impl UsagePrior {
    /// Read a prior in the closed shape of the contract.
    ///
    /// # Errors
    /// [`PriorError::Shape`] when the record is not exactly the contract's.
    pub fn read(value: &Value) -> Res<Self> {
        let map = object(
            value,
            &[
                "schema_version",
                "format_id",
                "engine_data_hash",
                "vocabulary_hash",
                "source",
                "derivation",
                "species",
            ],
            &[],
        )?;
        if int(map, "schema_version", 1, 1)? != 1 {
            return shape("the schema version is not 1");
        }
        let source = get(map, "source")?;
        check_source(source)?;
        check_derivation(get(map, "derivation")?)?;
        Ok(Self {
            format_id: id(map, "format_id")?,
            engine_data_hash: hash(map, "engine_data_hash")?,
            vocabulary_hash: hash(map, "vocabulary_hash")?,
            source: source.clone(),
            derivation: get(map, "derivation")?.clone(),
            species: array(map, "species", 1, 1024)?
                .iter()
                .map(species)
                .collect::<Res<_>>()?,
        })
    }

    /// The prior as the contract writes it (the round trip of [`UsagePrior::read`]).
    #[must_use]
    pub fn to_json(&self) -> Value {
        json!({
            "schema_version": 1,
            "format_id": self.format_id,
            "engine_data_hash": self.engine_data_hash,
            "vocabulary_hash": self.vocabulary_hash,
            "source": self.source,
            "derivation": self.derivation,
            "species": self.species.iter().map(species_json).collect::<Vec<_>>(),
        })
    }

    /// The species entry of `id`.
    #[must_use]
    pub fn species_of(&self, id: &str) -> Option<&Species> {
        self.species.iter().find(|s| s.id == id)
    }
}

fn list_json(list: &IdList, weight: &str) -> Value {
    let entries: Vec<Value> = list
        .entries
        .iter()
        .map(|e| json!({"id": e.id, weight: e.weight}))
        .collect();
    let mut out = json!({
        "denominator": list.denominator,
        "entries": entries,
        "residual": list.residual,
        "unmapped": list.unmapped,
    });
    if let (Some(none), Some(map)) = (list.no_item, out.as_object_mut()) {
        map.insert("no_item".to_owned(), json!(none));
    }
    out
}

fn species_json(species: &Species) -> Value {
    let formes: Vec<Value> = species
        .formes
        .iter()
        .map(|f| {
            let mut out = json!({
                "id": f.id,
                "weight": f.weight,
                "abilities": list_json(&f.abilities, "weight"),
                "items": list_json(&f.items, "weight"),
                "spreads": {
                    "denominator": f.spreads.denominator,
                    "entries": f.spreads.entries.iter().map(|s| json!({
                        "nature": s.nature,
                        "stat_points": STATS.iter().zip(s.stat_points).map(|(k, v)| ((*k).to_owned(), json!(v))).collect::<Map<String, Value>>(),
                        "weight": s.weight,
                    })).collect::<Vec<_>>(),
                    "residual": f.spreads.residual,
                    "unmapped": f.spreads.unmapped,
                },
                "moves": {
                    "denominator": f.moves.denominator,
                    "slots": f.moves.slots,
                    "entries": f.moves.entries.iter().map(|e| json!({"id": e.id, "inclusion": e.weight})).collect::<Vec<_>>(),
                    "empty_slots": f.moves.empty_slots,
                    "residual": f.moves.residual,
                    "unmapped": f.moves.unmapped,
                },
            });
            if let (Some(held), Some(map)) = (&f.holder_abilities, out.as_object_mut()) {
                map.insert("holder_abilities".to_owned(), list_json(held, "weight"));
            }
            out
        })
        .collect();
    json!({"id": species.id, "denominator": species.denominator, "formes": formes})
}

/// The belief's reviewed configuration (`BeliefConfig`), without the evidence switches the native path does not serve.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BeliefConfig {
    /// The abilities that let a Pokemon hide its identity, sorted and unique.
    pub identity_hiding_abilities: Vec<String>,
    pub max_legality_redraws: i64,
    pub max_disguise_assignments: i64,
    /// `support_floor_ppm`, absent for no floor.
    pub support_floor_ppm: Option<i64>,
}

impl BeliefConfig {
    /// Read a config (`belief.v1` and `belief.v2` shapes).
    ///
    /// # Errors
    /// [`PriorError::Shape`] for a record that is not the contract's; [`PriorError::Unserved`] for one with
    /// `damage_evidence` or `speed_evidence`, which need the engine's probe and stay on the Showdown path.
    pub fn read(value: &Value) -> Res<Self> {
        let map = object(
            value,
            &[
                "schema_version",
                "identity_hiding_abilities",
                "max_legality_redraws",
                "max_disguise_assignments",
            ],
            &["support_floor_ppm", "damage_evidence", "speed_evidence"],
        )?;
        if map.contains_key("damage_evidence") || map.contains_key("speed_evidence") {
            return Err(PriorError::Unserved(
                "damage and speed evidence need the engine's probe: the run stays on Showdown",
            ));
        }
        if int(map, "schema_version", 1, 1)? != 1 {
            return shape("the schema version is not 1");
        }
        let abilities: Vec<String> = array(map, "identity_hiding_abilities", 0, 16)?
            .iter()
            .map(id_text)
            .collect::<Res<_>>()?;
        if abilities.windows(2).any(|pair| pair[0] >= pair[1]) {
            return shape("identity_hiding_abilities is not strictly ascending");
        }
        Ok(Self {
            identity_hiding_abilities: abilities,
            max_legality_redraws: int(map, "max_legality_redraws", 0, 1_000_000)?,
            max_disguise_assignments: int(map, "max_disguise_assignments", 1, 1_000_000)?,
            support_floor_ppm: map
                .contains_key("support_floor_ppm")
                .then(|| int(map, "support_floor_ppm", 1, 100_000))
                .transpose()?,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn weights() -> Value {
        json!({"denominator": 10, "entries": [{"id": "a", "weight": 5}], "residual": 0, "unmapped": 0})
    }

    fn prior() -> Value {
        json!({
            "schema_version": 1,
            "format_id": "gen9x",
            "engine_data_hash": "0".repeat(64),
            "vocabulary_hash": "1".repeat(64),
            "source": {"kind": "role-sets", "role_set_table_hash": "2".repeat(64), "fill_prior_hash": "3".repeat(64)},
            "derivation": {"script_version": "v1", "k_items": 4, "k_moves": 8, "k_spreads": 3},
            "species": [{
                "id": "altaria", "denominator": 4,
                "formes": [{
                    "id": "altaria", "weight": 4,
                    "abilities": weights(),
                    "holder_abilities": weights(),
                    "items": {"denominator": 10, "entries": [{"id": "leftovers", "weight": 5}], "no_item": 1, "residual": 0, "unmapped": 0},
                    "spreads": {"denominator": 10, "entries": [{"nature": "adamant", "stat_points": {"hp": 1, "atk": 2, "def": 3, "spa": 4, "spd": 5, "spe": 6}, "weight": 5}], "residual": 0, "unmapped": 0},
                    "moves": {"denominator": 10, "slots": 4, "entries": [{"id": "surf", "inclusion": 5}], "empty_slots": 0, "residual": 0, "unmapped": 0},
                }],
            }],
        })
    }

    #[test]
    fn a_prior_round_trips_and_is_looked_up_by_species() {
        let value = prior();
        let read = UsagePrior::read(&value).unwrap();
        assert_eq!(read.to_json(), value);
        assert_eq!(read.species_of("altaria").unwrap().formes.len(), 1);
        assert!(read.species_of("nothing").is_none());
        let mut plain = prior();
        plain["species"][0]["formes"][0]
            .as_object_mut()
            .unwrap()
            .remove("holder_abilities");
        assert_eq!(UsagePrior::read(&plain).unwrap().to_json(), plain);
    }

    type Change = Box<dyn Fn(&mut Value)>;

    #[test]
    fn every_other_shape_of_a_prior_is_refused() {
        let broken: Vec<Change> = vec![
            Box::new(|p| *p = json!([])),
            Box::new(|p| p["extra"] = json!(1)),
            Box::new(|p| {
                p.as_object_mut().unwrap().remove("species");
            }),
            Box::new(|p| p["schema_version"] = json!(2)),
            Box::new(|p| p["format_id"] = json!("Gen9")),
            Box::new(|p| p["engine_data_hash"] = json!("AB")),
            Box::new(|p| p["engine_data_hash"] = json!(5)),
            Box::new(|p| p["source"] = json!({"kind": "other"})),
            Box::new(|p| p["source"]["extra"] = json!(1)),
            Box::new(|p| p["source"]["fill_prior_hash"] = json!("x")),
            Box::new(|p| p["derivation"]["k_items"] = json!(0)),
            Box::new(|p| p["derivation"]["script_version"] = json!("_v")),
            Box::new(|p| p["derivation"] = json!({})),
            Box::new(|p| p["species"] = json!([])),
            Box::new(|p| p["species"] = json!("none")),
            Box::new(|p| p["species"][0]["formes"] = json!([])),
            Box::new(|p| p["species"][0]["denominator"] = json!(0)),
            Box::new(|p| p["species"][0]["denominator"] = json!(1.5)),
            Box::new(|p| p["species"][0]["denominator"] = json!(1_000_000_000_001_i64)),
            Box::new(|p| p["species"][0]["formes"][0]["extra"] = json!(1)),
            Box::new(|p| p["species"][0]["formes"][0]["abilities"]["no_item"] = json!(1)),
            Box::new(|p| {
                p["species"][0]["formes"][0]["items"]
                    .as_object_mut()
                    .unwrap()
                    .remove("no_item");
            }),
            Box::new(|p| {
                p["species"][0]["formes"][0]["abilities"]["entries"] =
                    json!([{"id": "A", "weight": 1}]);
            }),
            Box::new(|p| {
                p["species"][0]["formes"][0]["abilities"]["entries"] =
                    json!([{"id": "a", "weight": 0}]);
            }),
            Box::new(|p| {
                p["species"][0]["formes"][0]["spreads"]["entries"][0]["stat_points"]["hp"] =
                    json!(256);
            }),
            Box::new(|p| {
                p["species"][0]["formes"][0]["spreads"]["entries"][0]["stat_points"]
                    .as_object_mut()
                    .unwrap()
                    .remove("spe");
            }),
            Box::new(|p| p["species"][0]["formes"][0]["moves"]["slots"] = json!(9)),
            Box::new(|p| {
                p["species"][0]["formes"][0]["moves"]["entries"] =
                    json!([{"id": "surf", "weight": 1}]);
            }),
        ];
        for (at, change) in broken.iter().enumerate() {
            let mut value = prior();
            change(&mut value);
            assert!(
                matches!(UsagePrior::read(&value), Err(PriorError::Shape(_))),
                "shape {at}"
            );
        }
    }

    #[test]
    fn the_three_kinds_of_source_are_read_in_their_closed_shapes() {
        let input = json!({"source_id": "a.b", "url": "https://x.org/a", "retrieved_at": "2026-09-01T00:00:00Z", "size": 5, "sha256": "4".repeat(64)});
        let chaos = json!({"kind": "smogon-chaos", "month": "2026-09", "cutoff": 1630, "number_of_battles": 9, "inputs": [input],
            "fallback": {"kind": "generator-matched", "prior_hash": "5".repeat(64), "species": ["altaria"]}});
        let generated = json!({"kind": "generator-matched", "generator_config_hash": "6".repeat(64), "generator_commit": "7".repeat(40)});
        for source in [&chaos, &generated] {
            let mut value = prior();
            value["source"] = source.clone();
            assert_eq!(UsagePrior::read(&value).unwrap().to_json(), value);
        }
        let broken: Vec<Box<dyn Fn(&mut Value)>> = vec![
            Box::new(|c| c["month"] = json!("2026-13")),
            Box::new(|c| c["month"] = json!("2026-9")),
            Box::new(|c| c["cutoff"] = json!(100_001)),
            Box::new(|c| c["inputs"] = json!([])),
            Box::new(|c| c["inputs"][0]["url"] = json!("http://x.org")),
            Box::new(|c| c["inputs"][0]["url"] = json!("https://a b")),
            Box::new(|c| c["inputs"][0]["retrieved_at"] = json!("2026-09-01 00:00:00Z")),
            Box::new(|c| c["inputs"][0]["source_id"] = json!("")),
            Box::new(|c| c["inputs"][0]["sha256"] = json!("g".repeat(64))),
            Box::new(|c| c["fallback"]["kind"] = json!("role-sets")),
            Box::new(|c| c["fallback"]["species"] = json!([])),
            Box::new(|c| c["fallback"]["species"] = json!(["A"])),
        ];
        for (at, change) in broken.iter().enumerate() {
            let mut source = chaos.clone();
            change(&mut source);
            let mut value = prior();
            value["source"] = source;
            assert!(UsagePrior::read(&value).is_err(), "source {at}");
        }
        let mut bad = generated;
        bad["generator_commit"] = json!("A".repeat(40));
        let mut value = prior();
        value["source"] = bad;
        assert!(UsagePrior::read(&value).is_err());
    }

    fn config() -> Value {
        json!({
            "schema_version": 1,
            "identity_hiding_abilities": ["illusion"],
            "max_legality_redraws": 32,
            "max_disguise_assignments": 64,
        })
    }

    #[test]
    fn a_config_is_read_and_one_with_evidence_switches_is_unserved() {
        let read = BeliefConfig::read(&config()).unwrap();
        assert_eq!(read.identity_hiding_abilities, ["illusion"]);
        assert_eq!(read.max_legality_redraws, 32);
        assert_eq!(read.support_floor_ppm, None);
        let mut floor = config();
        floor["support_floor_ppm"] = json!(50);
        assert_eq!(
            BeliefConfig::read(&floor).unwrap().support_floor_ppm,
            Some(50)
        );
        for key in ["damage_evidence", "speed_evidence"] {
            let mut on = config();
            on[key] = json!({});
            assert!(matches!(
                BeliefConfig::read(&on),
                Err(PriorError::Unserved(_))
            ));
        }
        let broken: Vec<Box<dyn Fn(&mut Value)>> = vec![
            Box::new(|c| c["extra"] = json!(1)),
            Box::new(|c| c["schema_version"] = json!(2)),
            Box::new(|c| c["identity_hiding_abilities"] = json!(["b", "a"])),
            Box::new(|c| c["identity_hiding_abilities"] = json!(["a", "a"])),
            Box::new(|c| c["identity_hiding_abilities"] = json!(vec!["a"; 17])),
            Box::new(|c| c["max_legality_redraws"] = json!(1_000_001)),
            Box::new(|c| c["max_disguise_assignments"] = json!(0)),
            Box::new(|c| c["support_floor_ppm"] = json!(0)),
        ];
        for (at, change) in broken.iter().enumerate() {
            let mut value = config();
            change(&mut value);
            assert!(
                matches!(BeliefConfig::read(&value), Err(PriorError::Shape(_))),
                "config {at}"
            );
        }
    }
}
