//! Every id the belief's lists can name, numbered in the order of the ids: a list of ids is a list of small numbers that sort as
//! the ids do, so what the solver keeps of a Pokemon is small and nothing is copied until a block or a belief is written.

use std::collections::{BTreeSet, HashMap};

use super::fields::{OTHER_SPREAD, spread_key};
use super::prior::UsagePrior;
use super::vocab::BeliefVocabulary;

/// The number of "holds no item": before every id, as the empty text is.
pub const NO_ITEM: u32 = 0;

/// The ids of one prior and vocabulary.
pub struct Names {
    list: Vec<String>,
    numbers: HashMap<String, u32>,
}

impl Names {
    #[must_use]
    pub fn new(prior: &UsagePrior, vocabulary: &BeliefVocabulary) -> Self {
        let mut ids: BTreeSet<String> = BTreeSet::from([String::new(), OTHER_SPREAD.to_owned()]);
        ids.extend(vocabulary.items.iter().cloned());
        for r in &vocabulary.roster {
            ids.extend(r.abilities.iter().chain(&r.moves).cloned());
            ids.extend(r.required_item.clone());
        }
        for f in prior.species.iter().flat_map(|s| &s.formes) {
            let holder = f.holder_abilities.iter().flat_map(|h| &h.entries);
            let entries = f.abilities.entries.iter().chain(holder);
            let entries = entries.chain(&f.items.entries).chain(&f.moves.entries);
            ids.extend(entries.map(|e| e.id.clone()));
            ids.extend(f.spreads.entries.iter().map(spread_key));
        }
        let list: Vec<String> = ids.into_iter().collect();
        let numbers = list
            .iter()
            .zip(0..)
            .map(|(id, n)| (id.clone(), n))
            .collect();
        Self { list, numbers }
    }

    /// The number of an id, `None` for one no list names.
    #[must_use]
    pub fn number(&self, id: &str) -> Option<u32> {
        self.numbers.get(id).copied()
    }

    /// The id of a number this gave.
    #[must_use]
    pub fn id(&self, number: u32) -> &str {
        self.list.get(number as usize).map_or("", String::as_str)
    }

    /// The item of a number this gave: `None` for [`NO_ITEM`].
    #[must_use]
    pub fn item(&self, number: u32) -> Option<&str> {
        (number != NO_ITEM).then(|| self.id(number))
    }
}
