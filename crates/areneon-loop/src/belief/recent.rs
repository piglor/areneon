//! The results of a pure function for its most recently used inputs, at most a fixed number of them. Reading or storing one makes
//! it the newest; the oldest goes first. A result that was dropped is made again, so what a caller gets never depends on the limit,
//! nor on the order in which several threads ask.

use std::collections::{BTreeMap, HashMap};
use std::hash::Hash;
use std::sync::{Arc, Mutex, PoisonError};

/// How often results were asked for and how often one had to be made, and how many are held now. A diagnostic: never part of a
/// record.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MemoCounts {
    pub asked: u64,
    pub made: u64,
    pub held: usize,
}

struct Kept<K, V> {
    counts: MemoCounts,
    values: HashMap<Arc<K>, (u64, V)>,
    order: BTreeMap<u64, Arc<K>>,
    clock: u64,
}

pub struct Recent<K, V> {
    kept: Mutex<Kept<K, V>>,
    limit: usize,
}

impl<K: Eq + Hash, V: Clone> Recent<K, V> {
    #[must_use]
    pub fn new(limit: usize) -> Self {
        Self {
            kept: Mutex::new(Kept {
                counts: MemoCounts::default(),
                values: HashMap::new(),
                order: BTreeMap::new(),
                clock: 0,
            }),
            limit,
        }
    }

    #[must_use]
    pub fn counts(&self) -> MemoCounts {
        let kept = self.kept.lock().unwrap_or_else(PoisonError::into_inner);
        MemoCounts {
            held: kept.values.len(),
            ..kept.counts
        }
    }

    /// The result for `key`: the one held, or `make(&key)`, which runs without the lock.
    pub fn of(&self, key: K, make: impl FnOnce(&K) -> V) -> V {
        if let Some(value) = self.touch(&key) {
            return value;
        }
        let value = make(&key);
        let key = Arc::new(key);
        let mut guard = self.kept.lock().unwrap_or_else(PoisonError::into_inner);
        let kept = &mut *guard;
        kept.clock += 1;
        let stored = (kept.clock, value.clone());
        if let Some((before, _)) = kept.values.insert(Arc::clone(&key), stored) {
            // Another thread made it meanwhile: the same result.
            kept.order.remove(&before);
        }
        kept.order.insert(kept.clock, key);
        if kept.values.len() > self.limit
            && let Some((_, oldest)) = kept.order.pop_first()
        {
            kept.values.remove(&oldest);
        }
        value
    }

    /// The result held for `key`, which becomes the newest.
    fn touch(&self, key: &K) -> Option<V> {
        let mut guard = self.kept.lock().unwrap_or_else(PoisonError::into_inner);
        let kept = &mut *guard;
        kept.counts.asked += 1;
        let Some((at, value)) = kept.values.get_mut(key) else {
            kept.counts.made += 1;
            return None;
        };
        kept.clock += 1;
        let held = kept.order.remove(at)?;
        *at = kept.clock;
        kept.order.insert(kept.clock, held);
        Some(value.clone())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_one_unused_for_longest_goes_and_is_made_again_when_asked() {
        let recent = Recent::new(2);
        let mut made = Vec::new();
        for key in ["a", "b", "a", "c", "a", "b"] {
            let got = recent.of(key, |k| {
                made.push(*k);
                k.to_uppercase()
            });
            assert_eq!(got, key.to_uppercase());
        }
        assert_eq!(made, ["a", "b", "c", "b"]);
        let counts = recent.counts();
        assert_eq!((counts.asked, counts.made, counts.held), (6, 4, 2));
    }

    #[test]
    fn a_result_made_twice_at_once_is_held_once() {
        let recent = Recent::new(2);
        // The inner call stands for another thread that asked for the same key while it was being made.
        let got = recent.of(1, |k| recent.of(*k, |k| k + 1));
        assert_eq!((got, recent.counts().held), (2, 1));
        assert_eq!(recent.of(1, |_| 0), 2);
        for key in 2..6 {
            assert_eq!(recent.of(key, |k| k + 1), key + 1);
        }
        assert_eq!(recent.counts().held, 2);
    }
}
