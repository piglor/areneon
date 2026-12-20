//! Disguise assignments (`disguise.ts`): while a preview species that can hide its identity is unsettled, a Pokemon shown on
//! a position may be that member in disguise. An assignment maps each shown position to the slot its evidence belongs to:
//! the position's own slot, or an unsettled identity-hiding slot, each hiding slot used by at most one position. This is the
//! combinatorics only; the evidence per assignment is the belief's.

use std::collections::{BTreeMap, BTreeSet};

/// For each shown position (in order), the slots its evidence may be attributed to, own slot first.
pub type Options = Vec<Vec<usize>>;

fn place(
    options: &Options,
    position: usize,
    seen: &mut BTreeSet<usize>,
    owner: &mut BTreeMap<usize, usize>,
) -> bool {
    for &slot in options.get(position).map_or(&[][..], Vec::as_slice) {
        if !seen.insert(slot) {
            continue;
        }
        let holder = owner.get(&slot).copied();
        if holder.is_none_or(|h| place(options, h, seen, owner)) {
            owner.insert(slot, position);
            return true;
        }
    }
    false
}

/// Whether every position can be given a slot of its own list with no slot used twice (a complete matching, by Kuhn's
/// augmenting paths).
#[must_use]
pub fn has_matching(options: &Options) -> bool {
    let mut owner = BTreeMap::new();
    (0..options.len()).all(|position| place(options, position, &mut BTreeSet::new(), &mut owner))
}

struct Walk<'a> {
    options: &'a Options,
    hiding: &'a BTreeSet<usize>,
    limit: usize,
    used: BTreeSet<usize>,
    chosen: Vec<usize>,
    out: Vec<Vec<usize>>,
    exceeded: bool,
}

impl Walk<'_> {
    fn go(&mut self, position: usize) {
        if self.exceeded {
            return;
        }
        if position == self.options.len() {
            if self.out.len() >= self.limit {
                self.exceeded = true;
            } else {
                self.out.push(self.chosen.clone());
            }
            return;
        }
        for &slot in self.options.get(position).map_or(&[][..], Vec::as_slice) {
            if self.hiding.contains(&slot) && self.used.contains(&slot) {
                continue;
            }
            let fresh = self.used.insert(slot);
            self.chosen.push(slot);
            self.go(position + 1);
            self.chosen.pop();
            if fresh {
                self.used.remove(&slot);
            }
        }
    }
}

/// Every complete assignment, in the order of the options, where no slot of `hiding` is used twice; `None` as soon as there
/// are more than `limit` of them.
#[must_use]
pub fn enumerate(
    options: &Options,
    hiding: &BTreeSet<usize>,
    limit: usize,
) -> Option<Vec<Vec<usize>>> {
    let mut walk = Walk {
        options,
        hiding,
        limit,
        used: BTreeSet::new(),
        chosen: Vec::new(),
        out: Vec::new(),
        exceeded: false,
    };
    walk.go(0);
    (!walk.exceeded).then_some(walk.out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_matching_needs_a_slot_per_position() {
        assert!(has_matching(&vec![vec![0, 5], vec![1, 5]]));
        assert!(has_matching(&vec![]));
        // Two positions that can only go to the same hiding slot.
        assert!(!has_matching(&vec![vec![5], vec![5]]));
        // Augmenting: the first position must give way to let the second in.
        assert!(has_matching(&vec![vec![5, 0], vec![5]]));
        // A position with no slot at all.
        assert!(!has_matching(&vec![vec![]]));
    }

    #[test]
    fn assignments_use_a_hiding_slot_once_and_are_capped() {
        let hiding: BTreeSet<usize> = [5].into();
        let options = vec![vec![0, 5], vec![1, 5]];
        let all = enumerate(&options, &hiding, 10).unwrap();
        assert_eq!(all, vec![vec![0, 1], vec![0, 5], vec![5, 1]]);
        assert_eq!(enumerate(&options, &hiding, 2), None);
        assert_eq!(enumerate(&options, &hiding, 3).unwrap().len(), 3);
        // No position: the one empty assignment, which the limit 0 already exceeds.
        assert_eq!(enumerate(&vec![], &hiding, 0), None);
        assert_eq!(enumerate(&vec![], &hiding, 1), Some(vec![vec![]]));
    }
}
