//! Fixed-capacity containers (ADR-033 section 1): no allocation, no panic. A push beyond the capacity is a typed
//! [`CoreError::Overflow`] naming the margin row, never a truncation.

use core::fmt;

use crate::error::{CoreError, Field};

/// A vector of at most `N` copyable items.
#[derive(Clone, Copy, Debug)]
pub struct FixedVec<T: Copy + Default, const N: usize> {
    items: [T; N],
    len: usize,
}

impl<T: Copy + Default, const N: usize> Default for FixedVec<T, N> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: Copy + Default, const N: usize> FixedVec<T, N> {
    /// An empty vector.
    #[must_use]
    pub fn new() -> Self {
        FixedVec {
            items: [T::default(); N],
            len: 0,
        }
    }

    /// How many items it holds.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Whether it holds none.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The most it can hold.
    #[must_use]
    pub const fn capacity(&self) -> usize {
        N
    }

    /// Add an item.
    ///
    /// # Errors
    /// [`CoreError::Overflow`] naming `field` when the vector is full.
    pub fn push(&mut self, field: Field, item: T) -> Result<(), CoreError> {
        let slot = self
            .items
            .get_mut(self.len)
            .ok_or(CoreError::Overflow(field))?;
        *slot = item;
        self.len += 1;
        Ok(())
    }

    /// Take the last item.
    pub fn pop(&mut self) -> Option<T> {
        let last = self.len.checked_sub(1)?;
        let item = self.items.get(last).copied()?;
        self.len = last;
        Some(item)
    }

    /// The items, in order.
    #[must_use]
    pub fn as_slice(&self) -> &[T] {
        self.items.get(..self.len).unwrap_or(&[])
    }

    /// The items, mutable.
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        self.items.get_mut(..self.len).unwrap_or(&mut [])
    }

    /// The item at `index`, mutable.
    pub fn get_mut(&mut self, index: usize) -> Option<&mut T> {
        self.as_mut_slice().get_mut(index)
    }

    /// Remove every item `gone` is true for, keeping the order of the rest.
    pub fn remove_where(&mut self, gone: impl Fn(&T) -> bool) {
        let mut kept = 0;
        for read in 0..self.len {
            let Some(item) = self.items.get(read).copied() else {
                break;
            };
            if !gone(&item) {
                if let Some(slot) = self.items.get_mut(kept) {
                    *slot = item;
                }
                kept += 1;
            }
        }
        self.len = kept;
    }

    /// Take the item at `index` out, keeping the order of the rest.
    pub fn remove_at(&mut self, index: usize) -> Option<T> {
        let item = self.as_slice().get(index).copied()?;
        for at in index..self.len.saturating_sub(1) {
            let next = self.items.get(at + 1).copied()?;
            if let Some(slot) = self.items.get_mut(at) {
                *slot = next;
            }
        }
        self.len = self.len.saturating_sub(1);
        Some(item)
    }

    /// The item at `index`.
    #[must_use]
    pub fn get(&self, index: usize) -> Option<&T> {
        self.as_slice().get(index)
    }

    /// Forget every item.
    pub const fn clear(&mut self) {
        self.len = 0;
    }
}

/// A string of at most `N` bytes, written through [`fmt::Write`]. A write that does not fit fails whole.
#[derive(Clone, Copy)]
pub struct FixedStr<const N: usize> {
    bytes: [u8; N],
    len: usize,
}

/// The text, quoted as a `str` prints it: a refusal printed for a person holds these.
impl<const N: usize> fmt::Debug for FixedStr<N> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(self.as_str(), f)
    }
}

impl<const N: usize> Default for FixedStr<N> {
    fn default() -> Self {
        Self::new()
    }
}

impl<const N: usize> PartialEq for FixedStr<N> {
    fn eq(&self, other: &Self) -> bool {
        self.as_str() == other.as_str()
    }
}

impl<const N: usize> Eq for FixedStr<N> {}

impl<const N: usize> FixedStr<N> {
    /// An empty string.
    #[must_use]
    pub const fn new() -> Self {
        FixedStr {
            bytes: [0; N],
            len: 0,
        }
    }

    /// The text written so far.
    #[must_use]
    pub fn as_str(&self) -> &str {
        self.bytes
            .get(..self.len)
            .and_then(|b| core::str::from_utf8(b).ok())
            .unwrap_or("")
    }

    /// How many bytes it holds.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Whether it is empty.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Forget the text.
    pub const fn clear(&mut self) {
        self.len = 0;
    }
}

impl<const N: usize> fmt::Write for FixedStr<N> {
    fn write_str(&mut self, text: &str) -> fmt::Result {
        let end = self.len.checked_add(text.len()).ok_or(fmt::Error)?;
        let slot = self.bytes.get_mut(self.len..end).ok_or(fmt::Error)?;
        slot.copy_from_slice(text.as_bytes());
        self.len = end;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::fmt::Write;

    #[test]
    fn a_vector_fills_then_refuses() {
        let mut v: FixedVec<u8, 2> = FixedVec::default();
        assert!(v.is_empty());
        assert_eq!(v.capacity(), 2);
        v.push(Field::Moves, 1).unwrap();
        v.push(Field::Moves, 2).unwrap();
        assert_eq!(
            v.push(Field::Moves, 3),
            Err(CoreError::Overflow(Field::Moves))
        );
        assert_eq!(
            (v.len(), v.as_slice(), v.get(1), v.get(2)),
            (2, &[1, 2][..], Some(&2), None)
        );
        assert_eq!(v.pop(), Some(2));
        assert_eq!(v.pop(), Some(1));
        assert_eq!(v.pop(), None);
        v.push(Field::Moves, 9).unwrap();
        v.clear();
        assert!(v.is_empty());
    }

    #[test]
    fn items_can_be_changed_and_removed_in_place() {
        let mut v: FixedVec<u8, 4> = FixedVec::new();
        for n in [1, 2, 3, 4] {
            v.push(Field::Moves, n).unwrap();
        }
        *v.get_mut(1).unwrap() = 9;
        assert_eq!(v.get_mut(4), None);
        v.as_mut_slice().swap(0, 3);
        assert_eq!(v.as_slice(), &[4, 9, 3, 1]);
        v.remove_where(|n| *n > 3);
        assert_eq!(v.as_slice(), &[3, 1]);
        v.remove_where(|_| true);
        assert!(v.is_empty());
    }

    #[test]
    fn an_item_is_taken_out_by_place() {
        let mut v: FixedVec<u8, 4> = FixedVec::new();
        for n in [1, 2, 3, 4] {
            v.push(Field::Moves, n).unwrap();
        }
        assert_eq!(v.remove_at(1), Some(2));
        assert_eq!(v.as_slice(), &[1, 3, 4]);
        assert_eq!(v.remove_at(3), None);
        assert_eq!(v.remove_at(2), Some(4));
        assert_eq!(v.remove_at(0), Some(1));
        assert_eq!(v.remove_at(0), Some(3));
        assert_eq!(v.remove_at(0), None);
    }

    #[test]
    fn a_zero_capacity_vector_refuses_every_push() {
        let mut v: FixedVec<u8, 0> = FixedVec::new();
        assert_eq!(
            v.push(Field::Roster, 1),
            Err(CoreError::Overflow(Field::Roster))
        );
        assert_eq!(v.pop(), None);
    }

    #[test]
    fn a_string_takes_writes_until_one_does_not_fit() {
        let mut s: FixedStr<8> = FixedStr::default();
        write!(s, "ab{}", 12).unwrap();
        assert_eq!((s.as_str(), s.len(), s.is_empty()), ("ab12", 4, false));
        assert!(write!(s, "toolong!").is_err());
        assert_eq!(s.as_str(), "ab12");
        s.write_str("cdef").unwrap();
        assert!(s.write_str("g").is_err());
        let mut other: FixedStr<8> = FixedStr::new();
        other.write_str("ab12cdef").unwrap();
        assert_eq!(s, other);
        s.clear();
        assert!(s.is_empty());
        assert_ne!(s, other);
    }

    #[test]
    fn a_string_prints_as_text_for_a_person() {
        extern crate std;
        let mut s: FixedStr<16> = FixedStr::new();
        s.write_str("a \"Pokémon\"").unwrap();
        assert_eq!(std::format!("{s:?}"), "\"a \\\"Pokémon\\\"\"");
        assert_eq!(std::format!("{:?}", FixedStr::<4>::new()), "\"\"");
    }
}
