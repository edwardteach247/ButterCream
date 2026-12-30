//! Flat `Vec` + `u64`-bitset dense arenas replacing `BTreeMap`/`BTreeSet` in
//! `larp-rendergraph` so 60-segment frame DAG solves perform zero tree-node heap
//! allocations per frame (`NS3-3.2`).

use crate::types::{PassId, PassNode, ResourceDesc, ResourceId};

/// Inline dense threshold before spilling sparse high IDs to a linear tail `Vec`.
const MAX_DENSE_SLOTS: usize = 4096;

/// Compact growable `u64`-word bitset.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct BitSet {
    words: Vec<u64>,
}

impl BitSet {
    #[inline]
    pub(crate) fn new() -> Self {
        Self { words: Vec::new() }
    }

    #[inline]
    pub(crate) fn with_bits(bits: usize) -> Self {
        Self { words: vec![0; bits.div_ceil(64)] }
    }

    #[inline]
    pub(crate) fn clear(&mut self) {
        self.words.fill(0);
    }

    #[inline]
    fn ensure_bit(&mut self, bit: usize) {
        let word = bit >> 6;
        if word >= self.words.len() {
            self.words.resize(word + 1, 0);
        }
    }

    /// Sets `bit` and returns `true` iff it was previously unset.
    #[inline]
    pub(crate) fn insert(&mut self, bit: usize) -> bool {
        self.ensure_bit(bit);
        let word = bit >> 6;
        let mask = 1u64 << (bit & 63);
        let was_set = (self.words[word] & mask) != 0;
        self.words[word] |= mask;
        !was_set
    }

    #[inline]
    pub(crate) fn contains(&self, bit: usize) -> bool {
        let word = bit >> 6;
        self.words
            .get(word)
            .is_some_and(|&w| (w & (1u64 << (bit & 63))) != 0)
    }

    /// Iterates every set bit index in ascending order.
    #[inline]
    pub(crate) fn iter_ones(&self) -> impl Iterator<Item = usize> + '_ {
        self.words.iter().enumerate().flat_map(|(wi, &word)| {
            let mut rem = word;
            std::iter::from_fn(move || {
                if rem == 0 {
                    return None;
                }
                let tz = rem.trailing_zeros() as usize;
                rem &= rem - 1;
                Some((wi << 6) + tz)
            })
        })
    }
}

/// Flat `u32`-keyed map backed by a dense `Vec<Option<T>>` + [`BitSet`] for IDs
/// `< 4096` and a compact `Vec<(u32, T)>` overflow tail for sparse high IDs.
#[derive(Clone, Debug)]
pub(crate) struct FlatIdMap<T> {
    slots: Vec<Option<T>>,
    present: BitSet,
    overflow: Vec<(u32, T)>,
    count: usize,
}

impl<T> Default for FlatIdMap<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T> FlatIdMap<T> {
    #[inline]
    pub(crate) fn new() -> Self {
        Self {
            slots: Vec::new(),
            present: BitSet::new(),
            overflow: Vec::new(),
            count: 0,
        }
    }

    #[inline]
    pub(crate) fn with_capacity(cap: usize) -> Self {
        let dense = cap.min(MAX_DENSE_SLOTS);
        Self {
            slots: Vec::with_capacity(dense),
            present: BitSet::with_bits(dense),
            overflow: Vec::new(),
            count: 0,
        }
    }

    #[inline]
    pub(crate) fn len(&self) -> usize {
        self.count
    }

    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.count == 0
    }

    #[inline]
    pub(crate) fn clear(&mut self) {
        for idx in self.present.iter_ones() {
            if let Some(slot) = self.slots.get_mut(idx) {
                *slot = None;
            }
        }
        self.present.clear();
        self.overflow.clear();
        self.count = 0;
    }

    #[inline]
    pub(crate) fn trim_if_oversized(&mut self, max_slots: usize, max_overflow: usize) {
        debug_assert_eq!(self.count, 0);
        if self.slots.len() > max_slots {
            self.slots.truncate(max_slots);
            self.slots.shrink_to(max_slots);
        }
        let max_words = max_slots.div_ceil(64);
        if self.present.words.len() > max_words {
            self.present.words.truncate(max_words);
            self.present.words.shrink_to(max_words);
        }
        if self.overflow.capacity() > max_overflow {
            self.overflow.shrink_to(max_overflow);
        }
    }

    #[inline]
    pub(crate) fn contains(&self, key: u32) -> bool {
        let idx = key as usize;
        if idx < MAX_DENSE_SLOTS {
            self.present.contains(idx)
        } else {
            self.overflow.iter().any(|(k, _)| *k == key)
        }
    }

    #[inline]
    pub(crate) fn insert(&mut self, key: u32, value: T) -> Option<T> {
        let idx = key as usize;
        if idx < MAX_DENSE_SLOTS {
            if idx >= self.slots.len() {
                self.slots.resize_with(idx + 1, || None);
            }
            let was_new = self.present.insert(idx);
            let prev = self.slots[idx].replace(value);
            if was_new {
                self.count += 1;
            }
            prev
        } else if let Some((_, slot)) = self.overflow.iter_mut().find(|(k, _)| *k == key) {
            Some(std::mem::replace(slot, value))
        } else {
            self.overflow.push((key, value));
            self.count += 1;
            None
        }
    }

    #[inline]
    pub(crate) fn get(&self, key: u32) -> Option<&T> {
        let idx = key as usize;
        if idx < MAX_DENSE_SLOTS {
            if !self.present.contains(idx) {
                return None;
            }
            self.slots.get(idx).and_then(Option::as_ref)
        } else {
            self.overflow.iter().find(|(k, _)| *k == key).map(|(_, v)| v)
        }
    }

    #[inline]
    pub(crate) fn get_mut(&mut self, key: u32) -> Option<&mut T> {
        let idx = key as usize;
        if idx < MAX_DENSE_SLOTS {
            if !self.present.contains(idx) {
                return None;
            }
            self.slots.get_mut(idx).and_then(Option::as_mut)
        } else {
            self.overflow
                .iter_mut()
                .find(|(k, _)| *k == key)
                .map(|(_, v)| v)
        }
    }

    #[inline]
    pub(crate) fn values(&self) -> impl Iterator<Item = &T> + '_ {
        self.present
            .iter_ones()
            .filter_map(|i| self.slots.get(i).and_then(Option::as_ref))
            .chain(self.overflow.iter().map(|(_, v)| v))
    }

    #[inline]
    pub(crate) fn iter(&self) -> impl Iterator<Item = (u32, &T)> + '_ {
        self.present
            .iter_ones()
            .filter_map(|i| self.slots.get(i).and_then(Option::as_ref).map(|v| (i as u32, v)))
            .chain(self.overflow.iter().map(|(k, v)| (*k, v)))
    }
}

/// Dense resource descriptor arena keyed by [`ResourceId`].
#[derive(Clone, Debug, Default)]
pub struct ResourceArena(FlatIdMap<ResourceDesc>);

impl ResourceArena {
    #[inline]
    pub fn new() -> Self {
        Self(FlatIdMap::new())
    }

    #[inline]
    pub fn with_capacity(cap: usize) -> Self {
        Self(FlatIdMap::with_capacity(cap))
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.0.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    #[inline]
    pub fn clear(&mut self) {
        self.0.clear();
        self.0.trim_if_oversized(1024, 64);
    }

    #[inline]
    pub fn contains_key(&self, id: &ResourceId) -> bool {
        self.0.contains(id.0)
    }

    #[inline]
    pub fn insert(&mut self, id: ResourceId, desc: ResourceDesc) -> Option<ResourceDesc> {
        self.0.insert(id.0, desc)
    }

    #[inline]
    pub fn get(&self, id: &ResourceId) -> Option<&ResourceDesc> {
        self.0.get(id.0)
    }

    #[inline]
    pub fn get_mut(&mut self, id: &ResourceId) -> Option<&mut ResourceDesc> {
        self.0.get_mut(id.0)
    }

    #[inline]
    pub fn values(&self) -> impl Iterator<Item = &ResourceDesc> + '_ {
        self.0.values()
    }

    #[inline]
    pub fn iter(&self) -> impl Iterator<Item = (ResourceId, &ResourceDesc)> + '_ {
        self.0.iter().map(|(k, v)| (ResourceId(k), v))
    }
}

/// Dense pass-node arena keyed by [`PassId`].
#[derive(Clone, Debug, Default)]
pub struct PassArena(FlatIdMap<PassNode>);

impl PassArena {
    #[inline]
    pub fn new() -> Self {
        Self(FlatIdMap::new())
    }

    #[inline]
    pub fn with_capacity(cap: usize) -> Self {
        Self(FlatIdMap::with_capacity(cap))
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.0.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    #[inline]
    pub fn clear(&mut self) {
        self.0.clear();
        self.0.trim_if_oversized(1024, 64);
    }

    #[inline]
    pub fn insert(&mut self, id: PassId, pass: PassNode) -> Option<PassNode> {
        self.0.insert(id.0, pass)
    }

    #[inline]
    pub fn get(&self, id: &PassId) -> Option<&PassNode> {
        self.0.get(id.0)
    }

    #[inline]
    pub fn iter(&self) -> impl Iterator<Item = (PassId, &PassNode)> + '_ {
        self.0.iter().map(|(k, v)| (PassId(k), v))
    }
}
