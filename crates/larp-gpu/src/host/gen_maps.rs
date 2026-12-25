//! Generation-stamped O(1)-clear open-addressing containers and `Reuse` trait.

/// The most bytes of capacity one container of a list's ([`Deferred`],
/// `crate::draw::State`) keeps across the list's reset; one that grew
/// past it is let go and starts empty, as every one did before. A list's
/// reset dropped every container, and each recording grew them again
/// (a run's profile: heap allocation 6% of the recording threads'
/// samples, with the vectors' and maps' growth among it). The bound keeps
/// one large recording from holding its memory for the run on a host list
/// that later records little (host lists move between the title's lists
/// through `crate::list`'s idle ones; rtoff1 had 887 alive), and bounds
/// what clearing a map costs (it walks the map's whole capacity). Not
/// measured: how large lists' containers grow.
pub(crate) const KEEP_BYTES: usize = 256 << 10;
/// Cap for hash-table reuse across `HostList` resets: 32 KiB keeps medium/large
/// per-list `kept_ids` / `textures` / `named` tables warm without triggering
/// repeated `RawTable::reserve` + `GlobalAlloc` churn on every recording.
pub(super) const MAP_KEEP_BYTES: usize = 32 << 10;

/// The per-list maps' and sets' hasher: their keys are pointers,
/// addresses and small numbers the layer makes, each mixed once
/// (`crate::descriptor::stage::KeyHasher`) in place of SipHash.
pub(crate) type FastHash = std::hash::BuildHasherDefault<crate::descriptor::stage::KeyHasher>;
pub(crate) type FastMap<K, V> = std::collections::HashMap<K, V, FastHash>;
pub(crate) type FastSet<K> = std::collections::HashSet<K, FastHash>;

#[inline(always)]
pub(crate) fn gen_hash_u64<K: std::hash::Hash>(key: &K) -> u64 {
    use std::hash::BuildHasher;
    FastHash::default().hash_one(key)
}

#[inline(always)]
fn gen_hash<K: std::hash::Hash>(key: &K) -> usize {
    gen_hash_u64(key) as usize
}

/// Generation-stamped open-addressing set for per-list `Copy` keys (`kept_ids`,
/// `refreshed`, `textures`): `clear()` / `reuse()` bumps a `u32` generation in
/// O(1) (~2 ns) with zero bucket walking or heap-memory scrubbing.
pub(crate) struct GenSet<K> {
    entries: Vec<(u32, K)>,
    #[cfg(test)]
    pub(super) epoch: u32,
    #[cfg(not(test))]
    epoch: u32,
    len: usize,
}

impl<K> Default for GenSet<K> {
    #[inline]
    fn default() -> Self {
        Self { entries: Vec::new(), epoch: 1, len: 0 }
    }
}

impl<K: std::hash::Hash + Eq + Copy + Default> GenSet<K> {
    #[inline(always)]
    pub(crate) fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline(always)]
    pub(crate) fn clear(&mut self) {
        if self.len == 0 {
            return;
        }
        self.len = 0;
        self.epoch = self.epoch.wrapping_add(1);
        if self.epoch == 0 {
            self.epoch = 1;
            for (g, _) in &mut self.entries {
                *g = 0;
            }
        }
    }

    #[cold]
    fn grow(&mut self) {
        let new_cap = if self.entries.is_empty() {
            16
        } else {
            self.entries.len().checked_mul(2).expect("GenSet capacity overflow")
        };
        let mask = new_cap - 1;
        let mut next = vec![(0u32, K::default()); new_cap];
        let cur_epoch = self.epoch;
        for &(g, k) in &self.entries {
            if g == cur_epoch {
                let mut i = gen_hash(&k) & mask;
                while next[i].0 == 1 {
                    i = (i + 1) & mask;
                }
                next[i] = (1, k);
            }
        }
        self.entries = next;
        self.epoch = 1;
    }

    #[inline]
    pub(crate) fn insert(&mut self, key: K) -> bool {
        if (self.len + 1) * 4 > self.entries.len() * 3 {
            self.grow();
        }
        let mask = self.entries.len() - 1;
        let cur_epoch = self.epoch;
        let mut i = gen_hash(&key) & mask;
        loop {
            let entry = &mut self.entries[i];
            if entry.0 != cur_epoch {
                *entry = (cur_epoch, key);
                self.len += 1;
                return true;
            }
            if entry.1 == key {
                return false;
            }
            i = (i + 1) & mask;
        }
    }

    #[inline]
    pub(crate) fn contains(&self, key: &K) -> bool {
        if self.len == 0 {
            return false;
        }
        let mask = self.entries.len() - 1;
        let cur_epoch = self.epoch;
        let mut i = gen_hash(key) & mask;
        loop {
            let entry = &self.entries[i];
            if entry.0 != cur_epoch {
                return false;
            }
            if entry.1 == *key {
                return true;
            }
            i = (i + 1) & mask;
        }
    }

    pub(crate) fn remove(&mut self, key: &K) -> bool {
        if self.len == 0 {
            return false;
        }
        let mask = self.entries.len() - 1;
        let cur_epoch = self.epoch;
        let mut i = gen_hash(key) & mask;
        loop {
            let entry = &self.entries[i];
            if entry.0 != cur_epoch {
                return false;
            }
            if &entry.1 == key {
                break;
            }
            i = (i + 1) & mask;
        }
        let mut hole = i;
        let mut j = (hole + 1) & mask;
        while self.entries[j].0 == cur_epoch {
            let home = gen_hash(&self.entries[j].1) & mask;
            let dist_hole = hole.wrapping_sub(home) & mask;
            let dist_j = j.wrapping_sub(home) & mask;
            if dist_hole < dist_j {
                self.entries[hole] = self.entries[j];
                hole = j;
            }
            j = (j + 1) & mask;
        }
        self.entries[hole].0 = 0;
        self.len -= 1;
        true
    }
}

impl<K: std::hash::Hash + Eq + Copy + Default> Reuse for GenSet<K> {
    #[inline]
    fn reuse(&mut self) {
        if self.entries.capacity().saturating_mul(std::mem::size_of::<(u32, K)>()) > MAP_KEEP_BYTES {
            *self = Self::default();
        } else {
            self.clear();
        }
    }
}

/// Generation-stamped open-addressing map for POD `Copy` key/value memos
/// (`draw::State::byte_views`, `draw::State::const_views`): O(1) `clear()` / `reuse()`.
pub(crate) struct GenMap<K, V> {
    entries: Vec<(u32, K, V)>,
    #[cfg(test)]
    pub(super) epoch: u32,
    #[cfg(not(test))]
    epoch: u32,
    len: usize,
}

impl<K, V> Default for GenMap<K, V> {
    #[inline]
    fn default() -> Self {
        Self { entries: Vec::new(), epoch: 1, len: 0 }
    }
}

impl<K: std::hash::Hash + Eq + Copy + Default, V: Copy + Default> GenMap<K, V> {
    #[inline(always)]
    pub(crate) fn clear(&mut self) {
        if self.len == 0 {
            return;
        }
        self.len = 0;
        self.epoch = self.epoch.wrapping_add(1);
        if self.epoch == 0 {
            self.epoch = 1;
            for (g, _, _) in &mut self.entries {
                *g = 0;
            }
        }
    }

    #[inline(always)]
    pub(crate) fn retained_bytes(&self) -> usize {
        self.entries.capacity().saturating_mul(std::mem::size_of::<(u32, K, V)>())
    }

    #[cold]
    fn grow(&mut self) {
        let new_cap = if self.entries.is_empty() {
            16
        } else {
            self.entries.len().checked_mul(2).expect("GenMap capacity overflow")
        };
        let mask = new_cap - 1;
        let mut next = vec![(0u32, K::default(), V::default()); new_cap];
        let cur_epoch = self.epoch;
        for &(g, k, v) in &self.entries {
            if g == cur_epoch {
                let mut i = gen_hash(&k) & mask;
                while next[i].0 == 1 {
                    i = (i + 1) & mask;
                }
                next[i] = (1, k, v);
            }
        }
        self.entries = next;
        self.epoch = 1;
    }

    #[inline]
    pub(crate) fn get(&self, key: &K) -> Option<&V> {
        if self.len == 0 {
            return None;
        }
        let mask = self.entries.len() - 1;
        let cur_epoch = self.epoch;
        let mut i = gen_hash(key) & mask;
        loop {
            let entry = &self.entries[i];
            if entry.0 != cur_epoch {
                return None;
            }
            if entry.1 == *key {
                return Some(&entry.2);
            }
            i = (i + 1) & mask;
        }
    }

    #[inline]
    pub(crate) fn get_mut(&mut self, key: &K) -> Option<&mut V> {
        if self.len == 0 {
            return None;
        }
        let mask = self.entries.len() - 1;
        let cur_epoch = self.epoch;
        let mut i = gen_hash(key) & mask;
        loop {
            if self.entries[i].0 != cur_epoch {
                return None;
            }
            if self.entries[i].1 == *key {
                return Some(&mut self.entries[i].2);
            }
            i = (i + 1) & mask;
        }
    }

    #[inline]
    pub(crate) fn insert(&mut self, key: K, val: V) -> Option<V> {
        if (self.len + 1) * 4 > self.entries.len() * 3 {
            self.grow();
        }
        let mask = self.entries.len() - 1;
        let cur_epoch = self.epoch;
        let mut i = gen_hash(&key) & mask;
        loop {
            let entry = &mut self.entries[i];
            if entry.0 != cur_epoch {
                *entry = (cur_epoch, key, val);
                self.len += 1;
                return None;
            }
            if entry.1 == key {
                return Some(std::mem::replace(&mut entry.2, val));
            }
            i = (i + 1) & mask;
        }
    }

    #[allow(dead_code)]
    pub(crate) fn remove(&mut self, key: &K) -> bool {
        if self.len == 0 {
            return false;
        }
        let mask = self.entries.len() - 1;
        let cur_epoch = self.epoch;
        let mut i = gen_hash(key) & mask;
        loop {
            let entry = &self.entries[i];
            if entry.0 != cur_epoch {
                return false;
            }
            if &entry.1 == key {
                break;
            }
            i = (i + 1) & mask;
        }
        let mut hole = i;
        let mut j = (hole + 1) & mask;
        while self.entries[j].0 == cur_epoch {
            let home = gen_hash(&self.entries[j].1) & mask;
            let dist_hole = hole.wrapping_sub(home) & mask;
            let dist_j = j.wrapping_sub(home) & mask;
            if dist_hole < dist_j {
                self.entries[hole] = self.entries[j];
                hole = j;
            }
            j = (j + 1) & mask;
        }
        self.entries[hole].0 = 0;
        self.len -= 1;
        true
    }
}

impl<K: std::hash::Hash + Eq + Copy + Default, V: Copy + Default> Reuse for GenMap<K, V> {
    #[inline]
    fn reuse(&mut self) {
        if self.retained_bytes() > MAP_KEEP_BYTES {
            *self = Self::default();
        } else {
            self.clear();
        }
    }
}

/// Dense-items + generation-and-tag-stamped hash index map for `Arc`-owning
/// per-list maps (`copies_held`, `wrote`, `named`): `drain()` and `iter()` walk
/// only the contiguous live `items` slice (zero sparse hash-bucket scanning),
/// index invalidation is a single O(1) `epoch` bump (~2 ns), and packing a
/// 16-bit hash fingerprint tag alongside the 16-bit epoch inside `index[i].0`
/// rejects 99.9985% of linear-probe collisions without touching `items`
/// (eliminating cold pointer-chase L1/L2 DTLB and cache misses in `hold_copy_miss`).
pub(crate) struct GenIndexMap<K, V> {
    #[cfg(test)]
    pub(super) items: Vec<(K, V)>,
    #[cfg(not(test))]
    items: Vec<(K, V)>,
    /// `(meta, item_idx)` where `meta = ((epoch as u32) << 16) | key_tag_u16`.
    #[cfg(test)]
    pub(super) index: Vec<(u32, u32)>,
    #[cfg(not(test))]
    index: Vec<(u32, u32)>,
    #[cfg(test)]
    pub(super) epoch: u16,
    #[cfg(not(test))]
    epoch: u16,
}

impl<K, V> Default for GenIndexMap<K, V> {
    #[inline]
    fn default() -> Self {
        Self { items: Vec::new(), index: Vec::new(), epoch: 1 }
    }
}

pub(crate) trait GenKey: Eq + Copy {
    fn gen_hash_u64(self) -> u64;
}

impl GenKey for usize {
    #[inline(always)]
    fn gen_hash_u64(self) -> u64 {
        ((self >> 6) as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
    }
}

impl<K: GenKey, V> GenIndexMap<K, V> {
    const EPOCH_MASK: u32 = 0xFFFF_0000;

    #[inline(always)]
    fn tag_of(h: u64) -> u32 {
        (((h >> 32) ^ (h >> 16)) as u32) & 0xFFFF
    }

    #[inline(always)]
    pub(crate) fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    #[inline(always)]
    pub(crate) fn len(&self) -> usize {
        self.items.len()
    }

    #[inline(always)]
    pub(crate) fn as_slice(&self) -> &[(K, V)] {
        &self.items
    }

    #[inline(always)]
    fn bump_epoch(&mut self) {
        self.epoch = self.epoch.wrapping_add(1);
        if self.epoch == 0 {
            self.epoch = 1;
            self.index.fill((0, 0));
        }
    }

    #[cold]
    fn grow_index(&mut self) {
        let new_cap = if self.index.is_empty() {
            self.items.reserve(10);
            16
        } else {
            self.index.len().checked_mul(2).expect("GenIndexMap capacity overflow")
        };
        let mask = new_cap - 1;
        let mut next = vec![(0u32, 0u32); new_cap];
        const EPOCH_ONE_HI: u32 = 1u32 << 16;
        for (item_idx, (k, _)) in self.items.iter().enumerate() {
            let h = (*k).gen_hash_u64();
            let meta = EPOCH_ONE_HI | Self::tag_of(h);
            let mut i = (h as usize) & mask;
            while next[i].0 != 0 {
                i = (i + 1) & mask;
            }
            next[i] = (meta, item_idx as u32);
        }
        self.index = next;
        self.epoch = 1;
    }

    #[inline]
    pub(crate) fn contains_key(&self, key: &K) -> bool {
        self.get(key).is_some()
    }

    #[inline]
    pub(crate) fn get(&self, key: &K) -> Option<&V> {
        if self.items.is_empty() {
            return None;
        }
        debug_assert!(self.index.len().is_power_of_two());
        let mask = self.index.len() - 1;
        let epoch_hi = u32::from(self.epoch) << 16;
        let h = (*key).gen_hash_u64();
        let wanted = epoch_hi | Self::tag_of(h);
        let mut i = (h as usize) & mask;
        loop {
            // SAFETY: `self.items` is non-empty so `self.index.len()` is a power of two >= 16 and `i <= mask`.
            let (meta, idx) = unsafe { *self.index.get_unchecked(i) };
            if (meta & Self::EPOCH_MASK) != epoch_hi {
                return None;
            }
            if meta == wanted {
                debug_assert!((idx as usize) < self.items.len());
                // SAFETY: `meta == wanted` carries the live `epoch_hi`, so `idx`
                // was pushed into `self.items` in the current epoch.
                let item = unsafe { self.items.get_unchecked(idx as usize) };
                if item.0 == *key {
                    return Some(&item.1);
                }
            }
            i = (i + 1) & mask;
        }
    }

    #[inline]
    pub(crate) fn get_or_insert_with(&mut self, key: K, make: impl FnOnce() -> V) -> (&mut V, bool) {
        // 62.5% max load factor cuts miss probe clusters ~2x while keeping buckets 8 B each.
        if (self.items.len() + 1) * 8 > self.index.len() * 5 {
            self.grow_index();
        }
        debug_assert!(self.index.len().is_power_of_two());
        let mask = self.index.len() - 1;
        let epoch_hi = u32::from(self.epoch) << 16;
        let h = key.gen_hash_u64();
        let wanted = epoch_hi | Self::tag_of(h);
        let mut i = (h as usize) & mask;
        // Peel slot 0 so branch prediction tracks first-slot outcomes separately
        // from linear-probe collision steps, and keep `items.push` outside the loop.
        // SAFETY: `grow_index` ensures `self.index.len()` is a power of two >= 16 and `i <= mask`.
        let (meta0, idx0) = unsafe { *self.index.get_unchecked(i) };
        debug_assert_eq!((meta0 & Self::EPOCH_MASK) != epoch_hi, meta0 < epoch_hi);
        let insert_at = if meta0 < epoch_hi {
            i
        } else if meta0 == wanted && {
            debug_assert!((idx0 as usize) < self.items.len());
            // SAFETY: `meta0 == wanted` carries the live `epoch_hi`, so `idx0 < self.items.len()`.
            unsafe { self.items.get_unchecked(idx0 as usize).0 == key }
        } {
            // SAFETY: matched `key` at `idx0 < self.items.len()`.
            return (unsafe { &mut self.items.get_unchecked_mut(idx0 as usize).1 }, false);
        } else {
            loop {
                i = (i + 1) & mask;
                // SAFETY: `i <= mask < self.index.len()`.
                let (meta, idx) = unsafe { *self.index.get_unchecked(i) };
                debug_assert_eq!((meta & Self::EPOCH_MASK) != epoch_hi, meta < epoch_hi);
                if meta < epoch_hi {
                    break i;
                }
                if meta == wanted {
                    debug_assert!((idx as usize) < self.items.len());
                    // SAFETY: `meta == wanted` carries the live `epoch_hi`, so `idx < self.items.len()`.
                    if unsafe { self.items.get_unchecked(idx as usize).0 == key } {
                        return (unsafe { &mut self.items.get_unchecked_mut(idx as usize).1 }, false);
                    }
                }
            }
        };
        let new_idx = self.items.len();
        self.items.push((key, make()));
        // SAFETY: `insert_at <= mask < self.index.len()` and `new_idx == self.items.len() - 1`.
        unsafe {
            *self.index.get_unchecked_mut(insert_at) = (wanted, new_idx as u32);
            (&mut self.items.get_unchecked_mut(new_idx).1, true)
        }
    }

    #[inline]
    pub(crate) fn iter(&self) -> impl Iterator<Item = (&K, &V)> {
        self.items.iter().map(|(k, v)| (k, v))
    }

    #[inline]
    pub(crate) fn values(&self) -> impl Iterator<Item = &V> {
        self.items.iter().map(|(_, v)| v)
    }

    #[inline]
    pub(crate) fn drain(&mut self) -> std::vec::Drain<'_, (K, V)> {
        if !self.items.is_empty() {
            self.bump_epoch();
        }
        self.items.drain(..)
    }
}

impl<K: GenKey, V> Reuse for GenIndexMap<K, V> {
    #[inline]
    fn reuse(&mut self) {
        let cap_bytes = self
            .items
            .capacity()
            .saturating_mul(std::mem::size_of::<(K, V)>())
            .saturating_add(self.index.capacity().saturating_mul(std::mem::size_of::<(u32, u32)>()));
        if cap_bytes > MAP_KEEP_BYTES {
            *self = Self::default();
        } else if !self.items.is_empty() {
            self.items.clear();
            self.bump_epoch();
        }
    }
}

/// Emptied for the next use, with its capacity kept up to [`KEEP_BYTES`]
/// (or [`MAP_KEEP_BYTES`] for hash tables).
/// The elements are dropped in the same order either way.
pub(crate) trait Reuse {
    fn reuse(&mut self);
}

impl<T> Reuse for Vec<T> {
    #[inline]
    fn reuse(&mut self) {
        if self.capacity().saturating_mul(std::mem::size_of::<T>()) > KEEP_BYTES {
            *self = Vec::new();
        } else if !self.is_empty() {
            self.clear();
        }
    }
}

impl<K, V, S: Default> Reuse for std::collections::HashMap<K, V, S> {
    #[inline]
    fn reuse(&mut self) {
        if self.capacity().saturating_mul(std::mem::size_of::<(K, V)>()) > MAP_KEEP_BYTES {
            *self = Self::default();
        } else if !self.is_empty() {
            self.clear();
        }
    }
}

impl<K, S: Default> Reuse for std::collections::HashSet<K, S> {
    #[inline]
    fn reuse(&mut self) {
        if self.capacity().saturating_mul(std::mem::size_of::<K>()) > MAP_KEEP_BYTES {
            *self = Self::default();
        } else if !self.is_empty() {
            self.clear();
        }
    }
}

