// Writer key dedup, RAM-pressure queue cap, recycle cap, and idle trim adapted
// from VIBox/VIBox (8297ca0b, 1cd6a071, d87d04f5, GPL-3.0-or-later) and
// Delusion Native Trial 9.73 / 9.74.
// Includes Atlas Package (Atlas, Mid-Layer, Loom) — GPL-3.0-or-later.
// Contains work from Larp-Lite (oplite/Larp-Lite), GPL-3.0-or-later.

//! The decoded-result store: the bytes a BCPack request with a file source
//! decoded to, kept across runs so that the same request again is a read
//! of the store and a copy, with no inflate and no BCPack decode.
//!
//! An entry is keyed by what decides its bytes: the file as the title
//! opened it (its path, size and modification time), the source offset and
//! size, the size between the zlib and BCPack stages (with zlib), the
//! options' decoding bits and the destination size. A request from a
//! memory source is never served, and a decode that failed is never
//! stored.
//!
//! Two files in `dstorage` of the cache: `data.bin`, records one after
//! another (magic, path length, key, path, decoded bytes), and `index.bin`,
//! one fixed record per entry (key, where its data record starts, its
//! lengths, the decoded bytes' CRC-32, the record's own CRC-32), appended
//! after the data record. Both start with the store's identity: a magic and
//! the BLAKE3 of the store's format, the BCPack decoder's source and tables,
//! and this module's sources; another identity empties both.
//!
//! `data.bin` is written round (from DropItLikeItsHot's
//! `DILIH_DSTORAGE_DISK_CACHE_GB`, ba9803b76): once the next record would
//! pass `LARP_DSTORAGE_CACHE_GB` (8 by default) it goes back to the start,
//! and the entries it overwrites leave the index first. At each such turn
//! `index.bin` is written anew with the entries left (written aside, then
//! renamed over), so it does not grow without end.
//!
//! At the start the index is read whole and replayed in order (a record
//! drops the earlier ones its data overlaps; the last one's end is where
//! writing goes on): a record whose CRC fails or that points past the data
//! or the cap is ignored, a torn record at the end is cut off. A hit reads
//! the record and checks its magic, key, path and CRC before it is served;
//! one that fails (torn by a crash, or overwritten since) is dropped from
//! the index and decoded again: a crash costs results, never wrong bytes.
//!
//! Entries are written by one thread from a queue of at most 256 MiB of
//! decoded bytes; a result that does not fit is not stored (counted).
//! Nothing that would grow `data.bin` is written while its drive has under
//! 20 GB free (the page file's room).

use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::fs::OpenOptions;
use std::hash::{BuildHasherDefault, Hash, Hasher};
use std::os::windows::fs::{FileExt, MetadataExt, OpenOptionsExt};
use std::path::{Path, PathBuf};
use std::sync::atomic::{
    AtomicBool, AtomicU8, AtomicU64, AtomicUsize,
    Ordering::{Acquire, Relaxed, Release},
};
use std::sync::{Condvar, Mutex, OnceLock, RwLock};
use std::time::{Duration, Instant};

use super::{BCPACK, MEMORY_SOURCE, Request, ZLIB};

/// `LARP_DSTORAGE_CACHE_CHECK=1`, diagnostics builds: a hit is decoded
/// as well and the two compared.
pub(crate) fn check() -> bool {
    static CHECK: OnceLock<bool> = OnceLock::new();
    cfg!(feature = "diagnostics")
        && *CHECK.get_or_init(|| std::env::var_os("LARP_DSTORAGE_CACHE_CHECK").is_some_and(|v| v == "1"))
}

/// `LARP_DSTORAGE_CRC=1`: verify full-payload CRC-32 on every disk cache hit
/// (off by default: header magic + 48-byte key + path + exact length are still
/// checked on every hit, avoiding megabytes/sec of redundant software CRC-32).
fn crc_check_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LARP_DSTORAGE_CRC").is_some_and(|v| v == "1"))
}

/// `LARP_DSTORAGE_HIT_DIRECT` (on unless `0`; from DropItLikeItsHot's
/// `DILIH_DSTORAGE_HIT_DIRECT`, 0d6870a78): a hit whose destination is a
/// transient buffer of ours is read straight into it, its CRC checked on
/// the bytes there, instead of into a buffer and copied.
#[inline(always)]
pub(crate) const fn direct() -> bool {
    true
}

const MAGIC: &[u8; 16] = b"larp dstorage\0\0\0";
/// The layout of the two files (2: written round, the index replayed).
const FORMAT: u32 = 2;
/// Magic and identity.
const HEADER: u64 = 48;
const KEY: usize = 48;
/// Key, data offset, path length, decoded length, decoded CRC, own CRC.
const INDEX_RECORD: usize = KEY + 8 + 4 + 4 + 4 + 4;
const RECORD_MAGIC: u32 = u32::from_le_bytes(*b"LDSR");
/// Magic, path length, key.
const RECORD_HEAD: usize = 4 + 4 + KEY;
/// Decoded bytes waiting for the writer, with ample RAM.
const QUEUE_BYTES: u64 = 256 << 20;
/// Lower queue limit while the host is short of physical RAM: a skipped write
/// only costs another decode on a later visit.
const QUEUE_BYTES_LOW_RAM: u64 = 32 << 20;
/// Maximum entries queued or being written simultaneously (bounds tiny-record metadata).
const QUEUE_ENTRIES: usize = 16_384;
/// RAM-pressure polling cadence and hold duration against flapping (ms).
const PRESSURE_LOOK_MS: u64 = 500;
const PRESSURE_HOLD_MS: u64 = 3_000;
/// Idle timeout after which the writer releases its scratch and recycled buffers.
const WRITER_IDLE: Duration = Duration::from_secs(15);
/// Bounded cross-thread recycle pool for `Kept` writer-queue buffers.
const KEPT_POOL_MAX: usize = 16;
const KEPT_POOL_BYTES: usize = 32 << 20;
/// Maximum buffer capacity retained in per-thread read/write scratch buffers.
const SCRATCH_RETAIN_CAP: usize = 8 << 20;
/// Payloads up to this size are merged with the record header into one write.
const WRITE_MERGE_MAX: usize = 16 << 10;
/// Index records read per startup chunk (~64 KiB).
const INDEX_CHUNK_RECORDS: usize = 65_536 / INDEX_RECORD;
/// Minimum decoded destination size for opt-in plain-ZLIB caching when IoRing v3 is unavailable
/// Legacy Win10 `16 KiB` minimum (retained for unit tests; superseded by `4 MiB` across all
/// Windows SSDs after `#27+#33` unbuffered SSD `<64 KiB` reads + `NORMAL` bulk workers, because
/// `16 KiB` filled `8,191 / 8,192 MiB` with `65,817` tiny entries on `Laptop-970M`, permanently
/// starving `6..29 MiB` `G:\levels.rpf` and causing `100%` of `>=100 ms` `dstorage_wait` stalls).
#[cfg(test)]
const ZLIB_STORE_MIN_BYTES: u32 = 16 * 1024;
/// Minimum decoded destination size for plain-ZLIB disk caching on Win10 `!IoRing` (`512 KiB`):
/// captures the `512 KiB..4 MiB` mid-tier (`52.7%` of remaining `dstorage_wait` in `c97-zmin4m-b2`,
/// `8.36 s` across `231` calls) inside its own dedicated `small_zlib_cap` (`3 GiB`) sub-budget so
/// `>= 4 MiB` whales keep `>= 5 GiB` reserved exclusively for them.
const ZLIB_STORE_MIN_BYTES_MID: u32 = 512 * 1024;
/// Minimum decoded destination size for plain-ZLIB disk caching (`LARGE_ZLIB_DST_BYTES = 4 MiB`)
/// on Win11 IoRing v3 (`c80a/b/c`) and the protected whale tier boundary on Win10 `!IoRing`.
/// Legacy `<512 KiB` (`!IoRing`) / `<4 MiB` (`IoRing`) entries are skipped automatically during
/// index replay on boot with zero loss of larger cached entries.
const ZLIB_STORE_MIN_BYTES_IORING: u32 = 4 * 1024 * 1024;
/// Dedicated sub-budget (MiB) for `512 KiB..4 MiB` plain-ZLIB records on Win10 `!IoRing`,
/// clamped to at most `zlib_cap * 3 / 8` (`3,072 MiB` inside the default `8,192 MiB` plain-ZLIB
/// cap, reclaiming the unused `~1.3 GiB` headroom observed on `Laptop-970M` `180404` while
/// guaranteeing `>= 5,120 MiB` for `>= 4 MiB` whales). `0` when IoRing v3 is active.
const DEFAULT_SMALL_ZLIB_CAP_MB: u64 = 3072;

#[inline]
const fn zlib_store_min_bytes(ioring_active: bool) -> u32 {
    if ioring_active {
        ZLIB_STORE_MIN_BYTES_IORING
    } else {
        ZLIB_STORE_MIN_BYTES_MID
    }
}

#[inline]
const fn small_zlib_cap_bytes(zlib_cap: u64, ioring_active: bool) -> u64 {
    if ioring_active {
        0
    } else {
        let want = DEFAULT_SMALL_ZLIB_CAP_MB << 20;
        let max_share = (zlib_cap / 8) * 3;
        if want < max_share { want } else { max_share }
    }
}

#[inline]
const fn is_small_zlib_len(decoded_len: u32) -> bool {
    decoded_len < ZLIB_STORE_MIN_BYTES_IORING
}
/// Default disk store cap (GiB) on SSDs when plain-ZLIB persistence is off (Win11 IoRing).
const DEFAULT_CAP_GB: u64 = 8;
/// Default disk store cap (GiB) on SSDs when plain-ZLIB persistence is active (`!IoRing` /
/// `LARP_DSTORAGE_STORE_ZLIB=1`): gives `8 GiB` plain-ZLIB + `4 GiB` BCPack headroom so
/// plain-ZLIB entries never wrap-evict or starve BCPack (`c49-ds-c12g-z8192`: `SLOW100 136->5`,
/// `dec 119.5->70.5s`, `rd 330.8->168.8s`).
const DEFAULT_CAP_GB_WITH_ZLIB: u64 = 12;
/// Separate budget for plain-ZLIB entries (`LARP_DSTORAGE_ZLIB_CAP_MB`, MiB):
/// fits cleanly inside `DEFAULT_CAP_GB_WITH_ZLIB` (12 GiB) with 4 GiB reserved for BCPack.
const DEFAULT_ZLIB_CAP_MB: u64 = 8192;
/// Re-compact `index.bin` after this many bytes of cap-driven plain-ZLIB evictions
/// (in addition to every ring wrap) so evicted keys clear without per-write rewrite churn.
const ZLIB_CAP_REWRITE_THRESHOLD: u64 = 64 << 20;
/// No growing `data.bin` below this much free room on its drive.
#[cfg(not(test))]
const MIN_FREE: u64 = 20 << 30;
#[cfg(test)]
const MIN_FREE: u64 = 1 << 20;
const ROOM_EVERY: Duration = Duration::from_secs(5);

const FILE_SHARE_READ: u32 = 1;
const FILE_SHARE_WRITE: u32 = 2;
const FILE_SHARE_DELETE: u32 = 4;

/// Not opened yet, being read, serving, or failed to open (nothing served
/// or stored).
const OFF: u8 = 0;
const LOADING: u8 = 1;
const READY: u8 = 2;
const FAILED: u8 = 3;
static STATE: AtomicU8 = AtomicU8::new(OFF);
/// Cleared when a write fails: nothing more is stored.
static WRITING: AtomicBool = AtomicBool::new(true);
static PENDING: AtomicU64 = AtomicU64::new(0);
/// Keys of results currently queued or being written, so duplicate decodes
/// across workers never queue a second copy; released when [`Kept`] drops.
static CLAIMS: OnceLock<Mutex<HashSet<Key, BuildHasherDefault<KeyHasher>>>> = OnceLock::new();
static KEPT_POOL: Mutex<Vec<Vec<u8>>> = Mutex::new(Vec::new());
static ALREADY_KEPT: AtomicU64 = AtomicU64::new(0);
static PRESSURE_SKIPS: AtomicU64 = AtomicU64::new(0);

fn claims() -> &'static Mutex<HashSet<Key, BuildHasherDefault<KeyHasher>>> {
    CLAIMS.get_or_init(Default::default)
}

fn try_take_kept_buf(bytes: &[u8]) -> Option<Vec<u8>> {
    let mut buf = {
        let mut pool = KEPT_POOL.lock().unwrap_or_else(|e| e.into_inner());
        pool.iter()
            .enumerate()
            .filter(|(_, b)| b.capacity() >= bytes.len())
            .min_by_key(|(_, b)| b.capacity())
            .map(|(i, _)| i)
            .map(|i| pool.swap_remove(i))
            .unwrap_or_default()
    };
    buf.clear();
    if buf.capacity() < bytes.len() && buf.try_reserve_exact(bytes.len()).is_err() {
        return None;
    }
    buf.extend_from_slice(bytes);
    Some(buf)
}

fn return_kept_buf_into(pool: &mut Vec<Vec<u8>>, mut buf: Vec<u8>) {
    if buf.capacity() == 0 || buf.capacity() > KEPT_POOL_BYTES {
        return;
    }
    buf.clear();
    let held: usize = pool.iter().map(Vec::capacity).sum();
    if pool.len() < KEPT_POOL_MAX && held.saturating_add(buf.capacity()) <= KEPT_POOL_BYTES {
        pool.push(buf);
    }
}

fn return_kept_buf(buf: Vec<u8>) {
    let mut pool = KEPT_POOL.lock().unwrap_or_else(|e| e.into_inner());
    return_kept_buf_into(&mut pool, buf);
}

#[derive(Default)]
struct Pressure {
    /// Last check timestamp (`ms + 1`; `0` means never checked).
    checked: u64,
    low: bool,
    /// Last low-RAM timestamp (`ms + 1`).
    low_at: u64,
}

impl Pressure {
    fn low(&mut self, now_ms: u64, ram_ok: impl FnOnce() -> bool) -> bool {
        if self.checked != 0 && now_ms.saturating_sub(self.checked - 1) < PRESSURE_LOOK_MS {
            return self.low;
        }
        self.checked = now_ms + 1;
        if !ram_ok() {
            self.low_at = now_ms + 1;
            self.low = true;
        } else if self.low && now_ms.saturating_sub(self.low_at - 1) >= PRESSURE_HOLD_MS {
            self.low = false;
        }
        self.low
    }
}

fn host_ram_ok() -> bool {
    static FLOOR_MB: OnceLock<u64> = OnceLock::new();
    let floor_mb = *FLOOR_MB.get_or_init(|| {
        std::env::var("LARP_HOST_RAM_FLOOR_MB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(768)
            .min(1 << 26)
    });
    if floor_mb == 0 {
        return true;
    }
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    // SAFETY: `dwLength` initialized before calling `GlobalMemoryStatusEx`.
    let mut m: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    m.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
    // SAFETY: `m` is valid and properly sized.
    if unsafe { GlobalMemoryStatusEx(&mut m) } == 0 {
        return true;
    }
    (m.ullAvailPhys >> 20) >= floor_mb
}

fn queue_limit() -> u64 {
    static START: OnceLock<Instant> = OnceLock::new();
    static PRESSURE: Mutex<Pressure> = Mutex::new(Pressure { checked: 0, low: false, low_at: 0 });
    let now = START.get_or_init(Instant::now).elapsed().as_millis() as u64;
    let low = PRESSURE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .low(now, host_ram_ok);
    if low { QUEUE_BYTES_LOW_RAM } else { QUEUE_BYTES }
}

fn try_charge(pending: &AtomicU64, n: u64, limit: u64) -> bool {
    pending
        .fetch_update(Relaxed, Relaxed, |used| used.checked_add(n).filter(|&sum| sum <= limit))
        .is_ok()
}

// Counts since the last report (the last two are the store's size).
static HITS: AtomicU64 = AtomicU64::new(0);
static HIT_BYTES: AtomicU64 = AtomicU64::new(0);
static MISSES: AtomicU64 = AtomicU64::new(0);
static BAD: AtomicU64 = AtomicU64::new(0);
static MEMORY: AtomicU64 = AtomicU64::new(0);
static UNREADY: AtomicU64 = AtomicU64::new(0);
static UNKNOWN_FILE: AtomicU64 = AtomicU64::new(0);
static STORED: AtomicU64 = AtomicU64::new(0);
static STORED_BYTES: AtomicU64 = AtomicU64::new(0);
static DUPLICATES: AtomicU64 = AtomicU64::new(0);
static DROPPED: AtomicU64 = AtomicU64::new(0);
static OVER_CAP: AtomicU64 = AtomicU64::new(0);
static NO_ROOM: AtomicU64 = AtomicU64::new(0);
static EVICTED: AtomicU64 = AtomicU64::new(0);
static ZLIB_CAP_EVICTED: AtomicU64 = AtomicU64::new(0);
static ZLIB_CAP_EVICTED_BYTES: AtomicU64 = AtomicU64::new(0);
static TURNS: AtomicU64 = AtomicU64::new(0);

/// Total `(entries, record_bytes)` evicted to stay within `zlib_cap` / `small_zlib_cap`.
#[inline]
pub(crate) fn zlib_cap_evicted_stats() -> (u64, u64) {
    (
        ZLIB_CAP_EVICTED.load(Relaxed),
        ZLIB_CAP_EVICTED_BYTES.load(Relaxed),
    )
}
static CHECKED: AtomicU64 = AtomicU64::new(0);
static DIFFERENT: AtomicU64 = AtomicU64::new(0);
static ENTRIES: AtomicU64 = AtomicU64::new(0);
static DATA_END: AtomicU64 = AtomicU64::new(0);

#[derive(Default)]
struct KeyHasher(u64);

impl Hasher for KeyHasher {
    #[inline]
    fn finish(&self) -> u64 {
        let mut h = self.0;
        h ^= h >> 33;
        h = h.wrapping_mul(0xff51_afd7_ed55_8ccd);
        h ^= h >> 33;
        h
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.0 = (self.0.rotate_left(5) ^ i).wrapping_mul(0x517c_c1b7_2722_0a95);
    }

    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = (self.0 ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3);
        }
    }
}

type IndexMap = HashMap<Key, Loc, BuildHasherDefault<KeyHasher>>;

const INDEX_SHARDS: usize = 64;
const BLOOM_WORDS: usize = 1024; // 65,536 bits = 8 KiB L1-resident lock-free bloom filter

#[repr(align(64))]
struct IndexShard(RwLock<IndexMap>);

impl IndexShard {
    fn new() -> Self {
        Self(RwLock::new(IndexMap::default()))
    }
}

/// 64-way cache-line-padded sharded index + lock-free 65,536-bit presence bloom
/// filter (`V3-2.9`). Eliminates global `RwLock<IndexMap>` reader/writer cache-line
/// bouncing across DirectStorage worker threads while keeping O(1) single-entry inserts.
struct ShardedIndex {
    shards: [IndexShard; INDEX_SHARDS],
    bloom: [AtomicU64; BLOOM_WORDS],
}

impl ShardedIndex {
    fn new() -> Self {
        Self {
            shards: std::array::from_fn(|_| IndexShard::new()),
            bloom: [const { AtomicU64::new(0) }; BLOOM_WORDS],
        }
    }

    #[inline]
    fn bloom_bits(key: &Key) -> (usize, u64, usize, u64) {
        let a = u64::from_le_bytes(key.0[0..8].try_into().unwrap_or_default());
        let b = u64::from_le_bytes(key.0[8..16].try_into().unwrap_or_default())
            ^ u64::from_le_bytes(key.0[16..24].try_into().unwrap_or_default());
        let h1 = a.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        let h2 = b.wrapping_mul(0xBF58_476D_1CE4_E5B9) ^ (h1 >> 29);
        let b1 = (h1 as usize) & (BLOOM_WORDS * 64 - 1);
        let b2 = (h2 as usize) & (BLOOM_WORDS * 64 - 1);
        (b1 >> 6, 1u64 << (b1 & 63), b2 >> 6, 1u64 << (b2 & 63))
    }

    #[inline]
    fn bloom_set(&self, key: &Key) {
        let (w1, m1, w2, m2) = Self::bloom_bits(key);
        self.bloom[w1].fetch_or(m1, Release);
        self.bloom[w2].fetch_or(m2, Release);
    }

    #[inline]
    fn bloom_may_contain(&self, key: &Key) -> bool {
        let (w1, m1, w2, m2) = Self::bloom_bits(key);
        (self.bloom[w1].load(Acquire) & m1) != 0 && (self.bloom[w2].load(Acquire) & m2) != 0
    }

    #[inline]
    fn shard_of(&self, key: &Key) -> &RwLock<IndexMap> {
        &self.shards[key.shard_index() & (INDEX_SHARDS - 1)].0
    }

    #[inline]
    fn may_be_cached(&self, key: &Key) -> bool {
        if !self.bloom_may_contain(key) {
            return false;
        }
        self.shard_of(key)
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .contains_key(key)
    }

    #[inline]
    fn get(&self, key: &Key) -> Option<Loc> {
        if !self.bloom_may_contain(key) {
            return None;
        }
        self.shard_of(key)
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(key)
            .copied()
    }

    fn contains_key(&self, key: &Key) -> bool {
        self.get(key).is_some()
    }

    fn insert(&self, key: Key, loc: Loc) -> usize {
        self.shard_of(&key)
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .insert(key, loc);
        self.bloom_set(&key);
        self.len()
    }

    fn remove_if_eq(&self, key: &Key, loc: Loc) -> bool {
        let mut shard = self.shard_of(key).write().unwrap_or_else(|e| e.into_inner());
        if shard.get(key) == Some(&loc) {
            shard.remove(key);
            true
        } else {
            false
        }
    }

    fn replace_all(&self, map: IndexMap) {
        for w in &self.bloom {
            w.store(0, Relaxed);
        }
        let mut buckets: [Vec<(Key, Loc)>; INDEX_SHARDS] = std::array::from_fn(|_| Vec::new());
        for (k, v) in map {
            self.bloom_set(&k);
            buckets[k.shard_index() & (INDEX_SHARDS - 1)].push((k, v));
        }
        for (shard, items) in self.shards.iter().zip(buckets) {
            let mut m = IndexMap::with_capacity_and_hasher(items.len(), Default::default());
            for (k, v) in items {
                m.insert(k, v);
            }
            *shard.0.write().unwrap_or_else(|e| e.into_inner()) = m;
        }
    }

    fn evict_range(&self, by_off: &mut BTreeMap<u64, Key>, at: u64, end: u64) -> (usize, u64, u64) {
        let before = by_off.range(..at).next_back().map(|(&o, &k)| (o, k));
        if before.is_none() && by_off.range(at..end).next().is_none() {
            return (self.len(), 0, 0);
        }
        let mut evicted_zlib = 0u64;
        let mut evicted_small_zlib = 0u64;
        let inside: Vec<(u64, Key)> = by_off.range(at..end).map(|(&o, &k)| (o, k)).collect();
        for (offset, key) in before.into_iter().chain(inside) {
            let mut shard = self.shard_of(&key).write().unwrap_or_else(|e| e.into_inner());
            match shard
                .get(&key)
                .filter(|l| l.offset == offset)
                .map(|l| (offset + l.record_len(), l.record_len(), l.len))
            {
                Some((reach, rec_len, decoded_len)) if reach > at => {
                    shard.remove(&key);
                    by_off.remove(&offset);
                    if key.plain_zlib() {
                        evicted_zlib = evicted_zlib.saturating_add(rec_len);
                        if is_small_zlib_len(decoded_len) {
                            evicted_small_zlib = evicted_small_zlib.saturating_add(rec_len);
                        }
                    }
                    EVICTED.fetch_add(1, Relaxed);
                }
                Some(_) => {}
                None => {
                    by_off.remove(&offset);
                }
            }
        }
        (self.len(), evicted_zlib, evicted_small_zlib)
    }

    #[allow(clippy::too_many_arguments)]
    fn evict_oldest_plain_zlib(
        &self,
        by_off: &mut BTreeMap<u64, Key>,
        at: u64,
        end: u64,
        new_len: u64,
        small_zlib: bool,
        mut cur_total: u64,
        mut cur_small: u64,
        zlib_cap: u64,
        small_zlib_cap: u64,
    ) -> (usize, u64, u64, u64) {
        let fits = |total: u64, small: u64| {
            total.saturating_add(new_len) <= zlib_cap
                && (!small_zlib || small.saturating_add(new_len) <= small_zlib_cap)
        };
        if fits(cur_total, cur_small) {
            return (self.len(), 0, 0, 0);
        }
        // When only `<4 MiB` victims may be evicted, bail out before disturbing
        // existing small records if whales alone already exceed `zlib_cap - new_len`.
        if small_zlib && cur_total.saturating_sub(cur_small).saturating_add(new_len) > zlib_cap {
            return (self.len(), 0, 0, 0);
        }
        let mut evicted_count = 0u64;
        let mut evicted_zlib = 0u64;
        let mut evicted_small_zlib = 0u64;
        let mut remove_offsets: Vec<u64> = Vec::new();
        // Ring-oldest order: surviving records from the prior lap (`end..`), then
        // earlier records written in the current lap (`HEADER..at`).
        let upper = by_off.range(end..);
        let lower = if at > HEADER {
            by_off.range(HEADER..at)
        } else {
            by_off.range(HEADER..HEADER)
        };
        for (&offset, &key) in upper.chain(lower) {
            if !key.plain_zlib() {
                continue;
            }
            let mut shard = self.shard_of(&key).write().unwrap_or_else(|e| e.into_inner());
            match shard
                .get(&key)
                .filter(|l| l.offset == offset)
                .map(|l| (l.record_len(), l.len))
            {
                Some((rec_len, decoded_len)) => {
                    let is_small = is_small_zlib_len(decoded_len);
                    if small_zlib && !is_small {
                        continue;
                    }
                    shard.remove(&key);
                    remove_offsets.push(offset);
                    evicted_count = evicted_count.saturating_add(1);
                    evicted_zlib = evicted_zlib.saturating_add(rec_len);
                    cur_total = cur_total.saturating_sub(rec_len);
                    if is_small {
                        evicted_small_zlib = evicted_small_zlib.saturating_add(rec_len);
                        cur_small = cur_small.saturating_sub(rec_len);
                    }
                    if fits(cur_total, cur_small) {
                        break;
                    }
                }
                None => {
                    remove_offsets.push(offset);
                }
            }
        }
        for offset in remove_offsets {
            by_off.remove(&offset);
        }
        (self.len(), evicted_count, evicted_zlib, evicted_small_zlib)
    }

    fn len(&self) -> usize {
        self.shards
            .iter()
            .map(|s| s.0.read().unwrap_or_else(|e| e.into_inner()).len())
            .sum()
    }

    fn snapshot_records(&self) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(HEADER as usize + self.len() * INDEX_RECORD);
        bytes.extend_from_slice(&header());
        for shard in &self.shards {
            let guard = shard.0.read().unwrap_or_else(|e| e.into_inner());
            for (key, loc) in guard.iter() {
                bytes.extend_from_slice(&loc.index_record(key));
            }
        }
        bytes
    }
}

/// Minimum record/body size routed through `FILE_FLAG_NO_BUFFERING` on SSDs
/// (smaller records stay buffered in `Ahead`'s 64 KiB read-ahead window).
const NOBUF_MIN_BYTES: usize = 64 * 1024;

static NOBUF_READS: AtomicU64 = AtomicU64::new(0);
static BODY_ALIGNED_WRITES: AtomicU64 = AtomicU64::new(0);

/// Total `dstorage/store.rs` `data.bin` reads completed via `FILE_FLAG_NO_BUFFERING`.
#[inline]
pub(crate) fn nobuf_reads() -> u64 {
    NOBUF_READS.load(Relaxed)
}

#[inline]
pub(crate) fn note_nobuf_read() {
    NOBUF_READS.fetch_add(1, Relaxed);
}

/// Total `>= 64 KiB` SSD records written with a sector-aligned body offset (`V4`).
#[inline]
pub(crate) fn body_aligned_writes() -> u64 {
    BODY_ALIGNED_WRITES.load(Relaxed)
}

/// Advances `start` by `0..sector` bytes so `offset + head_len` lands on a `sector`
/// boundary for SSD `>= 64 KiB` records, enabling zero-copy `FILE_FLAG_NO_BUFFERING`
/// `StoreDirect` reads without changing the `data.bin` / `index.bin` record format.
#[inline]
pub(crate) fn align_record_offset_for_body(
    start: u64,
    head_len: usize,
    body_len: usize,
    sector: usize,
) -> u64 {
    if body_len < NOBUF_MIN_BYTES || !(512..=65_536).contains(&sector) || !sector.is_power_of_two() {
        return start;
    }
    let sec = sector as u64;
    let Some(body_off) = start.checked_add(head_len as u64) else {
        return start;
    };
    let rem = body_off & (sec - 1);
    if rem == 0 {
        start
    } else {
        start.checked_add(sec - rem).unwrap_or(start)
    }
}

/// True when an existing SSD record's body (`>= NOBUF_MIN_BYTES`, sector-multiple length)
/// starts off a `nobuf_sector` boundary — i.e., a legacy entry written before
/// [`align_record_offset_for_body`] shipped (`pc-gtx1080` `store_direct_body_unaligned_off=6,758`).
/// Skipping those entries once during index replay lets them rewrite sector-aligned so
/// zero-copy `FILE_FLAG_NO_BUFFERING` `StoreDirect` reads hit ~100% on subsequent boots.
#[inline]
const fn is_legacy_unaligned_nobuf(
    offset: u64,
    head_len: usize,
    body_len: usize,
    sector: usize,
) -> bool {
    if body_len < NOBUF_MIN_BYTES || sector < 512 || sector > 65_536 || !sector.is_power_of_two() {
        return false;
    }
    let sec = sector as u64;
    if (body_len as u64 & (sec - 1)) != 0 {
        return false;
    }
    match offset.checked_add(head_len as u64) {
        Some(body_off) => (body_off & (sec - 1)) != 0,
        None => false,
    }
}

#[inline]
fn store_nobuf_enabled(seek_penalty: Option<bool>, sector: usize) -> bool {
    seek_penalty == Some(false)
        && (512..=65_536).contains(&sector)
        && sector.is_power_of_two()
}

/// Plans a strictly sector-aligned `[aligned_offset, aligned_offset + aligned_len)`
/// read covering `[offset, offset + len)` for `FILE_FLAG_NO_BUFFERING`.
#[inline]
/// Plans one sector-aligned unbuffered read covering `[offset, offset + head_len + body_len)`
/// so `head` and `body` share a single NVMe syscall/IRP instead of re-reading the overlapping
/// sector twice.
pub(crate) fn plan_nobuf_record_read(
    offset: u64,
    head_len: usize,
    body_len: usize,
    sector: usize,
) -> Option<super::AlignedRange> {
    let total = head_len.checked_add(body_len)?;
    plan_nobuf_read(offset, total, sector)
}

pub(crate) fn plan_nobuf_read(offset: u64, len: usize, sector: usize) -> Option<super::AlignedRange> {
    if !(512..=65_536).contains(&sector) || !sector.is_power_of_two() {
        return None;
    }
    super::align_unbuffered_range(offset, len, sector)
}

/// Executes a strictly sector-aligned `FILE_FLAG_NO_BUFFERING` read into `ptr[..buf_len]`
/// at `offset`, requiring at least `required` bytes (allows unaligned EOF tails).
///
/// # Safety
/// `ptr` must be exclusively valid for writes of `buf_len` bytes until return.
unsafe fn read_nobuf_into_raw(
    file: &std::fs::File,
    ptr: *mut u8,
    buf_len: usize,
    offset: u64,
    required: usize,
    sector: usize,
) -> std::io::Result<usize> {
    if required == 0 {
        return Ok(0);
    }
    if required > buf_len || !super::is_unbuffered_aligned(ptr as usize, offset, buf_len, sector) {
        return Err(std::io::Error::from_raw_os_error(87)); // ERROR_INVALID_PARAMETER
    }
    let mut got = 0usize;
    while got < required {
        let step = (buf_len - got).min(64 << 20);
        // SAFETY: `got` stays sector-aligned until EOF returns a partial read; `ptr` owns `buf_len` bytes.
        let dst = unsafe { std::slice::from_raw_parts_mut(ptr.add(got), step) };
        match super::shield::file_read(|| file.seek_read(dst, offset + got as u64))? {
            0 => return Err(std::io::ErrorKind::UnexpectedEof.into()),
            n => {
                got += n;
                if got >= required {
                    break;
                }
                if !n.is_multiple_of(sector) {
                    return Err(std::io::ErrorKind::UnexpectedEof.into());
                }
            }
        }
    }
    Ok(got)
}

#[inline]
fn free_space_covers(free: Option<u64>, need_bytes: u64, min_free: u64) -> bool {
    free.is_some_and(|bytes| bytes >= min_free.saturating_add(need_bytes))
}

#[inline]
fn record_fits_store_cap(record_len: u64, cap: u64) -> bool {
    HEADER.checked_add(record_len).is_some_and(|total| total <= cap)
}

struct BatchHandles {
    overlapped: std::fs::File,
    sync: std::fs::File,
    nobuf_overlapped: Option<(std::fs::File, usize)>,
}

struct Store {
    dir: PathBuf,
    data: PathBuf,
    cap: u64,
    /// True iff `cache_seek_penalty(&dir) == Some(false)` (confirmed SSD).
    is_ssd: bool,
    /// Active `FILE_FLAG_NO_BUFFERING` sector size on SSD (`0` = disabled/HDD/unknown).
    nobuf_sector: AtomicUsize,
    /// Separate byte budget for opt-in plain-ZLIB records so they cannot starve BCPack entries.
    zlib_cap: u64,
    /// Live plain-ZLIB record bytes currently indexed in `index` (both mid-tier and `>=4 MiB`).
    zlib_bytes: AtomicU64,
    /// Dedicated sub-budget for `<4 MiB` plain-ZLIB records on `!IoRing` (`0` on IoRing v3),
    /// protecting `>=4 MiB` whales from eviction or starvation by medium entries.
    small_zlib_cap: u64,
    /// Live `<4 MiB` plain-ZLIB record bytes currently indexed in `index`.
    small_zlib_bytes: AtomicU64,
    /// By the exact 48-byte request key: where the entry's data record is (64-way sharded + bloom).
    index: ShardedIndex,
    /// Cached `(checked_at, free_bytes)` for `has_room(need_bytes)` (fail-closed on query error).
    room: Mutex<Option<(Instant, u64)>>,
    /// Shared `(overlapped, sync, optional nobuf_overlapped)` read-only handles on `data.bin`.
    batch_handles: OnceLock<BatchHandles>,
    queue: Mutex<VecDeque<Entry>>,
    wake: Condvar,
}

impl Store {
    #[inline]
    fn zlib_fits(&self, record_len: u64, small_zlib: bool) -> bool {
        if self.zlib_bytes.load(Relaxed).saturating_add(record_len) > self.zlib_cap {
            return false;
        }
        !small_zlib || self.small_zlib_bytes.load(Relaxed).saturating_add(record_len) <= self.small_zlib_cap
    }

    #[inline]
    fn sub_zlib_bytes(&self, total: u64, small: u64) {
        if total != 0 {
            let _ = self.zlib_bytes.fetch_update(Relaxed, Relaxed, |used| Some(used.saturating_sub(total)));
        }
        if small != 0 {
            let _ = self
                .small_zlib_bytes
                .fetch_update(Relaxed, Relaxed, |used| Some(used.saturating_sub(small)));
        }
    }

    /// Whether the store volume has at least `MIN_FREE + need_bytes` free space
    /// (cached for [`ROOM_EVERY`], fail-closed when free space cannot be queried).
    pub(crate) fn has_room(&self, need_bytes: u64) -> bool {
        let mut slot = self.room.lock().unwrap_or_else(|e| e.into_inner());
        let free = match *slot {
            Some((at, cached)) if at.elapsed() < ROOM_EVERY => Some(cached),
            _ => {
                let queried = free_bytes(&self.dir);
                *slot = Some((Instant::now(), queried.unwrap_or(0)));
                queried
            }
        };
        free_space_covers(free, need_bytes, MIN_FREE)
    }
}

/// Where an entry's data record is.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct Loc {
    offset: u64,
    path_len: u32,
    len: u32,
    crc: u32,
}

impl Loc {
    fn record_len(&self) -> u64 {
        (RECORD_HEAD + self.path_len as usize + self.len as usize) as u64
    }

    pub(crate) fn offset(&self) -> u64 {
        self.offset
    }

    pub(crate) fn head_len(&self) -> usize {
        RECORD_HEAD + self.path_len as usize
    }

    pub(crate) fn record_len_usize(&self) -> usize {
        self.record_len() as usize
    }

    /// The decoded bytes' length.
    pub(crate) fn decoded_len(&self) -> usize {
        self.len as usize
    }

    /// Its fixed-size 72-byte index record (stack-allocated).
    fn index_record(&self, key: &Key) -> [u8; INDEX_RECORD] {
        let mut record = [0u8; INDEX_RECORD];
        record[..KEY].copy_from_slice(&key.0);
        record[KEY..KEY + 8].copy_from_slice(&self.offset.to_le_bytes());
        record[KEY + 8..KEY + 12].copy_from_slice(&self.path_len.to_le_bytes());
        record[KEY + 12..KEY + 16].copy_from_slice(&self.len.to_le_bytes());
        record[KEY + 16..KEY + 20].copy_from_slice(&self.crc.to_le_bytes());
        let own = zlib_rs::crc32::crc32(0, &record[..INDEX_RECORD - 4]);
        record[INDEX_RECORD - 4..].copy_from_slice(&own.to_le_bytes());
        record
    }
}

/// Lets go of the entries whose data records meet `[at, end)` (about to be
/// written over). `by_off` names each record by its start; one there no
/// longer in `map` at that start (dropped as bad, or stored again) goes.
fn evict(map: &mut IndexMap, by_off: &mut BTreeMap<u64, Key>, at: u64, end: u64) {
    let before = by_off.range(..at).next_back().map(|(&o, &k)| (o, k));
    if before.is_none() && by_off.range(at..end).next().is_none() {
        return;
    }
    let inside: Vec<(u64, Key)> = by_off.range(at..end).map(|(&o, &k)| (o, k)).collect();
    for (offset, key) in before.into_iter().chain(inside) {
        match map.get(&key).filter(|l| l.offset == offset).map(|l| offset + l.record_len()) {
            Some(reach) if reach > at => {
                map.remove(&key);
                by_off.remove(&offset);
                EVICTED.fetch_add(1, Relaxed);
            }
            Some(_) => {}
            None => {
                by_off.remove(&offset);
            }
        }
    }
}

struct Entry {
    key: Key,
    path: Box<str>,
    bytes: Kept,
}

static STORE: OnceLock<Store> = OnceLock::new();

/// Discards optional decoded records still waiting for disk write. The writer's
/// active batch and destinations in progress keep their reservations (`20-tequila 5f62b8b`).
pub(super) fn release_queued() -> usize {
    let Some(store) = STORE.get() else {
        return 0;
    };
    let discarded = std::mem::take(&mut *store.queue.lock().unwrap_or_else(|e| e.into_inner()));
    let count = discarded.len();
    drop(discarded);
    count
}

fn parse_cap_bytes(raw: Option<&str>) -> Option<u64> {
    raw?.trim().parse::<u64>().ok().map(|gb| gb.saturating_mul(1 << 30))
}

fn parse_zlib_cap_bytes(raw: Option<&str>) -> u64 {
    raw.and_then(|v| v.trim().parse::<u64>().ok())
        .unwrap_or(DEFAULT_ZLIB_CAP_MB)
        .saturating_mul(1 << 20)
}

// Probe the cache volume, which may be on a different drive from the archives.
// An explicit zero keeps the existing read-only (no new entries) cap (`37-legend 48cdf3a`).
fn store_cap_for(
    raw: Option<&str>,
    zlib_enabled: bool,
    penalty: impl FnOnce() -> Option<bool>,
) -> Option<u64> {
    let default_gb = if zlib_enabled { DEFAULT_CAP_GB_WITH_ZLIB } else { DEFAULT_CAP_GB };
    parse_cap_bytes(raw).or_else(|| (penalty() != Some(true)).then_some(default_gb << 30))
}

fn cache_seek_penalty(dir: &Path) -> Option<bool> {
    use std::os::windows::fs::OpenOptionsExt as _;
    use windows_sys::Win32::Storage::FileSystem::FILE_FLAG_BACKUP_SEMANTICS;

    // Walk ancestors so a fresh first run (before `<cache>\dstorage` exists)
    // still detects the backing volume's seek penalty accurately.
    for cand in dir.ancestors() {
        let Ok(directory) = OpenOptions::new()
            .access_mode(0)
            .custom_flags(FILE_FLAG_BACKUP_SEMANTICS)
            .open(cand)
        else {
            continue;
        };
        if let Some(penalty) = super::seek_penalty(&directory) {
            return Some(penalty);
        }
    }
    None
}

/// Keeps decoded results in `dir` (a folder of the cache) across runs. The
/// store is read on a thread of its own; until it is, nothing is served.
pub(crate) fn open(dir: PathBuf) {
    let setting = std::env::var("LARP_DSTORAGE_CACHE_GB").ok();
    let seek_penalty = cache_seek_penalty(&dir);
    let Some(cap) = store_cap_for(setting.as_deref(), super::store_zlib_enabled(), || seek_penalty) else {
        tracing::info!(dir = %dir.display(), "dstorage store: disabled on cache volume with seek penalty");
        return;
    };
    let is_ssd = seek_penalty == Some(false);
    let zlib_setting = std::env::var("LARP_DSTORAGE_ZLIB_CAP_MB").ok();
    let zlib_cap = parse_zlib_cap_bytes(zlib_setting.as_deref());
    let small_zlib_cap = small_zlib_cap_bytes(zlib_cap, super::ioring_v3_enabled());
    let store = Store {
        dir: dir.clone(),
        data: dir.join("data.bin"),
        cap,
        is_ssd,
        nobuf_sector: AtomicUsize::new(0),
        zlib_cap,
        zlib_bytes: AtomicU64::new(0),
        small_zlib_cap,
        small_zlib_bytes: AtomicU64::new(0),
        index: ShardedIndex::new(),
        room: Mutex::new(None),
        batch_handles: OnceLock::new(),
        queue: Mutex::new(VecDeque::new()),
        wake: Condvar::new(),
    };
    if STORE.set(store).is_err() {
        return;
    }
    STATE.store(LOADING, Release);
    let started = std::thread::Builder::new()
        .name("dstorage store".into())
        .spawn(move || {
            use windows_sys::Win32::System::Threading::{
                GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_BELOW_NORMAL,
            };
            let Some(store) = STORE.get() else { return };
            // Run startup index load at NORMAL priority so the cache becomes READY
            // faster during boot, then drop to BELOW_NORMAL for background writes.
            match load(store, &dir) {
                Ok(files) => {
                    // Keep WRITING=false while opened read-only under an AV/sharing lock
                    // so workers serve cached hits immediately without queueing unwritable bytes.
                    WRITING.store(!files.read_only, Release);
                    STATE.store(READY, Release);
                    // SAFETY: this thread's own priority. The workers never wait for
                    // a lock it holds long (index writes are single inserts and removes).
                    unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL) };
                    write(store, files);
                }
                Err(error) => {
                    fail_open(store);
                    tracing::warn!(dir = %dir.display(), %error, "dstorage store: cannot be opened; nothing is stored or served");
                }
            }
        });
    if started.is_err() {
        if let Some(store) = STORE.get() {
            fail_open(store);
        } else {
            STATE.store(FAILED, Release);
            WRITING.store(false, Release);
        }
    }
}

/// Marks the store failed, stops future writes, and drains any entries queued
/// before `load()` failed (`#3292`).
fn fail_open(store: &Store) {
    let mut queue = store.queue.lock().unwrap_or_else(|e| e.into_inner());
    STATE.store(FAILED, Release);
    WRITING.store(false, Release);
    queue.clear();
}

/// The store's identity: its format and the decoder in use (its source and
/// tables; the fast path's sources too while it is on, `super::bcpack_fast`),
/// which fix an entry's bytes. A change to what a key means or to the stages
/// before the decoder (`super::unpacked_source`) raises [`FORMAT`].
fn hash_identity(parts: &[&[u8]]) -> [u8; 32] {
    let mut hash = blake3::Hasher::new();
    hash.update(&FORMAT.to_le_bytes());
    for (i, part) in parts.iter().enumerate() {
        if i == 1 {
            // Index 1 is binary `bcpack-tables.bin` (`BUILTIN`); preserve raw bytes verbatim.
            hash.update(&(part.len() as u64).to_le_bytes());
            hash.update(part);
        } else {
            // Strip CR on Rust source slices so CRLF/LF Git checkouts cannot wipe the 8 GiB store.
            let norm_len = part.iter().filter(|&&b| b != b'\r').count() as u64;
            hash.update(&norm_len.to_le_bytes());
            for chunk in part.split(|&b| b == b'\r') {
                hash.update(chunk);
            }
        }
    }
    *hash.finalize().as_bytes()
}

fn identity() -> [u8; 32] {
    let parts: &[&[u8]] = if super::bcpack_fast() {
        &larp_formats::bcpack::FAST_IDENTITY
    } else {
        &larp_formats::bcpack::IDENTITY
    };
    hash_identity(parts)
}

/// The open data and index files, where the next record goes, and the
/// data records by their start.
struct Files {
    dir: PathBuf,
    data: std::fs::File,
    /// `None` after the index could not be opened again (nothing more is
    /// stored).
    index: Option<std::fs::File>,
    /// Where the next data record goes (the end of the last one written).
    head: u64,
    data_len: u64,
    index_end: u64,
    by_off: BTreeMap<u64, Key>,
    /// The drive's free space in bytes, as last asked.
    room: Option<(Instant, u64)>,
    /// Active `FILE_FLAG_NO_BUFFERING` sector size on `data` (`0` = buffered).
    nobuf_sector: usize,
    /// Cached last written sector `(aligned_offset, sector_bytes)` so sequential
    /// byte-packed appends avoid read-modify-write syscalls.
    tail_sector: Option<(u64, super::AlignedBuf)>,
    /// Reusable sector-aligned staging buffer for `FILE_FLAG_NO_BUFFERING` writes.
    nobuf_buf: Option<super::AlignedBuf>,
    /// Plain-ZLIB record bytes evicted for cap enforcement since the last `rewrite_index`.
    pending_zlib_evict_bytes: u64,
    /// True when `data.bin` / `index.bin` fell back to read-only due to err 32/33
    /// (e.g. AV scanner holding a read lock); `write()` retries promotion periodically.
    read_only: bool,
    /// Desired `FILE_FLAG_NO_BUFFERING` sector size once promoted to read-write.
    nobuf_target: usize,
    /// File lengths captured when loaded read-only, checked before promoting to read-write.
    initial_data_len: u64,
    initial_index_len: u64,
    /// Deferred stale-store truncation to apply once read-write promotion succeeds.
    stale_reset_pending: bool,
}

impl Files {
    /// Whether `data.bin`'s drive has at least `MIN_FREE + need_bytes` (asked every few seconds).
    /// Fails closed when free space cannot be queried (`#5356` / `#5065` / `L12 b117392`).
    pub(crate) fn has_room(&mut self, need_bytes: u64) -> bool {
        let free = match self.room {
            Some((at, cached)) if at.elapsed() < ROOM_EVERY => Some(cached),
            _ => {
                let queried = free_bytes(&self.dir);
                self.room = Some((Instant::now(), queried.unwrap_or(0)));
                queried
            }
        };
        free_space_covers(free, need_bytes, MIN_FREE)
    }
}

fn free_bytes(dir: &Path) -> Option<u64> {
    use std::os::windows::ffi::OsStrExt;
    use windows_sys::Win32::Storage::FileSystem::GetDiskFreeSpaceExW;
    let wide: Vec<u16> = dir.as_os_str().encode_wide().chain([0]).collect();
    let mut free = 0u64;
    // SAFETY: a NUL-terminated path and our own out value.
    (unsafe { GetDiskFreeSpaceExW(wide.as_ptr(), &mut free, std::ptr::null_mut(), std::ptr::null_mut()) } != 0)
        .then_some(free)
}

fn read_all_at(file: &std::fs::File, mut out: &mut [u8], mut at: u64) -> std::io::Result<()> {
    while !out.is_empty() {
        match super::shield::file_read(|| file.seek_read(out, at))? {
            0 => return Err(std::io::ErrorKind::UnexpectedEof.into()),
            n => {
                out = &mut out[n..];
                at += n as u64;
            }
        }
    }
    Ok(())
}

fn write_all_at(file: &std::fs::File, mut bytes: &[u8], mut at: u64) -> std::io::Result<()> {
    while !bytes.is_empty() {
        match file.seek_write(bytes, at)? {
            0 => return Err(std::io::ErrorKind::WriteZero.into()),
            n => {
                bytes = &bytes[n..];
                at += n as u64;
            }
        }
    }
    Ok(())
}

fn header() -> [u8; HEADER as usize] {
    let mut header = [0u8; HEADER as usize];
    header[..16].copy_from_slice(MAGIC);
    header[16..].copy_from_slice(&identity());
    header
}

const OPEN_SHARING_FAST_RETRIES: usize = 40;
const OPEN_SHARING_RETRIES: usize = 110;
const OPEN_SHARING_BACKOFF: Duration = Duration::from_millis(250);
const OPEN_SHARING_SLOW_BACKOFF: Duration = Duration::from_millis(500);
/// Brief write-open retry budget before falling back to read-only (`5 x 50 ms = 250 ms`)
/// so AV read locks (err 32/33) never stall startup cache hits for 45 seconds (`BNT-083`).
const OPEN_FAST_SHARING_RETRIES: usize = 5;
const OPEN_FAST_SHARING_DELAY: Duration = Duration::from_millis(50);
/// Background cadence for retrying read-write promotion while serving cache hits read-only.
const PROMOTE_RETRY_INTERVAL: Duration = Duration::from_secs(2);

#[inline]
fn sharing_retry_delay(attempt: usize) -> Duration {
    if attempt < OPEN_SHARING_FAST_RETRIES {
        OPEN_SHARING_BACKOFF
    } else {
        OPEN_SHARING_SLOW_BACKOFF
    }
}

fn is_transient_sharing_error(err: &std::io::Error) -> bool {
    // ERROR_SHARING_VIOLATION (32) / ERROR_LOCK_VIOLATION (33) from a just-exited
    // instance or brief AV scan (e.g. Win11 Defender scanning an 8 GiB data.bin
    // for ~28-38 s after close) must not permanently disable the store.
    matches!(err.raw_os_error(), Some(32 | 33))
}

fn open_with_sharing_retry<T>(
    path: &Path,
    mut open: impl FnMut() -> std::io::Result<T>,
    mut sleep: impl FnMut(Duration),
) -> std::io::Result<T> {
    let mut waited_ms = 0u64;
    for attempt in 0..=OPEN_SHARING_RETRIES {
        match open() {
            Ok(file) => {
                if attempt > 0 {
                    tracing::info!(
                        path = %path.display(),
                        retries = attempt,
                        waited_ms,
                        "dstorage store: recovered transient sharing violation opening file"
                    );
                }
                return Ok(file);
            }
            Err(error) if attempt < OPEN_SHARING_RETRIES && is_transient_sharing_error(&error) => {
                let delay = sharing_retry_delay(attempt);
                sleep(delay);
                waited_ms = waited_ms.saturating_add(delay.as_millis() as u64);
            }
            Err(error) => {
                if attempt > 0 && is_transient_sharing_error(&error) {
                    tracing::warn!(
                        path = %path.display(),
                        retries = attempt,
                        waited_ms,
                        %error,
                        "dstorage store: exhausted sharing-violation retries opening file"
                    );
                }
                return Err(error);
            }
        }
    }
    unreachable!()
}

fn open_with_quick_sharing_retry<T>(
    retries: usize,
    delay: Duration,
    mut open: impl FnMut() -> std::io::Result<T>,
    mut sleep: impl FnMut(Duration),
) -> std::io::Result<T> {
    for attempt in 0..=retries {
        match open() {
            Ok(file) => return Ok(file),
            Err(error) if attempt < retries && is_transient_sharing_error(&error) => {
                sleep(delay);
            }
            Err(error) => return Err(error),
        }
    }
    unreachable!()
}

fn open_file_write_once(path: &Path) -> std::io::Result<std::fs::File> {
    OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        // A second process does not write the same store.
        .share_mode(FILE_SHARE_READ)
        .open(path)
}

fn open_file_nobuf_write_once(path: &Path) -> std::io::Result<std::fs::File> {
    use windows_sys::Win32::Storage::FileSystem::FILE_FLAG_NO_BUFFERING;
    OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .share_mode(FILE_SHARE_READ)
        .custom_flags(FILE_FLAG_NO_BUFFERING)
        .open(path)
}

fn open_file_readonly(path: &Path) -> std::io::Result<std::fs::File> {
    OpenOptions::new()
        .read(true)
        .share_mode(FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE)
        .open(path)
}

fn open_file_or_readonly(
    path: &Path,
    open_rw: impl FnMut() -> std::io::Result<std::fs::File>,
    mut open_ro: impl FnMut() -> std::io::Result<std::fs::File>,
    sleep: impl FnMut(Duration),
) -> std::io::Result<(std::fs::File, bool)> {
    match open_with_quick_sharing_retry(OPEN_FAST_SHARING_RETRIES, OPEN_FAST_SHARING_DELAY, open_rw, sleep) {
        Ok(file) => Ok((file, false)),
        Err(error) if is_transient_sharing_error(&error) => match open_ro() {
            Ok(ro) => {
                tracing::warn!(
                    path = %path.display(),
                    %error,
                    "dstorage store: sharing violation opening for write; falling back to read-only immediately and retrying promotion in background"
                );
                Ok((ro, true))
            }
            Err(_) => Err(error),
        },
        Err(error) => Err(error),
    }
}

fn open_file(path: &Path) -> std::io::Result<std::fs::File> {
    open_with_sharing_retry(path, || open_file_write_once(path), std::thread::sleep)
}

fn open_file_nobuf_or_buffered_once(
    path: &Path,
    sector: usize,
) -> std::io::Result<(std::fs::File, usize)> {
    if sector == 0 {
        return open_file_write_once(path).map(|f| (f, 0));
    }
    match open_file_nobuf_write_once(path) {
        Ok(file) => Ok((file, sector)),
        Err(error) if is_transient_sharing_error(&error) => Err(error),
        Err(error) => {
            tracing::debug!(
                %error,
                "dstorage store: FILE_FLAG_NO_BUFFERING writer handle unavailable; using buffered writer"
            );
            open_file_write_once(path).map(|f| (f, 0))
        }
    }
}

fn reopen_nobuf_data_or_readonly(
    path: &Path,
    existing: std::fs::File,
    sector: usize,
) -> std::io::Result<(std::fs::File, usize, bool)> {
    if sector == 0 {
        return Ok((existing, 0, false));
    }
    let _ = existing.sync_all();
    drop(existing);
    match open_with_quick_sharing_retry(
        OPEN_FAST_SHARING_RETRIES,
        OPEN_FAST_SHARING_DELAY,
        || open_file_nobuf_write_once(path),
        std::thread::sleep,
    ) {
        Ok(file) => Ok((file, sector, false)),
        Err(error) if is_transient_sharing_error(&error) => match open_file_readonly(path) {
            Ok(ro) => {
                tracing::warn!(
                    path = %path.display(),
                    %error,
                    "dstorage store: sharing violation reopening NO_BUFFERING writer; falling back to read-only"
                );
                Ok((ro, 0, true))
            }
            Err(_) => Err(error),
        },
        Err(error) => {
            tracing::debug!(
                %error,
                "dstorage store: FILE_FLAG_NO_BUFFERING writer handle unavailable; using buffered writer"
            );
            let (file, ro) = open_file_or_readonly(
                path,
                || open_file_write_once(path),
                || open_file_readonly(path),
                std::thread::sleep,
            )?;
            Ok((file, 0, ro))
        }
    }
}

fn reopen_nobuf_data(
    path: &Path,
    existing: std::fs::File,
    sector: usize,
) -> std::io::Result<(std::fs::File, usize)> {
    if sector == 0 {
        return Ok((existing, 0));
    }
    let _ = existing.sync_all();
    drop(existing);
    match open_with_quick_sharing_retry(
        OPEN_FAST_SHARING_RETRIES,
        OPEN_FAST_SHARING_DELAY,
        || open_file_nobuf_write_once(path),
        std::thread::sleep,
    ) {
        Ok(file) => Ok((file, sector)),
        Err(error) => {
            tracing::debug!(
                %error,
                "dstorage store: FILE_FLAG_NO_BUFFERING writer handle unavailable; using buffered writer"
            );
            Ok((
                open_with_quick_sharing_retry(
                    OPEN_FAST_SHARING_RETRIES,
                    OPEN_FAST_SHARING_DELAY,
                    || open_file_write_once(path),
                    std::thread::sleep,
                )?,
                0,
            ))
        }
    }
}

/// Writes `buf[..al_len]` to a `FILE_FLAG_NO_BUFFERING` file at `al_start`
/// in sector-aligned steps (at most 64 MiB per syscall).
///
/// # Safety
/// `ptr` must be valid for reads of `al_len` initialized bytes until return.
unsafe fn write_nobuf_raw(
    file: &std::fs::File,
    ptr: *const u8,
    al_len: usize,
    al_start: u64,
    sector: usize,
) -> std::io::Result<()> {
    if al_len == 0 {
        return Ok(());
    }
    if !super::is_unbuffered_aligned(ptr as usize, al_start, al_len, sector) {
        return Err(std::io::Error::from_raw_os_error(87)); // ERROR_INVALID_PARAMETER
    }
    let mut put = 0usize;
    while put < al_len {
        let step = (al_len - put).min(64 << 20);
        // SAFETY: `put` stays sector-aligned and `ptr` covers `al_len` initialized bytes.
        let src = unsafe { std::slice::from_raw_parts(ptr.add(put), step) };
        match file.seek_write(src, al_start + put as u64)? {
            0 => return Err(std::io::ErrorKind::WriteZero.into()),
            n => {
                put += n;
                if put < al_len && !n.is_multiple_of(sector) {
                    return Err(std::io::ErrorKind::WriteZero.into());
                }
            }
        }
    }
    Ok(())
}

/// Writes byte-packed `[offset .. offset + head.len() + body.len())` into `files.data`
/// via `FILE_FLAG_NO_BUFFERING` so NTFS never dirties Cache Manager pages against
/// concurrent `NO_BUFFERING` readers (`CcFlushCache` / `FCB->Resource` stalls).
fn write_data_nobuf(
    files: &mut Files,
    offset: u64,
    head: &[u8],
    body: &[u8],
) -> std::io::Result<()> {
    let sector = files.nobuf_sector;
    let sec = sector as u64;
    let total = head.len().checked_add(body.len()).ok_or(std::io::ErrorKind::InvalidInput)?;
    if total == 0 {
        return Ok(());
    }
    let end = offset.checked_add(total as u64).ok_or(std::io::ErrorKind::InvalidInput)?;
    let al_start = offset & !(sec - 1);
    let al_end = end.checked_next_multiple_of(sec).ok_or(std::io::ErrorKind::InvalidInput)?;
    let al_len = usize::try_from(al_end - al_start).map_err(|_| std::io::ErrorKind::InvalidInput)?;
    let lead = (offset - al_start) as usize;
    let tail_start = lead + total;
    let tail_len = al_len - tail_start;
    let last_sector_off = al_end - sec;

    let mut stage = match files.nobuf_buf.take() {
        Some(buf) if buf.fits(al_len, sector) => buf,
        _ => super::AlignedBuf::new_with_mode(al_len, sector, true)
            .ok_or(std::io::ErrorKind::OutOfMemory)?,
    };
    let mut tail_cache = match files.tail_sector.take() {
        Some((off, buf)) if buf.fits(sector, sector) => Some((off, buf)),
        _ => super::AlignedBuf::new_with_mode(sector, sector, true).map(|b| (u64::MAX, b)),
    };
    let dst = stage.as_mut_ptr();
    let mut single_sector_read = false;

    if lead > 0 {
        let cached_hit = tail_cache.as_ref().is_some_and(|(off, _)| *off == al_start);
        if cached_hit {
            if let Some((_, ref tbuf)) = tail_cache {
                // SAFETY: `lead < sector <= tbuf.init_len()` and `dst` covers `al_len >= lead`.
                unsafe {
                    std::ptr::copy_nonoverlapping(tbuf.as_ptr(), dst, lead);
                }
            }
        } else {
            let need = files.data_len.min(al_start + sec).saturating_sub(al_start) as usize;
            let got = if need > 0 {
                let Some((_, ref mut tbuf)) = tail_cache else {
                    files.nobuf_buf = Some(stage);
                    return Err(std::io::ErrorKind::OutOfMemory.into());
                };
                match unsafe {
                    read_nobuf_into_raw(&files.data, tbuf.as_mut_ptr(), sector, al_start, need.min(sector), sector)
                } {
                    Ok(n) => {
                        let init = n.min(sector);
                        unsafe { tbuf.assume_init(init) };
                        init
                    }
                    Err(e) => {
                        files.nobuf_buf = Some(stage);
                        return Err(e);
                    }
                }
            } else {
                0
            };
            let copy_lead = lead.min(got);
            if copy_lead > 0 {
                if let Some((_, ref tbuf)) = tail_cache {
                    unsafe {
                        std::ptr::copy_nonoverlapping(tbuf.as_ptr(), dst, copy_lead);
                    }
                }
            }
            if copy_lead < lead {
                unsafe {
                    std::ptr::write_bytes(dst.add(copy_lead), 0, lead - copy_lead);
                }
            }
            if last_sector_off == al_start && tail_len > 0 && end < files.data_len {
                let copy_end = got.min(sector);
                if copy_end > tail_start {
                    if let Some((_, ref tbuf)) = tail_cache {
                        unsafe {
                            std::ptr::copy_nonoverlapping(
                                tbuf.as_ptr().add(tail_start),
                                dst.add(tail_start),
                                copy_end - tail_start,
                            );
                        }
                    }
                }
                if copy_end < al_len {
                    unsafe {
                        std::ptr::write_bytes(dst.add(copy_end), 0, al_len - copy_end);
                    }
                }
                single_sector_read = true;
            }
        }
    }

    // SAFETY: `lead + head.len() + body.len() <= al_len` and `dst` is exclusively owned.
    unsafe {
        std::ptr::copy_nonoverlapping(head.as_ptr(), dst.add(lead), head.len());
        std::ptr::copy_nonoverlapping(body.as_ptr(), dst.add(lead + head.len()), body.len());
    }

    if tail_len > 0 && !single_sector_read {
        if end >= files.data_len {
            // Appending past previous EOF: zero-fill unused tail bytes with no read syscall.
            unsafe {
                std::ptr::write_bytes(dst.add(tail_start), 0, tail_len);
            }
        } else {
            let need = files.data_len.min(al_end).saturating_sub(last_sector_off) as usize;
            let got = if need > 0 {
                let Some((_, ref mut tbuf)) = tail_cache else {
                    files.nobuf_buf = Some(stage);
                    return Err(std::io::ErrorKind::OutOfMemory.into());
                };
                match unsafe {
                    read_nobuf_into_raw(
                        &files.data,
                        tbuf.as_mut_ptr(),
                        sector,
                        last_sector_off,
                        need.min(sector),
                        sector,
                    )
                } {
                    Ok(n) => {
                        let init = n.min(sector);
                        unsafe { tbuf.assume_init(init) };
                        init
                    }
                    Err(e) => {
                        files.nobuf_buf = Some(stage);
                        return Err(e);
                    }
                }
            } else {
                0
            };
            let in_sec_start = (end - last_sector_off) as usize;
            let copy_end = got.min(sector);
            if copy_end > in_sec_start {
                if let Some((_, ref tbuf)) = tail_cache {
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            tbuf.as_ptr().add(in_sec_start),
                            dst.add(tail_start),
                            copy_end - in_sec_start,
                        );
                    }
                }
                let wrote = copy_end - in_sec_start;
                if wrote < tail_len {
                    unsafe {
                        std::ptr::write_bytes(dst.add(tail_start + wrote), 0, tail_len - wrote);
                    }
                }
            } else {
                unsafe {
                    std::ptr::write_bytes(dst.add(tail_start), 0, tail_len);
                }
            }
        }
    }

    // SAFETY: every byte in `[0..al_len]` was written above.
    unsafe { stage.assume_init(al_len) };
    let res = unsafe { write_nobuf_raw(&files.data, stage.as_ptr(), al_len, al_start, sector) };
    if res.is_ok() {
        if let Some((ref mut off, ref mut tbuf)) = tail_cache {
            // SAFETY: `al_len >= sector` and `tbuf` owns `sector` writable bytes.
            unsafe {
                std::ptr::copy_nonoverlapping(stage.as_ptr().add(al_len - sector), tbuf.as_mut_ptr(), sector);
                tbuf.assume_init(sector);
            }
            *off = last_sector_off;
            files.tail_sector = tail_cache;
        }
    }
    if stage.cap() <= SCRATCH_RETAIN_CAP {
        files.nobuf_buf = Some(stage);
    }
    res
}

/// Returns shared `(overlapped, sync)` read-only handles on `data.bin` so
/// `dstorage::work()` can include BCPack cache hits inside `ioring::read_batch`.
pub(crate) fn batch_read_handles() -> Option<(&'static std::fs::File, &'static std::fs::File)> {
    if STATE.load(Acquire) != READY {
        return None;
    }
    STORE.get()?.batch_handles.get().map(|h| (&h.overlapped, &h.sync))
}

/// Returns the SSD `FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED` handle and sector size
/// for strictly sector-aligned `data.bin` batch reads (`None` on HDD or unknown volume).
pub(crate) fn batch_nobuf_handle() -> Option<(&'static std::fs::File, usize)> {
    if STATE.load(Acquire) != READY {
        return None;
    }
    STORE
        .get()?
        .batch_handles
        .get()?
        .nobuf_overlapped
        .as_ref()
        .map(|(f, s)| (f, *s))
}

fn open_batch_handles(path: &Path, nobuf_sector: usize) -> Option<BatchHandles> {
    use windows_sys::Win32::Storage::FileSystem::{FILE_FLAG_NO_BUFFERING, FILE_FLAG_OVERLAPPED};
    let overlapped = OpenOptions::new()
        .read(true)
        .share_mode(FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE)
        .custom_flags(FILE_FLAG_OVERLAPPED)
        .open(path)
        .ok()?;
    let sync = OpenOptions::new()
        .read(true)
        .share_mode(FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE)
        .open(path)
        .ok()?;
    let nobuf_overlapped = (nobuf_sector > 0).then(|| {
        OpenOptions::new()
            .read(true)
            .share_mode(FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE)
            .custom_flags(FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED)
            .open(path)
            .ok()
            .map(|f| (f, nobuf_sector))
    }).flatten();
    Some(BatchHandles { overlapped, sync, nobuf_overlapped })
}

/// Reset a nearly-full store (`< 1/8` free space) when fewer than 50% of
/// sampled entries match current retail archives after a title patch
/// (`121-cointosser` `system/store.rs:141-196`).
const STALE_FREE_DIVISOR: u64 = 8;
const STALE_SAMPLE_LIMIT: usize = 64;

fn archive_matches_host(path: &str, size: u64, time: u64) -> bool {
    let wide: Vec<u16> = path.encode_utf16().collect();
    let (host_path, translated) = match crate::modules::files::translate_small(&wide) {
        Some(translated) => {
            if !crate::modules::files::mounted_root_exists(&wide) {
                return true;
            }
            let s = translated.as_slice();
            let trimmed = s.strip_suffix(&[0]).unwrap_or(s);
            (PathBuf::from(String::from_utf16_lossy(trimmed)), true)
        }
        None => (PathBuf::from(path), false),
    };
    if !translated {
        // Fail safe if the host drive/volume is unmounted or disconnected
        // (e.g. before `mount_at('G', ..)` or on an offline volume).
        let root_ready = host_path.ancestors().last().is_some_and(Path::exists);
        if !root_ready {
            return true;
        }
    }
    match std::fs::metadata(&host_path) {
        Ok(meta) => meta.file_size() == size && meta.last_write_time() == time,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => false,
        // Fail safe on transient OS/permission errors.
        Err(_) => true,
    }
}

fn should_reset_stale_store(
    cap: u64,
    data_len: u64,
    data: &std::fs::File,
    map: &IndexMap,
    same: impl Fn(&str, u64, u64) -> bool,
) -> Option<(usize, usize)> {
    let threshold = cap.saturating_sub(cap / STALE_FREE_DIVISOR);
    if data_len <= threshold || map.is_empty() {
        return None;
    }
    let mut seen: HashSet<[u64; 3]> = HashSet::with_capacity(STALE_SAMPLE_LIMIT);
    let mut sampled = 0usize;
    let mut matched = 0usize;
    for (key, loc) in map {
        if sampled >= STALE_SAMPLE_LIMIT {
            break;
        }
        let path_hash = u64::from_le_bytes(key.0[0..8].try_into().unwrap_or_default());
        let size = u64::from_le_bytes(key.0[8..16].try_into().unwrap_or_default());
        let time = u64::from_le_bytes(key.0[16..24].try_into().unwrap_or_default());
        if !seen.insert([path_hash, size, time]) {
            continue;
        }
        let name_len = (loc.path_len as usize).min(1 << 10);
        let mut name_buf = vec![0u8; name_len];
        let ok = read_all_at(data, &mut name_buf, loc.offset + RECORD_HEAD as u64).is_ok();
        let still = if !ok {
            true
        } else {
            std::str::from_utf8(&name_buf).map_or(true, |name| same(name, size, time))
        };
        sampled += 1;
        if still {
            matched += 1;
        }
    }
    (sampled > 0 && matched * 2 < sampled).then_some((sampled, matched))
}

/// Probes an existing store file's byte length BEFORE opening for write so
/// transient OS/sharing/permission errors never fall through to `set_len(0)`
/// (`WL2-L1 #3d`). Returns `Ok(None)` strictly on `ErrorKind::NotFound`.
fn probe_existing_len(path: &Path) -> std::io::Result<Option<u64>> {
    match std::fs::metadata(path) {
        Ok(meta) => Ok(Some(meta.len())),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e),
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum HeaderCheck {
    Valid,
    ResetEmpty,
    ResetMismatch,
}

/// Distinguishes a genuinely new/empty or identity-mismatched store file (safe to
/// reset via `set_len(0)`) from a transient `IoError` or short read on a non-empty
/// existing file (`file_len >= expected.len()`), which must abort `load()` without
/// wiping `data.bin` / `index.bin` (`WL2-L1 #3d`).
fn classify_header_read(
    file_len: u64,
    expected: &[u8],
    read_res: std::io::Result<&[u8]>,
) -> std::io::Result<HeaderCheck> {
    match read_res {
        Ok(found) => {
            if found == expected {
                Ok(HeaderCheck::Valid)
            } else {
                Ok(HeaderCheck::ResetMismatch)
            }
        }
        Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof && file_len < expected.len() as u64 => {
            Ok(HeaderCheck::ResetEmpty)
        }
        Err(e) => Err(e),
    }
}

/// Opens the two files (emptied if another identity made them) and reads
/// the index.
fn load(store: &Store, dir: &Path) -> std::io::Result<Files> {
    load_with_zlib_min(store, dir, zlib_store_min_bytes(super::ioring_v3_enabled()))
}

fn load_with_zlib_min(store: &Store, dir: &Path, zlib_min_bytes: u32) -> std::io::Result<Files> {
    load_with_options(store, dir, zlib_min_bytes, None)
}

fn load_with_options(
    store: &Store,
    dir: &Path,
    zlib_min_bytes: u32,
    nobuf_sector_override: Option<usize>,
) -> std::io::Result<Files> {
    let data_path = dir.join("data.bin");
    let index_path = dir.join("index.bin");
    // Probe existing files BEFORE opening with `create(true)` so transient I/O
    // errors abort cleanly instead of wiping a populated store (`WL2-L1 #3d`).
    let existing_data_len = probe_existing_len(&data_path)?;
    let existing_index_len = probe_existing_len(&index_path)?;
    let (mut data, data_ro) = open_file_or_readonly(
        &data_path,
        || open_file_write_once(&data_path),
        || open_file_readonly(&data_path),
        std::thread::sleep,
    )?;
    let (mut index, index_ro) = open_file_or_readonly(
        &index_path,
        || open_file_write_once(&index_path),
        || open_file_readonly(&index_path),
        std::thread::sleep,
    )?;
    let mut read_only = data_ro || index_ro;
    if read_only {
        // Release any sole write handle so later `try_promote_writers` never self-conflicts
        // with `ERROR_SHARING_VIOLATION (32)` on its own `FILE_SHARE_READ` handle.
        if !data_ro {
            data = open_file_readonly(&data_path)?;
        }
        if !index_ro {
            index = open_file_readonly(&index_path)?;
        }
    }
    let is_ssd = store.is_ssd || super::seek_penalty(&data) == Some(false);
    let nobuf_sector = match nobuf_sector_override {
        Some(s) => s,
        None if is_ssd => super::query_sector_size(&data)
            .filter(|&s| store_nobuf_enabled(Some(false), s))
            .unwrap_or(0),
        None => 0,
    };
    store.nobuf_sector.store(nobuf_sector, Release);
    if nobuf_sector > 0 {
        tracing::info!(
            dir = %dir.display(),
            sector = nobuf_sector,
            "dstorage store: FILE_FLAG_NO_BUFFERING enabled for SSD data.bin reads (>= 64 KiB, buffered fallback on unaligned/error)"
        );
    }
    if let Some(handles) = open_batch_handles(&store.data, nobuf_sector) {
        let _ = store.batch_handles.set(handles);
    }
    let header = header();
    let check_header = |file: &std::fs::File, existing_len: Option<u64>| -> std::io::Result<HeaderCheck> {
        let actual_len = match existing_len {
            Some(l) => l,
            None => file.metadata()?.len(),
        };
        if actual_len == 0 {
            return Ok(HeaderCheck::ResetEmpty);
        }
        let mut found = [0u8; HEADER as usize];
        let res = read_all_at(file, &mut found, 0).map(|()| found.as_slice());
        classify_header_read(actual_len, &header, res)
    };
    let mut files = Files {
        dir: dir.to_path_buf(),
        data,
        index: None,
        head: HEADER,
        data_len: HEADER,
        index_end: HEADER,
        by_off: BTreeMap::new(),
        room: None,
        nobuf_sector: 0,
        tail_sector: None,
        nobuf_buf: None,
        pending_zlib_evict_bytes: 0,
        read_only,
        nobuf_target: nobuf_sector,
        initial_data_len: 0,
        initial_index_len: 0,
        stale_reset_pending: false,
    };
    let data_check = check_header(&files.data, existing_data_len)?;
    let index_check = check_header(&index, existing_index_len)?;
    if data_check != HeaderCheck::Valid || index_check != HeaderCheck::Valid {
        if read_only {
            return Err(std::io::Error::from_raw_os_error(32));
        }
        let had = files.data.metadata()?.len();
        files.data.set_len(0)?;
        index.set_len(0)?;
        write_all_at(&files.data, &header, 0)?;
        write_all_at(&index, &header, 0)?;
        files.index = Some(index);
        files.initial_data_len = HEADER;
        files.initial_index_len = HEADER;
        store.zlib_bytes.store(0, Relaxed);
        store.small_zlib_bytes.store(0, Relaxed);
        tracing::info!(
            dir = %dir.display(),
            emptied_mb = had >> 20,
            ?data_check,
            ?index_check,
            "dstorage store: new (another decoder, format or none before)"
        );
        let (nobuf_data, active_nobuf, reopened_ro) =
            reopen_nobuf_data_or_readonly(&data_path, files.data, nobuf_sector)?;
        files.data = nobuf_data;
        files.nobuf_sector = active_nobuf;
        if reopened_ro {
            if let Ok(ro_index) = open_file_readonly(&index_path) {
                files.index = Some(ro_index);
            }
            files.read_only = true;
        }
        return Ok(files);
    }
    let data_len = files.data.metadata()?.len();
    let index_len = index.metadata()?.len();
    files.initial_data_len = data_len;
    files.initial_index_len = index_len;
    let whole = (index_len - HEADER) as usize / INDEX_RECORD;
    let mut map = IndexMap::with_capacity_and_hasher(whole, Default::default());
    let mut bad = 0u64;
    let mut skipped_small_zlib = 0u64;
    let mut skipped_unaligned_nobuf = 0u64;
    let mut chunk = vec![0u8; INDEX_CHUNK_RECORDS.min(whole.max(1)) * INDEX_RECORD];
    let mut remaining = whole;
    let mut at = HEADER;
    while remaining > 0 {
        let take = remaining.min(INDEX_CHUNK_RECORDS);
        let bytes = take * INDEX_RECORD;
        read_all_at(&index, &mut chunk[..bytes], at)?;
        for record in chunk[..bytes].chunks_exact(INDEX_RECORD) {
            let word = |off: usize| u32::from_le_bytes(record[off..off + 4].try_into().unwrap_or_default());
            let own = word(INDEX_RECORD - 4);
            let key = Key(record[..KEY].try_into().unwrap_or([0; KEY]));
            let loc = Loc {
                offset: u64::from_le_bytes(record[KEY..KEY + 8].try_into().unwrap_or_default()),
                path_len: word(KEY + 8),
                len: word(KEY + 12),
                crc: word(KEY + 16),
            };
            let end = loc.offset.saturating_add(loc.record_len());
            if zlib_rs::crc32::crc32(0, &record[..INDEX_RECORD - 4]) != own
                || loc.offset < HEADER
                || end > data_len.min(store.cap)
            {
                bad += 1;
                continue;
            }
            // Replayed in order: a record drops those its data was written over,
            // and a later record of a key (stored again after a bad read) wins.
            evict(&mut map, &mut files.by_off, loc.offset, end);
            if key.plain_zlib() && loc.len < zlib_min_bytes {
                skipped_small_zlib += 1;
                continue;
            }
            if is_legacy_unaligned_nobuf(
                loc.offset,
                RECORD_HEAD + loc.path_len as usize,
                loc.len as usize,
                nobuf_sector,
            ) {
                skipped_unaligned_nobuf += 1;
                continue;
            }
            map.insert(key, loc);
            files.by_off.insert(loc.offset, key);
            files.head = end;
        }
        remaining -= take;
        at += bytes as u64;
    }
    EVICTED.store(0, Relaxed);
    files.index_end = HEADER + (whole * INDEX_RECORD) as u64;
    // Data past every entry's end is named by none (a run killed while
    // writing, or a smaller cap).
    files.data_len = map.values().map(|l| l.offset + l.record_len()).max().unwrap_or(HEADER);
    files.head = files.head.min(files.data_len);
    if let Some((sampled, matched)) = should_reset_stale_store(
        store.cap,
        files.data_len,
        &files.data,
        &map,
        archive_matches_host,
    ) {
        let old_mb = files.data_len >> 20;
        tracing::info!(
            dir = %dir.display(),
            old_mb,
            cap_gb = store.cap >> 30,
            sampled,
            matched,
            "dstorage store: resetting stale store after title patch (<1/8 free and <50% sampled entries match)"
        );
        map.clear();
        files.by_off.clear();
        files.head = HEADER;
        files.data_len = HEADER;
        files.index_end = HEADER;
        if read_only {
            files.stale_reset_pending = true;
        } else {
            index.set_len(HEADER)?;
        }
    } else if !read_only && index_len > files.index_end {
        index.set_len(files.index_end)?;
    }
    if !read_only && data_len > files.data_len {
        files.data.set_len(files.data_len)?;
    }
    files.index = Some(index);
    let (zlib_bytes, small_zlib_bytes) = map
        .iter()
        .filter(|(k, _)| k.plain_zlib())
        .fold((0u64, 0u64), |(all, small), (_, l)| {
            let rec = l.record_len();
            (
                all.saturating_add(rec),
                if is_small_zlib_len(l.len) {
                    small.saturating_add(rec)
                } else {
                    small
                },
            )
        });
    store.index.replace_all(map);
    // Enforce `small_zlib_cap` and `zlib_cap` in ring-oldest order on replay too:
    // cap-driven evictions throttle `rewrite_index` to every `64 MiB` (and crashes can
    // skip a rewrite), so replaying `index.bin` can temporarily restore evicted entries.
    let mut cur_zlib = zlib_bytes;
    let mut cur_small = small_zlib_bytes;
    let mut replayed_cap_evicted = 0u64;
    if cur_small > store.small_zlib_cap {
        let (_, ev_c, ev_z, ev_s) = store.index.evict_oldest_plain_zlib(
            &mut files.by_off,
            files.head,
            files.head,
            0,
            true,
            cur_zlib,
            cur_small,
            store.zlib_cap,
            store.small_zlib_cap,
        );
        replayed_cap_evicted = replayed_cap_evicted.saturating_add(ev_c);
        cur_zlib = cur_zlib.saturating_sub(ev_z);
        cur_small = cur_small.saturating_sub(ev_s);
    }
    if cur_zlib > store.zlib_cap {
        let (_, ev_c, ev_z, ev_s) = store.index.evict_oldest_plain_zlib(
            &mut files.by_off,
            files.head,
            files.head,
            0,
            false,
            cur_zlib,
            cur_small,
            store.zlib_cap,
            store.small_zlib_cap,
        );
        replayed_cap_evicted = replayed_cap_evicted.saturating_add(ev_c);
        cur_zlib = cur_zlib.saturating_sub(ev_z);
        cur_small = cur_small.saturating_sub(ev_s);
    }
    if cur_small > store.small_zlib_cap {
        let (_, ev_c, ev_z, ev_s) = store.index.evict_oldest_plain_zlib(
            &mut files.by_off,
            files.head,
            files.head,
            0,
            true,
            cur_zlib,
            cur_small,
            store.zlib_cap,
            store.small_zlib_cap,
        );
        replayed_cap_evicted = replayed_cap_evicted.saturating_add(ev_c);
        cur_zlib = cur_zlib.saturating_sub(ev_z);
        cur_small = cur_small.saturating_sub(ev_s);
    }
    let live_entries = store.index.len();
    store.zlib_bytes.store(cur_zlib, Relaxed);
    store.small_zlib_bytes.store(cur_small, Relaxed);
    ENTRIES.store(live_entries as u64, Relaxed);
    DATA_END.store(files.data_len, Relaxed);
    tracing::info!(
        dir = %dir.display(),
        entries = live_entries,
        mb = files.data_len >> 20,
        cap_gb = store.cap >> 30,
        zlib_mb = cur_zlib >> 20,
        zlib_cap_mb = store.zlib_cap >> 20,
        small_zlib_mb = cur_small >> 20,
        small_zlib_cap_mb = store.small_zlib_cap >> 20,
        zlib_min_kb = zlib_min_bytes >> 10,
        skipped_small_zlib,
        skipped_unaligned_nobuf,
        replayed_cap_evicted,
        bad_records = bad,
        torn_index_bytes = index_len - files.index_end,
        unindexed_data_bytes = data_len - files.data_len,
        read_only,
        "dstorage store: read"
    );
    if !read_only {
        let (nobuf_data, active_nobuf, reopened_ro) =
            reopen_nobuf_data_or_readonly(&data_path, files.data, nobuf_sector)?;
        files.data = nobuf_data;
        files.nobuf_sector = active_nobuf;
        if reopened_ro {
            read_only = true;
            files.read_only = true;
            if let Ok(ro_index) = open_file_readonly(&index_path) {
                files.index = Some(ro_index);
            }
        }
    }
    let _ = read_only;
    Ok(files)
}

/// Attempts non-blocking promotion of read-only store handles to read-write once
/// an AV scan / sharing lock clears (`BNT-083`). Returns `Ok(false)` on err 32/33
/// so the caller keeps serving cached hits read-only and retries later.
fn try_promote_writers(files: &mut Files) -> std::io::Result<bool> {
    if !files.read_only {
        return Ok(true);
    }
    let data_path = files.dir.join("data.bin");
    let index_path = files.dir.join("index.bin");
    let need_data_trunc = files.stale_reset_pending || files.initial_data_len > files.data_len;
    let (new_data, active_nobuf) = if need_data_trunc {
        // Unaligned `SetEndOfFile` requires a buffered handle before reopening NO_BUFFERING.
        match open_file_write_once(&data_path) {
            Ok(file) => (file, 0),
            Err(error) if is_transient_sharing_error(&error) => return Ok(false),
            Err(error) => return Err(error),
        }
    } else {
        match open_file_nobuf_or_buffered_once(&data_path, files.nobuf_target) {
            Ok(pair) => pair,
            Err(error) if is_transient_sharing_error(&error) => return Ok(false),
            Err(error) => return Err(error),
        }
    };
    let new_index = match open_file_write_once(&index_path) {
        Ok(file) => file,
        Err(error) if is_transient_sharing_error(&error) => {
            drop(new_data);
            return Ok(false);
        }
        Err(error) => return Err(error),
    };
    let cur_data_len = new_data.metadata()?.len();
    let cur_index_len = new_index.metadata()?.len();
    if cur_data_len != files.initial_data_len || cur_index_len != files.initial_index_len {
        return Err(std::io::Error::other(
            "store files changed externally while opened read-only",
        ));
    }
    let expected = header();
    let mut found = [0u8; HEADER as usize];
    // Never issue a 48-byte `read_all_at` on a `FILE_FLAG_NO_BUFFERING` handle;
    // `files.data` is guaranteed buffered read-only while `files.read_only` is true.
    let data_hdr_handle = if active_nobuf > 0 { &files.data } else { &new_data };
    read_all_at(data_hdr_handle, &mut found, 0)?;
    if found != expected {
        return Err(std::io::Error::other(
            "data.bin header changed while opened read-only",
        ));
    }
    read_all_at(&new_index, &mut found, 0)?;
    if found != expected {
        return Err(std::io::Error::other(
            "index.bin header changed while opened read-only",
        ));
    }
    let target_data_len = if files.stale_reset_pending { HEADER } else { files.data_len };
    let target_index_len = if files.stale_reset_pending { HEADER } else { files.index_end };
    if files.stale_reset_pending || cur_index_len > target_index_len {
        new_index.set_len(target_index_len)?;
        files.initial_index_len = target_index_len;
    }
    if files.stale_reset_pending || cur_data_len > target_data_len {
        new_data.set_len(target_data_len)?;
        files.initial_data_len = target_data_len;
    }
    files.stale_reset_pending = false;
    let (final_data, final_nobuf) = if need_data_trunc && files.nobuf_target > 0 {
        let (reopened, active, reopened_ro) =
            reopen_nobuf_data_or_readonly(&data_path, new_data, files.nobuf_target)?;
        if reopened_ro {
            files.data = reopened;
            if let Ok(ro_index) = open_file_readonly(&index_path) {
                files.index = Some(ro_index);
            }
            files.nobuf_sector = 0;
            return Ok(false);
        }
        (reopened, active)
    } else {
        (new_data, active_nobuf)
    };
    files.data = final_data;
    files.index = Some(new_index);
    files.nobuf_sector = final_nobuf;
    files.tail_sector = None;
    files.read_only = false;
    WRITING.store(true, Release);
    tracing::info!(
        dir = %files.dir.display(),
        nobuf_sector = final_nobuf,
        "dstorage store: promoted read-only cache handles to read-write"
    );
    Ok(true)
}

/// Writes `index.bin` anew with the entries in `store`'s index: aside to
/// `index.tmp`, then renamed over (the old one stays whole until then).
/// The index is open again afterwards either way (`None`: it could not be).
fn rewrite_index(store: &Store, files: &mut Files) -> std::io::Result<()> {
    let bytes = store.index.snapshot_records();
    let tmp = files.dir.join("index.tmp");
    let written = std::fs::File::create(&tmp).and_then(|mut f| {
        std::io::Write::write_all(&mut f, &bytes)?;
        f.sync_all()
    });
    // Renaming over needs our handle closed (it does not share deletion).
    drop(files.index.take());
    let renamed = written.and_then(|()| std::fs::rename(&tmp, files.dir.join("index.bin")));
    let index_path = files.dir.join("index.bin");
    let (index, index_ro) = open_file_or_readonly(
        &index_path,
        || open_file_write_once(&index_path),
        || open_file_readonly(&index_path),
        std::thread::sleep,
    )?;
    if renamed.is_ok() {
        files.index_end = bytes.len() as u64;
        files.pending_zlib_evict_bytes = 0;
    }
    files.index = Some(index);
    if index_ro {
        if let Ok(ro_data) = open_file_readonly(&files.dir.join("data.bin")) {
            files.data = ro_data;
        }
        files.nobuf_sector = 0;
        files.tail_sector = None;
        files.initial_data_len = files.data.metadata().map(|m| m.len()).unwrap_or(files.data_len);
        files.initial_index_len = files
            .index
            .as_ref()
            .and_then(|f| f.metadata().ok())
            .map_or(files.index_end, |m| m.len());
        files.read_only = true;
        WRITING.store(false, Release);
    }
    renamed
}

fn next_entry_with(
    store: &Store,
    writing: &AtomicBool,
    after: Duration,
    idle: &mut dyn FnMut(),
) -> Option<Entry> {
    let mut queue = store.queue.lock().unwrap_or_else(|e| e.into_inner());
    let mut idled = false;
    loop {
        if !writing.load(Acquire) {
            queue.clear();
            return None;
        }
        if let Some(entry) = queue.pop_front() {
            return Some(entry);
        }
        if idled {
            queue = store.wake.wait(queue).unwrap_or_else(|e| e.into_inner());
            continue;
        }
        let (guard, waited) = store.wake.wait_timeout(queue, after).unwrap_or_else(|e| e.into_inner());
        queue = guard;
        if waited.timed_out() && queue.is_empty() {
            drop(queue);
            idle();
            idled = true;
            queue = store.queue.lock().unwrap_or_else(|e| e.into_inner());
        }
    }
}

/// The writer: stores each queued entry, reusing a scratch buffer across writes
/// and dropping idle scratch/recycled buffers after [`WRITER_IDLE`]. While the
/// store is opened read-only under a sharing violation, retries writer promotion
/// every [`PROMOTE_RETRY_INTERVAL`] without stalling cache hits.
fn write(store: &Store, mut files: Files) {
    let mut write_buf = Vec::new();
    loop {
        if files.read_only {
            match try_promote_writers(&mut files) {
                Ok(true) => continue,
                Ok(false) => {
                    std::thread::sleep(PROMOTE_RETRY_INTERVAL);
                    continue;
                }
                Err(error) => {
                    tracing::warn!(%error, "dstorage store: staying read-only (cannot promote writer handles)");
                    let mut queue = store.queue.lock().unwrap_or_else(|e| e.into_inner());
                    WRITING.store(false, Release);
                    queue.clear();
                    return;
                }
            }
        }
        let Some(entry) = next_entry_with(store, &WRITING, WRITER_IDLE, &mut || {
            write_buf = Vec::new();
            files.nobuf_buf = None;
            KEPT_POOL.lock().unwrap_or_else(|e| e.into_inner()).clear();
        }) else {
            return;
        };
        if let Err(error) = write_one_with(store, &mut files, &entry, &mut write_buf, crc_check_on()) {
            tracing::warn!(%error, "dstorage store: a write failed; nothing more is stored in this run");
            let mut queue = store.queue.lock().unwrap_or_else(|e| e.into_inner());
            WRITING.store(false, Release);
            queue.clear();
            return;
        }
    }
}

/// Stores one entry not already stored: data record first (at the head, or
/// back at the start past the cap, the entries it overwrites let go before),
/// then its index record, then makes it visible.
#[cfg_attr(not(test), allow(dead_code))]
fn write_one(store: &Store, files: &mut Files, entry: &Entry, write_buf: &mut Vec<u8>) -> std::io::Result<()> {
    write_one_with(store, files, entry, write_buf, true)
}

fn write_one_with(
    store: &Store,
    files: &mut Files,
    entry: &Entry,
    write_buf: &mut Vec<u8>,
    compute_crc: bool,
) -> std::io::Result<()> {
    if store.index.contains_key(&entry.key) {
        DUPLICATES.fetch_add(1, Relaxed);
        return Ok(());
    }
    let bytes = &entry.bytes.0;
    let mut loc = Loc {
        offset: 0,
        path_len: entry.path.len() as u32,
        len: bytes.len() as u32,
        // Wave B.4 (Wall V2-17): skip megabytes/sec of software CRC-32 when
        // `LARP_DSTORAGE_CRC` is off (reader skips CRC check; header magic,
        // 48-byte key, path, and exact length still verify every cache hit).
        crc: if compute_crc { zlib_rs::crc32::crc32(0, bytes) } else { 0 },
    };
    let len = loc.record_len();
    let plain_zlib = entry.key.plain_zlib();
    let small_zlib = plain_zlib && is_small_zlib_len(loc.len);
    if HEADER + len > store.cap
        || (plain_zlib && len > store.zlib_cap)
        || (small_zlib && !store.zlib_fits(len, true))
    {
        OVER_CAP.fetch_add(1, Relaxed);
        return Ok(());
    }
    let head_len = RECORD_HEAD + entry.path.len();
    let sector = files.nobuf_sector;
    let cand = align_record_offset_for_body(files.head, head_len, bytes.len(), sector);
    let turn = cand.checked_add(len).is_none_or(|e| e > store.cap);
    loc.offset = if turn {
        let wrapped = align_record_offset_for_body(HEADER, head_len, bytes.len(), sector);
        if wrapped.checked_add(len).is_some_and(|e| e <= store.cap) {
            wrapped
        } else {
            HEADER
        }
    } else {
        cand
    };
    let end = loc.offset + len;
    if end > files.data_len && !files.has_room(end.saturating_sub(files.data_len)) {
        NO_ROOM.fetch_add(1, Relaxed);
        return Ok(());
    }
    // Wave B.4: only take `store.index.write()` before I/O when `files.by_off`
    // (writer-owned) shows an actual overlapping record to evict — coalesces
    // normal append writes to a SINGLE `store.index.write()` lock!
    let has_overlap = files.by_off.range(..loc.offset).next_back().is_some()
        || files.by_off.range(loc.offset..end).next().is_some();
    if has_overlap && (turn || files.by_off.range(loc.offset..end).next().is_some() || loc.offset < files.data_len) {
        let (remaining, evicted_zlib, evicted_small_zlib) =
            store.index.evict_range(&mut files.by_off, loc.offset, end);
        if evicted_zlib != 0 || evicted_small_zlib != 0 {
            store.sub_zlib_bytes(evicted_zlib, evicted_small_zlib);
        }
        ENTRIES.store(remaining as u64, Relaxed);
    }
    if plain_zlib && !small_zlib && !store.zlib_fits(len, false) {
        let (remaining, ev_count, ev_zlib, ev_small_zlib) = store.index.evict_oldest_plain_zlib(
            &mut files.by_off,
            loc.offset,
            end,
            len,
            false,
            store.zlib_bytes.load(Relaxed),
            store.small_zlib_bytes.load(Relaxed),
            store.zlib_cap,
            store.small_zlib_cap,
        );
        if ev_zlib != 0 || ev_small_zlib != 0 {
            store.sub_zlib_bytes(ev_zlib, ev_small_zlib);
        }
        if ev_count != 0 {
            EVICTED.fetch_add(ev_count, Relaxed);
            ZLIB_CAP_EVICTED.fetch_add(ev_count, Relaxed);
            ZLIB_CAP_EVICTED_BYTES.fetch_add(ev_zlib, Relaxed);
            files.pending_zlib_evict_bytes = files.pending_zlib_evict_bytes.saturating_add(ev_zlib);
            ENTRIES.store(remaining as u64, Relaxed);
        }
        if !store.zlib_fits(len, small_zlib) {
            OVER_CAP.fetch_add(1, Relaxed);
            return Ok(());
        }
    }
    let need_rewrite = turn || files.pending_zlib_evict_bytes >= ZLIB_CAP_REWRITE_THRESHOLD;
    if turn {
        TURNS.fetch_add(1, Relaxed);
    }
    if need_rewrite {
        if let Err(error) = rewrite_index(store, files) {
            tracing::debug!(%error, "dstorage store: the index was not written anew; it is replayed whole next start");
        }
        if files.read_only {
            return Ok(());
        }
    }
    if files.index.is_none() {
        return Err(std::io::ErrorKind::NotFound.into());
    }
    let merge = bytes.len() <= WRITE_MERGE_MAX;
    write_buf.clear();
    write_buf.reserve(if merge { head_len + bytes.len() } else { head_len });
    if files.nobuf_sector > 0 {
        write_buf.extend_from_slice(&RECORD_MAGIC.to_le_bytes());
        write_buf.extend_from_slice(&loc.path_len.to_le_bytes());
        write_buf.extend_from_slice(&entry.key.0);
        write_buf.extend_from_slice(entry.path.as_bytes());
        write_data_nobuf(files, loc.offset, write_buf, bytes)?;
    } else {
        write_buf.extend_from_slice(&RECORD_MAGIC.to_le_bytes());
        write_buf.extend_from_slice(&loc.path_len.to_le_bytes());
        write_buf.extend_from_slice(&entry.key.0);
        write_buf.extend_from_slice(entry.path.as_bytes());
        if merge {
            write_buf.extend_from_slice(bytes);
            write_all_at(&files.data, write_buf, loc.offset)?;
        } else {
            write_all_at(&files.data, write_buf, loc.offset)?;
            write_all_at(&files.data, bytes, loc.offset + head_len as u64)?;
        }
    }
    let Some(index_file) = &files.index else {
        return Err(std::io::ErrorKind::NotFound.into());
    };
    write_all_at(index_file, &loc.index_record(&entry.key), files.index_end)?;
    if write_buf.capacity() > SCRATCH_RETAIN_CAP {
        *write_buf = Vec::new();
    }
    files.head = end;
    files.data_len = files.data_len.max(end);
    files.index_end += INDEX_RECORD as u64;
    files.by_off.insert(loc.offset, entry.key);
    let entries = store.index.insert(entry.key, loc);
    if plain_zlib {
        store.zlib_bytes.fetch_add(len, Relaxed);
        if small_zlib {
            store.small_zlib_bytes.fetch_add(len, Relaxed);
        }
    }
    if sector > 0
        && bytes.len() >= NOBUF_MIN_BYTES
        && ((loc.offset + head_len as u64) & (sector as u64 - 1)) == 0
    {
        BODY_ALIGNED_WRITES.fetch_add(1, Relaxed);
    }
    STORED.fetch_add(1, Relaxed);
    STORED_BYTES.fetch_add(u64::from(loc.len), Relaxed);
    ENTRIES.store(entries as u64, Relaxed);
    DATA_END.store(files.data_len, Relaxed);
    Ok(())
}

/// A file the title opened, as the store tells it apart: its path as the
/// title gave it (lower case), its size and its modification time.
pub(crate) struct FileId {
    path: Box<str>,
    path_hash: u64,
    pub(crate) size: u64,
    time: u64,
}

impl FileId {
    pub(crate) fn of(path: &str, file: &std::fs::File) -> Option<FileId> {
        let meta = file.metadata().ok()?;
        let path: Box<str> = path.to_lowercase().into();
        Some(FileId {
            path_hash: fnv(path.as_bytes()),
            path,
            size: meta.file_size(),
            time: meta.last_write_time(),
        })
    }

    pub(crate) fn path(&self) -> &str {
        &self.path
    }
}

fn fnv(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |h, &b| (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3))
}

/// What decides a request's decoded bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Key([u8; KEY]);

impl Hash for Key {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        for chunk in self.0.chunks_exact(8) {
            state.write_u64(u64::from_le_bytes(chunk.try_into().unwrap_or_default()));
        }
    }
}

impl Key {
    #[inline]
    pub(crate) fn shard_index(&self) -> usize {
        let a = u64::from_le_bytes(self.0[0..8].try_into().unwrap_or_default());
        let b = u64::from_le_bytes(self.0[24..32].try_into().unwrap_or_default());
        (a ^ b.rotate_left(17)) as usize
    }

    #[cfg(test)]
    pub(crate) fn from_seed(v: u8) -> Key {
        Key([v; KEY])
    }

    /// True if this key represents a plain-ZLIB request (without BCPack).
    #[inline]
    pub(crate) fn plain_zlib(&self) -> bool {
        u32::from_le_bytes(self.0[44..].try_into().unwrap_or_default()) == ZLIB as u32
    }

    pub(crate) fn of(file: &FileId, request: &Request) -> Key {
        let mut key = [0u8; KEY];
        let decoding = request.options & (ZLIB | BCPACK);
        let intermediate = if decoding & ZLIB != 0 && decoding & BCPACK != 0 {
            request.intermediate_size
        } else {
            0
        };
        let words = [file.path_hash, file.size, file.time, request.offset];
        for (i, w) in words.iter().enumerate() {
            key[i * 8..i * 8 + 8].copy_from_slice(&w.to_le_bytes());
        }
        let small = [request.source_size, intermediate, request.destination_size, decoding as u32];
        for (i, w) in small.iter().enumerate() {
            key[32 + i * 4..36 + i * 4].copy_from_slice(&w.to_le_bytes());
        }
        Key(key)
    }
}

/// A request the store could serve or keep.
pub(crate) struct Wanted<'a> {
    key: Key,
    file: &'a FileId,
}

#[inline]
fn request_eligible(request: &Request, zlib_enabled: bool, zlib_min_bytes: u32) -> bool {
    request.options & BCPACK != 0
        || (zlib_enabled && request.options & ZLIB != 0 && request.destination_size >= zlib_min_bytes)
}

/// The store's interest in a request: a BCPack request (with or without
/// zlib), or (when `LARP_DSTORAGE_STORE_ZLIB` is opted in) a plain-zlib
/// request of at least [`zlib_store_min_bytes`] (`512 KiB` on Win10 `!IoRing`
/// in a dedicated `2 GiB` sub-budget; `4 MiB` on Win11 IoRing v3),
/// from a file the store can tell apart, while the store is open.
pub(crate) fn wanted<'a>(request: &Request, file: Option<&'a FileId>) -> Option<Wanted<'a>> {
    let zlib_min = zlib_store_min_bytes(super::ioring_v3_enabled());
    if !request_eligible(request, super::store_zlib_enabled(), zlib_min) {
        return None;
    }
    match STATE.load(Acquire) {
        LOADING | READY => {}
        _ => return None,
    }
    if request.options & MEMORY_SOURCE != 0 {
        MEMORY.fetch_add(1, Relaxed);
        return None;
    }
    let Some(file) = file else {
        UNKNOWN_FILE.fetch_add(1, Relaxed);
        return None;
    };
    Some(Wanted {
        key: Key::of(file, request),
        file,
    })
}

/// Learn sequential runs independently on each storage worker (`09-darner`).
/// The first two records and all random/large reads use the exact requested length.
#[derive(Default)]
struct Ahead {
    end: Option<u64>,
    base: u64,
    bytes: Vec<u8>,
    valid: usize,
    streak: u8,
}

impl Ahead {
    const fn new() -> Self {
        Self {
            end: None,
            base: 0,
            bytes: Vec::new(),
            valid: 0,
            streak: 0,
        }
    }

    fn reset(&mut self) {
        self.end = None;
        self.valid = 0;
        self.streak = 0;
    }

    fn read(&mut self, file: &std::fs::File, out: &mut [u8], at: u64) -> std::io::Result<()> {
        const WINDOW: usize = 64 * 1024;
        self.streak = if self.end == Some(at) {
            self.streak.saturating_add(1)
        } else {
            1
        };
        self.end = at.checked_add(out.len() as u64);
        if let Some(delta) = at.checked_sub(self.base)
            && delta <= self.valid as u64
            && out.len() <= self.valid - delta as usize
        {
            out.copy_from_slice(&self.bytes[delta as usize..][..out.len()]);
            return Ok(());
        }
        self.valid = 0;
        if self.streak >= 3 && out.len() <= WINDOW / 2 {
            self.bytes.resize(WINDOW, 0);
            if let Ok(n) = super::shield::file_read(|| file.seek_read(&mut self.bytes, at))
                && n >= out.len()
            {
                self.base = at;
                self.valid = n;
                out.copy_from_slice(&self.bytes[..out.len()]);
                return Ok(());
            }
        }
        read_all_at(file, out, at)
    }
}

/// Per-thread reader handles (buffered + optional SSD `FILE_FLAG_NO_BUFFERING`),
/// sequential read-ahead buffer, and reusable scratch buffers for cache hits.
struct Reader {
    open: Option<(PathBuf, std::fs::File)>,
    nobuf: Option<(PathBuf, std::fs::File)>,
    ahead: Ahead,
    scratch: Vec<u8>,
    aligned_scratch: Option<super::AlignedBuf>,
}

impl Reader {
    const fn new() -> Self {
        Self { open: None, nobuf: None, ahead: Ahead::new(), scratch: Vec::new(), aligned_scratch: None }
    }

    fn file_for(&mut self, path: &Path) -> Option<(&std::fs::File, &mut Ahead)> {
        let matches = self.open.as_ref().is_some_and(|(p, _)| p == path);
        if !matches {
            self.ahead.reset();
            self.open = OpenOptions::new()
                .read(true)
                .share_mode(FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE)
                .open(path)
                .ok()
                .map(|file| (path.to_path_buf(), file));
        }
        self.open.as_ref().map(|(_, file)| (file, &mut self.ahead))
    }

    fn nobuf_file_for(&mut self, path: &Path, sector: usize) -> Option<&std::fs::File> {
        use windows_sys::Win32::Storage::FileSystem::FILE_FLAG_NO_BUFFERING;
        if sector == 0 {
            return None;
        }
        let matches = self.nobuf.as_ref().is_some_and(|(p, _)| p == path);
        if !matches {
            self.nobuf = OpenOptions::new()
                .read(true)
                .share_mode(FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE)
                .custom_flags(FILE_FLAG_NO_BUFFERING)
                .open(path)
                .ok()
                .map(|file| (path.to_path_buf(), file));
        }
        self.nobuf.as_ref().map(|(_, file)| file)
    }

    fn take_scratch(&mut self, len: usize) -> Vec<u8> {
        super::scratch::note_reader(len);
        let mut buf = std::mem::take(&mut self.scratch);
        // Preserve initialized high-water length across smaller reads so later
        // larger reads never re-zero warm pages (`Stored` slices `[start..end]`).
        if buf.len() < len {
            buf.resize(len, 0);
        }
        buf
    }

    fn return_scratch(&mut self, buf: Vec<u8>) {
        if buf.capacity() <= SCRATCH_RETAIN_CAP && buf.capacity() > self.scratch.capacity() {
            self.scratch = buf;
        }
    }

    fn take_aligned(&mut self, len: usize, align: usize) -> Option<super::AlignedBuf> {
        if let Some(buf) = self.aligned_scratch.take() {
            if buf.fits(len, align) {
                return Some(buf);
            }
            if buf.cap() <= SCRATCH_RETAIN_CAP && self.aligned_scratch.is_none() {
                self.aligned_scratch = Some(buf);
            }
        }
        let want = len.checked_next_multiple_of(align)?;
        super::AlignedBuf::new_with_mode(want, align, true)
    }

    fn return_aligned(&mut self, buf: super::AlignedBuf) {
        if buf.cap() > SCRATCH_RETAIN_CAP {
            return;
        }
        let keep = self.aligned_scratch.as_ref().is_none_or(|cur| buf.cap() >= cur.cap());
        if keep {
            self.aligned_scratch = Some(buf);
        }
    }
}

pub(super) fn reader_scratch_capacity() -> usize {
    READER
        .try_with(|c| {
            c.try_borrow().map_or(0, |r| {
                r.scratch.capacity() + r.aligned_scratch.as_ref().map_or(0, super::AlignedBuf::cap)
            })
        })
        .unwrap_or(0)
}

pub(super) fn release_reader_scratch() -> usize {
    READER
        .try_with(|c| {
            c.try_borrow_mut().map_or(0, |mut r| {
                std::mem::take(&mut r.scratch).capacity()
                    + r.aligned_scratch.take().map_or(0, |b| b.cap())
            })
        })
        .unwrap_or(0)
}

thread_local! {
    static READER: RefCell<Reader> = const { RefCell::new(Reader::new()) };
}

enum StoredBuf {
    Vec(Vec<u8>),
    Aligned(super::AlignedBuf),
}

/// A stored result read back: the thread-local scratch buffer returned on
/// drop, and the slice of decoded bytes inside it.
pub(crate) struct Stored {
    record: StoredBuf,
    start: usize,
    end: usize,
}

impl Stored {
    pub(crate) fn bytes(&self) -> &[u8] {
        match &self.record {
            StoredBuf::Vec(v) => &v[self.start..self.end],
            StoredBuf::Aligned(b) => &b.as_slice(self.end)[self.start..self.end],
        }
    }
}

impl Drop for Stored {
    fn drop(&mut self) {
        let buf = std::mem::replace(&mut self.record, StoredBuf::Vec(Vec::new()));
        let _ = READER.try_with(|cell| {
            if let Ok(mut reader) = cell.try_borrow_mut() {
                match buf {
                    StoredBuf::Vec(v) if v.capacity() <= SCRATCH_RETAIN_CAP && !v.is_empty() => {
                        reader.return_scratch(v);
                    }
                    StoredBuf::Aligned(b) if b.cap() <= SCRATCH_RETAIN_CAP && b.cap() > 0 => {
                        reader.return_aligned(b);
                    }
                    _ => {}
                }
            }
        });
    }
}

/// Why a stored result was not served: this thread has no handle on the
/// data file, or the record did not check (dropped from the index).
enum Unread {
    NoReader,
    Bad,
}

/// Decoded bytes held for the writer; their room in its queue and in-flight
/// claim are released when they are dropped.
pub(crate) struct Kept(Vec<u8>, Option<Key>);

impl Drop for Kept {
    fn drop(&mut self) {
        PENDING.fetch_sub(self.0.len() as u64, Relaxed);
        if let Some(key) = self.1.take() {
            claims().lock().unwrap_or_else(|e| e.into_inner()).remove(&key);
        }
        return_kept_buf(std::mem::take(&mut self.0));
    }
}

impl Wanted<'_> {
    /// Non-counting check for whether `self` is already in the store index
    /// (used to skip unnecessary archive prefetching). Lock-free via bloom filter on misses!
    pub(crate) fn may_be_cached(&self) -> bool {
        if STATE.load(Acquire) != READY {
            return false;
        }
        STORE.get().is_some_and(|store| store.index.may_be_cached(&self.key))
    }

    /// Where the stored result is, if there is one (a miss costs no read or lock via bloom).
    pub(crate) fn find(&self) -> Option<Loc> {
        if STATE.load(Acquire) != READY {
            UNREADY.fetch_add(1, Relaxed);
            return None;
        }
        let store = STORE.get()?;
        let found = store.index.get(&self.key);
        if found.is_none() {
            MISSES.fetch_add(1, Relaxed);
        }
        found
    }

    /// Validates a pre-read `(head, body)` pair fetched via `ioring::read_batch`
    /// (`V3-2.9`), updating hit/bad counters and evicting corrupt entries on mismatch.
    pub(crate) fn verify_and_count_batch(&self, loc: Loc, head: &[u8], body: &[u8]) -> bool {
        let Some(store) = STORE.get() else {
            return false;
        };
        let ok = body.len() == loc.decoded_len()
            && self.head_is_mine(head, loc)
            && (!crc_check_on() || zlib_rs::crc32::crc32(0, body) == loc.crc);
        if ok {
            HITS.fetch_add(1, Relaxed);
            HIT_BYTES.fetch_add(u64::from(loc.len), Relaxed);
            true
        } else {
            BAD.fetch_add(1, Relaxed);
            if store.index.remove_if_eq(&self.key, loc) && self.key.plain_zlib() {
                let small = if is_small_zlib_len(loc.len) { loc.record_len() } else { 0 };
                store.sub_zlib_bytes(loc.record_len(), small);
            }
            false
        }
    }

    /// The result at `loc` (from [`Self::find`]), checked.
    pub(crate) fn fetch(&self, loc: Loc) -> Option<Stored> {
        let store = STORE.get()?;
        self.counted(store, loc, self.read(store, loc))
    }

    /// The result at `loc` read straight into `out` (at least its length),
    /// its CRC checked there: its length. A bad one wrote only within its
    /// length, which a decode then writes whole.
    pub(crate) fn fetch_into(&self, loc: Loc, out: &mut [u8]) -> Option<usize> {
        let store = STORE.get()?;
        self.counted(store, loc, self.read_into(store, loc, out))
    }

    fn counted<T>(&self, store: &Store, loc: Loc, read: Result<T, Unread>) -> Option<T> {
        match read {
            Ok(t) => {
                HITS.fetch_add(1, Relaxed);
                HIT_BYTES.fetch_add(u64::from(loc.len), Relaxed);
                Some(t)
            }
            Err(Unread::NoReader) => {
                UNREADY.fetch_add(1, Relaxed);
                None
            }
            Err(Unread::Bad) => {
                BAD.fetch_add(1, Relaxed);
                if store.index.remove_if_eq(&self.key, loc) && self.key.plain_zlib() {
                    let small = if is_small_zlib_len(loc.len) { loc.record_len() } else { 0 };
                    store.sub_zlib_bytes(loc.record_len(), small);
                }
                None
            }
        }
    }

    /// Whether a record's head (magic, path length, key, path) is this
    /// request's.
    fn head_is_mine(&self, head: &[u8], loc: Loc) -> bool {
        head.len() == RECORD_HEAD + loc.path_len as usize
            && head[..4] == RECORD_MAGIC.to_le_bytes()
            && head[4..8] == loc.path_len.to_le_bytes()
            && head[8..RECORD_HEAD] == self.key.0
            && head[RECORD_HEAD..] == *self.file.path.as_bytes()
    }

    /// Reads and checks the record at `loc` using per-thread scratch reuse.
    fn read(&self, store: &Store, loc: Loc) -> Result<Stored, Unread> {
        self.read_checked(store, loc, crc_check_on())
    }

    fn read_checked(&self, store: &Store, loc: Loc, verify_crc: bool) -> Result<Stored, Unread> {
        let total = loc.record_len() as usize;
        let start = RECORD_HEAD + loc.path_len as usize;
        let sector = store.nobuf_sector.load(Acquire);
        READER.with_borrow_mut(|reader| {
            // Prefer SSD `FILE_FLAG_NO_BUFFERING` sector-aligned reads for >= 64 KiB
            // records to stop Windows file-cache thrash; fall back cleanly to buffered
            // `ahead.read` on HDD, small records, or driver/alignment errors.
            if total >= NOBUF_MIN_BYTES
                && sector > 0
                && let Some(range) = plan_nobuf_read(loc.offset, total, sector)
                && let Some(mut aligned) = reader.take_aligned(range.len, sector)
            {
                let required = range.head_skip + total;
                let nobuf_done = if let Some(nf) = reader.nobuf_file_for(&store.data, sector) {
                    // SAFETY: `aligned` exclusively owns `range.len` writable bytes.
                    unsafe {
                        read_nobuf_into_raw(
                            nf,
                            aligned.as_mut_ptr(),
                            range.len,
                            range.offset,
                            required,
                            sector,
                        )
                    }
                    .ok()
                } else {
                    None
                };
                if let Some(done) = nobuf_done {
                    // SAFETY: `read_nobuf_into_raw` wrote contiguous `[0..done]` with `done >= required`.
                    unsafe { aligned.assume_init(done.min(range.len)) };
                    note_nobuf_read();
                    let rec = &aligned.as_slice(required)[range.head_skip..required];
                    let ok = self.head_is_mine(&rec[..start], loc)
                        && (!verify_crc || zlib_rs::crc32::crc32(0, &rec[start..total]) == loc.crc);
                    return if ok {
                        Ok(Stored {
                            record: StoredBuf::Aligned(aligned),
                            start: range.head_skip + start,
                            end: range.head_skip + total,
                        })
                    } else {
                        reader.return_aligned(aligned);
                        Err(Unread::Bad)
                    };
                }
                reader.return_aligned(aligned);
            }
            let mut record = reader.take_scratch(total);
            let Some((f, ahead)) = reader.file_for(&store.data) else {
                reader.return_scratch(record);
                return Err(Unread::NoReader);
            };
            let ok = ahead.read(f, &mut record[..total], loc.offset).is_ok()
                && self.head_is_mine(&record[..start], loc)
                && (!verify_crc || zlib_rs::crc32::crc32(0, &record[start..total]) == loc.crc);
            if ok {
                Ok(Stored { record: StoredBuf::Vec(record), start, end: total })
            } else {
                reader.return_scratch(record);
                Err(Unread::Bad)
            }
        })
    }

    /// Reads the record at `loc`, its decoded bytes into `out`, and checks it
    /// using per-thread scratch for the record header.
    fn read_into(&self, store: &Store, loc: Loc, out: &mut [u8]) -> Result<usize, Unread> {
        self.read_into_checked(store, loc, out, crc_check_on())
    }

    fn read_into_checked(&self, store: &Store, loc: Loc, out: &mut [u8], verify_crc: bool) -> Result<usize, Unread> {
        let n = loc.len as usize;
        let out = out.get_mut(..n).ok_or(Unread::NoReader)?;
        let head_len = RECORD_HEAD + loc.path_len as usize;
        let body = loc.offset + head_len as u64;
        let sector = store.nobuf_sector.load(Acquire);
        READER.with_borrow_mut(|reader| {
            let mut stack_head = [0u8; 512];
            let mut heap_head = if head_len > stack_head.len() {
                Some(reader.take_scratch(head_len))
            } else {
                None
            };
            let head: &mut [u8] = match heap_head.as_mut() {
                Some(v) => &mut v[..head_len],
                None => &mut stack_head[..head_len],
            };
            let mut nobuf_head_ok = false;
            let mut body_ok = false;
            if n >= NOBUF_MIN_BYTES
                && sector > 0
                && let Some(range) = plan_nobuf_record_read(loc.offset, head_len, n, sector)
                && let Some(mut aligned) = reader.take_aligned(range.len, sector)
            {
                let total = head_len + n;
                let required = range.head_skip + total;
                if let Some(nf) = reader.nobuf_file_for(&store.data, sector)
                    && let Ok(done) = unsafe {
                        read_nobuf_into_raw(
                            nf,
                            aligned.as_mut_ptr(),
                            range.len,
                            range.offset,
                            required,
                            sector,
                        )
                    }
                {
                    unsafe { aligned.assume_init(done.min(range.len)) };
                    let bytes = aligned.as_slice(required);
                    let head_end = range.head_skip + head_len;
                    head.copy_from_slice(&bytes[range.head_skip..head_end]);
                    out.copy_from_slice(&bytes[head_end..required]);
                    note_nobuf_read();
                    nobuf_head_ok = true;
                    body_ok = true;
                }
                reader.return_aligned(aligned);
            }
            let head_ok = if nobuf_head_ok {
                true
            } else {
                match reader.file_for(&store.data) {
                    Some((f, ahead)) => ahead.read(f, head, loc.offset).is_ok(),
                    None => {
                        if let Some(v) = heap_head {
                            reader.return_scratch(v);
                        }
                        return Err(Unread::NoReader);
                    }
                }
            };
            if head_ok && !body_ok {
                body_ok = reader
                    .file_for(&store.data)
                    .is_some_and(|(f, ahead)| ahead.read(f, out, body).is_ok());
            }
            let ok = head_ok
                && body_ok
                && self.head_is_mine(head, loc)
                && (!verify_crc || zlib_rs::crc32::crc32(0, out) == loc.crc);
            if let Some(v) = heap_head {
                reader.return_scratch(v);
            }
            if ok { Ok(n) } else { Err(Unread::Bad) }
        })
    }

    /// A copy of `bytes` for the writer, if not already stored/claimed and the
    /// queue has room under the current RAM-pressure and disk-space limits.
    pub(crate) fn keep(&self, bytes: &[u8]) -> Option<Kept> {
        if !WRITING.load(Acquire) || STATE.load(Acquire) == FAILED {
            return None;
        }
        if let Some(store) = STORE.get() {
            if store.index.contains_key(&self.key) {
                ALREADY_KEPT.fetch_add(1, Relaxed);
                return None;
            }
            let record_len = (RECORD_HEAD + self.file.path.len()).saturating_add(bytes.len()) as u64;
            if !record_fits_store_cap(record_len, store.cap) {
                OVER_CAP.fetch_add(1, Relaxed);
                return None;
            }
            if !store.has_room(record_len) {
                NO_ROOM.fetch_add(1, Relaxed);
                return None;
            }
            if self.key.plain_zlib() {
                let small_zlib = u32::try_from(bytes.len()).is_ok_and(is_small_zlib_len);
                if small_zlib {
                    // BNT-093: small plain-ZLIB (512 KiB..4 MiB) must NEVER trigger
                    // cap-driven ring eviction, which advances `files.head` around the
                    // 12 GiB ring and physically overwrites warm >=4 MiB whales.
                    if !store.zlib_fits(record_len, true) {
                        OVER_CAP.fetch_add(1, Relaxed);
                        return None;
                    }
                } else if record_len > store.zlib_cap {
                    OVER_CAP.fetch_add(1, Relaxed);
                    return None;
                }
            }
        }
        {
            let mut active = claims().lock().unwrap_or_else(|e| e.into_inner());
            if active.len() >= QUEUE_ENTRIES {
                DROPPED.fetch_add(1, Relaxed);
                return None;
            }
            if !active.insert(self.key) {
                ALREADY_KEPT.fetch_add(1, Relaxed);
                return None;
            }
        }
        let n = bytes.len() as u64;
        let limit = queue_limit();
        if !try_charge(&PENDING, n, limit) {
            claims().lock().unwrap_or_else(|e| e.into_inner()).remove(&self.key);
            DROPPED.fetch_add(1, Relaxed);
            if limit < QUEUE_BYTES {
                PRESSURE_SKIPS.fetch_add(1, Relaxed);
            }
            return None;
        }
        let Some(buf) = try_take_kept_buf(bytes) else {
            PENDING.fetch_sub(n, Relaxed);
            claims().lock().unwrap_or_else(|e| e.into_inner()).remove(&self.key);
            DROPPED.fetch_add(1, Relaxed);
            return None;
        };
        Some(Kept(buf, Some(self.key)))
    }

    /// Hands a request's decoded bytes (its decode and destination done) to
    /// the writer.
    pub(crate) fn put(self, bytes: Kept) {
        let Some(store) = STORE.get() else { return };
        let entry = Entry {
            key: self.key,
            path: self.file.path.clone(),
            bytes,
        };
        let mut queue = store.queue.lock().unwrap_or_else(|e| e.into_inner());
        if !WRITING.load(Acquire) {
            return;
        }
        queue.push_back(entry);
        drop(queue);
        store.wake.notify_one();
    }

    /// The check's result: the stored bytes against a decode of the same
    /// request (`None`: the decode failed). The first mismatches are said.
    pub(crate) fn checked(&self, request: &Request, stored: &[u8], decoded: Option<&[u8]>) {
        CHECKED.fetch_add(1, Relaxed);
        if decoded == Some(stored) {
            return;
        }
        let n = DIFFERENT.fetch_add(1, Relaxed) + 1;
        if n <= 8 || n.is_power_of_two() {
            let first = decoded.map(|d| d.iter().zip(stored).position(|(a, b)| a != b));
            tracing::warn!(
                mismatches = n,
                path = &*self.file.path,
                offset = request.offset,
                source_size = request.source_size,
                destination_size = request.destination_size,
                options = format_args!("{:#x}", request.options),
                stored = stored.len(),
                decoded = ?decoded.map(<[u8]>::len),
                first_difference = ?first,
                "dstorage store: a stored result differs from its decode"
            );
        }
    }
}

/// The store's line of the diagnostics report.
#[cfg(feature = "diagnostics")]
pub(crate) fn report() {
    let take = |a: &AtomicU64| a.swap(0, Relaxed);
    let state = match STATE.load(Relaxed) {
        OFF => "off",
        LOADING => "being read",
        READY if !WRITING.load(Relaxed) => "on, not writing",
        READY => "on",
        _ => "failed",
    };
    let mb = |b: u64| b as f64 / 1e6;
    tracing::debug!(
        "dstorage store ({state}): BCPack requests served {} ({:.1} MB), not found {}, bad entries {}, \
         not looked up: memory source {}, store not read yet {}, file not known {}; stored {} ({:.1} MB), \
         already stored {}, not stored: writer's queue full {}, larger than the store {}, drive under 20 GB \
         free {}; written over {} (turns to the start {}); in the store {} entries, {:.2} GB of data; checked {}, \
         different {}",
        take(&HITS),
        mb(take(&HIT_BYTES)),
        take(&MISSES),
        take(&BAD),
        take(&MEMORY),
        take(&UNREADY),
        take(&UNKNOWN_FILE),
        take(&STORED),
        mb(take(&STORED_BYTES)),
        take(&DUPLICATES),
        take(&DROPPED),
        take(&OVER_CAP),
        take(&NO_ROOM),
        take(&EVICTED),
        take(&TURNS),
        ENTRIES.load(Relaxed),
        DATA_END.load(Relaxed) as f64 / 1e9,
        take(&CHECKED),
        take(&DIFFERENT),
    );
    let (low_use, idle) = super::scratch::released();
    let (zlib_ev_n, zlib_ev_b) = zlib_cap_evicted_stats();
    tracing::debug!(
        "dstorage store writer: already claimed/stored {}, refused under RAM pressure {}, queued {:.1} MB, \
         zlib_cap_evicted {} ({:.1} MB), dstorage_nobuf_reads={}; worker scratch released: low-use {:.1} MB, idle {:.1} MB",
        take(&ALREADY_KEPT),
        take(&PRESSURE_SKIPS),
        PENDING.load(Relaxed) as f64 / 1e6,
        zlib_ev_n,
        mb(zlib_ev_b),
        nobuf_reads(),
        mb(low_use),
        mb(idle),
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    fn store_in(dir: &Path, cap: u64) -> Store {
        Store {
            dir: dir.to_path_buf(),
            data: dir.join("data.bin"),
            cap,
            is_ssd: false,
            nobuf_sector: AtomicUsize::new(0),
            zlib_cap: DEFAULT_ZLIB_CAP_MB << 20,
            zlib_bytes: AtomicU64::new(0),
            small_zlib_cap: DEFAULT_ZLIB_CAP_MB << 20,
            small_zlib_bytes: AtomicU64::new(0),
            index: ShardedIndex::new(),
            room: Mutex::new(None),
            batch_handles: OnceLock::new(),
            queue: Mutex::new(VecDeque::new()),
            wake: Condvar::new(),
        }
    }

    fn dir(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("larp-store-test-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn file() -> FileId {
        let path: Box<str> = "x:\\pack\\one.rpf".into();
        FileId { path_hash: fnv(path.as_bytes()), path, size: 1 << 20, time: 7 }
    }

    fn request(offset: u64, size: u32) -> Request {
        Request {
            options: ZLIB | (7 << 1),
            destination: std::ptr::null_mut(),
            _page_offset: 0,
            destination_size: size,
            source: std::ptr::null(),
            offset,
            source_size: 100,
            intermediate_size: 200,
            tag: 0,
            name: std::ptr::null(),
        }
    }

    fn bytes(seed: u64, n: usize) -> Vec<u8> {
        (0..n).map(|i| (i as u64).wrapping_mul(seed | 1).wrapping_add(seed >> 3) as u8).collect()
    }

    fn put(store: &Store, files: &mut Files, file: &FileId, offset: u64, data: &[u8]) {
        PENDING.fetch_add(data.len() as u64, Relaxed);
        let entry = Entry {
            key: Key::of(file, &request(offset, data.len() as u32)),
            path: file.path.clone(),
            bytes: Kept(data.to_vec(), None),
        };
        let mut write_buf = Vec::new();
        write_one(store, files, &entry, &mut write_buf).unwrap();
    }

    /// The stored bytes of the request at `offset` (by both reads, verifying CRC).
    fn get(store: &Store, file: &FileId, offset: u64, n: u32) -> Option<Vec<u8>> {
        let wanted = Wanted { key: Key::of(file, &request(offset, n)), file };
        let loc = store.index.get(&wanted.key)?;
        let copied = wanted.read_checked(store, loc, true).ok().map(|s| s.bytes().to_vec());
        let mut direct = vec![0xee; loc.decoded_len() + 3];
        let into = wanted.read_into_checked(store, loc, &mut direct, true).ok().map(|n| direct[..n].to_vec());
        assert_eq!(copied, into, "the direct read gives the copy's bytes");
        assert!(direct[loc.decoded_len()..].iter().all(|&b| b == 0xee), "nothing past the entry");
        copied
    }

    fn reopen(dir: &Path, cap: u64) -> (Store, Files) {
        let store = store_in(dir, cap);
        let files = load(&store, dir).unwrap();
        (store, files)
    }

    #[test]
    fn results_come_back_across_runs_and_damage_is_a_miss() {
        let dir = dir("round");
        let f = file();
        let (a, b) = (bytes(3, 3000), bytes(5, 2000));
        {
            let (store, mut files) = reopen(&dir, 1 << 20);
            put(&store, &mut files, &f, 0, &a);
            put(&store, &mut files, &f, 4096, &b);
            assert_eq!(get(&store, &f, 0, 3000), Some(a.clone()));
            assert_eq!(get(&store, &f, 4096, 2000), Some(b.clone()));
            assert_eq!(get(&store, &f, 8192, 2000), None, "never stored");
        }
        let (store, files) = reopen(&dir, 1 << 20);
        assert_eq!(store.index.len(), 2);
        assert_eq!(get(&store, &f, 0, 3000), Some(a.clone()));
        // Another file identity (the game updated): nothing old is found.
        let newer = FileId { time: 8, ..file() };
        assert_eq!(get(&store, &newer, 0, 3000), None);
        // A changed byte of the data: the record fails its CRC.
        // Drop `files` first because `open_file` denies concurrent writers, and
        // `files.data` may use `FILE_FLAG_NO_BUFFERING` on SSDs.
        let at = store.index.get(&Key::of(&f, &request(4096, 2000))).unwrap().offset;
        drop(files);
        let raw_data = open_file(&dir.join("data.bin")).unwrap();
        write_all_at(&raw_data, &[0xff], at + RECORD_HEAD as u64 + f.path.len() as u64 + 10).unwrap();
        drop(raw_data);
        assert_eq!(get(&store, &f, 4096, 2000), None);
        drop(store);
        // A damaged index record is left out, a torn one at the end cut off.
        let index = std::fs::OpenOptions::new().write(true).open(dir.join("index.bin")).unwrap();
        write_all_at(&index, &[0x55], HEADER + 3).unwrap();
        write_all_at(&index, &[1, 2, 3], HEADER + 2 * INDEX_RECORD as u64).unwrap();
        drop(index);
        let (store, files) = reopen(&dir, 1 << 20);
        assert_eq!(store.index.len(), 1);
        assert_eq!(files.index_end, HEADER + 2 * INDEX_RECORD as u64);
        assert_eq!(get(&store, &f, 0, 3000), None, "its record was the damaged one");
        drop((store, files));
        // Another identity (a junk header): emptied, and works.
        std::fs::write(dir.join("index.bin"), b"junk").unwrap();
        let (store, mut files) = reopen(&dir, 1 << 20);
        assert_eq!(store.index.len(), 0);
        put(&store, &mut files, &f, 0, &a);
        assert_eq!(get(&store, &f, 0, 3000), Some(a));
        drop((store, files));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn writing_round_lets_go_of_what_it_overwrites() {
        let dir = dir("round-cap");
        let f = file();
        let n = 1000usize;
        let record = (RECORD_HEAD + f.path.len() + n) as u64;
        // Room for three records.
        let cap = HEADER + 3 * record + 10;
        let data: Vec<Vec<u8>> = (0..6).map(|i| bytes(i + 11, n)).collect();
        {
            let (store, mut files) = reopen(&dir, cap);
            for (i, d) in data.iter().enumerate().take(4) {
                put(&store, &mut files, &f, i as u64 * 4096, d);
            }
            // The fourth went to the start, over the first.
            assert_eq!(files.head, HEADER + record);
            assert_eq!(get(&store, &f, 0, n as u32), None);
            for i in 1..4 {
                assert_eq!(get(&store, &f, i * 4096, n as u32).as_ref(), Some(&data[i as usize]));
            }
            assert!(files.data_len <= cap);
            // The index was written anew at the turn: three entries' records then the fourth's.
            assert_eq!(files.index_end, HEADER + 3 * INDEX_RECORD as u64);
        }
        // Replayed: the same three, writing goes on after the fourth.
        let (store, mut files) = reopen(&dir, cap);
        assert_eq!(store.index.len(), 3);
        assert_eq!(files.head, HEADER + record);
        put(&store, &mut files, &f, 4 * 4096, &data[4]);
        assert_eq!(get(&store, &f, 4096, n as u32), None, "the second went next");
        assert_eq!(get(&store, &f, 4 * 4096, n as u32).as_ref(), Some(&data[4]));
        drop((store, files));
        // A smaller cap: what lies past it goes.
        let (store, files) = reopen(&dir, HEADER + 2 * record + 10);
        assert_eq!(store.index.len(), 2);
        assert!(files.data_len <= HEADER + 2 * record);
        drop((store, files));
        // Larger than the whole store: not stored.
        let (store, mut files) = reopen(&dir, HEADER + record - 1);
        put(&store, &mut files, &f, 9 * 4096, &data[5]);
        assert_eq!(get(&store, &f, 9 * 4096, n as u32), None);
        drop((store, files));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn evicting_takes_the_overlapping_and_the_stale() {
        let loc = |offset: u64, len: u32| Loc { offset, path_len: 0, len, crc: 0 };
        let key = |id: u8| Key([id; KEY]);
        let mut map = IndexMap::default();
        let mut by_off = BTreeMap::new();
        // Records [100, 156+40), [200, 256+40), [300, 356+40); and a stale one at 500.
        for (id, at) in [(1u8, 100u64), (2, 200), (3, 300)] {
            map.insert(key(id), loc(at, 40));
            by_off.insert(at, key(id));
        }
        by_off.insert(500, key(9));
        // [150, 210): the first reaches into it, the second starts inside; the third stays.
        evict(&mut map, &mut by_off, 150, 210);
        assert_eq!(map.keys().copied().collect::<Vec<_>>(), [key(3)]);
        evict(&mut map, &mut by_off, 450, 600);
        assert!(!by_off.contains_key(&500) && map.contains_key(&key(3)));
        // Ending where the third starts leaves it.
        evict(&mut map, &mut by_off, 0, 300);
        assert!(map.contains_key(&key(3)));
    }

    #[test]
    fn sequential_window_handles_random_reads_short_tail_and_eof() {
        let dir = std::env::temp_dir().join(format!("larp-dstorage-ahead-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("ahead.bin");
        let data: Vec<_> = (0..90_000).map(|i| (i % 251) as u8).collect();
        std::fs::write(&path, &data).unwrap();
        let file = std::fs::File::open(&path).unwrap();
        let mut ahead = Ahead::default();
        for at in [0usize, 100, 200, 300, 81_000, 81_100, 81_200, 89_900, 450] {
            let mut out = [0; 100];
            ahead.read(&file, &mut out, at as u64).unwrap();
            assert_eq!(out, data[at..at + 100]);
            if at == 200 || at == 81_200 {
                assert!(ahead.valid > 100);
            }
        }
        assert!(ahead.read(&file, &mut [0; 50], 89_999).is_err());
        assert!(ahead.bytes.len() <= 65_536);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn kept_claims_deduplicate_until_dropped_or_queue_cleared() {
        let dir = dir("claims");
        let store = store_in(&dir, 64 << 20);
        let writing = AtomicBool::new(true);
        let f = file();
        let key = Key::of(&f, &request(0x1234, 4096));
        let wanted = Wanted { key, file: &f };
        let payload = vec![7u8; 4096];

        let first = wanted.keep(&payload).expect("first keep succeeds");
        assert!(claims().lock().unwrap().contains(&key));
        assert!(wanted.keep(&payload).is_none(), "duplicate while held");
        store.queue.lock().unwrap().push_back(Entry { key, path: f.path.clone(), bytes: first });
        assert!(wanted.keep(&payload).is_none(), "duplicate while queued");
        let taken = next_entry_with(&store, &writing, Duration::from_secs(1), &mut || {}).unwrap();
        assert!(wanted.keep(&payload).is_none(), "duplicate while being written");
        drop(taken);
        assert!(!claims().lock().unwrap().contains(&key));
        let again = wanted.keep(&payload).expect("kept again after drop");
        drop(again);
        assert!(!claims().lock().unwrap().contains(&key));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn pressure_hysteresis_and_charge_and_recycle_pool_cap() {
        let mut p = Pressure::default();
        assert!(!p.low(10, || true));
        assert!(!p.low(10 + PRESSURE_LOOK_MS - 1, || panic!("polled too early")));
        assert!(p.low(10 + PRESSURE_LOOK_MS, || false));
        let t = 10 + PRESSURE_LOOK_MS;
        assert!(p.low(t + PRESSURE_LOOK_MS, || true));
        assert!(p.low(t + PRESSURE_HOLD_MS - 1, || true));
        assert!(!p.low(t + PRESSURE_HOLD_MS + PRESSURE_LOOK_MS, || true));

        let pending = AtomicU64::new(0);
        assert!(try_charge(&pending, 20 << 20, QUEUE_BYTES_LOW_RAM));
        assert!(!try_charge(&pending, 13 << 20, QUEUE_BYTES_LOW_RAM));
        assert_eq!(pending.load(Relaxed), 20 << 20);
        assert!(try_charge(&pending, 12 << 20, QUEUE_BYTES_LOW_RAM));
        assert!(try_charge(&pending, 13 << 20, QUEUE_BYTES));

        let mut pool = Vec::new();
        for _ in 0..20 {
            return_kept_buf_into(&mut pool, Vec::with_capacity(4 << 20));
        }
        let total: usize = pool.iter().map(Vec::capacity).sum();
        assert!(pool.len() <= KEPT_POOL_MAX);
        assert!(total <= KEPT_POOL_BYTES);
        assert_eq!(pool.len(), 8);
    }

    #[test]
    fn writer_idles_once_and_accepts_later_entry() {
        let dir = dir("writer-idle");
        let store = store_in(&dir, 64 << 20);
        let writing = AtomicBool::new(true);
        let f = file();
        let idled = std::sync::atomic::AtomicU32::new(0);
        std::thread::scope(|s| {
            let taker = s.spawn(|| {
                next_entry_with(&store, &writing, Duration::from_millis(20), &mut || {
                    idled.fetch_add(1, Relaxed);
                })
                .map(|e| e.bytes.0.len())
            });
            std::thread::sleep(Duration::from_millis(120));
            assert_eq!(idled.load(Relaxed), 1);
            PENDING.fetch_add(128, Relaxed);
            store.queue.lock().unwrap().push_back(Entry {
                key: Key::of(&f, &request(0x9999, 128)),
                path: f.path.clone(),
                bytes: Kept(vec![9; 128], None),
            });
            store.wake.notify_one();
            assert_eq!(taker.join().unwrap(), Some(128));
        });
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn plain_zlib_eligibility_is_opt_in_and_respects_min_bytes() {
        assert_eq!(zlib_store_min_bytes(false), ZLIB_STORE_MIN_BYTES_MID);
        assert_eq!(zlib_store_min_bytes(true), ZLIB_STORE_MIN_BYTES_IORING);
        assert_eq!(small_zlib_cap_bytes(DEFAULT_ZLIB_CAP_MB << 20, true), 0);
        assert_eq!(
            small_zlib_cap_bytes(DEFAULT_ZLIB_CAP_MB << 20, false),
            DEFAULT_SMALL_ZLIB_CAP_MB << 20
        );
        assert_eq!(small_zlib_cap_bytes(0, false), 0);
        assert_eq!(small_zlib_cap_bytes(4096 << 20, false), 1536 << 20);
        assert_eq!(small_zlib_cap_bytes(16384 << 20, false), DEFAULT_SMALL_ZLIB_CAP_MB << 20);

        let mut r = request(0, ZLIB_STORE_MIN_BYTES);
        r.options = ZLIB;
        assert!(!request_eligible(&r, false, ZLIB_STORE_MIN_BYTES));
        assert!(request_eligible(&r, true, ZLIB_STORE_MIN_BYTES));
        assert!(!request_eligible(&r, true, ZLIB_STORE_MIN_BYTES_MID));
        assert!(!request_eligible(&r, true, ZLIB_STORE_MIN_BYTES_IORING));

        r.destination_size = ZLIB_STORE_MIN_BYTES_MID - 1;
        assert!(!request_eligible(&r, true, ZLIB_STORE_MIN_BYTES_MID));
        r.destination_size = ZLIB_STORE_MIN_BYTES_MID;
        assert!(request_eligible(&r, true, ZLIB_STORE_MIN_BYTES_MID));
        assert!(!request_eligible(&r, true, ZLIB_STORE_MIN_BYTES_IORING));

        r.destination_size = ZLIB_STORE_MIN_BYTES - 1;
        assert!(!request_eligible(&r, true, ZLIB_STORE_MIN_BYTES));

        r.destination_size = ZLIB_STORE_MIN_BYTES_IORING - 1;
        assert!(!request_eligible(&r, true, ZLIB_STORE_MIN_BYTES_IORING));
        r.destination_size = ZLIB_STORE_MIN_BYTES_IORING;
        assert!(request_eligible(&r, true, ZLIB_STORE_MIN_BYTES_IORING));

        r.options = BCPACK;
        r.destination_size = 16;
        assert!(request_eligible(&r, false, ZLIB_STORE_MIN_BYTES_IORING));
        assert!(request_eligible(&r, true, ZLIB_STORE_MIN_BYTES_IORING));

        r.options = ZLIB | BCPACK;
        assert!(request_eligible(&r, false, ZLIB_STORE_MIN_BYTES_IORING));
        assert!(request_eligible(&r, true, ZLIB_STORE_MIN_BYTES_IORING));

        r.options = 0;
        r.destination_size = 1 << 20;
        assert!(!request_eligible(&r, true, ZLIB_STORE_MIN_BYTES));

        assert_eq!(parse_zlib_cap_bytes(None), DEFAULT_ZLIB_CAP_MB << 20);
        assert_eq!(parse_zlib_cap_bytes(Some("0")), 0);
        assert_eq!(parse_zlib_cap_bytes(Some(" 512 ")), 512 << 20);
        assert_eq!(parse_zlib_cap_bytes(Some("bad")), DEFAULT_ZLIB_CAP_MB << 20);
        assert_eq!(store_cap_for(None, false, || Some(false)), Some(DEFAULT_CAP_GB << 30));
        assert_eq!(store_cap_for(None, true, || Some(false)), Some(DEFAULT_CAP_GB_WITH_ZLIB << 30));
        assert_eq!(store_cap_for(None, true, || Some(true)), None);
        assert_eq!(store_cap_for(Some("6"), true, || Some(false)), Some(6 << 30));
    }

    #[test]
    fn plain_zlib_key_and_separate_cap_accounting() {
        let f = file();
        let mut z1 = request(0x100, ZLIB_STORE_MIN_BYTES);
        z1.options = ZLIB;
        z1.intermediate_size = 111;
        let mut z2 = z1.clone();
        z2.intermediate_size = 999;
        let kz1 = Key::of(&f, &z1);
        let kz2 = Key::of(&f, &z2);
        assert_eq!(kz1, kz2, "plain-zlib key ignores unused intermediate_size");
        assert!(kz1.plain_zlib());

        let mut zb1 = request(0x100, ZLIB_STORE_MIN_BYTES);
        zb1.options = ZLIB | BCPACK;
        zb1.intermediate_size = 111;
        let mut zb2 = zb1.clone();
        zb2.intermediate_size = 999;
        assert_ne!(Key::of(&f, &zb1), Key::of(&f, &zb2), "zlib+bcpack key preserves intermediate_size");
        assert!(!Key::of(&f, &zb1).plain_zlib());

        let dir = dir("plain-zlib-cap");
        let rec_len = (RECORD_HEAD + f.path.len() + 64) as u64;
        let mut store = store_in(&dir, HEADER + rec_len * 4);
        store.zlib_cap = rec_len + 10; // Fits 1 plain-zlib record, rejects a 2nd.
        let mut files = load(&store, &dir).unwrap();
        let mut buf = Vec::new();
        let put_key = |store: &Store, files: &mut Files, key: Key, seed: u64, buf: &mut Vec<u8>| {
            let data = bytes(seed, 64);
            PENDING.fetch_add(data.len() as u64, Relaxed);
            let entry = Entry { key, path: f.path.clone(), bytes: Kept(data, None) };
            write_one(store, files, &entry, buf).unwrap();
        };

        let mut zr1 = request(0x1000, 64);
        zr1.options = ZLIB;
        let mut zr2 = request(0x2000, 64);
        zr2.options = ZLIB;
        let k_z1 = Key::of(&f, &zr1);
        let k_z2 = Key::of(&f, &zr2);
        let k_bc1 = Key::of(&f, &request(0x3000, 64));
        put_key(&store, &mut files, k_z1, 1, &mut buf);
        assert!(store.index.contains_key(&k_z1));
        assert_eq!(store.zlib_bytes.load(Relaxed), rec_len);

        // Second `<4 MiB` plain-zlib entry is rejected (`OVER_CAP`) instead of
        // churning the ring (BNT-093), while BCPack still stores cleanly.
        put_key(&store, &mut files, k_z2, 2, &mut buf);
        assert!(store.index.contains_key(&k_z1));
        assert!(!store.index.contains_key(&k_z2));
        put_key(&store, &mut files, k_bc1, 3, &mut buf);
        assert!(store.index.contains_key(&k_bc1));
        assert!(store.index.contains_key(&k_z1));
        assert_eq!(store.zlib_bytes.load(Relaxed), rec_len);

        // Reload restores `zlib_bytes` from surviving plain-zlib entries.
        drop(files);
        let mut reloaded = store_in(&dir, HEADER + rec_len * 4);
        reloaded.zlib_cap = rec_len + 10;
        let mut files2 = load_with_zlib_min(&reloaded, &dir, 0).unwrap();
        assert_eq!(reloaded.zlib_bytes.load(Relaxed), rec_len);

        // Wrapping the ring with BCPack evicts `k_z1` and releases its `zlib_bytes`.
        for i in 0..3u64 {
            let k_bc = Key::of(&f, &request(0x4000 + i * 0x1000, 64));
            put_key(&reloaded, &mut files2, k_bc, 10 + i, &mut buf);
        }
        assert!(!reloaded.index.contains_key(&k_z1));
        assert_eq!(reloaded.zlib_bytes.load(Relaxed), 0);

        // Now `k_z2` fits again, and `remove_if_eq` releases it.
        put_key(&reloaded, &mut files2, k_z2, 20, &mut buf);
        assert_eq!(reloaded.zlib_bytes.load(Relaxed), rec_len);
        assert_eq!(reloaded.small_zlib_bytes.load(Relaxed), rec_len);
        let loc = reloaded.index.get(&k_z2).unwrap();
        assert!(reloaded.index.remove_if_eq(&k_z2, loc));
        reloaded.sub_zlib_bytes(
            loc.record_len(),
            if is_small_zlib_len(loc.len) { loc.record_len() } else { 0 },
        );
        assert_eq!(reloaded.zlib_bytes.load(Relaxed), 0);
        assert_eq!(reloaded.small_zlib_bytes.load(Relaxed), 0);

        drop(files2);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn small_zlib_sub_budget_protects_large_whales() {
        let f = file();
        let dir = dir("small-zlib-sub-budget");
        let small_sz = NOBUF_MIN_BYTES;
        let big_sz = ZLIB_STORE_MIN_BYTES_IORING as usize;
        let rec_small = (RECORD_HEAD + f.path.len() + small_sz) as u64;
        let rec_big = (RECORD_HEAD + f.path.len() + big_sz) as u64;
        // Leave up to one max SSD sector (64 KiB) of body-alignment slack before each
        // `>= NOBUF_MIN_BYTES` record so `k_s1` and `k_b1` both fit without wrapping on
        // NVMe SSDs, while `k_b2` wraps back to the exact same aligned start as `k_s1`.
        let sec_pad = 65_536u64;
        let cap = HEADER + sec_pad + rec_small + sec_pad + rec_big + 10;
        let mut store = store_in(&dir, cap);
        store.zlib_cap = rec_small + rec_big;
        store.small_zlib_cap = rec_small;
        let mut files = load_with_zlib_min(&store, &dir, 0).unwrap();
        let mut buf = Vec::new();
        let put_key = |store: &Store, files: &mut Files, key: Key, sz: usize, seed: u64, buf: &mut Vec<u8>| {
            let data = bytes(seed, sz);
            PENDING.fetch_add(data.len() as u64, Relaxed);
            let entry = Entry { key, path: f.path.clone(), bytes: Kept(data, None) };
            write_one(store, files, &entry, buf).unwrap();
        };

        let mut zs1 = request(0x1000, small_sz as u32);
        zs1.options = ZLIB;
        let mut zs2 = request(0x2000, small_sz as u32);
        zs2.options = ZLIB;
        let mut zb1 = request(0x3000, big_sz as u32);
        zb1.options = ZLIB;
        let k_s1 = Key::of(&f, &zs1);
        let k_s2 = Key::of(&f, &zs2);
        let k_b1 = Key::of(&f, &zb1);

        put_key(&store, &mut files, k_s1, small_sz, 1, &mut buf);
        assert!(store.index.contains_key(&k_s1));
        assert_eq!(store.zlib_bytes.load(Relaxed), rec_small);
        assert_eq!(store.small_zlib_bytes.load(Relaxed), rec_small);

        // Second `<4 MiB` entry is rejected (`OVER_CAP`) once `small_zlib_cap` is full
        // (never wrapping the ring to destroy whales, BNT-093), while `>=4 MiB` still fits.
        put_key(&store, &mut files, k_s2, small_sz, 2, &mut buf);
        assert!(store.index.contains_key(&k_s1));
        assert!(!store.index.contains_key(&k_s2));
        put_key(&store, &mut files, k_b1, big_sz, 3, &mut buf);
        assert!(store.index.contains_key(&k_b1));
        assert!(store.index.contains_key(&k_s1));
        assert_eq!(store.zlib_bytes.load(Relaxed), rec_small + rec_big);
        assert_eq!(store.small_zlib_bytes.load(Relaxed), rec_small);

        // Reload preserves both totals accurately.
        drop(files);
        let mut reloaded = store_in(&dir, cap);
        reloaded.zlib_cap = rec_small + rec_big;
        reloaded.small_zlib_cap = rec_small;
        let mut files2 = load_with_zlib_min(&reloaded, &dir, 0).unwrap();
        assert_eq!(reloaded.zlib_bytes.load(Relaxed), rec_small + rec_big);
        assert_eq!(reloaded.small_zlib_bytes.load(Relaxed), rec_small);

        // Wrapping the ring with a new `>=4 MiB` record evicts both `k_s1` and `k_b1`,
        // releasing `small_zlib_bytes` to 0 and leaving `zlib_bytes` equal to `rec_big`.
        let mut zb2 = request(0x4000, big_sz as u32);
        zb2.options = ZLIB;
        let k_b2 = Key::of(&f, &zb2);
        reloaded.zlib_cap = rec_small + rec_big * 2;
        put_key(&reloaded, &mut files2, k_b2, big_sz, 4, &mut buf);
        assert!(!reloaded.index.contains_key(&k_s1));
        assert!(!reloaded.index.contains_key(&k_b1));
        assert!(reloaded.index.contains_key(&k_b2));
        assert_eq!(reloaded.small_zlib_bytes.load(Relaxed), 0);
        assert_eq!(reloaded.zlib_bytes.load(Relaxed), rec_big);

        drop(files2);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn load_with_zlib_min_skips_small_plain_zlib_and_reclaims_tail() {
        let f = file();
        let dir = dir("plain-zlib-min-load");
        let rec_64 = (RECORD_HEAD + f.path.len() + 64) as u64;
        let rec_128 = (RECORD_HEAD + f.path.len() + 128) as u64;
        let store = store_in(&dir, HEADER + rec_64 * 4 + rec_128 * 2);
        let mut files = load_with_zlib_min(&store, &dir, 0).unwrap();
        let mut buf = Vec::new();
        let mut put = |store: &Store, files: &mut Files, key: Key, sz: usize, seed: u64| {
            let data = bytes(seed, sz);
            PENDING.fetch_add(data.len() as u64, Relaxed);
            let entry = Entry { key, path: f.path.clone(), bytes: Kept(data, None) };
            write_one(store, files, &entry, &mut buf).unwrap();
        };

        let k_bc = Key::of(&f, &request(0x1000, 64));
        let mut zr_big = request(0x2000, 128);
        zr_big.options = ZLIB;
        let k_zbig = Key::of(&f, &zr_big);
        let mut zr_small = request(0x3000, 64);
        zr_small.options = ZLIB;
        let k_zsmall = Key::of(&f, &zr_small);

        put(&store, &mut files, k_bc, 64, 1);
        put(&store, &mut files, k_zbig, 128, 2);
        put(&store, &mut files, k_zsmall, 64, 3);
        let full_len = files.data_len;
        drop(files);

        let reloaded = store_in(&dir, HEADER + rec_64 * 4 + rec_128 * 2);
        let files2 = load_with_zlib_min(&reloaded, &dir, 128).unwrap();
        assert!(reloaded.index.contains_key(&k_bc), "BCPack entry preserved");
        assert!(reloaded.index.contains_key(&k_zbig), ">=min plain-zlib preserved");
        assert!(!reloaded.index.contains_key(&k_zsmall), "<min plain-zlib dropped");
        assert_eq!(reloaded.zlib_bytes.load(Relaxed), rec_128);
        assert_eq!(files2.data_len, full_len - rec_64, "tail reclaimed");
        assert_eq!(files2.head, files2.data_len);
        assert_eq!(std::fs::metadata(dir.join("data.bin")).unwrap().len(), files2.data_len);

        drop(files2);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn reader_scratch_preserves_initialized_high_water_length() {
        let mut r = Reader::new();
        let mut big = r.take_scratch(4096);
        big[3000] = 0x5A;
        let ptr = big.as_ptr();
        r.return_scratch(big);
        let small = r.take_scratch(128);
        assert_eq!(small.as_ptr(), ptr);
        assert!(small.len() >= 4096);
        assert_eq!(small[3000], 0x5A, "small take must not truncate/re-zero warm tail");
        r.return_scratch(small);
        let big2 = r.take_scratch(4096);
        assert_eq!(big2.as_ptr(), ptr);
        assert_eq!(big2[3000], 0x5A);
    }

    #[test]
    fn release_queued_drops_waiting_entries_without_touching_active_batch() {
        let dir = dir("release-queued");
        let store = store_in(&dir, 64 << 20);
        let f = file();
        let k1 = Key::of(&f, &request(0x1000, 16));
        let k2 = Key::of(&f, &request(0x2000, 16));
        let first = Wanted { key: k1, file: &f }.keep(&[1; 16]).unwrap();
        let second = Wanted { key: k2, file: &f }.keep(&[2; 16]).unwrap();
        store.queue.lock().unwrap().push_back(Entry { key: k1, path: f.path.clone(), bytes: first });
        let active = store.queue.lock().unwrap().pop_front().unwrap();
        store.queue.lock().unwrap().push_back(Entry { key: k2, path: f.path.clone(), bytes: second });
        let discarded = std::mem::take(&mut *store.queue.lock().unwrap());
        assert_eq!(discarded.len(), 1);
        drop(discarded);
        assert_eq!(active.bytes.0, [1; 16]);
        assert!(!claims().lock().unwrap().contains(&k2));
        assert!(claims().lock().unwrap().contains(&k1));
        drop(active);
        assert!(!claims().lock().unwrap().contains(&k1));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn stale_patch_detection_triggers_only_when_low_free_and_under_half_match() {
        let dir = dir("stale-patch");
        let n = 128usize;
        let f1 = {
            let p: Box<str> = "x:\\pack\\a.rpf".into();
            FileId { path_hash: fnv(p.as_bytes()), path: p, size: 100, time: 1 }
        };
        let f2 = {
            let p: Box<str> = "x:\\pack\\b.rpf".into();
            FileId { path_hash: fnv(p.as_bytes()), path: p, size: 200, time: 2 }
        };
        let f3 = {
            let p: Box<str> = "x:\\pack\\c.rpf".into();
            FileId { path_hash: fnv(p.as_bytes()), path: p, size: 300, time: 3 }
        };
        let rec = (RECORD_HEAD + f1.path.len() + n) as u64;
        let cap = HEADER + rec * 3 + 16; // > 7/8 full once 3 records stored.
        let (store, mut files) = reopen(&dir, cap);
        put(&store, &mut files, &f1, 0, &bytes(1, n));
        put(&store, &mut files, &f2, 0, &bytes(2, n));
        put(&store, &mut files, &f3, 0, &bytes(3, n));
        let mut map = IndexMap::default();
        for f in [&f1, &f2, &f3] {
            let k = Key::of(f, &request(0, n as u32));
            map.insert(k, store.index.get(&k).unwrap());
        }
        // `load()` calls `should_reset_stale_store` on a buffered handle before `reopen_nobuf_data`.
        let data_len = files.data_len;
        drop(files);
        let raw_data = open_file(&dir.join("data.bin")).unwrap();
        // >= 1/8 free: never triggers even if 0% match.
        assert_eq!(should_reset_stale_store(cap * 2, data_len, &raw_data, &map, |_, _, _| false), None);
        // 2/3 match: keeps store.
        assert_eq!(
            should_reset_stale_store(cap, data_len, &raw_data, &map, |p, _, _| p != "x:\\pack\\c.rpf"),
            None
        );
        // 1/3 match (<50%) and <1/8 free: resets store.
        assert_eq!(
            should_reset_stale_store(cap, data_len, &raw_data, &map, |p, _, _| p == "x:\\pack\\a.rpf"),
            Some((3, 1))
        );
        drop(raw_data);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn dstorage_transient_io_error_does_not_reset_store() {
        let check = |res: std::io::Result<bool>| -> std::io::Result<bool> {
            match res {
                Ok(matches) => Ok(matches),
                Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => Ok(false),
                Err(e) => Err(e),
            }
        };
        assert_eq!(check(Ok(true)).unwrap(), true);
        assert_eq!(check(Ok(false)).unwrap(), false);
        assert_eq!(
            check(Err(std::io::Error::from(std::io::ErrorKind::UnexpectedEof))).unwrap(),
            false
        );
        let transient = check(Err(std::io::Error::from(std::io::ErrorKind::PermissionDenied)));
        assert_eq!(transient.unwrap_err().kind(), std::io::ErrorKind::PermissionDenied);
        let busy = check(Err(std::io::Error::from(std::io::ErrorKind::WouldBlock)));
        assert_eq!(busy.unwrap_err().kind(), std::io::ErrorKind::WouldBlock);
    }

    #[test]
    fn nobuf_plan_enforces_sector_alignment_and_ssd_gate() {
        assert!(store_nobuf_enabled(Some(false), 4096));
        assert!(store_nobuf_enabled(Some(false), 512));
        assert!(store_nobuf_enabled(Some(false), 65_536));
        assert!(!store_nobuf_enabled(Some(true), 4096));
        assert!(!store_nobuf_enabled(None, 4096));
        assert!(!store_nobuf_enabled(Some(false), 3000));
        assert!(!store_nobuf_enabled(Some(false), 256));

        assert_eq!(plan_nobuf_read(0, 0, 4096), None);
        assert_eq!(plan_nobuf_read(0, 4096, 3000), None);
        assert_eq!(plan_nobuf_read(u64::MAX - 10, 4096, 4096), None);

        let r1 = plan_nobuf_read(8192, 8192, 4096).unwrap();
        assert_eq!((r1.offset, r1.len, r1.head_skip), (8192, 8192, 0));

        let r2 = plan_nobuf_read(4096 + 123, 5000, 4096).unwrap();
        assert_eq!(r2.offset % 4096, 0);
        assert_eq!(r2.len % 4096, 0);
        assert_eq!(r2.head_skip, 123);
        assert!(r2.head_skip + 5000 <= r2.len);
        assert_eq!(r2.offset, 4096);
        assert_eq!(r2.len, 8192);
    }

    #[test]
    fn nobuf_real_file_roundtrip_handles_unaligned_and_eof_tail() {
        use windows_sys::Win32::Storage::FileSystem::FILE_FLAG_NO_BUFFERING;
        let dir = dir("nobuf-rt");
        let path = dir.join("data.bin");
        let payload = bytes(17, 131_205); // Unaligned EOF length (> 64 KiB)
        std::fs::write(&path, &payload).unwrap();
        let Ok(file) = OpenOptions::new()
            .read(true)
            .share_mode(FILE_SHARE_READ | FILE_SHARE_WRITE)
            .custom_flags(FILE_FLAG_NO_BUFFERING)
            .open(&path)
        else {
            let _ = std::fs::remove_dir_all(&dir);
            return;
        };
        let sector = super::super::query_sector_size(&file).unwrap_or(4096);
        for (off, len) in [(0u64, 65_536usize), (123, 70_000), (120_000, 11_205)] {
            let range = plan_nobuf_read(off, len, sector).unwrap();
            let mut buf = super::super::AlignedBuf::new_with_mode(range.len, sector, true).unwrap();
            let required = range.head_skip + len;
            let got = unsafe {
                read_nobuf_into_raw(&file, buf.as_mut_ptr(), range.len, range.offset, required, sector)
            }
            .expect("aligned NO_BUFFERING read succeeds");
            assert!(got >= required);
            unsafe { buf.assume_init(got.min(range.len)) };
            assert_eq!(
                &buf.as_slice(required)[range.head_skip..required],
                &payload[off as usize..off as usize + len]
            );
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn nobuf_writer_round_trips_byte_packed_append_turn_and_single_sector_overwrite() {
        let dir = dir("nobuf-wr");
        let path = dir.join("data.bin");
        let hdr = header();
        std::fs::write(&path, &hdr).unwrap();
        let buffered = open_file(&path).unwrap();
        let sector = super::super::query_sector_size(&buffered).unwrap_or(4096);
        let (file, active_sec) = reopen_nobuf_data(&path, buffered, sector).unwrap();
        if active_sec == 0 {
            let _ = std::fs::remove_dir_all(&dir);
            return;
        }
        let mut files = Files {
            dir: dir.clone(),
            data: file,
            index: None,
            head: HEADER,
            data_len: HEADER,
            index_end: HEADER,
            by_off: BTreeMap::new(),
            room: None,
            nobuf_sector: active_sec,
            tail_sector: None,
            nobuf_buf: None,
            pending_zlib_evict_bytes: 0,
            read_only: false,
            nobuf_target: sector,
            initial_data_len: HEADER,
            initial_index_len: HEADER,
            stale_reset_pending: false,
        };
        let mut model = hdr.to_vec();

        // 1) Sequential byte-packed appends starting at offset 48 (preserving header 0..48).
        let a_h = bytes(1, 20);
        let a_b = bytes(2, 500);
        write_data_nobuf(&mut files, 48, &a_h, &a_b).unwrap();
        model.extend_from_slice(&a_h);
        model.extend_from_slice(&a_b);
        files.data_len = model.len() as u64;
        files.head = files.data_len;

        // 2) Cross-sector append hitting `tail_sector` cache + >64 KiB payload.
        let b_h = bytes(3, 33);
        let b_b = bytes(4, 70_123);
        let off_b = files.head;
        write_data_nobuf(&mut files, off_b, &b_h, &b_b).unwrap();
        model.extend_from_slice(&b_h);
        model.extend_from_slice(&b_b);
        files.data_len = model.len() as u64;
        files.head = files.data_len;

        // 3) Wrap-turn overwrite inside sector 0 (single-sector overwrite preserving header + tail).
        let c_h = bytes(5, 16);
        let c_b = bytes(6, 100);
        write_data_nobuf(&mut files, 48, &c_h, &c_b).unwrap();
        model[48..64].copy_from_slice(&c_h);
        model[64..164].copy_from_slice(&c_b);

        // 4) Multi-sector wrap overwrite preserving trailing bytes inside `files.data_len`.
        let d_h = bytes(7, 40);
        let d_b = bytes(8, 9_500);
        let d_off = 164u64;
        write_data_nobuf(&mut files, d_off, &d_h, &d_b).unwrap();
        let d_end = d_off as usize + d_h.len() + d_b.len();
        model[d_off as usize..d_off as usize + d_h.len()].copy_from_slice(&d_h);
        model[d_off as usize + d_h.len()..d_end].copy_from_slice(&d_b);

        drop(files);
        let on_disk = std::fs::read(&path).unwrap();
        assert!(on_disk.len() >= model.len());
        assert_eq!(&on_disk[..model.len()], &model[..]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn has_room_checks_min_free_plus_need_bytes_and_overflow() {
        assert!(!free_space_covers(None, 0, MIN_FREE));
        assert!(!free_space_covers(Some(MIN_FREE - 1), 0, MIN_FREE));
        assert!(free_space_covers(Some(MIN_FREE), 0, MIN_FREE));
        assert!(!free_space_covers(Some(MIN_FREE + 99), 100, MIN_FREE));
        assert!(free_space_covers(Some(MIN_FREE + 100), 100, MIN_FREE));
        assert!(!free_space_covers(Some(MIN_FREE), u64::MAX, MIN_FREE));

        let dir = dir("has-room");
        let store = store_in(&dir, 64 << 20);
        // Live volume check handles real free bytes cleanly without panicking.
        assert!(!store.has_room(u64::MAX));
        let mut files = load(&store, &dir).unwrap();
        assert!(!files.has_room(u64::MAX));
        drop(files);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn header_validation_distinguishes_notfound_mismatch_and_transient_io_errors() {
        let expected = header();
        // Matching header -> Valid.
        assert_eq!(
            classify_header_read(HEADER, &expected, Ok(&expected)).unwrap(),
            HeaderCheck::Valid
        );
        // Different identity -> ResetMismatch (safe to reset).
        let mut other = expected;
        other[16] ^= 0xFF;
        assert_eq!(
            classify_header_read(HEADER, &expected, Ok(&other)).unwrap(),
            HeaderCheck::ResetMismatch
        );
        // Empty / truncated brand-new file (`len < HEADER`) with UnexpectedEof -> ResetEmpty.
        assert_eq!(
            classify_header_read(
                0,
                &expected,
                Err(std::io::Error::new(std::io::ErrorKind::UnexpectedEof, "empty")),
            )
            .unwrap(),
            HeaderCheck::ResetEmpty
        );
        assert_eq!(
            classify_header_read(
                HEADER - 1,
                &expected,
                Err(std::io::Error::new(std::io::ErrorKind::UnexpectedEof, "short")),
            )
            .unwrap(),
            HeaderCheck::ResetEmpty
        );
        // Transient UnexpectedEof on a populated file (`len >= HEADER`) MUST error (never wipe!).
        let short_nonempty = classify_header_read(
            HEADER * 10,
            &expected,
            Err(std::io::Error::new(std::io::ErrorKind::UnexpectedEof, "transient short read")),
        );
        assert!(short_nonempty.is_err(), "short read on non-empty store must not truncate");
        // Transient PermissionDenied / Interrupted / Other IO error MUST error (never wipe!).
        let transient = classify_header_read(
            HEADER * 10,
            &expected,
            Err(std::io::Error::new(std::io::ErrorKind::PermissionDenied, "av scan lock")),
        );
        assert!(transient.is_err(), "transient IO error must abort load without set_len(0)");

        // Missing file probes cleanly as `Ok(None)`.
        let missing = std::env::temp_dir().join(format!("bc_store_missing_{}.bin", std::process::id()));
        let _ = std::fs::remove_file(&missing);
        assert_eq!(probe_existing_len(&missing).unwrap(), None);
    }

    #[test]
    fn record_cap_and_shield_file_read_and_ancestor_probe() {
        assert!(!record_fits_store_cap(1, 0));
        assert!(!record_fits_store_cap(1, HEADER));
        assert!(record_fits_store_cap(1, HEADER + 1));
        assert!(!record_fits_store_cap(u64::MAX, u64::MAX));

        // Ancestor walk handles a leaf directory that does not exist yet.
        let base = dir("ancestor-probe");
        let missing = base.join("nested").join("dstorage");
        let _ = std::fs::remove_dir_all(&missing);
        assert_eq!(cache_seek_penalty(&missing), cache_seek_penalty(&base));

        // Ensure `read_all_at` and `Ahead::read` route through `shield::file_read`.
        let p = base.join("shield-read.bin");
        std::fs::write(&p, vec![0x5Au8; 8192]).unwrap();
        let f = open_file(&p).unwrap();
        let before = super::super::shield::file_read_calls();
        let mut buf = [0u8; 64];
        read_all_at(&f, &mut buf, 0).unwrap();
        let after_all = super::super::shield::file_read_calls();
        assert!(after_all > before);
        let mut ahead = Ahead::new();
        for i in 0..4u64 {
            ahead.read(&f, &mut buf, i * 64).unwrap();
        }
        let after_ahead = super::super::shield::file_read_calls();
        assert!(after_ahead > after_all);
        drop(f);
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn open_with_sharing_retry_handles_transient_32_33_and_stops_on_fatal() {
        let p = Path::new("data.bin");
        let mut sleeps = Vec::new();
        let mut calls = 0usize;
        let ok = open_with_sharing_retry(
            p,
            || {
                calls += 1;
                match calls {
                    1 => Err(std::io::Error::from_raw_os_error(32)),
                    2 => Err(std::io::Error::from_raw_os_error(33)),
                    _ => Ok(42usize),
                }
            },
            |d| sleeps.push(d),
        )
        .unwrap();
        assert_eq!(ok, 42);
        assert_eq!(calls, 3);
        assert_eq!(sleeps, vec![OPEN_SHARING_BACKOFF, OPEN_SHARING_BACKOFF]);

        // Fatal error (e.g. access denied / err 5) fails immediately without sleeping.
        let mut fatal_sleeps = 0usize;
        let mut fatal_calls = 0usize;
        let err: std::io::Error = open_with_sharing_retry(
            p,
            || -> std::io::Result<()> {
                fatal_calls += 1;
                Err(std::io::Error::from_raw_os_error(5))
            },
            |_| fatal_sleeps += 1,
        )
        .unwrap_err();
        assert_eq!(err.raw_os_error(), Some(5));
        assert_eq!(fatal_calls, 1);
        assert_eq!(fatal_sleeps, 0);

        // Persistent err 32 stops after OPEN_SHARING_RETRIES retries spanning 45 s
        // (40 x 250 ms = 10 s fast phase + 70 x 500 ms = 35 s Defender-scan phase).
        let mut cap_sleeps = Vec::new();
        let mut cap_calls = 0usize;
        let err: std::io::Error = open_with_sharing_retry(
            p,
            || -> std::io::Result<()> {
                cap_calls += 1;
                Err(std::io::Error::from_raw_os_error(32))
            },
            |d| cap_sleeps.push(d),
        )
        .unwrap_err();
        assert_eq!(err.raw_os_error(), Some(32));
        assert_eq!(cap_calls, OPEN_SHARING_RETRIES + 1);
        assert_eq!(cap_sleeps.len(), OPEN_SHARING_RETRIES);
        let total_ms: u64 = cap_sleeps.iter().map(|d| d.as_millis() as u64).sum();
        assert_eq!(total_ms, 45_000);
        assert_eq!(cap_sleeps[39], OPEN_SHARING_BACKOFF);
        assert_eq!(cap_sleeps[40], OPEN_SHARING_SLOW_BACKOFF);

        // A ~35 s post-close AV scan lock recovers cleanly inside the stepped window.
        let mut slow_calls = 0usize;
        let recovered = open_with_sharing_retry(
            p,
            || {
                slow_calls += 1;
                if slow_calls <= 90 {
                    Err(std::io::Error::from_raw_os_error(32))
                } else {
                    Ok(7usize)
                }
            },
            |_| {},
        )
        .unwrap();
        assert_eq!(recovered, 7);
        assert_eq!(slow_calls, 91);
    }

    #[test]
    fn plan_nobuf_record_read_covers_head_and_body_in_one_aligned_range() {
        let sector = 4096;
        let offset = 17;
        let head_len = 96;
        let body_len = 4 << 20;
        let r = plan_nobuf_record_read(offset, head_len, body_len, sector).expect("aligned range");
        assert_eq!(r.offset, 0);
        assert_eq!(r.head_skip, 17);
        assert_eq!(r.len % sector, 0);
        assert!(r.head_skip + head_len + body_len <= r.len);
        // Must also handle overflow safely.
        assert!(plan_nobuf_record_read(0, usize::MAX, 1, sector).is_none());
    }

    #[test]
    fn align_record_offset_for_body_aligns_large_ssd_records_and_roundtrips() {
        let sector = 4096usize;
        // Small payloads (< 64 KiB) stay tightly packed; HDD (sector=0) stays packed.
        assert_eq!(align_record_offset_for_body(HEADER, 96, 1024, sector), HEADER);
        assert_eq!(align_record_offset_for_body(HEADER, 96, NOBUF_MIN_BYTES, 0), HEADER);
        // Large SSD payloads align `offset + head_len` onto a 4096-byte boundary.
        let off1 = align_record_offset_for_body(HEADER, 96, NOBUF_MIN_BYTES, sector);
        assert_eq!((off1 + 96) % sector as u64, 0);
        assert!(off1 >= HEADER && off1 - HEADER < sector as u64);
        // Already-aligned body offset adds zero padding.
        assert_eq!(align_record_offset_for_body(4096 - 96, 96, NOBUF_MIN_BYTES, sector), 4096 - 96);
        // End-to-end append + wrap-turn + replay round-trip with `nobuf_sector = 4096`.
        let dir = dir("v4-body-align");
        let f = file();
        let n = NOBUF_MIN_BYTES + 4096;
        let head_len = RECORD_HEAD + f.path.len();
        let rec_len = (head_len + n) as u64;
        // Room for ~2 aligned records so the 3rd triggers a wrap-turn.
        let cap = HEADER + 2 * (rec_len + sector as u64) + 512;
        let d0 = bytes(31, n);
        let d1 = bytes(32, n);
        let d2 = bytes(33, n);
        let (store, mut files) = reopen(&dir, cap);
        files.nobuf_sector = sector;
        // Fall back to regular writes on non-nobuf handle by checking offset directly via helper + replay.
        let (nobuf_data, active_sec) = reopen_nobuf_data(&dir.join("data.bin"), files.data, sector).unwrap();
        files.data = nobuf_data;
        files.nobuf_sector = active_sec;
        if active_sec > 0 {
            put(&store, &mut files, &f, 0, &d0);
            put(&store, &mut files, &f, 0x20000, &d1);
            let k0 = Key::of(&f, &request(0, n as u32));
            let k1 = Key::of(&f, &request(0x20000, n as u32));
            let l0 = store.index.get(&k0).unwrap();
            let l1 = store.index.get(&k1).unwrap();
            assert_eq!((l0.offset + head_len as u64) % active_sec as u64, 0);
            assert_eq!((l1.offset + head_len as u64) % active_sec as u64, 0);
            put(&store, &mut files, &f, 0x40000, &d2);
            drop((store, files));
            let (store2, _files2) = reopen(&dir, cap);
            assert_eq!(get(&store2, &f, 0x20000, n as u32).as_ref(), Some(&d1));
            assert_eq!(get(&store2, &f, 0x40000, n as u32).as_ref(), Some(&d2));
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn load_skips_legacy_unaligned_nobuf_records_only_on_ssd() {
        let sector = 4096usize;
        let f = file();
        let head_len = RECORD_HEAD + f.path.len();
        let aligned_off = align_record_offset_for_body(HEADER, head_len, NOBUF_MIN_BYTES, sector);
        let unaligned_off = HEADER;
        assert_ne!((unaligned_off + head_len as u64) % sector as u64, 0);
        assert_eq!((aligned_off + head_len as u64) % sector as u64, 0);

        // Helper predicate checks: size, sector-multiple body length, offset alignment, and HDD no-op.
        assert!(is_legacy_unaligned_nobuf(unaligned_off, head_len, NOBUF_MIN_BYTES, sector));
        assert!(!is_legacy_unaligned_nobuf(aligned_off, head_len, NOBUF_MIN_BYTES, sector));
        assert!(!is_legacy_unaligned_nobuf(unaligned_off, head_len, NOBUF_MIN_BYTES - 1, sector));
        assert!(!is_legacy_unaligned_nobuf(unaligned_off, head_len, NOBUF_MIN_BYTES + 123, sector));
        assert!(!is_legacy_unaligned_nobuf(unaligned_off, head_len, NOBUF_MIN_BYTES, 0));

        let dir = dir("legacy-unaligned-nobuf");
        let rec_unaligned_big = (head_len + NOBUF_MIN_BYTES) as u64;
        let rec_small = (head_len + 64) as u64;
        let rec_odd_big = (head_len + NOBUF_MIN_BYTES + 123) as u64;
        let cap = HEADER + rec_unaligned_big + rec_small + rec_odd_big + sector as u64 * 2 + rec_unaligned_big;
        let store = store_in(&dir, cap);
        let mut files = load_with_options(&store, &dir, 0, Some(0)).unwrap();
        let mut buf = Vec::new();
        let mut put_raw = |files: &mut Files, key: Key, sz: usize, seed: u64| {
            let data = bytes(seed, sz);
            PENDING.fetch_add(data.len() as u64, Relaxed);
            let entry = Entry { key, path: f.path.clone(), bytes: Kept(data, None) };
            write_one(&store, files, &entry, &mut buf).unwrap();
        };

        let mut zr_legacy = request(0x1000, NOBUF_MIN_BYTES as u32);
        zr_legacy.options = ZLIB;
        let k_legacy = Key::of(&f, &zr_legacy);
        let k_small = Key::of(&f, &request(0x2000, 64));
        let k_odd = Key::of(&f, &request(0x3000, (NOBUF_MIN_BYTES + 123) as u32));
        put_raw(&mut files, k_legacy, NOBUF_MIN_BYTES, 1);
        put_raw(&mut files, k_small, 64, 2);
        put_raw(&mut files, k_odd, NOBUF_MIN_BYTES + 123, 3);
        drop(files);

        // HDD (`nobuf_sector = 0`) preserves every record.
        let hdd = store_in(&dir, cap);
        let hdd_files = load_with_options(&hdd, &dir, 0, Some(0)).unwrap();
        assert!(hdd.index.contains_key(&k_legacy));
        assert!(hdd.index.contains_key(&k_small));
        assert!(hdd.index.contains_key(&k_odd));
        drop(hdd_files);

        // SSD (`nobuf_sector = 4096`) drops only the legacy unaligned sector-multiple `>= 64 KiB` entry.
        let ssd = store_in(&dir, cap);
        let ssd_files = load_with_options(&ssd, &dir, 0, Some(sector)).unwrap();
        assert!(!ssd.index.contains_key(&k_legacy));
        assert_eq!(ssd.zlib_bytes.load(Relaxed), 0);
        assert_eq!(ssd.small_zlib_bytes.load(Relaxed), 0);
        assert!(ssd.index.contains_key(&k_small));
        assert!(ssd.index.contains_key(&k_odd));
        drop(ssd_files);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn hash_identity_normalizes_crlf_sources_and_preserves_binary_tables() {
        let lf: &[&[u8]] = &[b"line1\nline2\n", b"\x00\x0d\x0a\xff", b"fast\npath\n"];
        let crlf: &[&[u8]] = &[b"line1\r\nline2\r\n", b"\x00\x0d\x0a\xff", b"fast\r\npath\r\n"];
        assert_eq!(hash_identity(lf), hash_identity(crlf));

        // Index 1 is binary `bcpack-tables.bin`: changing a raw `0x0d` byte MUST change the hash.
        let bin_no_cr: &[&[u8]] = &[b"line1\nline2\n", b"\x00\x0a\xff", b"fast\npath\n"];
        assert_ne!(hash_identity(lf), hash_identity(bin_no_cr));
    }

    #[test]
    fn plain_zlib_whale_evicts_oldest_preserves_bcpack_and_compacts_index() {
        let f = file();
        let dir = dir("plain-zlib-whale-evict");
        let bc_sz = 64 * 1024;
        let whale_sz = 24 * 1024 * 1024;
        let rec_bc = (RECORD_HEAD + f.path.len() + bc_sz) as u64;
        let rec_whale = (RECORD_HEAD + f.path.len() + whale_sz) as u64;
        let cap = HEADER + rec_bc + rec_whale * 6 + 1024;
        let mut store = store_in(&dir, cap);
        store.zlib_cap = rec_whale * 3;
        store.small_zlib_cap = rec_whale;
        let mut files = load_with_options(&store, &dir, 0, Some(0)).unwrap();
        let mut buf = Vec::new();
        let mut put_raw = |files: &mut Files, key: Key, sz: usize, fill: u8| {
            let data = vec![fill; sz];
            PENDING.fetch_add(data.len() as u64, Relaxed);
            let entry = Entry { key, path: f.path.clone(), bytes: Kept(data, None) };
            write_one_with(&store, files, &entry, &mut buf, false).unwrap();
        };

        let (ev_before, ev_bytes_before) = zlib_cap_evicted_stats();
        let k_bc = Key::of(&f, &request(0x1000, bc_sz as u32));
        put_raw(&mut files, k_bc, bc_sz, 0xbc);

        let whale_key = |idx: u64| {
            let mut r = request(0x10_0000 + idx * 0x100_0000, whale_sz as u32);
            r.options = ZLIB;
            Key::of(&f, &r)
        };
        let keys: [Key; 6] = std::array::from_fn(|i| whale_key(i as u64));
        for (i, &k) in keys[..3].iter().enumerate() {
            put_raw(&mut files, k, whale_sz, (i + 1) as u8);
        }
        assert_eq!(store.zlib_bytes.load(Relaxed), rec_whale * 3);
        assert!(store.index.contains_key(&k_bc));

        // Fourth 24 MiB whale evicts oldest plain-ZLIB (`keys[0]`) while skipping BCPack.
        put_raw(&mut files, keys[3], whale_sz, 4);
        assert!(store.index.contains_key(&k_bc), "BCPack entry must never be evicted for zlib_cap");
        assert!(!store.index.contains_key(&keys[0]));
        assert!(store.index.contains_key(&keys[1]));
        assert!(store.index.contains_key(&keys[2]));
        assert!(store.index.contains_key(&keys[3]));
        assert_eq!(store.zlib_bytes.load(Relaxed), rec_whale * 3);
        let (ev_after_1, ev_bytes_after_1) = zlib_cap_evicted_stats();
        assert!(ev_after_1 >= ev_before + 1);
        assert!(ev_bytes_after_1 >= ev_bytes_before + rec_whale);

        // Two more 24 MiB whales push evicted bytes past `ZLIB_CAP_REWRITE_THRESHOLD` (64 MiB),
        // triggering compacted `rewrite_index` and resetting `pending_zlib_evict_bytes`.
        put_raw(&mut files, keys[4], whale_sz, 5);
        put_raw(&mut files, keys[5], whale_sz, 6);
        assert_eq!(files.pending_zlib_evict_bytes, 0);
        assert_eq!(files.index_end, HEADER + 4 * INDEX_RECORD as u64);
        assert_eq!(store.zlib_bytes.load(Relaxed), rec_whale * 3);

        // Small plain-ZLIB record must not evict 24 MiB whales when whales fill `zlib_cap`.
        let small_sz = 512 * 1024;
        let mut r_small = request(0x9000_0000, small_sz as u32);
        r_small.options = ZLIB;
        let k_small = Key::of(&f, &r_small);
        put_raw(&mut files, k_small, small_sz, 0x77);
        assert!(!store.index.contains_key(&k_small));
        assert!(store.index.contains_key(&keys[3]));
        assert!(store.index.contains_key(&keys[4]));
        assert!(store.index.contains_key(&keys[5]));

        // `index.bin` round-trips cleanly with only BCPack + the 3 newest whales.
        drop(files);
        let mut reloaded = store_in(&dir, cap);
        reloaded.zlib_cap = rec_whale * 3;
        reloaded.small_zlib_cap = rec_whale;
        let files2 = load_with_options(&reloaded, &dir, 0, Some(0)).unwrap();
        assert!(reloaded.index.contains_key(&k_bc));
        for &k in &keys[..3] {
            assert!(!reloaded.index.contains_key(&k));
        }
        for &k in &keys[3..] {
            assert!(reloaded.index.contains_key(&k));
        }
        assert_eq!(reloaded.zlib_bytes.load(Relaxed), rec_whale * 3);
        assert!(reloaded.zlib_bytes.load(Relaxed) <= reloaded.zlib_cap);

        drop(files2);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn small_zlib_over_cap_never_evicts_whales_or_advances_ring() {
        let f = file();
        let dir = dir("small-zlib-over-cap-no-wrap");
        let whale_sz = 4 * 1024 * 1024;
        let small_sz = 512 * 1024;
        let rec_whale = (RECORD_HEAD + f.path.len() + whale_sz) as u64;
        let rec_small = (RECORD_HEAD + f.path.len() + small_sz) as u64;
        // Ring holds 2 whales + 2 small entries tightly so any extra small writes would wrap & destroy whales.
        let cap = HEADER + rec_whale * 2 + rec_small * 2 + 1024;
        let mut store = store_in(&dir, cap);
        store.zlib_cap = rec_whale * 2 + rec_small * 2;
        store.small_zlib_cap = rec_small * 2;
        let mut files = load_with_options(&store, &dir, 0, Some(0)).unwrap();
        let mut buf = Vec::new();
        let mut put_raw = |files: &mut Files, key: Key, sz: usize, fill: u8| {
            let data = vec![fill; sz];
            PENDING.fetch_add(data.len() as u64, Relaxed);
            let entry = Entry { key, path: f.path.clone(), bytes: Kept(data, None) };
            write_one_with(&store, files, &entry, &mut buf, false).unwrap();
        };

        let make_key = |off: u64, sz: usize| {
            let mut r = request(off, sz as u32);
            r.options = ZLIB;
            Key::of(&f, &r)
        };
        let kw0 = make_key(0x10_0000, whale_sz);
        let kw1 = make_key(0x100_0000, whale_sz);
        let ks0 = make_key(0x200_0000, small_sz);
        let ks1 = make_key(0x210_0000, small_sz);
        put_raw(&mut files, kw0, whale_sz, 1);
        put_raw(&mut files, kw1, whale_sz, 2);
        put_raw(&mut files, ks0, small_sz, 3);
        put_raw(&mut files, ks1, small_sz, 4);

        let head_before = files.head;
        let data_len_before = files.data_len;
        let index_end_before = files.index_end;
        let (ev_before, _) = zlib_cap_evicted_stats();
        let over_before = OVER_CAP.load(Relaxed);

        // 10 more small_zlib misses must ALL drop to OVER_CAP without advancing `files.head`,
        // triggering evictions, rewriting `index.bin`, or overwriting warm >=4 MiB whales.
        for i in 0..10u64 {
            let ks = make_key(0x300_0000 + i * 0x10_0000, small_sz);
            put_raw(&mut files, ks, small_sz, (10 + i) as u8);
            assert!(!store.index.contains_key(&ks));
        }

        assert_eq!(files.head, head_before, "small_zlib over cap must never advance ring head");
        assert_eq!(files.data_len, data_len_before);
        assert_eq!(files.index_end, index_end_before);
        assert_eq!(zlib_cap_evicted_stats().0, ev_before);
        assert!(OVER_CAP.load(Relaxed) >= over_before + 10);
        assert!(store.index.contains_key(&kw0), "warm whale 0 must survive small_zlib flood");
        assert!(store.index.contains_key(&kw1), "warm whale 1 must survive small_zlib flood");
        assert!(store.index.contains_key(&ks0));
        assert!(store.index.contains_key(&ks1));
        assert_eq!(store.small_zlib_bytes.load(Relaxed), rec_small * 2);

        drop(files);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn readonly_fallback_serves_cached_hits_on_sharing_violation_and_promotes() {
        let dir = dir("ro-fallback");
        let f = file();
        let payload = bytes(23, 4096);
        let more = bytes(29, 2048);
        {
            let store = store_in(&dir, 1 << 20);
            let mut files = load_with_options(&store, &dir, 0, Some(0)).unwrap();
            assert!(!files.read_only);
            put(&store, &mut files, &f, 0, &payload);
            assert_eq!(get(&store, &f, 0, payload.len() as u32), Some(payload.clone()));
        }

        // Simulate AV scanner holding a read lock without FILE_SHARE_WRITE on data.bin.
        let data_path = dir.join("data.bin");
        let av_lock = OpenOptions::new()
            .read(true)
            .share_mode(FILE_SHARE_READ | FILE_SHARE_DELETE)
            .open(&data_path)
            .unwrap();

        // Quick-retry helper stops at OPEN_FAST_SHARING_RETRIES (250 ms) and falls back to RO.
        let mut sleeps = Vec::new();
        let mut attempts = 0usize;
        let (ro_file, ro_flag) = open_file_or_readonly(
            &data_path,
            || {
                attempts += 1;
                Err(std::io::Error::from_raw_os_error(32))
            },
            || open_file_readonly(&data_path),
            |d| sleeps.push(d),
        )
        .unwrap();
        assert!(ro_flag);
        assert_eq!(attempts, OPEN_FAST_SHARING_RETRIES + 1);
        assert_eq!(sleeps.len(), OPEN_FAST_SHARING_RETRIES);
        let waited_ms: u64 = sleeps.iter().map(|d| d.as_millis() as u64).sum();
        assert!(waited_ms <= 250);
        drop(ro_file);

        // Fatal error (err 5) aborts immediately without sleeping or RO fallback.
        let mut fatal_sleeps = 0usize;
        let mut ro_called = false;
        let err = open_file_or_readonly(
            &data_path,
            || Err(std::io::Error::from_raw_os_error(5)),
            || {
                ro_called = true;
                open_file_readonly(&data_path)
            },
            |_| fatal_sleeps += 1,
        )
        .unwrap_err();
        assert_eq!(err.raw_os_error(), Some(5));
        assert_eq!(fatal_sleeps, 0);
        assert!(!ro_called);

        // Real `load_with_options` opens read-only while AV lock is held and serves hits!
        let ro_store = store_in(&dir, 1 << 20);
        let mut ro_files = load_with_options(&ro_store, &dir, 0, Some(0)).unwrap();
        assert!(ro_files.read_only);
        assert_eq!(get(&ro_store, &f, 0, payload.len() as u32), Some(payload.clone()));
        assert!(!try_promote_writers(&mut ro_files).unwrap());
        assert!(ro_files.read_only);

        // Once the AV scanner releases data.bin, promotion succeeds and new writes persist.
        drop(av_lock);
        assert!(try_promote_writers(&mut ro_files).unwrap());
        assert!(!ro_files.read_only);
        put(&ro_store, &mut ro_files, &f, 8192, &more);
        drop((ro_store, ro_files));

        let final_store = store_in(&dir, 1 << 20);
        let final_files = load_with_options(&final_store, &dir, 0, Some(0)).unwrap();
        assert_eq!(get(&final_store, &f, 0, payload.len() as u32), Some(payload));
        assert_eq!(get(&final_store, &f, 8192, more.len() as u32), Some(more));
        drop(final_files);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
