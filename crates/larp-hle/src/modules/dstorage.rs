// DirectStorage Express scan & Win10 OVERLAPPED fallback adapted from
// TheDoc/ThanosV6.0.0-Doomsday / LovelyCrybaby/thanos-larp (GPL-3.0-or-later);
// worker scratch trim adapted from VIBox/VIBox (1cd6a071, GPL-3.0-or-later)
// and Delusion Native Trial 9.74.
// Includes Atlas Package (Atlas, Mid-Layer, Loom) — GPL-3.0-or-later.
// Contains work from Larp-Lite (oplite/Larp-Lite), GPL-3.0-or-later.

//! The console's DirectStorage (`XCRDAPI.dll`): a factory that opens files
//! and creates request queues and status arrays the title polls. Its
//! interfaces have grown since 2020 (new interface ids, new slots); the
//! slots here are the ones the title calls, read from its call
//! sites. Slots nobody has needed yet log their offset.
//!
//! Submitted requests of every queue run on one pool of workers, as the
//! console's hardware runs them: in parallel, started in queue order,
//! queues served by weighted round robin over their priorities (about 10x
//! per level, counted in bytes), with at most the staging buffer's worth of
//! compressed source in flight. Each request reads its source (a file or
//! memory), inflates zlib data and/or unpacks BCPack data, and writes the
//! destination, an address (a request whose destination is physical pages
//! fails, [`execute`]). Completion is what stays
//! in order: a status entry is written once every request enqueued before
//! it on its queue has finished, with the first failure (in queue order)
//! since the previous status entry, or success.
//!
//! A BCPack request from a file is served from the decoded-result store
//! when it holds the same request's bytes, and its decoded bytes are kept
//! there when not ([`store`]); every other request is decoded.
//! Diagnostics builds count the requests and their time ([`stats`]).
#![allow(non_snake_case)]
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::ffi::{CStr, c_char, c_void};
use std::os::windows::fs::FileExt;
use std::os::windows::io::{AsRawHandle, FromRawHandle};
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU8, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock};

use larp_formats::bcpack::{self, Tables};
use larp_gpu::mips::Destination;

mod destinations;
mod ioring;
mod notice;
mod retry;
mod reuse;
mod scratch;
mod shield;
mod stats;
mod store;

/// Opt-in streaming-score and queue-age API (`LARP_STREAM_SCORE=1`).
pub mod score {
    pub use super::notice::{dropped, enable, enabled, frame, held, observe_queue, oldest_us};
}

/// Records whether an `.asi`/`.dll` mod hooked `NtReadFile` (`FN2-IO.4`).
pub fn set_ntreadfile_hooked(hooked: bool) {
    ioring::set_ntreadfile_hooked(hooked);
}

/// Returns `true` when an `.asi`/`.dll` mod hooked `NtReadFile` (`FN2-IO.4`).
pub fn ntreadfile_hooked() -> bool {
    ioring::ntreadfile_hooked()
}

/// Returns `true` while any DirectStorage worker is blocked inside an OS disk read (`BNT-099`).
#[inline]
pub(crate) fn disk_io_wait_open() -> bool {
    shield::disk_io_wait_open()
}

#[cfg(test)]
pub(crate) fn with_test_disk_read<T>(f: impl FnOnce() -> T) -> T {
    shield::file_read(f)
}

use stats::{Phase, Served, Stamp};

use super::xasync::{E_INVALIDARG, E_NOTIMPL, E_PENDING};
use super::xgameruntime::{Guid, HRESULT, Methods, Object, S_OK, add_ref, missing, put};
use crate::{HleModule, hle_export};

/// The factory interface the title asks for.
const FACTORY: Guid = Guid::new(
    0x6295_9d11,
    0xd45f,
    0x4884,
    [0xa0, 0xa3, 0xf7, 0x86, 0x2e, 0xa2, 0x43, 0xae],
);
const E_NOINTERFACE: HRESULT = 0x8000_4002_u32 as i32;
const E_OUTOFMEMORY: HRESULT = 0x8007_000E_u32 as i32;
/// `HRESULT_FROM_WIN32(ERROR_HANDLE_EOF)`: the source ends early.
const END_OF_FILE: HRESULT = 0x8007_0026_u32 as i32;
/// `HRESULT_FROM_WIN32(ERROR_INVALID_DATA)`: a bad compressed stream.
const INVALID_DATA: HRESULT = 0x8007_000D_u32 as i32;

type Out = *mut *mut c_void;

static FACTORY_OBJECT: Object = Object::new("dstorage factory", &FACTORY_VTABLE);

pub extern "system" fn DStorageGetFactory(iid: *const Guid, out: Out) -> HRESULT {
    // SAFETY: the title passes a GUID (null tolerated).
    match unsafe { iid.as_ref() } {
        Some(&iid) if iid == FACTORY => {
            put(out, std::ptr::from_ref(&FACTORY_OBJECT).cast_mut().cast())
        }
        iid => {
            tracing::warn!(iid = ?iid.map(Guid::to_string), "DStorageGetFactory: unknown interface");
            E_NOINTERFACE
        }
    }
}

/// One of our objects with state: the runtime's object header (method
/// table first), a reference count, then `T`.
#[repr(C)]
struct Instance<T> {
    base: Object,
    refs: AtomicU32,
    state: T,
}

impl<T> Instance<T> {
    fn create(base: Object, state: T) -> *mut c_void {
        Box::into_raw(Box::new(Instance {
            base,
            refs: AtomicU32::new(1),
            state,
        }))
        .cast()
    }
}

extern "system" fn add_ref_instance<T>(this: *const Instance<T>) -> u32 {
    // SAFETY: an instance we created and the title still holds.
    unsafe { &*this }.refs.fetch_add(1, Ordering::Relaxed) + 1
}

extern "system" fn release<T>(this: *mut Instance<T>) -> u32 {
    // SAFETY: as above.
    let left = unsafe { &*this }.refs.fetch_sub(1, Ordering::AcqRel) - 1;
    if left == 0 {
        // SAFETY: the last reference; created by `Instance::create`.
        drop(unsafe { Box::from_raw(this) });
    }
    left
}

fn iid_text(iid: *const Guid) -> String {
    // SAFETY: the title passes a GUID (null tolerated).
    unsafe { iid.as_ref() }.map_or_else(|| "null".into(), Guid::to_string)
}

/// `HRESULT_FROM_WIN32` of a host error.
fn from_win32(error: &std::io::Error) -> HRESULT {
    error
        .raw_os_error()
        .map_or(E_INVALIDARG, |e| (0x8007_0000 | (e as u32 & 0xffff)) as i32)
}

// The factory.

type Factory = *const Object;

/// Opens `path` for reading; the file object owns the handle.
extern "system" fn open_file(_: Factory, path: *const u16, iid: *const Guid, out: Out) -> HRESULT {
    if path.is_null() || out.is_null() {
        return E_INVALIDARG;
    }
    // Goes through `files::open_for_storage` (`black_box(CreateFileW)` + TLS `AS_GIVEN`),
    // so virtual drives, overlay paths, and mod-loader `CreateFileW` detours (ViceRPF)
    // all apply while keeping flags as given.
    let handle = super::files::open_for_storage(path);
    // SAFETY: the title passes a NUL-terminated path.
    let name = unsafe {
        let len = (0..).take_while(|&i| *path.add(i) != 0).count();
        String::from_utf16_lossy(std::slice::from_raw_parts(path, len))
    };
    if handle as isize == -1 {
        let error = std::io::Error::last_os_error();
        tracing::warn!(path = name, %error, "dstorage: opening a file failed");
        return from_win32(&error);
    }
    tracing::debug!(path = name, iid = iid_text(iid), "dstorage: file opened");
    // SAFETY: a handle we just opened and nobody else owns.
    let file = unsafe { std::fs::File::from_raw_handle(handle) };
    let seeks = seek_penalty(&file);
    let id = store::FileId::of(&name, &file);
    let file = Instance::create(Object::new("dstorage file", &FILE_VTABLE), File::new(name, file, seeks, id));
    put(out, file)
}

/// `(capacity, name, iid, out)`.
extern "system" fn create_status_array(
    _: Factory,
    capacity: u32,
    name: *const c_char,
    iid: *const Guid,
    out: Out,
) -> HRESULT {
    if out.is_null() {
        return E_INVALIDARG;
    }
    tracing::debug!(
        capacity,
        name = text(name),
        iid = iid_text(iid),
        "dstorage: status array"
    );
    let entries = StatusArray::new(capacity as usize, barrier_prio_enabled());
    let array = Instance::create(
        Object::new("dstorage status array", &STATUS_VTABLE),
        entries,
    );
    put(out, array)
}

/// The queue's description: as in 2020 (source type, capacity, priority,
/// name), plus a field the title sets to 1.
#[repr(C)]
struct QueueDesc {
    source_type: u64,
    capacity: u16,
    priority: i8,
    name: *const c_char,
    unknown: u64,
}

extern "system" fn create_queue(
    _: Factory,
    desc: *const QueueDesc,
    iid: *const Guid,
    out: Out,
) -> HRESULT {
    if out.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: the title passes its description (null tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    let name = text(desc.name);
    tracing::debug!(
        source = desc.source_type,
        capacity = desc.capacity,
        priority = desc.priority,
        name,
        unknown = desc.unknown,
        iid = iid_text(iid),
        "dstorage: queue"
    );
    let Some(scheduler) = scheduler() else {
        return E_OUTOFMEMORY;
    };
    let mut lanes = scheduler.lock();
    let id = lanes.next_id;
    lanes.next_id += 1;
    let lane = Lane::new(desc.priority, desc.capacity);
    let local = Arc::clone(&lane.local);
    let submitted_entries = Arc::clone(&lane.submitted_entries);
    lanes.lanes.insert(id, lane);
    drop(lanes);
    put(
        out,
        Instance::create(
            Object::new("dstorage queue", &QUEUE_VTABLE),
            Queue {
                id,
                capacity: usize::from(desc.capacity),
                local,
                submitted_entries,
            },
        ),
    )
}

/// Parses `LARP_DSTORAGE_STAGING_MB` (16..=512 MiB), saturating `PosOverflow`
/// to `512` while rejecting empty, negative, or malformed text (`#5863`).
fn parse_staging_mb(raw: Option<&str>) -> Option<u64> {
    let s = raw?.trim();
    match s.parse::<u64>() {
        Ok(mb) => Some(mb.clamp(16, 512)),
        Err(e) if *e.kind() == std::num::IntErrorKind::PosOverflow => Some(512),
        Err(_) => None,
    }
}

fn staging_override() -> Option<u64> {
    static BYTES: OnceLock<Option<u64>> = OnceLock::new();
    *BYTES.get_or_init(|| {
        let raw = std::env::var("LARP_DSTORAGE_STAGING_MB")
            .or_else(|_| std::env::var("DARNER_DSTORAGE_STAGING_MB"))
            .ok();
        parse_staging_mb(raw.as_deref()).map(|mb| mb << 20)
    })
}

/// Rounds `ullTotalPhys` to the nearest GiB so nominal 16/24/32/48 GB hosts
/// whose firmware/OS reserves a few hundred MiB (e.g. `24514 MiB` on a 24 GB
/// laptop -> `24`, `32640 MiB` on a 32 GB desktop -> `32`) land in their real
/// RAM tier instead of truncating down by 1 GiB.
#[inline]
fn round_ram_gib(total_phys_bytes: u64) -> Option<u64> {
    (total_phys_bytes > 0).then(|| total_phys_bytes.saturating_add(512 << 20) >> 30)
}

fn total_ram_gib() -> Option<u64> {
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
        let mut mem: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
        mem.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
        // SAFETY: `dwLength` is initialized to the struct size.
        if unsafe { GlobalMemoryStatusEx(&mut mem) } != 0 {
            return round_ram_gib(mem.ullTotalPhys);
        }
    }
    None
}

/// Machine-adaptive staging floor (`17-revive 9eb20e8`): keeps 128 MiB headroom
/// on >=20 GiB machines, 64 MiB on 14..19 GiB, and the console 32 MiB below.
fn staging_floor(ram_gib: Option<u64>) -> u64 {
    match ram_gib {
        Some(gb) if gb >= 20 => 128 << 20,
        Some(gb) if gb >= 14 => 64 << 20,
        Some(_) => STAGING,
        None => 128 << 20,
    }
}

/// The title asks for 32 MiB and stops if this fails.
extern "system" fn set_staging_buffer_size(_: Factory, size: u32) -> HRESULT {
    let floor = staging_floor(total_ram_gib());
    let effective = staging_override().unwrap_or_else(|| u64::from(size).max(floor));
    tracing::debug!(requested = size, effective, "dstorage: staging buffer size");
    if let Some(scheduler) = scheduler() {
        scheduler.lock().staging = effective;
    }
    S_OK
}

fn text(name: *const c_char) -> String {
    if name.is_null() {
        return String::new();
    }
    // SAFETY: a NUL-terminated name from the title.
    unsafe { CStr::from_ptr(name) }
        .to_string_lossy()
        .into_owned()
}

static FACTORY_VTABLE: Methods<16> = Methods([
    missing::<0> as *const (),
    add_ref as *const (),
    add_ref as *const (),
    missing::<3> as *const (),            // 0x18 (2020: queue creation)
    open_file as *const (),               // 0x20
    create_status_array as *const (),     // 0x28
    missing::<6> as *const (),            // 0x30 (2020: CPU affinity)
    missing::<7> as *const (),            // 0x38 (2020: debug flags)
    set_staging_buffer_size as *const (), // 0x40
    missing::<9> as *const (),
    create_queue as *const (), // 0x50
    missing::<11> as *const (),
    missing::<12> as *const (),
    missing::<13> as *const (),
    missing::<14> as *const (),
    missing::<15> as *const (),
]);

// Files.

#[inline(always)]
const fn overlapped_io_enabled() -> bool {
    true
}

/// Minimum request size routed through `FILE_FLAG_NO_BUFFERING` in `auto` mode.
/// Smaller reads stay buffered so tiny archive headers/TOCs hit the OS page cache.
const UNBUFFERED_MIN_BYTES: usize = 64 * 1024;
/// Floor/ceiling for cached `FILE_FLAG_NO_BUFFERING` sector alignment (4 KiB covers
/// both 512e and 4Kn NVMe drives; <= 64 KiB divides `ioring`'s 512 KiB chunks).
const UNBUFFERED_MIN_SECTOR: usize = 4096;
const UNBUFFERED_MAX_SECTOR: usize = 64 * 1024;
/// Maximum retained byte capacity of the per-thread unbuffered alignment scratch buffer
/// on tight/16 GiB-under-pressure hosts (or when `LARP_DSTORAGE_PAR_LARGE=0`).
const UNBUFFERED_SCRATCH_CAP: usize = 4 << 20;
/// Maximum retained byte capacity on calm 16 GiB-class hosts (`Some(14..=23)`,
/// `headroom_gib >= 4` or `None` at init, no RAM/commit pressure, and
/// `LARP_DSTORAGE_UNINIT_SCRATCH` enabled) so `4..8 MiB` chunks reuse 1 warm
/// `AlignedBuf` without thrashing allocation every read.
const MID_UNBUFFERED_SCRATCH_CAP: usize = 8 << 20;
/// Maximum retained byte capacity on ample-RAM hosts (`>= 24 GiB`, `>= 4 GiB` headroom)
/// so `4..16 MiB` compressed chunks (`0xcc0000` / `0x7b0000` / `0x1010000`) reuse one
/// warm `AlignedBuf` instead of allocating/zeroing/freeing per read.
const LARGE_UNBUFFERED_SCRATCH_CAP: usize = 16 << 20;
/// Destination threshold (`4 MiB`) identifying large `ZLIB` streaming chunks (`0xcc0000`).
const LARGE_ZLIB_DST_BYTES: usize = 4 << 20;
/// Minimum compressed source size for single-job zero-copy `AlignedBuf` streaming.
const LARGE_ZLIB_DIRECT_MIN_SRC: usize = 1 << 20;
/// Per-worker total retained `BatchScratch` caps (prevents `16 * 16 MiB` blowup).
const BATCH_SCRATCH_MAX_BYTES_AMPLE: usize = 24 << 20;
const BATCH_SCRATCH_MAX_BYTES_MID: usize = 12 << 20;
const BATCH_SCRATCH_MAX_BYTES_TIGHT: usize = 8 << 20;
/// Shared process-wide aligned scratch pool size classes (`256 KiB .. 16 MiB`),
/// including a `4 MiB + 128 KiB` slot so `4 MiB` stored records (+ header/sector pad)
/// never double to `8 MiB` inside the pool (`8` classes fit exact `avail_mask: u8`).
const SHARED_POOL_MIN_CLASS: usize = 256 << 10;
const SHARED_POOL_STORE_4M_CLASS: usize = (4 << 20) + (128 << 10);
const SHARED_POOL_CLASS_COUNT: usize = 8;
const SHARED_POOL_LARGE_FIRST_CLASS: usize = 6; // 8 MiB (index 6), 16 MiB (index 7)
const SHARED_POOL_CLASS_16M: usize = 7;
const SHARED_POOL_CLASSES: [usize; SHARED_POOL_CLASS_COUNT] = [
    256 << 10,
    512 << 10,
    1 << 20,
    2 << 20,
    4 << 20,
    SHARED_POOL_STORE_4M_CLASS,
    8 << 20,
    16 << 20,
];
/// Host-RAM-scaled caps for `SharedAlignedPool` (zeroed on low-RAM / tight commit headroom).
const SHARED_POOL_MAX_BYTES_AMPLE: usize = 64 << 20;
const SHARED_POOL_MAX_BYTES_MID: usize = 32 << 20;
const SHARED_POOL_MAX_BYTES_TIGHT: usize = 24 << 20;
/// Maximum cumulative `ZLIB`-only decoded output bytes popped into one worker batch
/// so one `0xcc0000` (12.75 MiB) inflate never hoards peer huge chunks or traps trailing reads.
const WORK_BATCH_MAX_ZLIB_DST_BYTES: u64 = 4 << 20;
/// Under `LARP_UNIFIED_WORK_POOL=1`, allow batching up to `4 MiB` of BCPack output so
/// multiple `>= 1 MiB` BC6H/BC7 jobs fan out concurrently via `global_pool::submit_bg`.
const WORK_BATCH_MAX_BCPACK_DST_UNIFIED: u64 = 4 << 20;
const STAGE0_LOG_INTERVAL_MS: u64 = 10_000;
const LARGE_ZLIB_SLOW_DIAG_LIMIT: u64 = 6;

static LARGE_UNBUF_CAP: AtomicUsize = AtomicUsize::new(UNBUFFERED_SCRATCH_CAP);
static LOW_RAM_ACTIVE: AtomicBool = AtomicBool::new(false);
static PAR_BCPACK_POOL_BATCHES: AtomicU64 = AtomicU64::new(0);
static PAR_BCPACK_POOL_JOBS: AtomicU64 = AtomicU64::new(0);
static PAR_BCPACK_FALLBACKS: AtomicU64 = AtomicU64::new(0);
static LARGE_ZLIB_REQS: AtomicU64 = AtomicU64::new(0);
static LARGE_ZLIB_DIRECT_HITS: AtomicU64 = AtomicU64::new(0);
static LARGE_ZLIB_DIRECT_WIN32_HITS: AtomicU64 = AtomicU64::new(0);
static LARGE_ZLIB_BATCH_DIRECT_HITS: AtomicU64 = AtomicU64::new(0);
static LARGE_ZLIB_NON_DIRECT_REQS: AtomicU64 = AtomicU64::new(0);
static LARGE_ZLIB_DIRECT_DECODE_MAX_US: AtomicU64 = AtomicU64::new(0);
static FAST_BULK_STEALS: AtomicU64 = AtomicU64::new(0);
static BULK_PREWORLD_NORMAL_HOLDS: AtomicU64 = AtomicU64::new(0);
static BULK_PRIO_BOOSTS: AtomicU64 = AtomicU64::new(0);
static BULK_PRIO_RT_ZLIB_BOOSTS: AtomicU64 = AtomicU64::new(0);
static BULK_PRIO_BACKLOG_BOOSTS: AtomicU64 = AtomicU64::new(0);
static LARGE_ZLIB_SOLO_RESCUE_HITS: AtomicU64 = AtomicU64::new(0);
static LARGE_ZLIB_STORE_RESCUE_HITS: AtomicU64 = AtomicU64::new(0);
static LARGE_ZLIB_STORE_BATCH_HITS: AtomicU64 = AtomicU64::new(0);
static STORE_DIRECT_BODY_NOBUF_HITS: AtomicU64 = AtomicU64::new(0);
static STORE_DIRECT_BODY_UNALIGNED_OFF: AtomicU64 = AtomicU64::new(0);
static STORE_DIRECT_BODY_UNALIGNED_DST: AtomicU64 = AtomicU64::new(0);
static LARGE_ZLIB_ND_SMALL_SRC: AtomicU64 = AtomicU64::new(0);
static LARGE_ZLIB_ND_CACHE_SKIP: AtomicU64 = AtomicU64::new(0);
static LARGE_ZLIB_ND_NO_UNBUF: AtomicU64 = AtomicU64::new(0);
static LARGE_ZLIB_ND_OTHER: AtomicU64 = AtomicU64::new(0);
static LARGE_ZLIB_READ_US_TOTAL: AtomicU64 = AtomicU64::new(0);
static LARGE_ZLIB_DECODE_US_TOTAL: AtomicU64 = AtomicU64::new(0);
static LARGE_ZLIB_STORED_REQS: AtomicU64 = AtomicU64::new(0);
static LARGE_ZLIB_STORED_US_TOTAL: AtomicU64 = AtomicU64::new(0);
static LARGE_ZLIB_STORED_MAX_US: AtomicU64 = AtomicU64::new(0);
static LARGE_ZLIB_MAX_US: AtomicU64 = AtomicU64::new(0);
static LARGE_ZLIB_SLOW_LOGS: AtomicU64 = AtomicU64::new(0);
static LARGE_SCRATCH_HITS: AtomicU64 = AtomicU64::new(0);
static LARGE_SCRATCH_ALLOCS: AtomicU64 = AtomicU64::new(0);
static LARGE_SCRATCH_OVER_CAP_ALLOCS: AtomicU64 = AtomicU64::new(0);
static SHARED_POOL_HITS: AtomicU64 = AtomicU64::new(0);
static SHARED_POOL_RETURNS: AtomicU64 = AtomicU64::new(0);
static SHARED_POOL_EVICTS: AtomicU64 = AtomicU64::new(0);
static OS_ALIGNED_ALLOCS_SMALL: AtomicU64 = AtomicU64::new(0);
static OS_ALIGNED_ALLOCS_LARGE: AtomicU64 = AtomicU64::new(0);
static UNINIT_ALIGNED_ALLOCS: AtomicU64 = AtomicU64::new(0);
static UNINIT_ALIGNED_BYTES: AtomicU64 = AtomicU64::new(0);
static ZLIB_RS_FALLBACKS: AtomicU64 = AtomicU64::new(0);
static SOLO_PRECHECK_SPLITS: AtomicU64 = AtomicU64::new(0);
static CLASS3_FIFO_PICKS: AtomicU64 = AtomicU64::new(0);
static URGENT_READS_OVERTOOK: AtomicU64 = AtomicU64::new(0);
static PREFETCH_SHED_CONTENDED: AtomicU64 = AtomicU64::new(0);
static ZLIB_CACHE_LARGE_HITS: AtomicU64 = AtomicU64::new(0);
static ZLIB_CACHE_LARGE_INSERTS: AtomicU64 = AtomicU64::new(0);
static ZLIB_CACHE_LARGE_REPEAT_SEEN: AtomicU64 = AtomicU64::new(0);
static ZLIB_RAM_DIRECT_ADMIT: AtomicU64 = AtomicU64::new(0);
/// Only fresh CPU-decoded `>= 16 MiB` mega-whales (e.g. `23..28 MiB` `BNT-077` blobs
/// costing `50..71 ms` to inflate) bypass 2-hit `ZlibRamCache` admission on calm
/// `>= 24 GiB` hosts; warm disk-store hits stay strictly 2-hit so HighwayGlide never
/// thrashes `ZlibRamCache` (`13 -> 944` inserts on 8 GB 4K).
const ZLIB_DIRECT_ADMIT_MIN_BYTES: usize = 16 * 1024 * 1024;
static ZLIB_CACHE_IO_SKIPPED: AtomicU64 = AtomicU64::new(0);
static ZLIB_CACHE_NON_IORING_IO_SKIPPED: AtomicU64 = AtomicU64::new(0);
static NON_IORING_SMALL_SYNC_READS: AtomicU64 = AtomicU64::new(0);
static READER_POOL_HITS: AtomicU64 = AtomicU64::new(0);
static READER_REOPENS: AtomicU64 = AtomicU64::new(0);
static READER_REOPEN_FAILS: AtomicU64 = AtomicU64::new(0);
static READER_REOPEN_US_TOTAL: AtomicU64 = AtomicU64::new(0);
static READER_REOPEN_US_MAX: AtomicU64 = AtomicU64::new(0);
static READER_DROPS_PER_FILE: AtomicU64 = AtomicU64::new(0);
static READER_DROPS_GLOBAL: AtomicU64 = AtomicU64::new(0);
static STAGE0_LAST_MS: AtomicU64 = AtomicU64::new(0);

/// `LARP_DSTORAGE_UNINIT_SCRATCH` (default ON; `=0|off|false|no` burn-in kill-switch):
/// allocates `AlignedBuf` via `std::alloc::alloc` (skipping 4..23 MiB zero-faulting
/// before unbuffered OS reads overwrite it) and unlocks calm-pressure `8 MiB` retention
/// (`12 MiB` total cap) on 16 GiB-class hosts (`Some(14..=23)`).
#[inline(always)]
const fn uninit_scratch_enabled() -> bool {
    true
}

#[inline]
fn current_pressure_low() -> bool {
    LOW_RAM_ACTIVE.load(Ordering::Relaxed)
        || (zlib_reclaim_enabled() && ZLIB_UNDER_PRESSURE.load(Ordering::Relaxed))
}

/// `LARP_DSTORAGE_PAR_LARGE` (default ON; `=0|off|false|no` burn-in kill-switch):
/// enables large-chunk `ZLIB` batch-splitting (`4 MiB` cap), zero-copy single-job
/// `AlignedBuf` reads, ample-RAM (`>= 24 GiB`) `16 MiB` large-scratch retention,
/// `UnifiedWorkPool` `4 MiB` BCPack batch fan-out, and default `bcpack::Pool::run`
/// batch fan-out (with zero extra OS threads).
fn par_large_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = default_on_flag(std::env::var("LARP_DSTORAGE_PAR_LARGE").ok().as_deref());
        let ram = total_ram_gib();
        let headroom = larp_gpu::commit_pressure::last_headroom_bytes().map(|b| b >> 30);
        let scale_on = commit_scale_enabled();
        let pressure_low = current_pressure_low();
        let init_cap = scratch_retain_cap_for_host(
            ram,
            headroom,
            scale_on,
            on,
            uninit_scratch_enabled(),
            pressure_low,
        );
        let pool_budget = shared_pool_budget_for_host(ram, headroom, scale_on, pressure_low);
        let uninit_on = uninit_scratch_enabled();
        let max_16m_slots =
            shared_pool_max_16m_slots_for_host(ram, headroom, scale_on, on, uninit_on, pressure_low);
        LARGE_UNBUF_CAP.store(init_cap, Ordering::Relaxed);
        shared_aligned_pool().configure_with_16m_cap(pool_budget, init_cap, max_16m_slots);
        tracing::info!(
            on,
            unbuf_retain_cap_mib = init_cap >> 20,
            shared_pool_budget_mib = pool_budget >> 20,
            shared_pool_max_16m_slots = max_16m_slots,
            zlib_batch_cap_mib = WORK_BATCH_MAX_ZLIB_DST_BYTES >> 20,
            bcpack_unified_cap_mib = WORK_BATCH_MAX_BCPACK_DST_UNIFIED >> 20,
            "dstorage: large-chunk zero-copy/batch-split & parallel BCPack fan-out (LARP_DSTORAGE_PAR_LARGE=0: legacy)"
        );
        on
    })
}

/// Computes the per-buffer aligned/retained scratch ceiling for this host.
/// - `>= 24 GiB` RAM, healthy commit headroom (`>= 4 GiB` or `None` at init), calm: `16 MiB`.
/// - `14..=23 GiB` RAM (16 GiB class), healthy headroom, calm, `uninit_scratch` ON: `8 MiB`.
/// - `< 14 GiB` RAM, unknown RAM (`None`), tight headroom (`< 4 GiB`), pressure,
///   `LARP_DSTORAGE_PAR_LARGE=0`, or 16 GiB with `LARP_DSTORAGE_UNINIT_SCRATCH=0`: `4 MiB`.
fn scratch_retain_cap_for_host(
    ram_gib: Option<u64>,
    headroom_gib: Option<u64>,
    scale_on: bool,
    par_large: bool,
    uninit_scratch: bool,
    pressure_low: bool,
) -> usize {
    if !par_large {
        return UNBUFFERED_SCRATCH_CAP;
    }
    if !scale_on {
        return LARGE_UNBUFFERED_SCRATCH_CAP;
    }
    let tight_headroom = headroom_gib.is_some_and(|h| h < 4);
    if pressure_low || tight_headroom {
        return UNBUFFERED_SCRATCH_CAP;
    }
    match ram_gib {
        Some(24..) => LARGE_UNBUFFERED_SCRATCH_CAP,
        Some(14..=23) if uninit_scratch => MID_UNBUFFERED_SCRATCH_CAP,
        _ => UNBUFFERED_SCRATCH_CAP,
    }
}

#[inline]
fn batch_scratch_total_cap(retain_cap: usize) -> usize {
    if retain_cap >= LARGE_UNBUFFERED_SCRATCH_CAP {
        BATCH_SCRATCH_MAX_BYTES_AMPLE
    } else if retain_cap > UNBUFFERED_SCRATCH_CAP {
        BATCH_SCRATCH_MAX_BYTES_MID
    } else {
        BATCH_SCRATCH_MAX_BYTES_TIGHT
    }
}

/// Computes the byte budget for `SharedAlignedPool` across all DStorage workers.
/// Drains to `0` on low-RAM pressure or tight commit headroom (`< 4 GiB`).
fn shared_pool_budget_for_host(
    ram_gib: Option<u64>,
    headroom_gib: Option<u64>,
    scale_on: bool,
    pressure_low: bool,
) -> usize {
    if !scale_on {
        return SHARED_POOL_MAX_BYTES_AMPLE;
    }
    let tight_headroom = headroom_gib.is_some_and(|h| h < 4);
    if pressure_low || tight_headroom {
        return 0;
    }
    match ram_gib {
        Some(24..) => SHARED_POOL_MAX_BYTES_AMPLE,
        Some(14..=23) => SHARED_POOL_MAX_BYTES_MID,
        _ => SHARED_POOL_MAX_BYTES_TIGHT,
    }
}

/// Maximum `16 MiB` slots retained in `SharedAlignedPool`:
/// - Calm `>= 24 GiB` RAM (ample): bounded only by `large_budget` (`usize::MAX`).
/// - Calm `14..=23 GiB` RAM (16 GiB class and 24 GB machines reporting `23 GiB`) with
///   `par_large` + `uninit_scratch` ON and healthy commit headroom (`>= 4 GiB` or `None`
///   at init): `1` bounded process-wide `16 MiB` slot so `12.75 MiB` (`0xcc0000`) zlib
///   chunks avoid `VirtualAlloc`/`VirtualFree` churn without per-worker `BatchScratch` blowup.
/// - Tight headroom (`< 4 GiB`), pressure, `< 14 GiB` RAM, unknown RAM, or
///   `LARP_DSTORAGE_PAR_LARGE=0`: `0`.
fn shared_pool_max_16m_slots_for_host(
    ram_gib: Option<u64>,
    headroom_gib: Option<u64>,
    scale_on: bool,
    par_large: bool,
    uninit_scratch: bool,
    pressure_low: bool,
) -> usize {
    if !par_large {
        return 0;
    }
    if !scale_on {
        return usize::MAX;
    }
    let tight_headroom = headroom_gib.is_some_and(|h| h < 4);
    if pressure_low || tight_headroom {
        return 0;
    }
    match ram_gib {
        Some(24..) => usize::MAX,
        Some(14..=23) if uninit_scratch => 1,
        _ => 0,
    }
}

#[inline]
fn bucket_aligned_len(len: usize, retain_cap: usize) -> usize {
    if len == 0 || len > retain_cap {
        return len;
    }
    SHARED_POOL_CLASSES
        .iter()
        .copied()
        .find(|&c| c >= len && c <= retain_cap)
        .unwrap_or(retain_cap)
}

#[inline]
fn pool_class_index(cap: usize) -> Option<usize> {
    SHARED_POOL_CLASSES.iter().position(|&c| c == cap)
}

fn update_large_unbuf_cap_with_pressure(
    ram_gib: Option<u64>,
    headroom_gib: Option<u64>,
    scale_on: bool,
    pressure_low: bool,
) {
    let par_large = par_large_enabled();
    let uninit_scratch = uninit_scratch_enabled();
    let cap = scratch_retain_cap_for_host(
        ram_gib,
        headroom_gib,
        scale_on,
        par_large,
        uninit_scratch,
        pressure_low,
    );
    let pool_budget = shared_pool_budget_for_host(ram_gib, headroom_gib, scale_on, pressure_low);
    let max_16m_slots = shared_pool_max_16m_slots_for_host(
        ram_gib,
        headroom_gib,
        scale_on,
        par_large,
        uninit_scratch,
        pressure_low,
    );
    LARGE_UNBUF_CAP.store(cap, Ordering::Relaxed);
    shared_aligned_pool().configure_with_16m_cap(pool_budget, cap, max_16m_slots);
}

fn update_large_unbuf_cap(ram_gib: Option<u64>, headroom_gib: Option<u64>, scale_on: bool) {
    update_large_unbuf_cap_with_pressure(ram_gib, headroom_gib, scale_on, current_pressure_low());
}

#[inline]
fn current_unbuf_retain_cap() -> usize {
    if !par_large_enabled() {
        UNBUFFERED_SCRATCH_CAP
    } else {
        LARGE_UNBUF_CAP.load(Ordering::Relaxed)
    }
}

fn maybe_log_stage0_stats() {
    static START: OnceLock<std::time::Instant> = OnceLock::new();
    let now_ms = START.get_or_init(std::time::Instant::now).elapsed().as_millis() as u64;
    let prev = STAGE0_LAST_MS.load(Ordering::Relaxed);
    if now_ms.saturating_sub(prev) < STAGE0_LOG_INTERVAL_MS {
        return;
    }
    if STAGE0_LAST_MS
        .compare_exchange(prev, now_ms, Ordering::Relaxed, Ordering::Relaxed)
        .is_err()
    {
        return;
    }
    let large_reqs = LARGE_ZLIB_REQS.load(Ordering::Relaxed);
    let pool_batches = PAR_BCPACK_POOL_BATCHES.load(Ordering::Relaxed);
    let unified_batches = BCPACK_PARALLEL_BATCHES.load(Ordering::Relaxed);
    let uninit_allocs = UNINIT_ALIGNED_ALLOCS.load(Ordering::Relaxed);
    let shared_pool_hits = SHARED_POOL_HITS.load(Ordering::Relaxed);
    let shared_pool_returns = SHARED_POOL_RETURNS.load(Ordering::Relaxed);
    let shared_pool_evicts = SHARED_POOL_EVICTS.load(Ordering::Relaxed);
    let os_aligned_allocs_small = OS_ALIGNED_ALLOCS_SMALL.load(Ordering::Relaxed);
    let os_aligned_allocs_large = OS_ALIGNED_ALLOCS_LARGE.load(Ordering::Relaxed);
    let zlib_rs_fallbacks = ZLIB_RS_FALLBACKS.load(Ordering::Relaxed);
    let solo_precheck_splits = SOLO_PRECHECK_SPLITS.load(Ordering::Relaxed);
    let class3_fifo_picks = CLASS3_FIFO_PICKS.load(Ordering::Relaxed);
    let urgent_reads_overtook = URGENT_READS_OVERTOOK.load(Ordering::Relaxed);
    let prefetch_shed_contended = PREFETCH_SHED_CONTENDED.load(Ordering::Relaxed);
    let large_zlib_batch_direct_hits = LARGE_ZLIB_BATCH_DIRECT_HITS.load(Ordering::Relaxed);
    let large_zlib_direct_win32_hits = LARGE_ZLIB_DIRECT_WIN32_HITS.load(Ordering::Relaxed);
    let fast_bulk_steals = FAST_BULK_STEALS.load(Ordering::Relaxed);
    let bulk_preworld_normal_holds = BULK_PREWORLD_NORMAL_HOLDS.load(Ordering::Relaxed);
    let bulk_prio_boosts = BULK_PRIO_BOOSTS.load(Ordering::Relaxed);
    let bulk_prio_rt_zlib_boosts = BULK_PRIO_RT_ZLIB_BOOSTS.load(Ordering::Relaxed);
    let bulk_prio_backlog_boosts = BULK_PRIO_BACKLOG_BOOSTS.load(Ordering::Relaxed);
    let large_zlib_solo_rescue_hits = LARGE_ZLIB_SOLO_RESCUE_HITS.load(Ordering::Relaxed);
    let large_zlib_store_rescue_hits = LARGE_ZLIB_STORE_RESCUE_HITS.load(Ordering::Relaxed);
    let large_zlib_store_batch_hits = LARGE_ZLIB_STORE_BATCH_HITS.load(Ordering::Relaxed);
    let large_zlib_nd_small_src = LARGE_ZLIB_ND_SMALL_SRC.load(Ordering::Relaxed);
    let large_zlib_nd_cache_skip = LARGE_ZLIB_ND_CACHE_SKIP.load(Ordering::Relaxed);
    let large_zlib_nd_no_unbuf = LARGE_ZLIB_ND_NO_UNBUF.load(Ordering::Relaxed);
    let large_zlib_nd_other = LARGE_ZLIB_ND_OTHER.load(Ordering::Relaxed);
    let zlib_cache_large_hits = ZLIB_CACHE_LARGE_HITS.load(Ordering::Relaxed);
    let zlib_cache_large_inserts = ZLIB_CACHE_LARGE_INSERTS.load(Ordering::Relaxed);
    let zlib_cache_large_repeat_seen = ZLIB_CACHE_LARGE_REPEAT_SEEN.load(Ordering::Relaxed);
    let zlib_ram_direct_admit = ZLIB_RAM_DIRECT_ADMIT.load(Ordering::Relaxed);
    let (store_zlib_cap_evicted, store_zlib_cap_evicted_bytes) = store::zlib_cap_evicted_stats();
    let zlib_cache_io_skipped = ZLIB_CACHE_IO_SKIPPED.load(Ordering::Relaxed);
    let zlib_cache_non_ioring_io_skipped =
        ZLIB_CACHE_NON_IORING_IO_SKIPPED.load(Ordering::Relaxed);
    let non_ioring_small_sync_reads = NON_IORING_SMALL_SYNC_READS.load(Ordering::Relaxed);
    let reader_pool_hits = READER_POOL_HITS.load(Ordering::Relaxed);
    let reader_reopens = READER_REOPENS.load(Ordering::Relaxed);
    let reader_reopen_fails = READER_REOPEN_FAILS.load(Ordering::Relaxed);
    let reader_reopen_us_total = READER_REOPEN_US_TOTAL.load(Ordering::Relaxed);
    let reader_reopen_us_max = READER_REOPEN_US_MAX.load(Ordering::Relaxed);
    let reader_drops_per_file = READER_DROPS_PER_FILE.load(Ordering::Relaxed);
    let reader_drops_global = READER_DROPS_GLOBAL.load(Ordering::Relaxed);
    let large_zlib_non_direct_reqs = LARGE_ZLIB_NON_DIRECT_REQS.load(Ordering::Relaxed);
    let [shield_raises, shield_fallbacks, shield_contended_drops, shield_small_skipped, shield_capped_waits] =
        shield::stats();
    let dstorage_nobuf_reads = store::nobuf_reads();
    let store_body_aligned_writes = store::body_aligned_writes();
    let store_direct_body_nobuf_hits = STORE_DIRECT_BODY_NOBUF_HITS.load(Ordering::Relaxed);
    let store_direct_body_unaligned_off = STORE_DIRECT_BODY_UNALIGNED_OFF.load(Ordering::Relaxed);
    let store_direct_body_unaligned_dst = STORE_DIRECT_BODY_UNALIGNED_DST.load(Ordering::Relaxed);
    let tls_read_buf_hits = TLS_READ_BUF_HITS.load(Ordering::Relaxed);
    let bcpack_nested_inline = BCPACK_NESTED_INLINE.load(Ordering::Relaxed);
    let bcpack_saturated_inline = BCPACK_SATURATED_INLINE.load(Ordering::Relaxed);
    if large_reqs == 0
        && pool_batches == 0
        && unified_batches == 0
        && bcpack_nested_inline == 0
        && bcpack_saturated_inline == 0
        && uninit_allocs == 0
        && shared_pool_hits == 0
        && shared_pool_returns == 0
        && shared_pool_evicts == 0
        && os_aligned_allocs_small == 0
        && os_aligned_allocs_large == 0
        && zlib_rs_fallbacks == 0
        && solo_precheck_splits == 0
        && class3_fifo_picks == 0
        && urgent_reads_overtook == 0
        && prefetch_shed_contended == 0
        && large_zlib_batch_direct_hits == 0
        && large_zlib_direct_win32_hits == 0
        && large_zlib_non_direct_reqs == 0
        && large_zlib_solo_rescue_hits == 0
        && fast_bulk_steals == 0
        && bulk_preworld_normal_holds == 0
        && bulk_prio_boosts == 0
        && zlib_cache_large_hits == 0
        && zlib_cache_large_inserts == 0
        && zlib_cache_large_repeat_seen == 0
        && zlib_ram_direct_admit == 0
        && store_zlib_cap_evicted == 0
        && zlib_cache_io_skipped == 0
        && zlib_cache_non_ioring_io_skipped == 0
        && non_ioring_small_sync_reads == 0
        && reader_pool_hits == 0
        && reader_reopens == 0
        && reader_reopen_fails == 0
        && reader_drops_per_file == 0
        && reader_drops_global == 0
        && shield_small_skipped == 0
        && shield_capped_waits == 0
        && dstorage_nobuf_reads == 0
        && store_body_aligned_writes == 0
        && store_direct_body_nobuf_hits == 0
        && tls_read_buf_hits == 0
    {
        return;
    }
    tracing::info!(
        par_large = par_large_enabled(),
        uninit_scratch = uninit_scratch_enabled(),
        unbuf_cap_mib = current_unbuf_retain_cap() >> 20,
        large_zlib_reqs = large_reqs,
        large_zlib_direct_hits = LARGE_ZLIB_DIRECT_HITS.load(Ordering::Relaxed),
        large_zlib_direct_win32_hits,
        large_zlib_batch_direct_hits,
        large_zlib_solo_rescue_hits,
        large_zlib_store_rescue_hits,
        large_zlib_store_batch_hits,
        large_zlib_non_direct_reqs,
        large_zlib_nd_small_src,
        large_zlib_nd_cache_skip,
        large_zlib_nd_no_unbuf,
        large_zlib_nd_other,
        large_zlib_direct_decode_max_ms =
            LARGE_ZLIB_DIRECT_DECODE_MAX_US.load(Ordering::Relaxed) / 1000,
        fast_bulk_steals,
        bulk_preworld_normal_holds,
        bulk_prio = bulk_prio_enabled(),
        bulk_stays_normal = bulk_prio_enabled() && bulk_stays_normal_for_tier(larp_gpu::cpus::usable()),
        bulk_prio_boosts,
        bulk_prio_rt_zlib_boosts,
        bulk_prio_backlog_boosts,
        large_zlib_read_ms_total = LARGE_ZLIB_READ_US_TOTAL.load(Ordering::Relaxed) / 1000,
        large_zlib_decode_ms_total = LARGE_ZLIB_DECODE_US_TOTAL.load(Ordering::Relaxed) / 1000,
        large_zlib_stored_reqs = LARGE_ZLIB_STORED_REQS.load(Ordering::Relaxed),
        large_zlib_stored_ms_total = LARGE_ZLIB_STORED_US_TOTAL.load(Ordering::Relaxed) / 1000,
        large_zlib_stored_max_ms = LARGE_ZLIB_STORED_MAX_US.load(Ordering::Relaxed) / 1000,
        large_zlib_max_ms = LARGE_ZLIB_MAX_US.load(Ordering::Relaxed) / 1000,
        solo_precheck_splits,
        zlib_cache_large_hits,
        zlib_cache_large_inserts,
        zlib_cache_large_repeat_seen,
        zlib_ram_direct_admit,
        store_zlib_cap_evicted,
        store_zlib_cap_evicted_mb = store_zlib_cap_evicted_bytes >> 20,
        zlib_cache_io_skipped,
        zlib_cache_non_ioring_io_skipped,
        non_ioring_small_sync_reads,
        reader_pool_hits,
        reader_reopens,
        reader_reopen_fails,
        reader_reopen_ms_total = reader_reopen_us_total / 1000,
        reader_reopen_max_us = reader_reopen_us_max,
        reader_drops_per_file,
        reader_drops_global,
        large_scratch_hits = LARGE_SCRATCH_HITS.load(Ordering::Relaxed),
        large_scratch_allocs = LARGE_SCRATCH_ALLOCS.load(Ordering::Relaxed),
        large_scratch_over_cap_allocs = LARGE_SCRATCH_OVER_CAP_ALLOCS.load(Ordering::Relaxed),
        shared_pool_hits,
        shared_pool_returns,
        shared_pool_evicts,
        os_aligned_allocs_small,
        os_aligned_allocs_large,
        uninit_aligned_allocs = uninit_allocs,
        uninit_aligned_bytes = UNINIT_ALIGNED_BYTES.load(Ordering::Relaxed),
        zlib_rs_fallbacks,
        bcpack_unified_batches = unified_batches,
        bcpack_unified_jobs = BCPACK_UNIFIED_JOBS.load(Ordering::Relaxed),
        bcpack_nested_inline,
        bcpack_saturated_inline,
        bcpack_pool_batches = pool_batches,
        bcpack_pool_jobs = PAR_BCPACK_POOL_JOBS.load(Ordering::Relaxed),
        bcpack_par_fallbacks = PAR_BCPACK_FALLBACKS.load(Ordering::Relaxed),
        barrier_prio = barrier_prio_enabled(),
        class3_fifo_picks,
        urgent_reads_overtook,
        prefetch_shed_contended,
        barrier_overrides = notice::barrier_override_count(),
        shield_raises,
        shield_fallbacks,
        shield_contended_drops,
        shield_small_skipped,
        shield_capped_waits,
        dstorage_nobuf_reads,
        store_body_aligned_writes,
        store_direct_body_nobuf_hits,
        store_direct_body_unaligned_off,
        store_direct_body_unaligned_dst,
        tls_read_buf_hits,
        "dstorage: par_large stage0 counters"
    );
}
/// Maximum payload size eligible for a one-shot unbuffered-to-buffered fallback retry (`V6-A9`, `W23A-10(a)`).
/// Decoupled from `ZLIB_CACHE_MAX_ENTRY` (`4 MiB`) so damaged cached reads up to `16 MiB` retry cleanly.
const UNBUFFERED_RETRY_MAX_BYTES: usize = 16 << 20;
/// Per-archive and process-wide idle reopened reader handle caps (`V6-C2`, Cycle 78).
/// `READER_OPEN_LIMIT = 64` starved Win10 `!IoRing` archives: `158,140` `ReOpenFile`
/// calls (`24.64 s`, `69.6 ms` max) with `158,076` (`99.96%`) global drops on `Laptop-970M`.
const MAX_IDLE_READERS_PER_FILE: usize = 8;
const READER_OPEN_LIMIT: usize = 512;
static IDLE_READER_HANDLES: AtomicUsize = AtomicUsize::new(0);

fn try_acquire_idle_slot(counter: &AtomicUsize, limit: usize) -> bool {
    counter
        .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |cur| {
            (cur < limit).then_some(cur + 1)
        })
        .is_ok()
}

fn is_unbuffered_unsupported(error: &std::io::Error) -> bool {
    // Win32: 1=ERROR_INVALID_FUNCTION, 27=ERROR_SECTOR_NOT_FOUND,
    // 50=ERROR_NOT_SUPPORTED, 87=ERROR_INVALID_PARAMETER.
    is_invalid_parameter(error) || matches!(error.raw_os_error(), Some(1 | 27 | 50))
}

#[inline]
fn should_retry_unbuffered_as_buffered(len: usize) -> bool {
    len > 0 && len <= UNBUFFERED_RETRY_MAX_BYTES
}
/// Mirrors `ioring::read_on_ring`'s `REG_BOUNCE_SMALL_MAX`: unbuffered `IoRing`
/// single reads strictly above this bypass `reg_bounce` (which is not sector-aligned).
const IORING_REG_BOUNCE_MAX: usize = 64 * 1024;

const UNBUF_UNPROBED: u8 = 0;
const UNBUF_OK: u8 = 1;
const UNBUF_DISABLED: u8 = 2;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum UnbufferedMode {
    Auto,
    On,
    Off,
}

fn parse_unbuffered_mode(raw: Option<&str>) -> UnbufferedMode {
    let Some(value) = raw else {
        return UnbufferedMode::Auto;
    };
    match value.trim().to_ascii_lowercase().as_str() {
        "" | "auto" => UnbufferedMode::Auto,
        "1" | "on" | "true" | "yes" => UnbufferedMode::On,
        "0" | "off" | "false" | "no" => UnbufferedMode::Off,
        other => {
            tracing::warn!(
                value = other,
                "LARP_DSTORAGE_UNBUFFERED: unrecognized value, using auto"
            );
            UnbufferedMode::Auto
        }
    }
}

fn unbuffered_mode() -> UnbufferedMode {
    static MODE: OnceLock<UnbufferedMode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = parse_unbuffered_mode(std::env::var("LARP_DSTORAGE_UNBUFFERED").ok().as_deref());
        tracing::info!(
            ?mode,
            min_kib = UNBUFFERED_MIN_BYTES >> 10,
            "dstorage: unbuffered archive I/O (LARP_DSTORAGE_UNBUFFERED=auto|1|0)"
        );
        mode
    })
}

/// Normalizes queried `(logical, physical)` volume sector sizes into a power-of-two
/// alignment in `[4096, 65536]`, failing closed (`None`) on invalid/huge sizes.
fn normalize_sector_size(logical: u32, physical: u32) -> Option<usize> {
    let logical = logical as usize;
    let physical = physical as usize;
    let candidate = logical.max(physical);
    if candidate == 0 {
        return None;
    }
    let chosen = if candidate <= UNBUFFERED_MAX_SECTOR && candidate.is_power_of_two() {
        candidate
    } else if logical > 0 && logical <= UNBUFFERED_MAX_SECTOR && logical.is_power_of_two() {
        logical
    } else {
        return None;
    };
    Some(chosen.max(512).max(UNBUFFERED_MIN_SECTOR))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct AlignedRange {
    offset: u64,
    len: usize,
    head_skip: usize,
}

/// Rounds `[offset, offset + len)` outward to `sector` boundaries for `FILE_FLAG_NO_BUFFERING`.
/// Note: on EOF tails, `offset + len` may exceed `file_len` up to the next sector boundary;
/// Windows returns `file_len - aligned.offset` bytes when offset, length, and buffer are aligned.
fn align_unbuffered_range(offset: u64, len: usize, sector: usize) -> Option<AlignedRange> {
    if len == 0 || sector == 0 || !sector.is_power_of_two() {
        return None;
    }
    let mask = (sector as u64) - 1;
    let aligned_offset = offset & !mask;
    let head_skip = (offset - aligned_offset) as usize;
    let span = head_skip.checked_add(len)?;
    let aligned_len = span.checked_next_multiple_of(sector)?;
    aligned_offset.checked_add(aligned_len as u64)?;
    Some(AlignedRange { offset: aligned_offset, len: aligned_len, head_skip })
}

#[inline]
fn is_unbuffered_aligned(ptr: usize, offset: u64, len: usize, sector: usize) -> bool {
    if len == 0 || sector == 0 || !sector.is_power_of_two() {
        return false;
    }
    let mask = sector - 1;
    (ptr & mask) == 0 && (len & mask) == 0 && (offset & (mask as u64)) == 0
}

#[inline]
fn is_invalid_parameter(error: &std::io::Error) -> bool {
    const ERROR_INVALID_PARAMETER: i32 = 87;
    const HRESULT_INVALID_PARAMETER: i32 = 0x8007_0057_u32 as i32;
    const NTSTATUS_INVALID_PARAMETER: i32 = 0xC000_000D_u32 as i32;
    matches!(
        error.raw_os_error(),
        Some(ERROR_INVALID_PARAMETER | HRESULT_INVALID_PARAMETER | NTSTATUS_INVALID_PARAMETER)
    )
}

/// Heap buffer aligned to a power-of-two sector size for `FILE_FLAG_NO_BUFFERING`.
/// Under `LARP_DSTORAGE_UNINIT_SCRATCH` (default ON), allocates uninitialized pages
/// via `std::alloc::alloc` so Windows does not zero-fault 4..23 MiB right before
/// `ReadFile` / `IoRing` overwrites them; `init_len` tracks the contiguous initialized
/// prefix `[0..init_len]` so [`Self::as_slice`] / [`Self::as_mut_slice`] can never
/// expose uninitialized bytes. Returns `None` on OOM instead of aborting so callers
/// fall back to buffered I/O.
struct AlignedBuf {
    ptr: *mut u8,
    cap: usize,
    align: usize,
    init_len: usize,
}

// SAFETY: `AlignedBuf` exclusively owns its allocation and is never aliased.
unsafe impl Send for AlignedBuf {}

impl AlignedBuf {
    const fn empty() -> Self {
        Self { ptr: std::ptr::null_mut(), cap: 0, align: 1, init_len: 0 }
    }

    fn new(min_len: usize, align: usize) -> Option<Self> {
        Self::new_with_mode(min_len, align, uninit_scratch_enabled())
    }

    fn new_with_mode(min_len: usize, align: usize, uninit: bool) -> Option<Self> {
        if align == 0 || !align.is_power_of_two() || align > UNBUFFERED_MAX_SECTOR {
            return None;
        }
        if min_len == 0 {
            return Some(Self::empty());
        }
        let cap = min_len.checked_next_multiple_of(align)?;
        let layout = std::alloc::Layout::from_size_align(cap, align).ok()?;
        // SAFETY: `layout.size() == cap > 0` and `align` is a valid power of two.
        let (ptr, init_len) = if uninit {
            let p = unsafe { std::alloc::alloc(layout) };
            if p.is_null() {
                return None;
            }
            UNINIT_ALIGNED_ALLOCS.fetch_add(1, Ordering::Relaxed);
            UNINIT_ALIGNED_BYTES.fetch_add(cap as u64, Ordering::Relaxed);
            (p, 0)
        } else {
            let p = unsafe { std::alloc::alloc_zeroed(layout) };
            if p.is_null() {
                return None;
            }
            (p, cap)
        };
        if cap > UNBUFFERED_SCRATCH_CAP {
            OS_ALIGNED_ALLOCS_LARGE.fetch_add(1, Ordering::Relaxed);
        } else {
            OS_ALIGNED_ALLOCS_SMALL.fetch_add(1, Ordering::Relaxed);
        }
        Some(Self { ptr, cap, align, init_len })
    }

    #[inline]
    fn cap(&self) -> usize {
        self.cap
    }

    #[inline]
    fn align(&self) -> usize {
        self.align
    }

    #[inline]
    #[cfg_attr(not(test), allow(dead_code))]
    fn init_len(&self) -> usize {
        self.init_len
    }

    #[inline]
    fn as_ptr(&self) -> *const u8 {
        self.ptr
    }

    #[inline]
    fn as_mut_ptr(&mut self) -> *mut u8 {
        self.ptr
    }

    #[inline]
    fn fits(&self, len: usize, align: usize) -> bool {
        self.cap >= len && self.align >= align && (self.ptr as usize).is_multiple_of(align)
    }

    /// Marks the contiguous prefix `[0..len]` as initialized after OS I/O wrote it.
    ///
    /// # Safety
    /// Caller guarantees bytes `[0..len]` have been initialized.
    #[inline]
    unsafe fn assume_init(&mut self, len: usize) {
        assert!(len <= self.cap);
        if len > self.init_len {
            self.init_len = len;
        }
    }

    #[cfg(test)]
    fn zero_prefix(&mut self, len: usize) {
        assert!(len <= self.cap);
        if len > 0 {
            // SAFETY: `ptr` exclusively owns `cap >= len` writable bytes.
            unsafe { std::ptr::write_bytes(self.ptr, 0, len) };
            if len > self.init_len {
                self.init_len = len;
            }
        }
    }

    #[inline]
    fn as_slice(&self, len: usize) -> &[u8] {
        assert!(len <= self.init_len);
        if len == 0 {
            return &[];
        }
        // SAFETY: `ptr` points to `init_len >= len` initialized bytes exclusively owned by `self`.
        unsafe { std::slice::from_raw_parts(self.ptr, len) }
    }

    #[cfg(test)]
    #[inline]
    fn as_mut_slice(&mut self, len: usize) -> &mut [u8] {
        assert!(len <= self.init_len);
        if len == 0 {
            return &mut [];
        }
        // SAFETY: `ptr` points to `init_len >= len` initialized bytes exclusively owned by `self`.
        unsafe { std::slice::from_raw_parts_mut(self.ptr, len) }
    }

    /// Exposes `[start..start + len]` as a write-only destination slice solely for
    /// `ioring::read_batch`, whose `BatchReadOp::out` is currently typed `&mut [u8]`
    /// (outside this file's ownership). `ioring.rs` never reads from `out` before the
    /// OS writes it; callers must call [`Self::assume_init`] only over `[0..bytes_read]`.
    ///
    /// # Safety
    /// Caller must never read any byte from the returned slice before OS I/O writes it.
    #[inline]
    unsafe fn as_mut_io_buf(&mut self, start: usize, len: usize) -> &mut [u8] {
        assert!(start.checked_add(len).is_some_and(|end| end <= self.cap));
        if len == 0 {
            return &mut [];
        }
        // SAFETY: exclusive ownership of `cap >= start + len` bytes; write-only OS DMA sink.
        unsafe { std::slice::from_raw_parts_mut(self.ptr.add(start), len) }
    }

    #[cfg_attr(not(test), allow(dead_code))]
    fn clear_and_free(&mut self) -> usize {
        let old = std::mem::replace(self, Self::empty());
        old.cap
    }
}

impl Drop for AlignedBuf {
    fn drop(&mut self) {
        if self.cap != 0 && !self.ptr.is_null() {
            // SAFETY: `(cap, align)` matches the `Layout` used in `AlignedBuf::new`.
            unsafe {
                let layout = std::alloc::Layout::from_size_align_unchecked(self.cap, self.align);
                std::alloc::dealloc(self.ptr, layout);
            }
        }
    }
}

struct SharedAlignedPoolState {
    buckets: [Vec<AlignedBuf>; SHARED_POOL_CLASS_COUNT],
    total_bytes: usize,
    budget: usize,
    retain_cap: usize,
    max_16m_slots: usize,
    last_activity: Option<std::time::Instant>,
}

impl SharedAlignedPoolState {
    const fn new(budget: usize, retain_cap: usize) -> Self {
        Self {
            buckets: [const { Vec::new() }; SHARED_POOL_CLASS_COUNT],
            total_bytes: 0,
            budget,
            retain_cap,
            max_16m_slots: if retain_cap >= LARGE_UNBUFFERED_SCRATCH_CAP {
                usize::MAX
            } else {
                0
            },
            last_activity: None,
        }
    }

    #[inline]
    fn effective_retain_cap(&self) -> usize {
        if self.max_16m_slots > 0 {
            self.retain_cap.max(LARGE_UNBUFFERED_SCRATCH_CAP)
        } else {
            self.retain_cap
        }
    }

    #[inline]
    fn large_bytes(&self) -> usize {
        (SHARED_POOL_LARGE_FIRST_CLASS..SHARED_POOL_CLASS_COUNT)
            .map(|c| self.buckets[c].len() * SHARED_POOL_CLASSES[c])
            .sum()
    }

    #[inline]
    fn large_budget(budget: usize) -> usize {
        if budget >= (32 << 20) {
            (budget / 4) * 3
        } else {
            budget
        }
    }

    fn pop_from_class(&mut self, class: usize) -> Option<AlignedBuf> {
        let buf = self.buckets[class].pop()?;
        self.total_bytes = self.total_bytes.saturating_sub(buf.cap());
        Some(buf)
    }

    fn avail_mask(&self) -> u8 {
        let mut mask = 0u8;
        for (c, bucket) in self.buckets.iter().enumerate() {
            if !bucket.is_empty() {
                mask |= 1 << c;
            }
        }
        mask
    }

    fn evict_for_insert(&mut self, class: usize, cap: usize, evicted: &mut Vec<AlignedBuf>) -> bool {
        let budget = self.budget;
        if budget == 0 || cap > self.effective_retain_cap() || cap > budget {
            return false;
        }
        if class >= SHARED_POOL_LARGE_FIRST_CLASS {
            if class == SHARED_POOL_CLASS_16M
                && self.buckets[SHARED_POOL_CLASS_16M].len() >= self.max_16m_slots
            {
                return false;
            }
            let large_cap = Self::large_budget(budget);
            if cap > large_cap {
                return false;
            }
            let evictable_large: usize = (SHARED_POOL_LARGE_FIRST_CLASS..class)
                .map(|c| self.buckets[c].len() * SHARED_POOL_CLASSES[c])
                .sum();
            if self
                .large_bytes()
                .saturating_sub(evictable_large)
                .saturating_add(cap)
                > large_cap
            {
                return false;
            }
            // Evict surplus strictly-smaller large slots first (e.g., 8 MiB making room for 16 MiB).
            while self.large_bytes().saturating_add(cap) > large_cap {
                let victim = (SHARED_POOL_LARGE_FIRST_CLASS..class)
                    .filter(|&c| !self.buckets[c].is_empty())
                    .max_by_key(|&c| (self.buckets[c].len() > 1, SHARED_POOL_CLASSES[c]));
                let Some(c) = victim else {
                    return false;
                };
                if let Some(buf) = self.pop_from_class(c) {
                    evicted.push(buf);
                }
            }
            // Evict excess small (<= 4 MiB) slots (duplicates only — never wipe unique
            // small classes, or frequent 8 MiB store records thrash small OS allocations).
            let evictable_small: usize = (0..SHARED_POOL_LARGE_FIRST_CLASS)
                .map(|c| self.buckets[c].len().saturating_sub(1) * SHARED_POOL_CLASSES[c])
                .sum();
            if self
                .total_bytes
                .saturating_sub(evictable_small)
                .saturating_add(cap)
                > budget
            {
                return false;
            }
            while self.total_bytes.saturating_add(cap) > budget {
                let victim = (0..SHARED_POOL_LARGE_FIRST_CLASS)
                    .filter(|&c| self.buckets[c].len() > 1)
                    .max_by_key(|&c| (SHARED_POOL_CLASSES[c], self.buckets[c].len()));
                let Some(c) = victim else {
                    return false;
                };
                if let Some(buf) = self.pop_from_class(c) {
                    evicted.push(buf);
                }
            }
            true
        } else {
            // Never let small (<= 4 MiB) buffers evict large (> 4 MiB) slots or unique classes;
            // only reclaim duplicate small slots when full.
            let dup_bytes: usize = (0..SHARED_POOL_LARGE_FIRST_CLASS)
                .map(|c| self.buckets[c].len().saturating_sub(1) * SHARED_POOL_CLASSES[c])
                .sum();
            if self
                .total_bytes
                .saturating_sub(dup_bytes)
                .saturating_add(cap)
                > budget
            {
                return false;
            }
            while self.total_bytes.saturating_add(cap) > budget {
                let victim = (0..SHARED_POOL_LARGE_FIRST_CLASS)
                    .filter(|&c| self.buckets[c].len() > 1)
                    .max_by_key(|&c| (SHARED_POOL_CLASSES[c], self.buckets[c].len()));
                let Some(c) = victim else {
                    return false;
                };
                if let Some(buf) = self.pop_from_class(c) {
                    evicted.push(buf);
                }
            }
            true
        }
    }

    fn drain_all(&mut self, evicted: &mut Vec<AlignedBuf>) -> usize {
        let mut freed = 0usize;
        for bucket in &mut self.buckets {
            for buf in bucket.drain(..) {
                freed = freed.saturating_add(buf.cap());
                evicted.push(buf);
            }
        }
        self.total_bytes = 0;
        self.last_activity = None;
        freed
    }
}

/// Process-wide, bounded aligned scratch pool shared by `BatchScratch` and
/// `with_unbuf_aligned` so DStorage workers reuse warm power-of-two `AlignedBuf`
/// allocations instead of cold-allocating and page-faulting independently.
struct SharedAlignedPool {
    state: Mutex<SharedAlignedPoolState>,
    avail_mask: AtomicU8,
    total_bytes: AtomicUsize,
    budget: AtomicUsize,
    max_16m_slots: AtomicUsize,
}

impl SharedAlignedPool {
    const fn new(budget: usize, retain_cap: usize) -> Self {
        let max_16m = if retain_cap >= LARGE_UNBUFFERED_SCRATCH_CAP {
            usize::MAX
        } else {
            0
        };
        Self {
            state: Mutex::new(SharedAlignedPoolState::new(budget, retain_cap)),
            avail_mask: AtomicU8::new(0),
            total_bytes: AtomicUsize::new(0),
            budget: AtomicUsize::new(budget),
            max_16m_slots: AtomicUsize::new(max_16m),
        }
    }

    #[inline]
    fn allows_16m_slot(&self) -> bool {
        self.budget.load(Ordering::Relaxed) > 0 && self.max_16m_slots.load(Ordering::Relaxed) > 0
    }

    #[inline]
    fn effective_max_cap(&self, retain_cap: usize) -> usize {
        if self.allows_16m_slot() {
            retain_cap.max(LARGE_UNBUFFERED_SCRATCH_CAP)
        } else {
            retain_cap
        }
    }

    #[inline]
    fn is_non_empty(&self) -> bool {
        self.total_bytes.load(Ordering::Acquire) > 0
    }

    #[cfg(test)]
    fn total_bytes(&self) -> usize {
        self.total_bytes.load(Ordering::Acquire)
    }

    #[cfg(test)]
    fn config(&self) -> (usize, usize) {
        let state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        (state.budget, state.retain_cap)
    }

    fn sync_atomics(&self, state: &SharedAlignedPoolState) {
        self.avail_mask.store(state.avail_mask(), Ordering::Release);
        self.total_bytes.store(state.total_bytes, Ordering::Release);
    }

    fn take(&self, want: usize, align: usize, max_cap: usize) -> Option<AlignedBuf> {
        if self.budget.load(Ordering::Relaxed) == 0 {
            return None;
        }
        let start_class = pool_class_index(want)?;
        let max_class = if start_class >= SHARED_POOL_LARGE_FIRST_CLASS {
            SHARED_POOL_CLASS_COUNT - 1
        } else {
            (start_class + 1).min(SHARED_POOL_LARGE_FIRST_CLASS - 1)
        };
        let eligible_mask = ((1u16 << (max_class + 1)) - (1u16 << start_class)) as u8;
        if (self.avail_mask.load(Ordering::Acquire) & eligible_mask) == 0 {
            return None;
        }
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if state.budget == 0 {
            return None;
        }
        for c in start_class..=max_class {
            if SHARED_POOL_CLASSES[c] > max_cap {
                break;
            }
            if let Some(pos) = state.buckets[c].iter().position(|b| b.fits(want, align)) {
                let buf = state.buckets[c].swap_remove(pos);
                state.total_bytes = state.total_bytes.saturating_sub(buf.cap());
                state.last_activity = Some(std::time::Instant::now());
                self.sync_atomics(&state);
                drop(state);
                SHARED_POOL_HITS.fetch_add(1, Ordering::Relaxed);
                return Some(buf);
            }
        }
        None
    }

    fn give(&self, buf: AlignedBuf) -> bool {
        self.give_with_max_cap(buf, self.effective_max_cap(current_unbuf_retain_cap()))
    }

    fn give_with_max_cap(&self, buf: AlignedBuf, max_cap: usize) -> bool {
        let cap = buf.cap();
        let Some(class) = pool_class_index(cap) else {
            return false;
        };
        let budget = self.budget.load(Ordering::Relaxed);
        if budget == 0 || cap > max_cap || cap > budget {
            return false;
        }
        let mut evicted = Vec::new();
        let accepted = {
            let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if state.budget == 0
                || cap > state.effective_retain_cap()
                || cap > max_cap
                || cap > state.budget
            {
                false
            } else if state.evict_for_insert(class, cap, &mut evicted) {
                state.buckets[class].push(buf);
                state.total_bytes = state.total_bytes.saturating_add(cap);
                state.last_activity = Some(std::time::Instant::now());
                self.sync_atomics(&state);
                true
            } else {
                false
            }
        };
        let evicted_count = evicted.len() as u64;
        if evicted_count > 0 {
            SHARED_POOL_EVICTS.fetch_add(evicted_count, Ordering::Relaxed);
        }
        // Drop evicted buffers outside the pool lock so OS frees never stall peer workers.
        drop(evicted);
        if accepted {
            SHARED_POOL_RETURNS.fetch_add(1, Ordering::Relaxed);
        }
        accepted
    }

    fn configure(&self, budget: usize, retain_cap: usize) -> usize {
        let max_16m_slots = if retain_cap >= LARGE_UNBUFFERED_SCRATCH_CAP {
            usize::MAX
        } else {
            0
        };
        self.configure_with_16m_cap(budget, retain_cap, max_16m_slots)
    }

    fn configure_with_16m_cap(
        &self,
        budget: usize,
        retain_cap: usize,
        max_16m_slots: usize,
    ) -> usize {
        self.budget.store(budget, Ordering::Release);
        self.max_16m_slots.store(max_16m_slots, Ordering::Release);
        let mut evicted = Vec::new();
        let freed = {
            let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            state.budget = budget;
            state.retain_cap = retain_cap;
            state.max_16m_slots = max_16m_slots;
            let mut bytes = 0usize;
            if budget == 0 {
                bytes = state.drain_all(&mut evicted);
            } else {
                let effective_cap = state.effective_retain_cap();
                // Drop any buffer exceeding the new effective retain cap first.
                for (c, bucket) in state.buckets.iter_mut().enumerate() {
                    if SHARED_POOL_CLASSES[c] > effective_cap {
                        for buf in bucket.drain(..) {
                            bytes = bytes.saturating_add(buf.cap());
                            evicted.push(buf);
                        }
                    }
                }
                while state.buckets[SHARED_POOL_CLASS_16M].len() > max_16m_slots {
                    if let Some(buf) = state.buckets[SHARED_POOL_CLASS_16M].pop() {
                        bytes = bytes.saturating_add(buf.cap());
                        evicted.push(buf);
                    }
                }
                state.total_bytes = state.total_bytes.saturating_sub(bytes);
                let large_cap = SharedAlignedPoolState::large_budget(budget);
                while state.large_bytes() > large_cap {
                    let victim = (SHARED_POOL_LARGE_FIRST_CLASS..SHARED_POOL_CLASS_COUNT)
                        .filter(|&c| !state.buckets[c].is_empty())
                        .max_by_key(|&c| (state.buckets[c].len() > 1, SHARED_POOL_CLASSES[c]));
                    let Some(c) = victim else {
                        break;
                    };
                    if let Some(buf) = state.pop_from_class(c) {
                        bytes = bytes.saturating_add(buf.cap());
                        evicted.push(buf);
                    }
                }
                while state.total_bytes > budget {
                    let victim = (0..SHARED_POOL_LARGE_FIRST_CLASS)
                        .filter(|&c| !state.buckets[c].is_empty())
                        .max_by_key(|&c| (state.buckets[c].len() > 1, SHARED_POOL_CLASSES[c]))
                        .or_else(|| {
                            (SHARED_POOL_LARGE_FIRST_CLASS..SHARED_POOL_CLASS_COUNT)
                                .filter(|&c| !state.buckets[c].is_empty())
                                .max_by_key(|&c| SHARED_POOL_CLASSES[c])
                        });
                    let Some(c) = victim else {
                        break;
                    };
                    if let Some(buf) = state.pop_from_class(c) {
                        bytes = bytes.saturating_add(buf.cap());
                        evicted.push(buf);
                    }
                }
                if state.total_bytes == 0 {
                    state.last_activity = None;
                }
            }
            self.sync_atomics(&state);
            bytes
        };
        let evicted_count = evicted.len() as u64;
        if evicted_count > 0 {
            SHARED_POOL_EVICTS.fetch_add(evicted_count, Ordering::Relaxed);
        }
        drop(evicted);
        if freed > 0 {
            scratch::record_released(freed);
        }
        freed
    }

    fn drain(&self) -> usize {
        if !self.is_non_empty() {
            return 0;
        }
        let mut evicted = Vec::new();
        let freed = {
            let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let bytes = state.drain_all(&mut evicted);
            self.sync_atomics(&state);
            bytes
        };
        drop(evicted);
        if freed > 0 {
            scratch::record_released_idle(freed);
        }
        freed
    }

    fn idle_remaining(&self, now: std::time::Instant, idle: std::time::Duration) -> Option<std::time::Duration> {
        if !self.is_non_empty() {
            return None;
        }
        let state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if state.total_bytes == 0 {
            return None;
        }
        let elapsed = state
            .last_activity
            .map_or(idle, |t| now.saturating_duration_since(t));
        Some(idle.saturating_sub(elapsed))
    }

    fn release_if_idle(&self, now: std::time::Instant, idle: std::time::Duration) -> usize {
        if !self.is_non_empty() {
            return 0;
        }
        let mut evicted = Vec::new();
        let freed = {
            let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if state.total_bytes == 0 {
                return 0;
            }
            if state
                .last_activity
                .is_some_and(|t| now.saturating_duration_since(t) < idle)
            {
                return 0;
            }
            let bytes = state.drain_all(&mut evicted);
            self.sync_atomics(&state);
            bytes
        };
        drop(evicted);
        if freed > 0 {
            scratch::record_released_idle(freed);
        }
        freed
    }
}

fn shared_aligned_pool() -> &'static SharedAlignedPool {
    static POOL: OnceLock<SharedAlignedPool> = OnceLock::new();
    POOL.get_or_init(|| SharedAlignedPool::new(0, UNBUFFERED_SCRATCH_CAP))
}

struct PooledAlignedGuard(Option<AlignedBuf>);

impl PooledAlignedGuard {
    #[inline]
    fn as_mut(&mut self) -> &mut AlignedBuf {
        self.0.as_mut().expect("PooledAlignedGuard active")
    }
}

impl Drop for PooledAlignedGuard {
    fn drop(&mut self) {
        if let Some(buf) = self.0.take() {
            shared_aligned_pool().give(buf);
        }
    }
}

fn holds_unbuf_scratch() -> bool {
    shared_aligned_pool().is_non_empty()
}

const TLS_READ_BUF_CAP: usize = 4 << 20;
static TLS_READ_BUF_HITS: AtomicU64 = AtomicU64::new(0);

thread_local! {
    /// Lock-free reusable 4 MiB uninitialized sector-aligned read buffer (`120-redline`)
    /// avoiding shared-pool mutex hops and page-fault zeroing on per-worker unbuffered reads.
    static TLS_UNBUF_BUF: std::cell::RefCell<Option<AlignedBuf>> = const { std::cell::RefCell::new(None) };
}

struct TlsAlignedGuard(Option<AlignedBuf>);

impl TlsAlignedGuard {
    fn as_mut(&mut self) -> &mut AlignedBuf {
        self.0.as_mut().expect("tls aligned buffer present")
    }
}

impl Drop for TlsAlignedGuard {
    fn drop(&mut self) {
        if let Some(buf) = self.0.take() {
            if buf.cap() <= TLS_READ_BUF_CAP && buf.align() == UNBUFFERED_MIN_SECTOR {
                let spilled = TLS_UNBUF_BUF.try_with(|cell| {
                    if let Ok(mut slot) = cell.try_borrow_mut() {
                        if slot.is_none() {
                            *slot = Some(buf);
                            return None;
                        }
                    }
                    Some(buf)
                });
                if let Ok(Some(extra)) = spilled {
                    shared_aligned_pool().give(extra);
                }
            } else {
                shared_aligned_pool().give(buf);
            }
        }
    }
}

fn release_unbuf_scratch() -> usize {
    let tls = TLS_UNBUF_BUF
        .try_with(|cell| cell.try_borrow_mut().ok().and_then(|mut s| s.take()).map_or(0, |b| b.cap()))
        .unwrap_or(0);
    tls + shared_aligned_pool().drain()
}

/// Lock-free 4 MiB TLS uninitialized sector-aligned read buffer (`120-redline`)
/// for single-thread unbuffered reads; spills to `with_unbuf_aligned` when
/// `len > TLS_READ_BUF_CAP`, `align > UNBUFFERED_MIN_SECTOR`, or re-entrant.
fn with_tls_read_buf<R>(len: usize, align: usize, f: impl FnOnce(&mut AlignedBuf) -> R) -> Option<R> {
    if len == 0 {
        let mut empty = AlignedBuf::empty();
        return Some(f(&mut empty));
    }
    if len <= TLS_READ_BUF_CAP && align <= UNBUFFERED_MIN_SECTOR {
        let mut spilled_small: Option<AlignedBuf> = None;
        let cached = TLS_UNBUF_BUF
            .try_with(|cell| {
                let mut slot = cell.try_borrow_mut().ok()?;
                let buf = slot.take()?;
                if buf.fits(len, UNBUFFERED_MIN_SECTOR) {
                    Some(buf)
                } else {
                    spilled_small = Some(buf);
                    None
                }
            })
            .ok()
            .flatten();
        if let Some(old) = spilled_small {
            shared_aligned_pool().give(old);
        }
        if let Some(buf) = cached {
            TLS_READ_BUF_HITS.fetch_add(1, Ordering::Relaxed);
            let mut guard = TlsAlignedGuard(Some(buf));
            return Some(f(guard.as_mut()));
        }
        let want = bucket_aligned_len(len, TLS_READ_BUF_CAP);
        let fresh = AlignedBuf::new_with_mode(want, UNBUFFERED_MIN_SECTOR, true)?;
        let mut guard = TlsAlignedGuard(Some(fresh));
        return Some(f(guard.as_mut()));
    }
    with_unbuf_aligned(len, align, f)
}

fn with_unbuf_aligned<R>(len: usize, align: usize, f: impl FnOnce(&mut AlignedBuf) -> R) -> Option<R> {
    if len == 0 {
        let mut empty = AlignedBuf::empty();
        return Some(f(&mut empty));
    }
    let retain_cap = current_unbuf_retain_cap();
    let pool_cap = shared_aligned_pool().effective_max_cap(retain_cap);
    if len > pool_cap {
        if len > UNBUFFERED_SCRATCH_CAP {
            LARGE_SCRATCH_OVER_CAP_ALLOCS.fetch_add(1, Ordering::Relaxed);
        }
        let mut fresh = AlignedBuf::new(len, align)?;
        return Some(f(&mut fresh));
    }
    let want = bucket_aligned_len(len, pool_cap);
    let buf = if let Some(pooled) = shared_aligned_pool().take(want, align, pool_cap) {
        if len > UNBUFFERED_SCRATCH_CAP {
            LARGE_SCRATCH_HITS.fetch_add(1, Ordering::Relaxed);
        }
        pooled
    } else {
        if len > UNBUFFERED_SCRATCH_CAP {
            LARGE_SCRATCH_ALLOCS.fetch_add(1, Ordering::Relaxed);
        }
        AlignedBuf::new(want, align)?
    };
    let mut guard = PooledAlignedGuard(Some(buf));
    Some(f(guard.as_mut()))
}

struct ThreadEvent(windows_sys::Win32::Foundation::HANDLE);

impl ThreadEvent {
    fn new() -> Self {
        // SAFETY: auto-reset, non-signaled anonymous event for overlapped I/O on this worker.
        let h = unsafe {
            windows_sys::Win32::System::Threading::CreateEventW(std::ptr::null(), 0, 0, std::ptr::null())
        };
        Self(h)
    }
}

impl Drop for ThreadEvent {
    fn drop(&mut self) {
        if !self.0.is_null() {
            // SAFETY: event created and owned exclusively by this thread-local guard.
            unsafe { windows_sys::Win32::Foundation::CloseHandle(self.0) };
        }
    }
}

thread_local! {
    static READ_EVENT: ThreadEvent = ThreadEvent::new();
}

/// Raw-pointer variant of [`read_overlapped_chunk`] so uninitialized `AlignedBuf`
/// memory can be passed directly to `ReadFile` without forming `&mut [u8]` over uninit bytes.
///
/// # Safety
/// `out_ptr` must be valid for writes of `out_len` bytes until this function returns.
unsafe fn read_overlapped_chunk_raw(
    handle: windows_sys::Win32::Foundation::HANDLE,
    out_ptr: *mut u8,
    out_len: usize,
    offset: u64,
) -> std::io::Result<usize> {
    use windows_sys::Win32::Foundation::{ERROR_HANDLE_EOF, ERROR_IO_PENDING, GetLastError};
    use windows_sys::Win32::Storage::FileSystem::ReadFile;
    use windows_sys::Win32::System::IO::{GetOverlappedResult, OVERLAPPED, OVERLAPPED_0, OVERLAPPED_0_0};

    let event = READ_EVENT
        .try_with(|e| e.0)
        .map_err(|_| std::io::Error::other("dstorage thread event unavailable"))?;
    if event.is_null() {
        return Err(std::io::Error::last_os_error());
    }
    let to_read = out_len.min(64 << 20) as u32;
    let mut ov = OVERLAPPED {
        Internal: 0,
        InternalHigh: 0,
        Anonymous: OVERLAPPED_0 {
            Anonymous: OVERLAPPED_0_0 {
                Offset: offset as u32,
                OffsetHigh: (offset >> 32) as u32,
            },
        },
        hEvent: event,
    };
    let mut read_bytes = 0u32;
    // Wrap the overlapped `ReadFile` + `GetOverlappedResult` wait in
    // `shield::file_read` so disk wait is excluded from the primary reader's
    // rolling CPU budget (matching `seek_read` on buffered handles).
    shield::file_read(|| {
        // SAFETY: `handle` is live (`FILE_FLAG_OVERLAPPED`), `out_ptr` stays valid for writes of
        // `to_read <= out_len` bytes until `GetOverlappedResult(..., TRUE)` completes, and `ov`
        // lives on this stack frame.
        let ok = unsafe { ReadFile(handle, out_ptr.cast(), to_read, &mut read_bytes, &mut ov) };
        if ok != 0 {
            return Ok(read_bytes as usize);
        }
        // SAFETY: reading thread-local Win32 error immediately after `ReadFile`.
        let err = unsafe { GetLastError() };
        if err == ERROR_IO_PENDING {
            // SAFETY: `ov` points to our valid stack `OVERLAPPED` and `handle` stays open.
            let done = unsafe { GetOverlappedResult(handle, &ov, &mut read_bytes, 1) };
            if done != 0 {
                return Ok(read_bytes as usize);
            }
            // SAFETY: reading thread-local Win32 error immediately after `GetOverlappedResult`.
            let ov_err = unsafe { GetLastError() };
            if ov_err == ERROR_HANDLE_EOF {
                return Ok(0);
            }
            return Err(std::io::Error::from_raw_os_error(ov_err as i32));
        }
        if err == ERROR_HANDLE_EOF {
            return Ok(0);
        }
        Err(std::io::Error::from_raw_os_error(err as i32))
    })
}

/// Reads up to 64 MiB from a `FILE_FLAG_OVERLAPPED` handle at `offset` using a
/// per-thread event so Win10 / non-IoRing workers bypass `FILE_OBJECT->Lock`
/// without opening a separate synchronous kernel handle per worker.
fn read_overlapped_chunk(
    handle: windows_sys::Win32::Foundation::HANDLE,
    out: &mut [u8],
    offset: u64,
) -> std::io::Result<usize> {
    // SAFETY: `out` is uniquely valid for writes of `out.len()` bytes for the entire call.
    unsafe { read_overlapped_chunk_raw(handle, out.as_mut_ptr(), out.len(), offset) }
}

thread_local! {
    /// Whether the worker's current read is a texture mip (`Destination::Buffer`)
    /// or High/Realtime priority lane (`LARP_DSTORAGE_MIP_NORMAL_PRIO`).
    static READ_FOREGROUND: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// `FILE_IO_PRIORITY_HINT_INFO` at an eight-byte-aligned address.
#[repr(C, align(8))]
struct AlignedIoHint(windows_sys::Win32::Storage::FileSystem::FILE_IO_PRIORITY_HINT_INFO);

fn on_wine() -> bool {
    static WINE: OnceLock<bool> = OnceLock::new();
    *WINE.get_or_init(|| {
        use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress};
        // SAFETY: plain lookup in ntdll, always loaded.
        unsafe {
            let ntdll = GetModuleHandleA(c"ntdll.dll".as_ptr().cast());
            !ntdll.is_null() && GetProcAddress(ntdll, c"wine_get_version".as_ptr().cast()).is_some()
        }
    })
}

fn default_on_flag(raw: Option<&str>) -> bool {
    raw.map(str::trim)
        .is_none_or(|v| v != "0" && !v.eq_ignore_ascii_case("off") && !v.eq_ignore_ascii_case("false") && !v.eq_ignore_ascii_case("no"))
}

fn opt_in_flag(raw: Option<&str>) -> bool {
    raw.is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true" | "yes"))
}

/// `LARP_DSTORAGE_LOW_IO_PRIO` (default ON outside Wine; `0|off` disables):
/// routes background bulk archive reads through separate handles hinted
/// `IoPriorityHintLow` (after `larp-more-better` v0.6.1 B8 / `recompdev/tequila` `ae01ee1`).
fn low_io_priority_enabled() -> bool {
    !on_wine()
}

/// `LARP_DSTORAGE_URGENT_ROADS` (default ON; `0|off|false|no` disables):
/// breaks virtual-clock ties in favor of higher-priority lanes (`20-tequila 93ae8fc`).
#[inline(always)]
const fn urgent_roads_first() -> bool {
    true
}

/// `LARP_DSTORAGE_DIRECT_PLAIN_MIP` (default ON; `0|off|false|no` disables):
/// reads plain archive files directly into held `Destination::Buffer` mip memory
/// with zero bounce copy (`01-vodka 7971c01` / `lmb#219`).
#[inline(always)]
const fn direct_plain_mip_enabled() -> bool {
    true
}

/// `LARP_DSTORAGE_COMMIT_SCALE` (default ON; `0|off|false|no` disables):
/// tightens `ZlibRamCache` (`192 MiB`) and worker reuse buffers (`160 MiB`)
/// automatically on `<= 16 GiB` host RAM or tight commit headroom (`W14C-7a`).
#[inline(always)]
const fn commit_scale_enabled() -> bool {
    true
}

#[inline]
fn hitch_phase<T>(phase: larp_gpu::hitch::DstoragePhase, f: impl FnOnce() -> T) -> T {
    if !larp_gpu::hitch::enabled() {
        return f();
    }
    let started = std::time::Instant::now();
    let out = f();
    larp_gpu::hitch::record_dstorage_phase(phase, started.elapsed().as_micros() as u64);
    out
}

#[inline]
fn lane_tie_order(class: usize, urgent_first: bool) -> usize {
    if urgent_first { usize::MAX - class } else { class }
}

/// `LARP_DSTORAGE_MIP_NORMAL_PRIO` (default ON; `0|off` disables): keeps texture
/// mip reads and High/Realtime lanes on normal-priority handles.
#[inline(always)]
const fn mip_normal_priority_enabled() -> bool {
    true
}

fn decide_store_zlib(raw: Option<&str>, _ioring_active: bool) -> bool {
    match raw.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        Some("1" | "on" | "true" | "yes") => true,
        Some("0" | "off" | "false" | "no") => false,
        _ => true,
    }
}

/// `LARP_DSTORAGE_STORE_ZLIB` (default ON: `>= 4 MiB` on Win11 IoRing v3 to avoid
/// saturating `8 GiB` with tiny streams while cutting `dstorage_wait` `-70%` and
/// `World Entered` `-27%`; `>= 16 KiB` when IoRing v3 is unavailable, e.g. Win10
/// `19045`; `1|on` forces ON, `0|off` forces OFF): gates plain-ZLIB decoded-result
/// store persistence alongside BCPack (`skuza-oss/vodka` `2475487`), bounded
/// separately by `DEFAULT_ZLIB_CAP_MB` (8192 MiB) and `MIN_FREE` (20 GiB).
pub(super) fn store_zlib_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let ioring_active = ioring_v3_enabled();
        let raw = std::env::var("LARP_DSTORAGE_STORE_ZLIB").ok();
        let on = decide_store_zlib(raw.as_deref(), ioring_active);
        tracing::info!(
            on,
            ioring_active,
            explicit = raw.is_some(),
            "dstorage: plain-ZLIB store caching gate resolved (LARP_DSTORAGE_STORE_ZLIB=0|1 overrides)"
        );
        on
    })
}

#[inline]
fn store_wanted<'a>(request: &Request, file: Option<&'a store::FileId>) -> Option<store::Wanted<'a>> {
    if request.options & BCPACK == 0 && !(request.options & ZLIB != 0 && store_zlib_enabled()) {
        return None;
    }
    store::wanted(request, file)
}

#[inline]
fn read_is_foreground(mip_normal: bool, class: usize, into: Option<&Destination>) -> bool {
    mip_normal && (class >= 2 || matches!(into, Some(Destination::Buffer(_))))
}

fn reopen_read_handle(file: &std::fs::File, flags: u32) -> Option<std::fs::File> {
    use windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE;
    use windows_sys::Win32::Storage::FileSystem::{FILE_SHARE_READ, ReOpenFile};
    const GENERIC_READ: u32 = 0x8000_0000;
    // SAFETY: `file` is an open read-only handle; returned handle is owned solely by us.
    let handle = unsafe { ReOpenFile(file.as_raw_handle(), GENERIC_READ, FILE_SHARE_READ, flags) };
    if handle.is_null() || handle == INVALID_HANDLE_VALUE {
        None
    } else {
        // SAFETY: freshly opened handle owned exclusively by the returned `File`.
        Some(unsafe { std::fs::File::from_raw_handle(handle) })
    }
}

fn hint_low_io_priority(reader: &std::fs::File) {
    use windows_sys::Win32::Storage::FileSystem::{
        FILE_IO_PRIORITY_HINT_INFO, FileIoPriorityHintInfo, IoPriorityHintLow,
        SetFileInformationByHandle,
    };
    let hint = AlignedIoHint(FILE_IO_PRIORITY_HINT_INFO { PriorityHint: IoPriorityHintLow });
    // SAFETY: `reader` and the aligned hint struct live through this synchronous call.
    let accepted = unsafe {
        SetFileInformationByHandle(
            reader.as_raw_handle(),
            FileIoPriorityHintInfo,
            (&raw const hint.0).cast(),
            size_of::<FILE_IO_PRIORITY_HINT_INFO>() as u32,
        )
    } != 0;
    static FIRST: std::sync::Once = std::sync::Once::new();
    FIRST.call_once(|| {
        tracing::info!(
            accepted,
            error = (!accepted).then(|| std::io::Error::last_os_error().to_string()),
            "dstorage: LARP_DSTORAGE_LOW_IO_PRIO first background reader"
        );
    });
}

struct File {
    path: String,
    file: std::fs::File,
    /// `FILE_FLAG_OVERLAPPED` reopened handle for Win11 `IoRing` reads so all 8
    /// worker threads execute concurrently without serializing on the Windows
    /// kernel synchronous `FILE_OBJECT->Lock` (`file` stays synchronous for `seek_read`).
    overlapped: Option<std::fs::File>,
    /// Lazy `IoPriorityHintLow` counterpart to `overlapped` for bulk reads.
    overlapped_low: OnceLock<Option<std::fs::File>>,
    /// `FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED` handle bypassing Windows'
    /// Cache Manager for large streaming archive reads (`LARP_DSTORAGE_UNBUFFERED`).
    /// Lazily verified and fail-closed via `unbuffered_state` if rejected with
    /// `ERROR_INVALID_PARAMETER` (87).
    unbuffered: Option<std::fs::File>,
    /// Lazy `IoPriorityHintLow` counterpart to `unbuffered` for bulk reads.
    unbuffered_low: OnceLock<Option<std::fs::File>>,
    unbuffered_sector: usize,
    unbuffered_min_bytes: usize,
    unbuffered_state: AtomicU8,
    /// Cached OS-immutable file length (`FILE_SHARE_READ` read-only archive):
    /// avoids per-request `GetFileInformationByHandle` (`metadata().len()`) syscalls.
    file_len: Option<u64>,
    /// Per-worker reopened handles so concurrent `seek_read` calls don't
    /// serialize on Windows' kernel `FILE_OBJECT` lock (#3951, ~4x faster).
    readers: Mutex<Vec<std::fs::File>>,
    /// Separate `IoPriorityHintLow` reopened sync reader pool for bulk reads.
    readers_low: Mutex<Vec<std::fs::File>>,
    no_readers: AtomicBool,
    /// What the decoded-result store knows it by (`None`: its size and
    /// time could not be read; nothing of it is stored).
    id: Option<store::FileId>,
}

#[inline]
const fn unbuffered_min_bytes_for(mode: UnbufferedMode, hdd: bool, _use_ioring: bool) -> usize {
    match mode {
        UnbufferedMode::On => 1,
        // On all Windows SSDs (Win10 `!IoRing` and Win11 `IoRing` v3, paired with
        // `11df8750` per-worker `<=128 KiB` `small_aligned_bufs`), route all archive
        // reads through `FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED`, eliminating
        // mixed buffered+unbuffered NTFS contention and OS page-cache churn:
        // - 4C/8T Win10 `Laptop-970M`: `-58.1%` dsw (`59.5 -> 25.0..25.6 s`), `>=100: 993..1039 -> 927..952`
        // - 6C/12T Win11 `pc-6700xt` `4K`: `PM 27.17 -> 28.65 (+5.45%)`, `>=100: 192 -> 13` (w/ `11df8750`)
        // - 8C/16T Win11 `dev-pc` `4K`: `BU1 30.88`, `0.1% +8.5%`, `worst -14.3%`, `ge100=0`, `decode -30.1%`
        // HDDs and explicit `LARP_DSTORAGE_UNBUFFERED=0` keep `UNBUFFERED_MIN_BYTES`.
        UnbufferedMode::Auto if !hdd => 1,
        UnbufferedMode::Auto | UnbufferedMode::Off => UNBUFFERED_MIN_BYTES,
    }
}

impl File {
    fn new(path: String, file: std::fs::File, seeks: Option<bool>, id: Option<store::FileId>) -> Self {
        Self::new_with_mode_io(path, file, seeks, id, unbuffered_mode(), ioring_v3_enabled())
    }

    #[cfg(test)]
    fn new_with_mode(
        path: String,
        file: std::fs::File,
        seeks: Option<bool>,
        id: Option<store::FileId>,
        unbuf_mode: UnbufferedMode,
    ) -> Self {
        Self::new_with_mode_io(path, file, seeks, id, unbuf_mode, true)
    }

    fn new_with_mode_io(
        path: String,
        file: std::fs::File,
        seeks: Option<bool>,
        id: Option<store::FileId>,
        unbuf_mode: UnbufferedMode,
        use_ioring: bool,
    ) -> Self {
        // Keep per-worker reopened handles enabled on SSDs and unknown volumes,
        // and only serialize through the shared handle on spinning HDDs (`Some(true)`).
        let hdd = seeks == Some(true);
        let file_len = file.metadata().ok().map(|m| m.len());
        let overlapped = if !hdd {
            use std::os::windows::io::AsRawHandle;
            use windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE;
            use windows_sys::Win32::Storage::FileSystem::{
                FILE_FLAG_OVERLAPPED, FILE_SHARE_READ, ReOpenFile,
            };
            const GENERIC_READ: u32 = 0x8000_0000;
            // SAFETY: `file` is an open read-only handle; returned handle is owned by us.
            let handle = unsafe {
                ReOpenFile(file.as_raw_handle(), GENERIC_READ, FILE_SHARE_READ, FILE_FLAG_OVERLAPPED)
            };
            if handle.is_null() || handle == INVALID_HANDLE_VALUE {
                None
            } else {
                // SAFETY: newly created handle owned solely by `overlapped`.
                Some(unsafe { std::fs::File::from_raw_handle(handle) })
            }
        } else {
            None
        };
        let (unbuffered, unbuffered_sector) = match open_unbuffered_handle(&file, &path, unbuf_mode, hdd, file_len) {
            Some((handle, sector)) => (Some(handle), sector),
            None => (None, UNBUFFERED_MIN_SECTOR),
        };
        let unbuffered_min_bytes = unbuffered_min_bytes_for(unbuf_mode, hdd, use_ioring);
        let unbuffered_state = AtomicU8::new(if unbuffered.is_some() { UNBUF_UNPROBED } else { UNBUF_DISABLED });
        Self {
            path,
            file,
            overlapped,
            overlapped_low: OnceLock::new(),
            unbuffered,
            unbuffered_low: OnceLock::new(),
            unbuffered_sector,
            unbuffered_min_bytes,
            unbuffered_state,
            file_len,
            readers: Mutex::new(Vec::new()),
            readers_low: Mutex::new(Vec::new()),
            no_readers: AtomicBool::new(hdd),
            id,
        }
    }

    #[inline]
    fn active_unbuffered(&self, len: usize) -> Option<(&std::fs::File, usize)> {
        self.active_unbuffered_for(len, true)
    }

    #[inline]
    fn active_unbuffered_for(&self, len: usize, foreground: bool) -> Option<(&std::fs::File, usize)> {
        if len < self.unbuffered_min_bytes || self.unbuffered_state.load(Ordering::Acquire) == UNBUF_DISABLED {
            return None;
        }
        self.unbuffered_for(foreground).map(|f| (f, self.unbuffered_sector))
    }

    #[inline]
    fn overlapped_for(&self, foreground: bool) -> Option<&std::fs::File> {
        let base = self.overlapped.as_ref()?;
        if foreground || !low_io_priority_enabled() {
            return Some(base);
        }
        self.overlapped_low
            .get_or_init(|| {
                let reopened = reopen_read_handle(
                    &self.file,
                    windows_sys::Win32::Storage::FileSystem::FILE_FLAG_OVERLAPPED,
                )?;
                hint_low_io_priority(&reopened);
                Some(reopened)
            })
            .as_ref()
            .or(Some(base))
    }

    #[inline]
    fn unbuffered_for(&self, foreground: bool) -> Option<&std::fs::File> {
        let base = self.unbuffered.as_ref()?;
        if foreground || !low_io_priority_enabled() {
            return Some(base);
        }
        self.unbuffered_low
            .get_or_init(|| {
                let (reopened, _) =
                    open_unbuffered_handle(&self.file, &self.path, UnbufferedMode::On, false, self.file_len)?;
                hint_low_io_priority(&reopened);
                Some(reopened)
            })
            .as_ref()
            .or(Some(base))
    }

    #[inline]
    fn is_unbuffered_probed(&self) -> bool {
        self.unbuffered_state.load(Ordering::Acquire) == UNBUF_OK
    }

    #[inline]
    fn mark_unbuffered_ok(&self) {
        let _ = self
            .unbuffered_state
            .compare_exchange(UNBUF_UNPROBED, UNBUF_OK, Ordering::Release, Ordering::Relaxed);
    }

    fn disable_unbuffered(&self, error: &std::io::Error) {
        if self.unbuffered_state.swap(UNBUF_DISABLED, Ordering::AcqRel) != UNBUF_DISABLED {
            static WARNED: AtomicBool = AtomicBool::new(false);
            if !WARNED.swap(true, Ordering::Relaxed) {
                tracing::warn!(
                    path = %self.path,
                    sector = self.unbuffered_sector,
                    %error,
                    "dstorage: unbuffered read rejected; falling back to buffered I/O (said once)"
                );
            }
        }
    }

    /// Verifies `self.unbuffered` accepts a single sector-aligned `ReadFile` before
    /// submitting it into `ioring::read_batch` (which absorbs errors into sync fallback).
    fn probe_unbuffered(&self) -> bool {
        match self.unbuffered_state.load(Ordering::Acquire) {
            UNBUF_OK => return true,
            UNBUF_DISABLED => return false,
            _ => {}
        }
        let Some(ub) = self.unbuffered.as_ref() else {
            return false;
        };
        let sector = self.unbuffered_sector;
        let Some(res) = with_unbuf_aligned(sector, sector, |buf| {
            // SAFETY: `buf.cap() >= sector` and `ReadFile` writes strictly into `[0..sector]`.
            let n = unsafe { read_overlapped_chunk_raw(ub.as_raw_handle(), buf.as_mut_ptr(), sector, 0) }?;
            // SAFETY: `ReadFile` initialized `[0..n.min(sector)]`.
            unsafe { buf.assume_init(n.min(sector)) };
            Ok::<usize, std::io::Error>(n)
        }) else {
            return false;
        };
        match res {
            Ok(_) => {
                self.mark_unbuffered_ok();
                true
            }
            Err(error) if is_unbuffered_unsupported(&error) => {
                self.disable_unbuffered(&error);
                false
            }
            Err(_) => false,
        }
    }

    fn reader_for(&self, foreground: bool) -> Option<(std::fs::File, bool)> {
        let low = !foreground && low_io_priority_enabled();
        let pool = if low { &self.readers_low } else { &self.readers };
        if let Some(reader) = pool.lock().unwrap_or_else(|e| e.into_inner()).pop() {
            let _ = IDLE_READER_HANDLES.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |c| {
                Some(c.saturating_sub(1))
            });
            READER_POOL_HITS.fetch_add(1, Ordering::Relaxed);
            return Some((reader, low));
        }
        if self.no_readers.load(Ordering::Relaxed) {
            return None;
        }
        let reopen_started = std::time::Instant::now();
        let Some(reader) = reopen_read_handle(&self.file, 0) else {
            let us = reopen_started.elapsed().as_micros() as u64;
            READER_REOPEN_FAILS.fetch_add(1, Ordering::Relaxed);
            READER_REOPEN_US_TOTAL.fetch_add(us, Ordering::Relaxed);
            READER_REOPEN_US_MAX.fetch_max(us, Ordering::Relaxed);
            if !self.no_readers.swap(true, Ordering::Relaxed) {
                tracing::debug!(error = %std::io::Error::last_os_error(), "dstorage: ReOpenFile failed; using shared handle");
            }
            return None;
        };
        let us = reopen_started.elapsed().as_micros() as u64;
        READER_REOPENS.fetch_add(1, Ordering::Relaxed);
        READER_REOPEN_US_TOTAL.fetch_add(us, Ordering::Relaxed);
        READER_REOPEN_US_MAX.fetch_max(us, Ordering::Relaxed);
        if low {
            hint_low_io_priority(&reader);
        }
        Some((reader, low))
    }

    fn return_reader(&self, reader: std::fs::File, low: bool) {
        let pool = if low { &self.readers_low } else { &self.readers };
        let mut guard = pool.lock().unwrap_or_else(|e| e.into_inner());
        let drop_now = if guard.len() >= MAX_IDLE_READERS_PER_FILE {
            READER_DROPS_PER_FILE.fetch_add(1, Ordering::Relaxed);
            Some(reader)
        } else if try_acquire_idle_slot(&IDLE_READER_HANDLES, READER_OPEN_LIMIT) {
            guard.push(reader);
            None
        } else {
            READER_DROPS_GLOBAL.fetch_add(1, Ordering::Relaxed);
            Some(reader)
        };
        drop(guard);
        // Close excess handle strictly outside `pool` lock so `CloseHandle` never stalls readers.
        drop(drop_now);
    }
}

fn final_path_wide(file: &std::fs::File, flags: u32) -> Option<Vec<u16>> {
    use windows_sys::Win32::Storage::FileSystem::GetFinalPathNameByHandleW;
    let mut path = vec![0u16; 512];
    loop {
        // SAFETY: `path` holds `path.len()` UTF-16 code units.
        let n = unsafe {
            GetFinalPathNameByHandleW(
                file.as_raw_handle(),
                path.as_mut_ptr(),
                path.len() as u32,
                flags,
            )
        } as usize;
        match n {
            0 => return None,
            n if n >= path.len() => path.resize(n + 1, 0),
            n => {
                path.truncate(n);
                return Some(path);
            }
        }
    }
}

fn query_sector_size(file: &std::fs::File) -> Option<usize> {
    use windows_sys::Win32::Storage::FileSystem::{
        FILE_STORAGE_INFO, FileStorageInfo, GetDiskFreeSpaceW, GetFileInformationByHandleEx,
        VOLUME_NAME_GUID,
    };
    // SAFETY: `FILE_STORAGE_INFO` is a plain-old-data Win32 output struct.
    let mut info: FILE_STORAGE_INFO = unsafe { std::mem::zeroed() };
    let ok = unsafe {
        GetFileInformationByHandleEx(
            file.as_raw_handle(),
            FileStorageInfo,
            (&raw mut info).cast(),
            size_of_val(&info) as u32,
        )
    };
    if ok != 0 && info.LogicalBytesPerSector > 0 {
        let physical = info
            .FileSystemEffectivePhysicalBytesPerSectorForAtomicity
            .max(info.PhysicalBytesPerSectorForAtomicity);
        return normalize_sector_size(info.LogicalBytesPerSector, physical);
    }
    let mut root = final_path_wide(file, VOLUME_NAME_GUID)?;
    let end = root.iter().enumerate().filter(|&(_, &c)| c == u16::from(b'\\')).nth(3)?.0;
    // `GetDiskFreeSpaceW` requires the trailing backslash on `\\?\Volume{...}\`.
    root.truncate(end + 1);
    root.push(0);
    let mut bytes_per_sector = 0u32;
    // SAFETY: NUL-terminated volume root path and valid out pointer.
    let ok = unsafe {
        GetDiskFreeSpaceW(
            root.as_ptr(),
            std::ptr::null_mut(),
            &mut bytes_per_sector,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        )
    };
    if ok != 0 && bytes_per_sector > 0 {
        return normalize_sector_size(bytes_per_sector, bytes_per_sector);
    }
    None
}

fn open_unbuffered_handle(
    file: &std::fs::File,
    path: &str,
    mode: UnbufferedMode,
    hdd: bool,
    file_len: Option<u64>,
) -> Option<(std::fs::File, usize)> {
    use windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE;
    use windows_sys::Win32::Storage::FileSystem::{
        CreateFileW, FILE_FLAG_NO_BUFFERING, FILE_FLAG_OVERLAPPED, FILE_SHARE_READ, OPEN_EXISTING,
        ReOpenFile, VOLUME_NAME_DOS,
    };
    const GENERIC_READ: u32 = 0x8000_0000;
    if mode == UnbufferedMode::Off || file_len == Some(0) {
        return None;
    }
    if mode == UnbufferedMode::Auto && (hdd || file_len.is_some_and(|n| n < UNBUFFERED_MIN_BYTES as u64)) {
        return None;
    }
    let sector = query_sector_size(file)?;
    let flags = FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED;
    // SAFETY: `file` is an open read-only handle; bypasses `super::files::CreateFileW`
    // (which strips `FILE_FLAG_NO_BUFFERING` when `LARP_FILES_BUFFERED` is enabled).
    let mut handle = unsafe { ReOpenFile(file.as_raw_handle(), GENERIC_READ, FILE_SHARE_READ, flags) };
    if handle.is_null() || handle == INVALID_HANDLE_VALUE {
        if let Some(mut wide) = final_path_wide(file, VOLUME_NAME_DOS) {
            wide.push(0);
            // SAFETY: NUL-terminated resolved host path opened read-only.
            handle = unsafe {
                CreateFileW(
                    wide.as_ptr(),
                    GENERIC_READ,
                    FILE_SHARE_READ,
                    std::ptr::null(),
                    OPEN_EXISTING,
                    flags,
                    std::ptr::null_mut(),
                )
            };
        }
    }
    if handle.is_null() || handle == INVALID_HANDLE_VALUE {
        static WARNED: AtomicBool = AtomicBool::new(false);
        if !WARNED.swap(true, Ordering::Relaxed) {
            tracing::warn!(
                path,
                sector,
                error = %std::io::Error::last_os_error(),
                "dstorage: could not open FILE_FLAG_NO_BUFFERING handle; using buffered I/O (said once)"
            );
        }
        return None;
    }
    // SAFETY: newly created handle owned solely by the returned `File`.
    Some((unsafe { std::fs::File::from_raw_handle(handle) }, sector))
}

/// Combines per-extent seek-penalty query results for a multi-extent volume.
/// Conservatively reports `Some(true)` if any extent incurs a seek penalty,
/// `Some(false)` only when every extent is confirmed seek-penalty-free (and none
/// were truncated past our buffer), and `None` otherwise.
fn combine_extent_seek_penalties(
    total_extents: usize,
    results: impl IntoIterator<Item = Option<bool>>,
) -> Option<bool> {
    if total_extents == 0 {
        return None;
    }
    let mut seen = 0usize;
    let mut all_ssd = true;
    for res in results {
        seen += 1;
        match res {
            Some(true) => return Some(true),
            Some(false) => {}
            None => all_ssd = false,
        }
    }
    if all_ssd && seen == total_extents {
        Some(false)
    } else {
        None
    }
}

/// Queries `IOCTL_STORAGE_QUERY_PROPERTY` (`StorageDeviceSeekPenaltyProperty`)
/// on an already-opened volume or physical drive handle.
fn query_seek_penalty_handle(handle: std::os::windows::io::RawHandle) -> Option<bool> {
    use windows_sys::Win32::System::IO::DeviceIoControl;
    use windows_sys::Win32::System::Ioctl::{
        DEVICE_SEEK_PENALTY_DESCRIPTOR, IOCTL_STORAGE_QUERY_PROPERTY, PropertyStandardQuery,
        STORAGE_PROPERTY_QUERY, StorageDeviceSeekPenaltyProperty,
    };
    let query = STORAGE_PROPERTY_QUERY {
        PropertyId: StorageDeviceSeekPenaltyProperty,
        QueryType: PropertyStandardQuery,
        AdditionalParameters: [0],
    };
    let mut answer = DEVICE_SEEK_PENALTY_DESCRIPTOR::default();
    let mut size = 0u32;
    // SAFETY: synchronous query with accurately sized input/output structs.
    let ok = unsafe {
        DeviceIoControl(
            handle,
            IOCTL_STORAGE_QUERY_PROPERTY,
            (&raw const query).cast(),
            size_of_val(&query) as u32,
            (&raw mut answer).cast(),
            size_of_val(&answer) as u32,
            &mut size,
            std::ptr::null_mut(),
        )
    };
    (ok != 0 && size as usize >= size_of_val(&answer)).then_some(answer.IncursSeekPenalty)
}

/// Clean-room Windows Dynamic Disk fallback: resolves the physical disk extents
/// backing `volume` (`IOCTL_VOLUME_GET_VOLUME_DISK_EXTENTS`, up to 32 extents)
/// and queries each `\\.\PhysicalDrive{N}` directly for seek penalty.
fn seek_penalty_via_disk_extents(volume: std::os::windows::io::RawHandle) -> Option<bool> {
    use windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE;
    use windows_sys::Win32::Storage::FileSystem::{
        CreateFileW, FILE_SHARE_READ, FILE_SHARE_WRITE, IOCTL_VOLUME_GET_VOLUME_DISK_EXTENTS,
        OPEN_EXISTING,
    };
    use windows_sys::Win32::System::IO::DeviceIoControl;
    use windows_sys::Win32::System::Ioctl::DISK_EXTENT;

    const MAX_EXTENTS: usize = 32;
    #[repr(C)]
    struct DiskExtents32 {
        number_of_disk_extents: u32,
        _pad: u32,
        extents: [DISK_EXTENT; MAX_EXTENTS],
    }
    // SAFETY: `DISK_EXTENT` is plain-old-data (`u32`, `u32`, `i64`, `i64`).
    let mut buf: DiskExtents32 = unsafe { std::mem::zeroed() };
    let mut size = 0u32;
    // SAFETY: `buf` matches the Win32 `VOLUME_DISK_EXTENTS` layout with capacity for 32 extents.
    let ok = unsafe {
        DeviceIoControl(
            volume,
            IOCTL_VOLUME_GET_VOLUME_DISK_EXTENTS,
            std::ptr::null(),
            0,
            (&raw mut buf).cast(),
            size_of_val(&buf) as u32,
            &mut size,
            std::ptr::null_mut(),
        )
    };
    if ok == 0 {
        return None;
    }
    let total = buf.number_of_disk_extents as usize;
    let header = std::mem::offset_of!(DiskExtents32, extents);
    if total == 0 || (size as usize) < header {
        return None;
    }
    let avail = ((size as usize) - header) / size_of::<DISK_EXTENT>();
    let count = total.min(MAX_EXTENTS).min(avail);
    let results = (0..count).map(|i| {
        let disk_num = buf.extents[i].DiskNumber;
        let wide: Vec<u16> = format!(r"\\.\PhysicalDrive{disk_num}")
            .encode_utf16()
            .chain([0])
            .collect();
        // SAFETY: NUL-terminated physical drive path; access=0 queries metadata only.
        let h = unsafe {
            CreateFileW(
                wide.as_ptr(),
                0,
                FILE_SHARE_READ | FILE_SHARE_WRITE,
                std::ptr::null(),
                OPEN_EXISTING,
                0,
                std::ptr::null_mut(),
            )
        };
        if h == INVALID_HANDLE_VALUE || h.is_null() {
            return None;
        }
        // SAFETY: freshly opened handle owned exclusively here; closed on drop.
        let disk = unsafe { std::fs::File::from_raw_handle(h) };
        query_seek_penalty_handle(disk.as_raw_handle())
    });
    combine_extent_seek_penalties(total, results)
}

/// Whether the drive under `file` incurs a seek penalty (spinning HDD), where
/// concurrent reopened handles could thrash seeks instead of scaling IOPS.
/// Falls back to `IOCTL_VOLUME_GET_VOLUME_DISK_EXTENTS` (up to 32 extents) so
/// Windows Dynamic Disk SSDs are not misclassified. Returns `None` if unknown.
pub(super) fn seek_penalty(file: &std::fs::File) -> Option<bool> {
    use std::os::windows::io::AsRawHandle;
    use windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE;
    use windows_sys::Win32::Storage::FileSystem::{
        CreateFileW, FILE_SHARE_READ, FILE_SHARE_WRITE, OPEN_EXISTING, VOLUME_NAME_GUID,
    };
    let mut path = final_path_wide(file, VOLUME_NAME_GUID)?;
    let end = path.iter().enumerate().filter(|&(_, &c)| c == u16::from(b'\\')).nth(3)?.0;
    path.truncate(end);
    path.push(0);
    // SAFETY: NUL-terminated volume path; access=0 opens only for metadata queries.
    let handle = unsafe {
        CreateFileW(
            path.as_ptr(),
            0,
            FILE_SHARE_READ | FILE_SHARE_WRITE,
            std::ptr::null(),
            OPEN_EXISTING,
            0,
            std::ptr::null_mut(),
        )
    };
    if handle == INVALID_HANDLE_VALUE || handle.is_null() {
        return None;
    }
    // SAFETY: freshly opened volume handle owned exclusively here; closed on drop.
    let volume = unsafe { std::fs::File::from_raw_handle(handle) };
    query_seek_penalty_handle(volume.as_raw_handle())
        .or_else(|| seek_penalty_via_disk_extents(volume.as_raw_handle()))
}

impl Drop for File {
    fn drop(&mut self) {
        // Record specific closing handles BEFORE Rust drops the OS handles so
        // worker IoRings only invalidate when one of their registered handles closes.
        if let Some(Some(ub)) = self.unbuffered_low.get() {
            ioring::on_file_closed_handle(ub.as_raw_handle().cast::<c_void>());
        }
        if let Some(ub) = &self.unbuffered {
            ioring::on_file_closed_handle(ub.as_raw_handle().cast::<c_void>());
        }
        if let Some(Some(ov)) = self.overlapped_low.get() {
            ioring::on_file_closed_handle(ov.as_raw_handle().cast::<c_void>());
        }
        if let Some(ov) = &self.overlapped {
            ioring::on_file_closed_handle(ov.as_raw_handle().cast::<c_void>());
        }
        ioring::on_file_closed_handle(self.file.as_raw_handle().cast::<c_void>());
        let dropped_readers = self.readers.get_mut().unwrap_or_else(|e| e.into_inner()).len()
            + self.readers_low.get_mut().unwrap_or_else(|e| e.into_inner()).len();
        if dropped_readers > 0 {
            let _ = IDLE_READER_HANDLES.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |c| {
                Some(c.saturating_sub(dropped_readers))
            });
        }
    }
}

static FILE_VTABLE: Methods<8> = Methods([
    missing::<0> as *const (),
    add_ref_instance::<File> as *const (),
    release::<File> as *const (),
    missing::<3> as *const (),
    missing::<4> as *const (),
    missing::<5> as *const (),
    missing::<6> as *const (),
    missing::<7> as *const (),
]);

// Status arrays.

struct StatusArray {
    entries: Box<[AtomicI32]>,
    // Scheduling hints only. Zero allocation or clock reads when disabled.
    first_poll: Box<[AtomicU64]>,
    notices: Box<[notice::Slot]>,
}

impl StatusArray {
    fn new(capacity: usize, track_polls: bool) -> Self {
        let count = if track_polls { capacity } else { 0 };
        Self {
            entries: (0..capacity).map(|_| AtomicI32::new(S_OK)).collect(),
            first_poll: (0..count).map(|_| AtomicU64::new(0)).collect(),
            notices: notice::slots(capacity),
        }
    }

    #[cfg(test)]
    fn test_pending(capacity: usize) -> Self {
        Self {
            entries: (0..capacity).map(|_| AtomicI32::new(E_PENDING)).collect(),
            first_poll: Box::default(),
            notices: Box::default(),
        }
    }

    fn begin(&self, index: usize) -> Option<u64> {
        let entry = self.entries.get(index)?;
        if let Some(first) = self.first_poll.get(index) {
            // Unique odd tokens distinguish unpolled generations. A poll
            // delayed across completion and reuse must lose its CAS.
            static NEXT: AtomicU64 = AtomicU64::new(1);
            first.store(NEXT.fetch_add(2, Ordering::Relaxed), Ordering::Release);
        }
        entry.store(E_PENDING, Ordering::Release);
        Some(self.notices.get(index).map_or(0, notice::Slot::begin))
    }

    fn result(&self, index: usize, now: impl FnOnce() -> u64) -> HRESULT {
        let Some(entry) = self.entries.get(index) else {
            return E_INVALIDARG;
        };
        let slot = self.notices.get(index);
        let generation = slot.map_or(0, notice::Slot::generation);
        let first = self.first_poll.get(index);
        let token = first.map_or(0, |first| first.load(Ordering::Acquire));
        let result = entry.load(Ordering::Acquire);
        if result == E_PENDING
            && token & 1 != 0
            && let Some(first) = first
        {
            let _ = first.compare_exchange(token, now() << 1, Ordering::Relaxed, Ordering::Relaxed);
        }
        if let Some(slot) = slot
            && let Some((pending, sample)) = slot.poll(generation, result, poll_clock_us)
        {
            notice::observed(pending, sample);
        }
        result
    }
}

fn poll_clock_us() -> u64 {
    static START: OnceLock<std::time::Instant> = OnceLock::new();
    // Zero is reserved for a slot that was never enqueued.
    1 + START.get_or_init(std::time::Instant::now).elapsed().as_micros() as u64
}

type Array = *mut Instance<StatusArray>;

/// The result of the requests before entry `index`: pending, the first
/// failure, or success.
extern "system" fn status_result(this: Array, index: u32) -> HRESULT {
    // SAFETY: an array we created and the title still holds.
    unsafe { &*this }.state.result(index as usize, poll_clock_us)
}

/// Dynamic resolution of `WaitOnAddress` / `WakeByAddressAll` from
/// `api-ms-win-core-synch-l1-2-0.dll` so tight-spinning title `IsComplete()`
/// loops yield cleanly and wake immediately when `Lane::flush()` publishes.
#[cfg(windows)]
mod wait_addr {
    use std::ffi::c_void;
    use std::sync::OnceLock;
    use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress, LoadLibraryA};

    type WaitOnAddressFn = unsafe extern "system" fn(*const c_void, *const c_void, usize, u32) -> i32;
    type WakeByAddressAllFn = unsafe extern "system" fn(*const c_void);

    struct Fns {
        wait: Option<WaitOnAddressFn>,
        wake_all: Option<WakeByAddressAllFn>,
    }
    // SAFETY: function pointers in a loaded system DLL are process-global and immutable.
    unsafe impl Sync for Fns {}
    unsafe impl Send for Fns {}

    fn fns() -> &'static Fns {
        static FNS: OnceLock<Fns> = OnceLock::new();
        FNS.get_or_init(|| unsafe {
            let dll = c"api-ms-win-core-synch-l1-2-0.dll".as_ptr().cast::<u8>();
            let mut h = GetModuleHandleA(dll);
            if h.is_null() {
                h = LoadLibraryA(dll);
            }
            if h.is_null() {
                return Fns { wait: None, wake_all: None };
            }
            let wait = GetProcAddress(h, c"WaitOnAddress".as_ptr().cast::<u8>())
                .map(|p| std::mem::transmute::<unsafe extern "system" fn() -> isize, WaitOnAddressFn>(p));
            let wake_all = GetProcAddress(h, c"WakeByAddressAll".as_ptr().cast::<u8>())
                .map(|p| std::mem::transmute::<unsafe extern "system" fn() -> isize, WakeByAddressAllFn>(p));
            Fns { wait, wake_all }
        })
    }

    #[inline]
    pub(super) fn wait(addr: *const c_void, undesired: *const c_void, size: usize, timeout_ms: u32) -> bool {
        if let Some(f) = fns().wait {
            // SAFETY: caller passes valid readable pointers of `size` bytes.
            unsafe { f(addr, undesired, size, timeout_ms) != 0 }
        } else {
            false
        }
    }

    #[inline]
    pub(super) fn wake_all(addr: *const c_void) {
        if let Some(f) = fns().wake_all {
            // SAFETY: valid address pointer.
            unsafe { f(addr) };
        }
    }
}

/// The title polls this (entry 0, a tight spin or `Sleep(1)` loop) and never
/// reads the result itself. Detects tight spin-polls on the same `(this, index)`
/// within 20,000 TSC cycles (~4 us) and backs off via `PAUSE` -> `SwitchToThread`
/// -> `WaitOnAddress(1 ms)` (woken immediately by `Lane::flush()`), eliminating
/// ~300M wasted spin iterations without adding latency to once-per-frame checks.
extern "system" fn is_complete(this: Array, index: u32) -> bool {
    // SAFETY: an array we created and the title still holds.
    let state = &unsafe { &*this }.state;
    let Some(entry) = state.entries.get(index as usize) else {
        return true;
    };
    if state.result(index as usize, poll_clock_us) != E_PENDING {
        return true;
    }
    #[cfg(all(windows, target_arch = "x86_64"))]
    {
        thread_local! {
            static POLL_STREAK: std::cell::Cell<(usize, u32, u64, u32)> = const { std::cell::Cell::new((0, 0, 0, 0)) };
        }
        // SAFETY: `rdtsc` is always available on x86-64.
        let now_tsc = unsafe { std::arch::x86_64::_rdtsc() };
        let key = this as usize;
        let streak = POLL_STREAK.with(|c| {
            let (prev_key, prev_idx, prev_tsc, prev_streak) = c.get();
            let next = if prev_key == key
                && prev_idx == index
                && now_tsc.wrapping_sub(prev_tsc) < 20_000
            {
                prev_streak.saturating_add(1)
            } else {
                1
            };
            c.set((key, index, now_tsc, next));
            next
        });
        if streak >= 24 {
            let pending = E_PENDING;
            let wait_t0 = larp_gpu::hitch::enabled().then(std::time::Instant::now);
            let waited = wait_addr::wait(
                (entry as *const AtomicI32).cast::<c_void>(),
                std::ptr::from_ref(&pending).cast::<c_void>(),
                std::mem::size_of::<i32>(),
                1,
            );
            if let Some(t0) = wait_t0 {
                let waited_us = t0.elapsed().as_micros().min(u64::MAX as u128) as u64;
                if waited_us > 0 {
                    larp_gpu::hitch::record_dstorage_wait(waited_us, index as u64);
                }
            }
            // Stall watchdog (`34-nvictory` `2430fb0`, GPL-3.0): warn once per
            // 5,000 WaitOnAddress cycles (~5 s) or 1,000,000 raw spins if a
            // DirectStorage status slot never completes.
            let warn_every = if waited { 5_000 } else { 1_000_000 };
            if streak % warn_every == 0 {
                tracing::warn!(
                    array = format_args!("{key:#x}"),
                    index,
                    polls = streak,
                    "DirectStorage status poll stall watchdog: request still pending"
                );
            }
            // Refresh timestamp after waking so a subsequent poll still recognizes tight polling.
            let after_tsc = unsafe { std::arch::x86_64::_rdtsc() };
            POLL_STREAK.with(|c| c.set((key, index, after_tsc, streak)));
            return entry.load(Ordering::Acquire) != E_PENDING;
        } else if streak >= 16 {
            // SAFETY: Win32 thread yield.
            unsafe { windows_sys::Win32::System::Threading::SwitchToThread() };
            return entry.load(Ordering::Acquire) != E_PENDING;
        } else if streak >= 4 {
            for _ in 0..16 {
                std::hint::spin_loop();
            }
            return entry.load(Ordering::Acquire) != E_PENDING;
        }
    }
    false
}

static STATUS_VTABLE: Methods<5> = Methods([
    missing::<0> as *const (),
    add_ref_instance::<StatusArray> as *const (),
    release::<StatusArray> as *const (),
    is_complete as *const (),   // 0x18
    status_result as *const (), // 0x20
]);

// Queues.

/// Per-COM-queue local staging buffer shared between `Queue` and `Lane`.
/// Lets `enqueue_request` / `enqueue_status` accumulate up to 4,095 commands
/// without touching `Scheduler::lanes`, dropping title lock traffic 4,095x!
/// Lock order invariant: ALWAYS `Scheduler::lanes` -> `LocalQueue` (never reverse).
struct LocalQueue {
    commands: Vec<Command>,
    closed: bool,
}

// SAFETY: `Command` holds title pointers / refcounted handles identical to `Lane`.
unsafe impl Send for LocalQueue {}

/// A queue object: its lane in the scheduler plus its lock-isolated local batch.
struct Queue {
    id: u64,
    capacity: usize,
    local: Arc<Mutex<LocalQueue>>,
    submitted_entries: Arc<AtomicUsize>,
}

impl Drop for Queue {
    fn drop(&mut self) {
        close_lane(self.id);
    }
}

type QueueRef = *const Instance<Queue>;

/// Every queue's requests, run by a pool of workers.
struct Scheduler {
    lanes: Mutex<Lanes>,
    /// Dedicated wake queues per worker class so single-command submits wake
    /// only `min(added, idle)` matching workers without thundering herds or
    /// letting a `fast_only` worker swallow a bulk read.
    work_fast: Condvar,
    work_bulk: Condvar,
    /// Started worker counts per lane class (published once before `scheduler()` returns).
    workers_fast: AtomicUsize,
    workers_bulk: AtomicUsize,
    /// A request finished (for full queues and `close`).
    finished: Condvar,
    /// Active waiters blocked on `finished` (avoids spurious `notify_all` syscalls).
    finished_waiters: AtomicUsize,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct SubmitWake {
    fast_added: usize,
    bulk_added: usize,
}

/// Wakes up to `min(added, idle)` sleeping workers for a submit, falling back
/// to `all()` only when staging starvation requires re-evaluating every worker
/// or when all workers are idle and `added >= workers`.
fn wake_worker_count(
    added: usize,
    idle: usize,
    workers: usize,
    starved: bool,
    mut one: impl FnMut(),
    all: impl FnOnce(),
) -> usize {
    if added == 0 || workers == 0 {
        0
    } else if starved || (idle >= workers && added >= workers) {
        all();
        workers
    } else {
        let n = added.min(idle);
        for _ in 0..n {
            one();
        }
        n
    }
}

/// Maximum single blocking read size eligible for temporary `THREAD_PRIORITY_ABOVE_NORMAL`
/// drive-wait elevation (`02-larpcity` `drive_wait.rs`); larger reads spend more time
/// copying out of the OS file cache.
const DRIVE_WAIT_MAX_BYTES: usize = 1 << 20;

/// RAII guard elevating a `THREAD_PRIORITY_NORMAL` worker to
/// `THREAD_PRIORITY_ABOVE_NORMAL` strictly across a blocking drive read so the
/// OS scheduler wakes it promptly when NVMe/OS I/O completes. Unconditionally
/// restores `THREAD_PRIORITY_NORMAL` on drop and never alters `shield::Guard`
/// (`HIGHEST`) or `BELOW_NORMAL` threads.
struct DriveWaitGuard {
    _not_send: std::marker::PhantomData<*const ()>,
}

impl DriveWaitGuard {
    #[inline]
    fn raise(bytes: usize) -> Option<Self> {
        if bytes > DRIVE_WAIT_MAX_BYTES || on_wine() {
            return None;
        }
        Self::raise_unchecked()
    }

    #[cfg_attr(not(test), inline)]
    fn raise_unchecked() -> Option<Self> {
        use windows_sys::Win32::System::Threading::{
            GetCurrentThread, GetThreadPriority, SetThreadPriority,
            THREAD_PRIORITY_ABOVE_NORMAL, THREAD_PRIORITY_NORMAL,
        };
        // SAFETY: pseudo-handle denotes only the calling thread's priority.
        let raised = unsafe {
            let this = GetCurrentThread();
            GetThreadPriority(this) == THREAD_PRIORITY_NORMAL
                && SetThreadPriority(this, THREAD_PRIORITY_ABOVE_NORMAL) != 0
        };
        if raised {
            Some(Self {
                _not_send: std::marker::PhantomData,
            })
        } else {
            None
        }
    }
}

impl Drop for DriveWaitGuard {
    fn drop(&mut self) {
        use windows_sys::Win32::System::Threading::{
            GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_NORMAL,
        };
        // SAFETY: `raise_unchecked` only constructs `Self` from `THREAD_PRIORITY_NORMAL`
        // and `_not_send` prevents cross-thread drop.
        unsafe {
            SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_NORMAL);
        }
    }
}

/// Adjacent same-file read coalescing bounds (`S-06`, `02-larpcity` `joined.rs`).
const COALESCE_MAX_OPS: usize = 16;
const COALESCE_MAX_BYTES: u64 = 256 << 10;
const COALESCE_MAX_GAP: u64 = 4 << 10;

static COALESCED_READ_RUNS: AtomicU64 = AtomicU64::new(0);
static COALESCED_READ_REQS: AtomicU64 = AtomicU64::new(0);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct CoalescePiece {
    batch_idx: usize,
    file: usize,
    options: u64,
    at: u64,
    end: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct CoalescedMember {
    batch_idx: usize,
    off: usize,
    len: usize,
}

#[derive(Debug, PartialEq, Eq)]
struct CoalescedRun {
    offset: u64,
    span: usize,
    members: Vec<CoalescedMember>,
}

enum CoalescedBacking {
    Retained(Vec<u8>),
    Aligned { buf: AlignedBuf, range: AlignedRange },
}

impl CoalescedBacking {
    #[inline]
    fn as_slice(&self, off: usize, len: usize) -> &[u8] {
        match self {
            Self::Retained(buf) => &buf[off..off + len],
            Self::Aligned { buf, range } => {
                let start = range.head_skip + off;
                &buf.as_slice(start + len)[start..start + len]
            }
        }
    }
}

struct CoalescedBuf {
    backing: CoalescedBacking,
    span: usize,
    offset: u64,
    batch_idx: usize,
}

fn coalesce_runs_from_pieces(pieces: &[CoalescePiece]) -> Vec<CoalescedRun> {
    if pieces.len() < 2 {
        return Vec::new();
    }
    let mut sorted: Vec<CoalescePiece> = pieces.to_vec();
    sorted.sort_unstable_by_key(|p| (p.file, p.options, p.at, p.end, p.batch_idx));
    let mut runs = Vec::new();
    let mut i = 0usize;
    while i < sorted.len() {
        let first = sorted[i];
        let mut run_end = first.end;
        let mut j = i + 1;
        while j < sorted.len() && j - i < COALESCE_MAX_OPS {
            let next = sorted[j];
            if next.file != first.file || next.options != first.options {
                break;
            }
            let gap_ok = if next.at >= run_end {
                next.at.checked_sub(run_end).is_some_and(|gap| gap <= COALESCE_MAX_GAP)
            } else {
                true
            };
            let new_end = run_end.max(next.end);
            let span = new_end.saturating_sub(first.at);
            if !gap_ok || span > COALESCE_MAX_BYTES {
                break;
            }
            run_end = new_end;
            j += 1;
        }
        if j - i >= 2 {
            let offset = first.at;
            let span = (run_end - offset) as usize;
            let members = sorted[i..j]
                .iter()
                .map(|p| CoalescedMember {
                    batch_idx: p.batch_idx,
                    off: (p.at - offset) as usize,
                    len: (p.end - p.at) as usize,
                })
                .collect();
            runs.push(CoalescedRun { offset, span, members });
        }
        i = j;
    }
    runs
}

fn coalesce_piece(batch_idx: usize, req: &Request, into: Option<&Destination>) -> Option<CoalescePiece> {
    let options = req.options;
    if options & !ZLIB != 0
        || req.source.is_null()
        || req.destination.is_null()
        || req.source_size == 0
        || u64::from(req.source_size) > COALESCE_MAX_BYTES
    {
        return None;
    }
    if (options & ZLIB == 0)
        && (req.source_size > req.destination_size
            || !matches!(into, Some(Destination::Title | Destination::Buffer(_))))
    {
        return None;
    }
    if (options & ZLIB != 0) && store_wanted(req, file_id(req)).is_some() {
        return None;
    }
    if check_file_range(req).is_err() {
        return None;
    }
    let end = req.offset.checked_add(u64::from(req.source_size))?;
    Some(CoalescePiece {
        batch_idx,
        file: req.source as usize,
        options,
        at: req.offset,
        end,
    })
}

/// Priority weights per class (low=-1, normal=0, high=1, real-time=2), as the
/// console's: 10x per level, counted against request sizes (`VODKA` 4-class).
const PRIORITY_CLASSES: usize = 4;
const COST: [u64; PRIORITY_CLASSES] = [1000, 100, 10, 1];
/// The console's default staging buffer.
#[cfg_attr(not(test), allow(dead_code))]
const STAGING: u64 = 32 << 20;
/// Maximum smaller requests that may bypass a blocked minimum-virtual-time
/// winner before `Lanes::start` pauses bypasses so in-flight staging drains.
const MAX_HOL_BYPASS: usize = 4;

#[derive(Clone, Copy)]
struct BlockedWinner {
    lane: u64,
    seq: u64,
    bypasses: usize,
}

type Waiting = (u64, QueuedRequest, Stamp, Option<Destination>);

/// `LARP_DSTORAGE_ORDER` (default `oldest`; set `fair` for byte-fair round robin):
/// within a priority class, serve the oldest submitted batch first and start its
/// costliest reads first so the title's in-order batch ring retires sooner
/// (ReVIctory `f49e421` / DILIH `d0150b1d7`).
fn order_oldest() -> bool {
    static OLDEST: OnceLock<bool> = OnceLock::new();
    *OLDEST.get_or_init(|| {
        let oldest = !matches!(
            std::env::var("LARP_DSTORAGE_ORDER")
                .ok()
                .as_deref()
                .map(|s| s.trim().to_ascii_lowercase())
                .as_deref(),
            Some("fair" | "0" | "off" | "false")
        );
        if oldest {
            tracing::info!("dstorage: oldest-batch-first + costliest-first ordering active (set LARP_DSTORAGE_ORDER=fair for legacy)");
        }
        oldest
    })
}

/// Estimated worker cost in nanoseconds for intra-batch ordering (`order_oldest`).
/// Starting multi-megabyte BC6/BC7 levels first lets smaller reads run beside them
/// instead of straggling at the tail of the batch.
fn cost(request: &Request) -> u64 {
    let options = request.options;
    let read = if options & MEMORY_SOURCE != 0 {
        0
    } else {
        2 * u64::from(request.source_size) + 50_000
    };
    let per_byte = match ((options & BCPACK) >> 1, options & ZLIB != 0) {
        (0, true) => 1_200,
        (0, false) => 0,
        (bc, zlib) => {
            let bc = match bc {
                1 | 4 => 4_100,
                3 | 5 => 4_500,
                _ => 7_400,
            };
            bc + if zlib { 800 } else { 0 }
        }
    };
    read + u64::from(request.destination_size) * per_byte / 1000
}

/// Order realtime (class 3) queues FIFO (or oldest-batch-first under
/// `LARP_DSTORAGE_ORDER=oldest`) while serving any other polled class-3 queue
/// (synchronous packfile reads) at once, up to `MAX_BARRIER_OVERRIDES` times
/// before the ordinary winner gets a turn (`01-vodka #3791`).
const MAX_BARRIER_OVERRIDES: u8 = 3;

fn storage_opt_in(value: Option<&str>) -> bool {
    value.is_some_and(|v| {
        ["1", "on", "true", "yes"]
            .iter()
            .any(|s| v.trim().eq_ignore_ascii_case(s))
    })
}

#[inline(always)]
const fn barrier_prio_enabled() -> bool {
    true
}

fn shield_from_env(get: impl Fn(&str) -> Option<String>) -> bool {
    get("LARP_DSTORAGE_PRIORITY").is_none()
        && !matches!(
            get("LARP_AUDIO_PRIORITY").as_deref().map(str::trim),
            Some("0" | "off")
        )
}

fn shield_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = shield_from_env(|key| std::env::var(key).ok());
        tracing::info!(on, "dstorage: primary reader priority shield");
        on
    })
}

fn zlib_reclaim_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        storage_opt_in(std::env::var("LARP_DSTORAGE_ZLIB_RECLAIM").ok().as_deref())
    })
}

fn set_worker_priority(priority: i32, _burst: bool) -> bool {
    // SAFETY: plain priority adjustment on the calling worker thread only.
    unsafe {
        use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority};
        SetThreadPriority(GetCurrentThread(), priority) != 0
    }
}

struct Lanes {
    lanes: HashMap<u64, Lane>,
    destinations: destinations::Destinations,
    next_id: u64,
    /// Submission order over all queues.
    next_seq: u64,
    /// Bytes of staging held by running requests, and the limit.
    staged: u64,
    staging: u64,
    /// A start waited for staging space since the last finish.
    starved: bool,
    /// Blocked minimum-virtual-time winner and its bypass count for HoL fairness.
    blocked: Option<BlockedWinner>,
    /// Weighted round robin: each class's virtual time (bytes × cost), and
    /// the time of the last start; within a class, the lane clock of the
    /// last start.
    clock: [u64; PRIORITY_CLASSES],
    now: u64,
    lane_now: [u64; PRIORITY_CLASSES],
    /// Whether within-class scheduling serves the oldest batch first.
    oldest: bool,
    /// Whether polled class-3 queues may preempt the ordinary class-3 winner.
    barrier_prio: bool,
    /// Consecutive polled-realtime overrides served since the last ordinary winner.
    barrier_overrides: u8,
    /// Sleeping workers blocked inside `work_fast` / `work_bulk` (guarded by `lanes`).
    idle_fast: usize,
    idle_bulk: usize,
}

/// A queue's requests in the scheduler.
struct Lane {
    class: usize,
    capacity: usize,
    /// Bytes started, for round robin among the lanes of a class.
    clock: u64,
    /// Per-queue local unsubmitted batch shared with the COM `Queue` object.
    local: Arc<Mutex<LocalQueue>>,
    /// Approximate submitted + running + status count for fast-path capacity check.
    submitted_entries: Arc<AtomicUsize>,
    /// Enqueued, not yet submitted.
    unsubmitted: Vec<Command>,
    /// Submitted, by sequence number: reads not started (with when they
    /// were submitted, and their destination: [`Command::Read`]), status
    /// entries not written, reads running, and failures not yet reported.
    reads: VecDeque<Waiting>,
    statuses: VecDeque<(u64, Status)>,
    /// Reads running, each with its destination range if it names an
    /// address ([`Request::address_destination`]).
    running: BTreeMap<u64, Option<(usize, usize)>>,
    failures: BTreeMap<u64, HRESULT>,
    closed: bool,
}

// SAFETY: requests point into title memory and our own objects, which stay
// valid until the title has seen them complete; status arrays count their
// references atomically.
unsafe impl Send for Lane {}

/// A read a worker runs.
struct Job {
    lane: u64,
    seq: u64,
    /// The lane's priority class (0 low, 1 normal, 2 high, 3 real-time).
    class: usize,
    request: QueuedRequest,
    /// Its destination ([`Command::Read`]), taken when it has run.
    into: Option<Destination>,
    staging: u64,
    queued: Stamp,
    /// Whether this request waited long enough to qualify for priority shielding.
    aged: bool,
}

// SAFETY: as for `Lane`.
unsafe impl Send for Job {}

/// Caps the default DirectStorage worker count to 4 on discrete `2048..=8704 MiB`
/// (`<= 8.5 GiB`) GPUs (`!is_uma`) to curb concurrent staging/VRAM spikes without
/// throttling UMA APUs or `> 8.5 GiB` cards (`26-mandy`, V4-B1).
pub fn cap_workers_for_discrete_vram(n: usize, vram_mib: u64, is_uma: bool) -> usize {
    larp_gpu::storage_threads_for_vram(n, vram_mib, is_uma)
}

/// Host RAM threshold (GiB, `ullTotalPhys >> 30`) at or above which DirectStorage
/// keeps its full CPU-scaled worker count even on `<= 8.5 GiB` discrete GPUs:
/// `14 GiB` covers nominal `>= 16 GiB` RAM hosts after BIOS/hardware reservation
/// (`15 GiB` on 16 GB PCs, `23 GiB` on 24 GB laptops like GTX 970M). DStorage
/// staging, scratch, and decode buffers live in host RAM, while GPU VRAM is
/// bounded independently by `pager` / `cardmem` / `texheap`.
const AMPLE_RAM_WORKERS_GIB: u64 = 14;

fn default_worker_count(base: usize, vram_mib: u64, is_uma: bool, ram_gib: Option<u64>) -> usize {
    if ram_gib.is_some_and(|gb| gb >= AMPLE_RAM_WORKERS_GIB) {
        base
    } else {
        cap_workers_for_discrete_vram(base, vram_mib, is_uma)
    }
}

/// Caps automatic DirectStorage read workers to `2` on hybrid Intel CPUs whose
/// P-cores hold `< 14` logical threads (`20-tequila c174109b`) so streaming
/// bursts do not saturate shared E-cores. Explicit `LARP_DSTORAGE_WORKERS` wins.
fn effective_default_worker_count(
    base: usize,
    vram_mib: u64,
    is_uma: bool,
    ram_gib: Option<u64>,
    shared_behind: bool,
) -> usize {
    let count = default_worker_count(base, vram_mib, is_uma, ram_gib);
    if shared_behind { count.min(2) } else { count }
}

/// Disables automatic `Full` `ReaderShield` elevation on hybrid Intel `< 14T`
/// P-core CPUs when `LARP_DSTORAGE_SHIELD` is unset (`20-tequila c174109b`).
fn effective_shield_burst(
    fast_workers: usize,
    worker_idx: usize,
    shared_behind: bool,
    shield_env_present: bool,
) -> bool {
    if shared_behind && !shield_env_present {
        true
    } else if fast_workers > 0 {
        worker_idx >= fast_workers
    } else {
        worker_idx >= 2
    }
}

fn split_lane_fast_workers(workers: usize) -> usize {
    if workers >= 6 {
        2
    } else if workers >= 3 {
        1
    } else {
        0
    }
}

fn detile_worker_count(cpus: usize) -> usize {
    (cpus / 5).clamp(2, 4)
}

/// Logical-CPU ceiling at or below which bulk DirectStorage workers stay at
/// `NORMAL` priority by default (very low-core `<= 6T` systems only). Above
/// `6T` (including 6C/12T CPUs), bulk workers run at `BELOW_NORMAL` during
/// normal play so decompression never preempts render/title threads, while
/// still boosting back to `NORMAL` on loading/backlog bursts (`drop_in_play`).
const SMALL_CPU_NORMAL_PRIORITY_MAX_THREADS: usize = 6;

fn small_cpu_keeps_normal_priority(usable_cpus: usize) -> bool {
    usable_cpus <= SMALL_CPU_NORMAL_PRIORITY_MAX_THREADS
}

/// The scheduler, with its workers started on first use; `None` if not
/// even one worker could start.
/// On `<= 6` logical-CPU machines (`small_cpu`), default bulk DirectStorage
/// workers to `NORMAL` priority; on `> 6` CPUs (including 12T) default to
/// `BELOW_NORMAL` during steady-state play (loading/backlog bursts still boost
/// to `NORMAL`). Explicit `LARP_DSTORAGE_PRIORITY=normal|0|keep` or
/// `below|below_normal|-1|low` always overrides the topology default.
fn worker_priority_keep_normal(value: Option<&str>, small_cpu: bool) -> bool {
    match value.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        Some("normal" | "0" | "keep") => true,
        Some("below" | "below_normal" | "-1" | "low") => false,
        _ => small_cpu,
    }
}

fn scheduler() -> Option<&'static Scheduler> {
    static SCHEDULER: OnceLock<Option<Scheduler>> = OnceLock::new();
    static STARTED: std::sync::Once = std::sync::Once::new();
    let scheduler = SCHEDULER
        .get_or_init(|| {
            Some(Scheduler {
                lanes: Mutex::new(Lanes {
                    lanes: HashMap::new(),
                    destinations: Default::default(),
                    next_id: 0,
                    next_seq: 0,
                    staged: 0,
                    staging: staging_override().unwrap_or_else(|| staging_floor(total_ram_gib())),
                    starved: false,
                    blocked: None,
                    clock: [0; PRIORITY_CLASSES],
                    now: 0,
                    lane_now: [0; PRIORITY_CLASSES],
                    oldest: order_oldest(),
                    barrier_prio: barrier_prio_enabled(),
                    barrier_overrides: 0,
                    idle_fast: 0,
                    idle_bulk: 0,
                }),
                work_fast: Condvar::new(),
                work_bulk: Condvar::new(),
                workers_fast: AtomicUsize::new(0),
                workers_bulk: AtomicUsize::new(0),
                finished: Condvar::new(),
                finished_waiters: AtomicUsize::new(0),
            })
        })
        .as_ref()?;
    STARTED.call_once(|| {
        let base_workers = larp_gpu::cpus::threads(larp_gpu::cpus::Pool::Storage).clamp(2, 8);
        let shared_behind = crate::modules::placement::intel_hybrid_shared_behind();
        let shield_raw = std::env::var("LARP_DSTORAGE_SHIELD").ok();
        let shield_env_present = shield_raw.is_some();
        let shield_off = shield_raw.as_deref().is_some_and(|v| {
            matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no")
        });
        let default_workers = effective_default_worker_count(
            base_workers,
            larp_gpu::probe_max_vram_bytes().unwrap_or(0) >> 20,
            larp_gpu::is_uma_if_ready(),
            total_ram_gib(),
            shared_behind,
        );
        let workers = std::env::var("LARP_DSTORAGE_WORKERS")
            .or_else(|_| std::env::var("DARNER_DSTORAGE_WORKERS"))
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .map(|n| n.clamp(1, 64))
            .unwrap_or(default_workers);
        // WP-5.8B / WP-6.0 split-lane DirectStorage:
        // Dedicate `fast_workers` (NORMAL priority, unpinned) strictly to small urgent
        // non-bulk reads (`!is_bulk_request`) so multi-MiB terrain/BCPack bursts never
        // head-of-line block map, animation, UI, or small entity reads, while the
        // remaining bulk workers run at `BELOW_NORMAL` priority (unless
        // `LARP_DSTORAGE_PRIORITY=normal`) so heavy background decompression never
        // starves the recording threads or submit.
        let fast_workers = split_lane_fast_workers(workers);
        let bulk_workers = workers.saturating_sub(fast_workers);
        let unpin_pending = if bulk_workers <= 3 {
            BACKLOG_UNPIN_PENDING_SMALL
        } else {
            BACKLOG_UNPIN_PENDING
        };
        let small_cpu = small_cpu_keeps_normal_priority(larp_gpu::cpus::usable());
        let keep_normal = worker_priority_keep_normal(
            std::env::var("LARP_DSTORAGE_PRIORITY").ok().as_deref(),
            small_cpu,
        );
        let is_hybrid = larp_gpu::cpus::is_hybrid();
        let ecores = larp_gpu::cpus::e_core_mask().count_ones() as usize;
        let pin_bulk_ecores = !shield_off && should_pin_bulk_ecores(is_hybrid, ecores);
        let mut started_fast = 0usize;
        let mut started_bulk = 0usize;
        for i in 0..workers {
            let fast_only = i < fast_workers;
            let shield_burst = effective_shield_burst(
                fast_workers,
                i,
                shared_behind,
                shield_env_present,
            );
            let shield_reader = if fast_only || fast_workers == 0 {
                i
            } else {
                usize::MAX
            };
            let name = if fast_only {
                format!("dstorage-fast-{i}")
            } else {
                format!("dstorage-bulk-{}", i - fast_workers)
            };
            if std::thread::Builder::new()
                .name(name)
                .spawn(move || {
                    work(
                        scheduler,
                        fast_only,
                        !fast_only && !keep_normal,
                        pin_bulk_ecores,
                        unpin_pending,
                        shield_burst,
                        shield_reader,
                    )
                })
                .is_ok()
            {
                if fast_only {
                    started_fast += 1;
                } else {
                    started_bulk += 1;
                }
            }
        }
        let started = started_fast + started_bulk;
        scheduler.workers_fast.store(started_fast, Ordering::Release);
        scheduler.workers_bulk.store(started_bulk, Ordering::Release);
        update_large_unbuf_cap(
            total_ram_gib(),
            larp_gpu::commit_pressure::last_headroom_bytes().map(|b| b >> 30),
            commit_scale_enabled(),
        );
        let usable_cpus = larp_gpu::cpus::usable();
        let bulk_prio_on = bulk_prio_enabled();
        let bulk_stays_normal = bulk_prio_on && bulk_stays_normal_for_tier(usable_cpus);
        tracing::info!(
            workers = started,
            fast_workers,
            bulk_workers = started.saturating_sub(fast_workers),
            bulk_below_normal = effective_bulk_below_normal(keep_normal, bulk_prio_on, usable_cpus),
            bulk_stays_normal,
            is_hybrid,
            shared_behind,
            ecores,
            pin_bulk_ecores,
            backlog_max_cpus = BULK_PRIO_BACKLOG_MAX_CPUS,
            "dstorage: split-lane workers started"
        );
        #[cfg(feature = "diagnostics")]
        larp_gpu::on_report(stats::report);
    });
    Some(scheduler)
}

impl Scheduler {
    fn lock(&self) -> MutexGuard<'_, Lanes> {
        larp_tracy::lock_mutex(&self.lanes, larp_tracy::location!("lock wait: dstorage::lanes"))
    }

    #[inline]
    fn notify_starved(&self) {
        self.work_fast.notify_all();
        self.work_bulk.notify_all();
    }

    fn wake_for(
        &self,
        wake: SubmitWake,
        idle_fast: usize,
        idle_bulk: usize,
        starved: bool,
        world_drawn: Option<std::time::Duration>,
    ) {
        if wake.fast_added == 0 && wake.bulk_added == 0 {
            return;
        }
        if starved {
            self.notify_starved();
            return;
        }
        let workers_fast = self.workers_fast.load(Ordering::Acquire);
        let workers_bulk = self.workers_bulk.load(Ordering::Acquire);
        let mut fast_need = wake.fast_added;
        let mut bulk_need = wake.bulk_added;
        if workers_fast == 0 {
            bulk_need = bulk_need.saturating_add(fast_need);
            fast_need = 0;
        } else if workers_bulk == 0 {
            fast_need = fast_need.saturating_add(bulk_need);
            bulk_need = 0;
        }
        let woken_fast = wake_worker_count(
            fast_need,
            idle_fast,
            workers_fast,
            false,
            || self.work_fast.notify_one(),
            || self.work_fast.notify_all(),
        );
        let fast_overflow = fast_need.saturating_sub(idle_fast);
        let _ = wake_worker_count(
            bulk_need.saturating_add(fast_overflow),
            idle_bulk,
            workers_bulk,
            false,
            || self.work_bulk.notify_one(),
            || self.work_bulk.notify_all(),
        );
        if fast_worker_can_steal_bulk(true, world_drawn) {
            let bulk_overflow = bulk_need.saturating_sub(idle_bulk);
            let fast_remaining = idle_fast.saturating_sub(woken_fast);
            if bulk_overflow > 0 && fast_remaining > 0 {
                let _ = wake_worker_count(
                    bulk_overflow,
                    fast_remaining,
                    workers_fast,
                    false,
                    || self.work_fast.notify_one(),
                    || self.work_fast.notify_all(),
                );
            }
        }
    }

    #[inline]
    fn notify_finished(&self) {
        if self.finished_waiters.load(Ordering::Acquire) > 0 {
            self.finished.notify_all();
        }
    }

    fn wait_finished<'a>(&self, guard: MutexGuard<'a, Lanes>) -> MutexGuard<'a, Lanes> {
        self.finished_waiters.fetch_add(1, Ordering::AcqRel);
        let guard = self.finished.wait(guard).unwrap_or_else(|e| e.into_inner());
        self.finished_waiters.fetch_sub(1, Ordering::Release);
        guard
    }
}

#[inline]
fn wake_status_addrs(wakes: &mut Vec<usize>) {
    #[cfg(windows)]
    for addr in wakes.drain(..) {
        wait_addr::wake_all(addr as *const c_void);
    }
    #[cfg(not(windows))]
    wakes.clear();
}

/// Async detile pool (`dstorage-detile-*`, Wave B.4 / Wall V2-17):
/// Offloads `larp_gpu::mips::landed()` (up to 12 ms CPU detile/copy-queueing)
/// off the NVMe IoRing I/O workers so workers immediately pump the next read
/// batch. `Lanes::finish()` is called ONLY AFTER `landed()` returns, preserving
/// 100% strict status ordering!
struct DetileTask {
    job: Job,
    into: Destination,
    result: Result<Served, HRESULT>,
}

/// Forwards the binary's `UnifiedWorkPool` + shared `TimerWheel` hooks into
/// `larp_gpu::gpu_decomp::global_pool` (so `larp-gpu` and `larp-hle` share one pool
/// without touching `lib.rs` or `Cargo.toml`).
pub fn install_global_pool_hooks(
    submit_frame: fn(Box<dyn FnOnce() + Send + 'static>),
    submit_bg: fn(Box<dyn FnOnce() + Send + 'static>),
    schedule_periodic: fn(
        &'static str,
        std::time::Duration,
        Box<dyn FnMut() -> bool + Send + 'static>,
    ),
) {
    larp_gpu::gpu_decomp::global_pool::install(larp_gpu::gpu_decomp::global_pool::Hooks {
        submit_frame,
        submit_bg,
        schedule_periodic,
    });
    larp_gpu::register_memman_zlib_release(request_zlib_cache_release);
}

pub fn global_pool_note_threads_avoided(count: u64) {
    larp_gpu::gpu_decomp::global_pool::note_threads_avoided(count);
}

pub fn global_pool_threads_avoided() -> u64 {
    larp_gpu::gpu_decomp::global_pool::threads_avoided()
}

/// Stage 0 counters for `LARP_UNIFIED_WORK_POOL=1` (`V7-E6a`).
static BCPACK_UNIFIED_JOBS: AtomicU64 = AtomicU64::new(0);
static BCPACK_PARALLEL_BATCHES: AtomicU64 = AtomicU64::new(0);
static BCPACK_NESTED_INLINE: AtomicU64 = AtomicU64::new(0);
static BCPACK_SATURATED_INLINE: AtomicU64 = AtomicU64::new(0);
static ACTIVE_UNIFIED_BCPACK_HELPERS: AtomicUsize = AtomicUsize::new(0);
static DETILE_SLICES: AtomicU64 = AtomicU64::new(0);

static INFLATE_BACKOFF_YIELDS: AtomicU64 = AtomicU64::new(0);
static INFLATE_BACKOFF_SKIPPED: AtomicU64 = AtomicU64::new(0);
static LAST_PENDING_READS: AtomicUsize = AtomicUsize::new(0);

pub fn global_pool_bcpack_unified_jobs() -> u64 {
    BCPACK_UNIFIED_JOBS.load(Ordering::Relaxed)
}

pub fn global_pool_bcpack_parallel_batches() -> u64 {
    BCPACK_PARALLEL_BATCHES.load(Ordering::Relaxed)
}

pub fn global_pool_detile_slices() -> u64 {
    DETILE_SLICES.load(Ordering::Relaxed)
}

pub fn global_pool_tex_slices() -> u64 {
    larp_gpu::texevents::unified_tex_slices()
}

pub fn global_pool_inflate_backoff_yields() -> u64 {
    INFLATE_BACKOFF_YIELDS.load(Ordering::Relaxed)
}

pub fn global_pool_inflate_backoff_skipped() -> u64 {
    INFLATE_BACKOFF_SKIPPED.load(Ordering::Relaxed)
}

/// Mirrors `apps/larp/src/thread_policy.rs::{unified_worker_cap, unified_tier_split}`
/// without cross-crate coupling.
fn unified_bg_workers(usable_logical: usize, fast_cores: usize) -> usize {
    let hard_cap = if fast_cores <= 8 { 24 } else { 36 };
    let cap = usable_logical.clamp(2, hard_cap);
    if cap < 8 {
        let frame = (cap / 2).clamp(1, 3);
        cap.saturating_sub(frame).max(1)
    } else {
        let frame = (cap / 4).clamp(4, 6);
        (cap * 3 / 8).clamp(4, 10).min(cap.saturating_sub(frame).max(1))
    }
}

fn unified_subsystem_drainer_cap(usable_logical: usize, fast_cores: usize) -> usize {
    (unified_bg_workers(usable_logical, fast_cores) / 2).max(1)
}

/// Bounded tasks per unified BG wakeup so `drain_detile_unified` yields back
/// to `UnifiedWorkPool` and never starves `larp-textures` or BCPack fan-out.
const MAX_DETILE_TASKS_PER_SLICE: usize = 2;

/// Evaluates `LARP_IORING_V3=0|1` override on top of `ioring::enabled()`
/// (`LARP_DSTORAGE_IORING`). `LARP_IORING_V3=0` forces Win32 `ReadFile` fallback;
/// `LARP_IORING_V3=1` forces probing Win11 `kernelbase.dll` IoRing v3 (still
/// fail-closed to `ReadFile` when OS/emulation lacks native v3).
fn parse_ioring_v3_override(v3_env: Option<&str>, base_enabled: bool) -> bool {
    match v3_env.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
        Some("1" | "on" | "true" | "yes") => true,
        Some("0" | "off" | "false" | "no") => false,
        _ => base_enabled,
    }
}

/// Fail-closed gate ensuring `use_ioring` is true only when BOTH requested by
/// config AND backed by native Win11 kernel IoRing v3 (no UM emulation).
/// Without this probe, Win10 hosts kept `use_ioring=true`, which routed
/// `>64 KiB` unbuffered reads, fallback reads, and `read_batch` ops through
/// `ioring`'s serialized synchronous `entry.file.seek_read()` fallback instead
/// of parallel `OVERLAPPED` / `NO_BUFFERING` Win32 `ReadFile`, and left
/// `large_zlib_direct_win32_hits=0`.
#[inline]
fn effective_ioring_v3(asked: bool, native_available: bool) -> bool {
    asked && native_available
}

fn native_ioring_v3_available() -> bool {
    static AVAIL: OnceLock<bool> = OnceLock::new();
    *AVAIL.get_or_init(|| {
        #[cfg(windows)]
        {
            const IORING_VERSION_3: u32 = 300;
            const IORING_FEATURE_UM_EMULATION: u32 = 0x0000_0001;
            const KERNELBASE: &[u16] = &[
                b'k' as u16, b'e' as u16, b'r' as u16, b'n' as u16, b'e' as u16, b'l' as u16,
                b'b' as u16, b'a' as u16, b's' as u16, b'e' as u16, b'.' as u16, b'd' as u16,
                b'l' as u16, b'l' as u16, 0,
            ];
            #[repr(C)]
            #[derive(Default)]
            struct ProbeIoRingCaps {
                max_version: u32,
                max_sq_size: u32,
                max_cq_size: u32,
                feature_flags: u32,
            }
            type QueryCapsFn = unsafe extern "system" fn(*mut ProbeIoRingCaps) -> i32;
            unsafe extern "system" {
                fn GetModuleHandleW(name: *const u16) -> *mut c_void;
                fn LoadLibraryW(name: *const u16) -> *mut c_void;
                fn GetProcAddress(module: *mut c_void, name: *const c_char) -> *const c_void;
            }
            // SAFETY: NUL-terminated UTF-16 system DLL name and documented IoRing exports.
            unsafe {
                let lib = {
                    let h = GetModuleHandleW(KERNELBASE.as_ptr());
                    if h.is_null() { LoadLibraryW(KERNELBASE.as_ptr()) } else { h }
                };
                if lib.is_null() {
                    return false;
                }
                let query_caps = GetProcAddress(lib, c"QueryIoRingCapabilities".as_ptr());
                let create = GetProcAddress(lib, c"CreateIoRing".as_ptr());
                let build_read = GetProcAddress(lib, c"BuildIoRingReadFile".as_ptr());
                let submit = GetProcAddress(lib, c"SubmitIoRing".as_ptr());
                let pop = GetProcAddress(lib, c"PopIoRingCompletion".as_ptr());
                let close = GetProcAddress(lib, c"CloseIoRing".as_ptr());
                if [query_caps, create, build_read, submit, pop, close]
                    .iter()
                    .any(|p| p.is_null())
                {
                    return false;
                }
                let query_caps: QueryCapsFn = std::mem::transmute(query_caps);
                let mut caps = ProbeIoRingCaps::default();
                let hr = query_caps(&mut caps);
                hr >= 0
                    && caps.max_version >= IORING_VERSION_3
                    && (caps.feature_flags & IORING_FEATURE_UM_EMULATION) == 0
            }
        }
        #[cfg(not(windows))]
        {
            false
        }
    })
}

fn ioring_v3_enabled() -> bool {
    if ioring::ntreadfile_hooked() {
        return false;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let asked = parse_ioring_v3_override(
            std::env::var("LARP_IORING_V3").ok().as_deref(),
            ioring::enabled(),
        );
        let native = if asked { native_ioring_v3_available() } else { false };
        let on = effective_ioring_v3(asked, native);
        if std::env::var_os("LARP_IORING_V3").is_some() || (asked && !native) {
            tracing::info!(
                on,
                asked,
                native_available = native,
                "dstorage: IoRing v3 gate resolved (fail-closed to Win32 OVERLAPPED/NO_BUFFERING when unavailable)"
            );
        }
        on
    })
}

struct DetilePool {
    queue: Mutex<VecDeque<DetileTask>>,
    wake: Condvar,
    unified: bool,
    max_drainers: usize,
    active_drainers: AtomicUsize,
}

fn run_detile_task(scheduler: &'static Scheduler, task: DetileTask, wakes: &mut Vec<usize>) {
    let DetileTask { mut job, into, result } = task;
    larp_gpu::mips::landed(into, result.is_ok());
    stats::finished(&job.request, *result.as_ref().unwrap_or(&Served::Failed));
    job.request.release_file();
    let starved = {
        let mut lanes = scheduler.lock();
        lanes.finish_into(&job, result.map(drop), wakes);
        std::mem::take(&mut lanes.starved)
    };
    wake_status_addrs(wakes);
    if starved {
        scheduler.notify_starved();
    }
    scheduler.notify_finished();
}

fn kick_detile_unified(scheduler: &'static Scheduler, pool: &'static DetilePool) {
    // Dekker counterpart to `drain_detile_slice` releasing `active_drainers` before checking queue.
    std::sync::atomic::fence(Ordering::SeqCst);
    loop {
        let cur = pool.active_drainers.load(Ordering::Acquire);
        if cur >= pool.max_drainers {
            return;
        }
        if pool
            .active_drainers
            .compare_exchange_weak(cur, cur + 1, Ordering::AcqRel, Ordering::Relaxed)
            .is_ok()
        {
            if !larp_gpu::gpu_decomp::global_pool::submit_bg(move || drain_detile_unified(scheduler, pool))
            {
                pool.active_drainers.fetch_sub(1, Ordering::Release);
            }
            return;
        }
    }
}

fn drain_detile_slice<T>(
    queue: &Mutex<VecDeque<T>>,
    active_drainers: &AtomicUsize,
    max_tasks: usize,
    mut run_task: impl FnMut(T),
    mut kick: impl FnMut(),
) -> usize {
    let mut ran = 0usize;
    while ran < max_tasks {
        let task = {
            let mut q = queue.lock().unwrap_or_else(|e| e.into_inner());
            q.pop_front()
        };
        let Some(task) = task else {
            break;
        };
        ran += 1;
        run_task(task);
    }
    if ran > 0 {
        DETILE_SLICES.fetch_add(1, Ordering::Relaxed);
    }
    active_drainers.fetch_sub(1, Ordering::AcqRel);
    std::sync::atomic::fence(Ordering::SeqCst);
    let more = !queue.lock().unwrap_or_else(|e| e.into_inner()).is_empty();
    if more {
        kick();
    }
    ran
}

fn drain_detile_unified(scheduler: &'static Scheduler, pool: &'static DetilePool) {
    let _bg_guard = BgPoolWorkerGuard::enter();
    let mut wakes: Vec<usize> = Vec::with_capacity(8);
    drain_detile_slice(
        &pool.queue,
        &pool.active_drainers,
        MAX_DETILE_TASKS_PER_SLICE,
        |task| run_detile_task(scheduler, task, &mut wakes),
        || kick_detile_unified(scheduler, pool),
    );
}

fn detile_pool(scheduler: &'static Scheduler) -> &'static DetilePool {
    static POOL: OnceLock<DetilePool> = OnceLock::new();
    let pool = POOL.get_or_init(|| {
        let cpus = larp_gpu::cpus::usable();
        let detile_workers = detile_worker_count(cpus);
        let unified = larp_gpu::gpu_decomp::global_pool::is_installed();
        let max_drainers = if unified {
            unified_subsystem_drainer_cap(cpus, larp_gpu::cpus::this_pc().fast_cores)
        } else {
            detile_workers
        };
        DetilePool {
            queue: Mutex::new(VecDeque::new()),
            wake: Condvar::new(),
            unified,
            max_drainers,
            active_drainers: AtomicUsize::new(0),
        }
    });
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        if pool.unified {
            let avoided = detile_worker_count(larp_gpu::cpus::usable());
            larp_gpu::gpu_decomp::global_pool::note_threads_avoided(avoided as u64);
            tracing::info!(
                avoided,
                max_drainers = pool.max_drainers,
                max_tasks_per_slice = MAX_DETILE_TASKS_PER_SLICE,
                "dstorage: detile routed onto UnifiedWorkPool background tier (0 dedicated dstorage-detile threads)"
            );
            return;
        }
        for i in 0..pool.max_drainers {
            let _ = std::thread::Builder::new()
                .name(format!("dstorage-detile-{i}"))
                .spawn(move || {
                    below_normal();
                    let mut wakes: Vec<usize> = Vec::with_capacity(8);
                    loop {
                        let task = {
                            let mut q = pool.queue.lock().unwrap_or_else(|e| e.into_inner());
                            while q.is_empty() {
                                q = pool.wake.wait(q).unwrap_or_else(|e| e.into_inner());
                            }
                            q.pop_front().unwrap()
                        };
                        run_detile_task(scheduler, task, &mut wakes);
                    }
                });
        }
        tracing::info!(workers = pool.max_drainers, "dstorage: async detile workers started");
    });
    pool
}

fn enqueue_detile_batch(
    scheduler: &'static Scheduler,
    tasks: &mut Vec<(Job, Destination, Result<Served, HRESULT>)>,
) -> u64 {
    let mut staging_freed = 0u64;
    let count = tasks.len();
    if count == 0 {
        return 0;
    }
    let pool = detile_pool(scheduler);
    let mut q = pool.queue.lock().unwrap_or_else(|e| e.into_inner());
    for (mut job, into, result) in tasks.drain(..) {
        staging_freed += std::mem::take(&mut job.staging);
        job.request.release_file();
        q.push_back(DetileTask { job, into, result });
    }
    drop(q);
    if pool.unified {
        for _ in 0..count.min(pool.max_drainers) {
            kick_detile_unified(scheduler, pool);
        }
    } else if count == 1 {
        pool.wake.notify_one();
    } else {
        pool.wake.notify_all();
    }
    staging_freed
}

/// Keeps BCPack requests' decoded bytes in `dir` (a folder of the cache)
/// across runs ([`store`]).
pub fn use_cache(dir: std::path::PathBuf) {
    store::open(dir);
}

/// Requests waiting for a worker and running, over every queue.
#[cfg(feature = "diagnostics")]
fn depth_now() -> (usize, usize) {
    let Some(scheduler) = scheduler() else {
        return (0, 0);
    };
    let lanes = scheduler.lock();
    lanes
        .lanes
        .values()
        .fold((0, 0), |(w, r), l| (w + l.reads.len(), r + l.running.len()))
}

/// Large or heavy BCPack/zlib reads routed off the dedicated urgent fast-lane
/// workers so small urgent streaming/map/animation/UI reads (`<= 256 KiB` plain
/// zlib, `<= 64 KiB` small BCPack mips, `< 512 KiB` plain) never suffer HoL
/// stalls and multi-MiB chunks never steal NORMAL-priority cores from title
/// recording threads.
#[inline]
fn is_bulk_request(r: &Request) -> bool {
    let size = r.destination_size.max(r.source_size);
    ((r.options & BCPACK) != 0 && size > EXPRESS_SMALL_MIP_BYTES)
        || ((r.options & ZLIB) != 0 && size > EXPRESS_MAX_BYTES)
        || size >= (512 << 10)
}

/// Whether bulk DirectStorage workers temporarily boost to `THREAD_PRIORITY_NORMAL`
/// while `>= BURST_BOOST_PENDING` reads back up during area loads.
/// V3-2.7 / NS3-4.4: baked to mode `1` (boot/load-screen only; `LARP_DSTORAGE_BOOST`
/// BurnIn(8.0) retired).
#[inline(always)]
const fn burst_boost_mode() -> u8 {
    1
}

#[inline(always)]
fn burst_boost_enabled_for(
    mode: u8,
    holding_input: bool,
    frame: u64,
    world_drawn: Option<std::time::Duration>,
    pending: usize,
) -> bool {
    match mode {
        0 => false,
        2 => true,
        _ => {
            holding_input
                || frame < 180
                || world_drawn.is_none()
                || (world_drawn.is_some_and(|d| d < WORLD_LOAD_SETTLE)
                    && pending >= BURST_BOOST_PENDING_LOAD)
        }
    }
}

/// Pending queue depth threshold at which bulk workers on `<= 12` logical-CPU
/// hosts temporarily boost back to `THREAD_PRIORITY_NORMAL` during gameplay.
const BULK_PRIO_BACKLOG_PENDING: usize = 32;
/// Logical-CPU floor for backlog-triggered bulk priority boosting: on `<= 8T`
/// laptops (e.g. 4C/8T i7-6700HQ), boosting all bulk workers to `NORMAL` during
/// gameplay (`15,110` boosts/run on `Laptop-970M`) preempts render/title/audio
/// threads on saturated physical cores while `6C/12T` (`9..=12T`) keeps the boost.
const BULK_PRIO_BACKLOG_MIN_CPUS: usize = 9;
/// Logical-CPU ceiling for backlog-triggered bulk priority boosting (`W23C-5(c)`,
/// ref `11-larp-rtx ca1c2b60`): covers `9..=16T` hosts (incl. 6C/12T and 8C/16T
/// CPUs like Ryzen 7 7700X) so deep streaming backlogs cannot starve behind busy
/// frame threads, while leaving `17T+` and light steady-state play at `BELOW_NORMAL`.
const BULK_PRIO_BACKLOG_MAX_CPUS: usize = 16;
/// Minimum E-core count required before pinning bulk DirectStorage workers onto
/// efficiency cores on hybrid Intel CPUs (`W23C-5(c)`, ref `11-larp-rtx ca1c2b60`).
/// With 4–7 E-cores, unbound list translators can occupy every E-core and starve
/// pinned readers; uniform/dual-CCD CPUs (`!is_hybrid`) keep existing placement.
const DEDICATED_ECORES: usize = 8;

#[inline]
fn should_pin_bulk_ecores(is_hybrid: bool, ecores: usize) -> bool {
    !is_hybrid || ecores >= DEDICATED_ECORES
}

/// `LARP_DSTORAGE_BULK_PRIO` (default ON; `=0|off|false|no` burn-in kill-switch):
/// temporarily lifts `dstorage-bulk-*` workers from `BELOW_NORMAL` to `NORMAL`
/// while inflating a large Realtime (`class=3`) `ZLIB` chunk (`>= 4 MiB` dst) or
/// while draining a deep backlog (`pending >= 32`) on `9..=16` logical-CPU hosts.
fn bulk_prio_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = default_on_flag(std::env::var("LARP_DSTORAGE_BULK_PRIO").ok().as_deref());
        let stays_normal = on && bulk_stays_normal_for_tier(larp_gpu::cpus::usable());
        tracing::info!(
            on,
            stays_normal,
            backlog_pending = BULK_PRIO_BACKLOG_PENDING,
            backlog_max_cpus = BULK_PRIO_BACKLOG_MAX_CPUS,
            "{}",
            if stays_normal {
                "dstorage: bulk workers pinned at NORMAL (no per-batch priority toggles; LARP_DSTORAGE_BULK_PRIO=0: legacy BELOW_NORMAL)"
            } else {
                "dstorage: dynamic bulk worker NORMAL boost for large class=3 zlib & 9..=16T backlogs (LARP_DSTORAGE_BULK_PRIO=0: legacy BELOW_NORMAL)"
            }
        );
        on
    })
}

#[inline]
fn is_large_zlib_dst(opts: u64, dst_len: usize) -> bool {
    (opts & (ZLIB | BCPACK) == ZLIB) && dst_len >= LARGE_ZLIB_DST_BYTES
}

#[inline]
fn batch_has_large_realtime_zlib(batch: &[Job]) -> bool {
    batch
        .iter()
        .any(|job| job.class == 3 && is_large_zlib_dst(job.request.options, job.request.destination_size as usize))
}

#[inline(always)]
fn bulk_want_below_normal(
    mode: u8,
    holding_input: bool,
    frame: u64,
    world_drawn: Option<std::time::Duration>,
    pending: usize,
) -> bool {
    !holding_input && !burst_boost_enabled_for(mode, holding_input, frame, world_drawn, pending)
}

/// Post-`Win32SyncReaderPool` / `READER_OPEN_LIMIT=512`, keeping bulk workers at
/// `THREAD_PRIORITY_NORMAL` avoids `BELOW_NORMAL` preemption stalls AND eliminates
/// `19k..20k+` per-batch `SetThreadPriority` toggles across all tested CPU tiers:
/// - `4C/8T` Win10 `Laptop-970M`: `-60.4%` dsw, `PM >=100ms -14.1%`
/// - `6C/12T` Win11 `pc-6700xt`: `bulk_prio_boosts 20,445 -> 0`, `p99 -5.42 ms`, `PM +0.23`, `DropPSO 96 -> 3`
/// - `8C/16T` Win11 `dev-pc` `4K`: `bulk_prio_boosts 19,381 -> 0`, `0.1% +8.5%`, `worst -14.3%`, `decode -30.1%`
/// `LARP_DSTORAGE_BULK_PRIO=0` and `LARP_DSTORAGE_BOOST=0` remain kill-switches.
#[inline]
const fn bulk_stays_normal_for_tier(_usable_cpus: usize) -> bool {
    true
}

#[inline]
const fn effective_bulk_below_normal(
    keep_normal: bool,
    bulk_prio_on: bool,
    usable_cpus: usize,
) -> bool {
    !keep_normal && !(bulk_prio_on && bulk_stays_normal_for_tier(usable_cpus))
}

#[inline(always)]
fn bulk_want_below_normal_for_batch(
    mode: u8,
    holding_input: bool,
    frame: u64,
    world_drawn: Option<std::time::Duration>,
    pending: usize,
    bulk_prio_on: bool,
    has_large_rt_zlib: bool,
    usable_cpus: usize,
) -> (bool, bool, bool) {
    if !bulk_want_below_normal(mode, holding_input, frame, world_drawn, pending) {
        return (false, false, false);
    }
    if !bulk_prio_on || mode == 0 {
        return (true, false, false);
    }
    if bulk_stays_normal_for_tier(usable_cpus) {
        return (false, false, false);
    }
    let backlog_boost = (BULK_PRIO_BACKLOG_MIN_CPUS..=BULK_PRIO_BACKLOG_MAX_CPUS)
        .contains(&usable_cpus)
        && pending >= BULK_PRIO_BACKLOG_PENDING;
    if has_large_rt_zlib || backlog_boost {
        (false, has_large_rt_zlib, backlog_boost)
    } else {
        (true, false, false)
    }
}

#[inline]
fn should_rescue_lone_aligned_slot(
    par_large: bool,
    planned_ops: usize,
    opts: u64,
    dst_len: usize,
) -> bool {
    par_large && planned_ops == 1 && is_large_zlib_dst(opts, dst_len)
}

#[inline]
fn should_rescue_single_store_record(
    par_large: bool,
    store_zlib_on: bool,
    store_check_on: bool,
    opts: u64,
    dst_len: usize,
    record_len: usize,
) -> bool {
    par_large
        && store_zlib_on
        && !store_check_on
        && is_large_zlib_dst(opts, dst_len)
        && record_len >= UNBUFFERED_MIN_BYTES
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum NonDirectReason {
    SmallSrc,
    CacheSkip,
    NoUnbuf,
    Other,
}

#[inline]
fn classify_large_zlib_non_direct(
    cache_skipped: bool,
    opts: u64,
    src_len: usize,
    has_unbuf_probed: bool,
) -> NonDirectReason {
    if cache_skipped {
        NonDirectReason::CacheSkip
    } else if opts & (MEMORY_SOURCE | PAGE_DESTINATION) != 0 {
        NonDirectReason::Other
    } else if src_len < LARGE_ZLIB_DIRECT_MIN_SRC {
        NonDirectReason::SmallSrc
    } else if !has_unbuf_probed {
        NonDirectReason::NoUnbuf
    } else {
        NonDirectReason::Other
    }
}

/// Splits large plain-ZLIB latency telemetry so `LARGE_ZLIB_DECODE_US_TOTAL` and
/// `LARGE_ZLIB_DIRECT_DECODE_MAX_US` measure true CPU ZLIB decode (`Served::Decoded`),
/// while disk/RAM hits (`Served::Stored`) track separately.
#[inline]
fn record_large_zlib_latency(
    result: &Result<Served, HRESULT>,
    decode_us: u64,
    read_us: u64,
    direct_aligned: bool,
) -> (u64, u64) {
    let elapsed_us = decode_us.saturating_add(read_us);
    LARGE_ZLIB_REQS.fetch_add(1, Ordering::Relaxed);
    LARGE_ZLIB_READ_US_TOTAL.fetch_add(read_us, Ordering::Relaxed);
    LARGE_ZLIB_MAX_US.fetch_max(elapsed_us, Ordering::Relaxed);
    if matches!(result, Ok(Served::Decoded)) {
        LARGE_ZLIB_DECODE_US_TOTAL.fetch_add(decode_us, Ordering::Relaxed);
        if direct_aligned && read_us > 0 {
            LARGE_ZLIB_DIRECT_DECODE_MAX_US.fetch_max(decode_us, Ordering::Relaxed);
        }
        (decode_us, 0)
    } else if matches!(result, Ok(Served::Stored)) {
        LARGE_ZLIB_STORED_REQS.fetch_add(1, Ordering::Relaxed);
        LARGE_ZLIB_STORED_US_TOTAL.fetch_add(decode_us, Ordering::Relaxed);
        LARGE_ZLIB_STORED_MAX_US.fetch_max(decode_us, Ordering::Relaxed);
        (0, decode_us)
    } else {
        (0, 0)
    }
}

#[inline]
fn fast_worker_can_steal_bulk(
    fast_only: bool,
    world_drawn: Option<std::time::Duration>,
) -> bool {
    fast_only && world_drawn.is_none()
}

#[inline]
fn par_large_direct_eligible(
    par_large: bool,
    batch_len: usize,
    opts: u64,
    req_len: usize,
    dst_len: usize,
    has_ptrs: bool,
) -> bool {
    par_large
        && batch_len == 1
        && (opts & (ZLIB | BCPACK) == ZLIB)
        && (opts & (PAGE_DESTINATION | MEMORY_SOURCE) == 0)
        && has_ptrs
        && req_len >= LARGE_ZLIB_DIRECT_MIN_SRC
        && dst_len >= LARGE_ZLIB_DST_BYTES
}

#[inline(always)]
fn burst_boost_enabled(pending: usize) -> bool {
    burst_boost_enabled_for(
        burst_boost_mode(),
        larp_gpu::pipeline::holding_input(),
        larp_gpu::frame::current(),
        larp_gpu::hdr::world_drawn_for(),
        pending,
    )
}

const BURST_BOOST_PENDING: usize = 4;
const BURST_BOOST_PENDING_LOAD: usize = 8;
const WORLD_LOAD_SETTLE: std::time::Duration = std::time::Duration::from_secs(5);
const BACKLOG_UNPIN_PENDING: usize = 32;
const BACKLOG_UNPIN_PENDING_SMALL: usize = 16;
const BACKLOG_REPIN_PENDING: usize = 4;
const WORK_BATCH_BULK: usize = 16;
const WORK_BATCH_FAST: usize = 8;
const WORK_BATCH_MAX_SRC_BYTES: u64 = 16 << 20;
const WORK_BATCH_MAX_BCPACK_DST_BYTES: u64 = 1 << 20;
/// Base size (`64 KiB`, `16 x 64 KiB = 1 MiB` per worker) and ceiling (`128 KiB`
/// for unaligned `64 KiB` reads or `64 KiB`-sector volumes) for the per-worker
/// small `ArchiveAligned` pool. Keeps `<64 KiB` `Win11 IoRing` unbuffered batch
/// reads out of `SHARED_POOL_MIN_CLASS` (`256 KiB`), eliminating the `77,993`
/// `shared_pool_evicts` / `32.88 GB` `VirtualAlloc` storm seen on `pc-6700xt`.
const SMALL_ALIGNED_BASE_BYTES: usize = 64 << 10;
const SMALL_ALIGNED_MAX_BYTES: usize = 128 << 10;

#[inline]
const fn small_aligned_bucket(len: usize, align: usize) -> usize {
    let min_sz = if len > align { len } else { align };
    let base = if min_sz > SMALL_ALIGNED_BASE_BYTES {
        min_sz
    } else {
        SMALL_ALIGNED_BASE_BYTES
    };
    let pow2 = base.next_power_of_two();
    if pow2 > SMALL_ALIGNED_MAX_BYTES {
        SMALL_ALIGNED_MAX_BYTES
    } else {
        pow2
    }
}

#[inline]
fn next_backlog_unpinned(currently_unpinned: bool, pending: usize, high_water: usize) -> bool {
    if pending >= high_water {
        true
    } else if pending <= BACKLOG_REPIN_PENDING {
        false
    } else {
        currently_unpinned
    }
}

/// Per-worker reusable scratch vectors for multi-op concurrent `ioring::read_batch`.
/// Trims excess retained capacity after sustained low usage (`4x` over peak need
/// for `3 x 2s` windows) and releases everything after `scratch::IDLE` (4 s) idle.
pub(super) struct BatchScratch {
    bufs: Vec<Vec<u8>>,
    aligned_bufs: Vec<AlignedBuf>,
    small_aligned_bufs: Vec<AlignedBuf>,
    in_use_bytes: usize,
    tracker: scratch::WindowTracker,
}

#[inline]
fn pool_accepts_returned_aligned(cap: usize, retain_cap: usize, allow_16m: bool) -> bool {
    cap > SMALL_ALIGNED_MAX_BYTES
        && (cap <= retain_cap || (cap == LARGE_UNBUFFERED_SCRATCH_CAP && allow_16m))
}

impl BatchScratch {
    pub(super) const fn new() -> Self {
        Self {
            bufs: Vec::new(),
            aligned_bufs: Vec::new(),
            small_aligned_bufs: Vec::new(),
            in_use_bytes: 0,
            tracker: scratch::WindowTracker::new(),
        }
    }

    fn take_best_fit(&mut self, len: usize) -> Vec<u8> {
        let idx = self
            .bufs
            .iter()
            .enumerate()
            .filter(|(_, b)| b.capacity() >= len)
            .min_by_key(|(_, b)| b.capacity())
            .or_else(|| self.bufs.iter().enumerate().max_by_key(|(_, b)| b.capacity()))
            .map(|(i, _)| i);
        match idx {
            Some(i) => self.bufs.swap_remove(i),
            None => Vec::new(),
        }
    }

    #[allow(dead_code)]
    pub(super) fn take(&mut self, len: usize) -> Vec<u8> {
        self.in_use_bytes = self.in_use_bytes.saturating_add(len);
        self.tracker.note(self.in_use_bytes);
        let mut v = self.take_best_fit(len);
        v.resize(len, 0);
        v
    }

    /// Takes a best-fit buffer with at least `len` initialized bytes without
    /// zeroing already-initialized warm pages on reuse. Callers slice `&mut v[..len]`
    /// and return via [`Self::give_retained`].
    fn take_retained(&mut self, len: usize) -> Vec<u8> {
        self.in_use_bytes = self.in_use_bytes.saturating_add(len);
        self.tracker.note(self.in_use_bytes);
        let mut v = self.take_best_fit(len);
        if v.len() < len {
            v.resize(len, 0);
        }
        v
    }

    #[allow(dead_code)]
    pub(super) fn give(&mut self, mut v: Vec<u8>) {
        self.in_use_bytes = self.in_use_bytes.saturating_sub(v.len());
        if self.bufs.len() < WORK_BATCH_BULK && v.capacity() <= (4 << 20) {
            v.clear();
            self.bufs.push(v);
        }
    }

    fn give_retained(&mut self, v: Vec<u8>, used_len: usize) {
        self.in_use_bytes = self.in_use_bytes.saturating_sub(used_len);
        let retain_cap = current_unbuf_retain_cap();
        let cap = v.capacity();
        if self.bufs.len() >= WORK_BATCH_BULK || cap > retain_cap {
            return;
        }
        if cap > UNBUFFERED_SCRATCH_CAP
            && self.bufs.iter().any(|b| b.capacity() > UNBUFFERED_SCRATCH_CAP)
        {
            return;
        }
        if self.total_capacity().saturating_add(cap) <= batch_scratch_total_cap(retain_cap) {
            self.bufs.push(v);
        }
    }

    fn take_aligned(&mut self, len: usize, align: usize) -> Option<AlignedBuf> {
        if len <= SMALL_ALIGNED_MAX_BYTES && align <= SMALL_ALIGNED_MAX_BYTES {
            let best_small = self
                .small_aligned_bufs
                .iter()
                .enumerate()
                .filter(|(_, b)| b.fits(len, align))
                .min_by_key(|(_, b)| b.cap())
                .map(|(i, _)| i);
            let buf = match best_small {
                Some(i) => self.small_aligned_bufs.swap_remove(i),
                None => {
                    let want = if len == 0 {
                        0
                    } else {
                        small_aligned_bucket(len, align)
                    };
                    AlignedBuf::new(want, align)?
                }
            };
            self.in_use_bytes = self.in_use_bytes.saturating_add(len);
            self.tracker.note(self.in_use_bytes);
            return Some(buf);
        }
        let best = self
            .aligned_bufs
            .iter()
            .enumerate()
            .filter(|(_, b)| b.fits(len, align))
            .min_by_key(|(_, b)| b.cap())
            .map(|(i, _)| i);
        let buf = match best {
            Some(i) => {
                if len > UNBUFFERED_SCRATCH_CAP {
                    LARGE_SCRATCH_HITS.fetch_add(1, Ordering::Relaxed);
                }
                self.aligned_bufs.swap_remove(i)
            }
            None => {
                let retain_cap = current_unbuf_retain_cap();
                let pool_cap = shared_aligned_pool().effective_max_cap(retain_cap);
                // Coarse power-of-2 bucketing across [256 KiB .. 4 MiB] and >4 MiB up to
                // `pool_cap` so sequential reads hit warm local or shared-pool slots.
                let want = bucket_aligned_len(len, pool_cap);
                if len <= pool_cap
                    && let Some(pooled) = shared_aligned_pool().take(want, align, pool_cap)
                {
                    if len > UNBUFFERED_SCRATCH_CAP {
                        LARGE_SCRATCH_HITS.fetch_add(1, Ordering::Relaxed);
                    }
                    pooled
                } else {
                    if len > UNBUFFERED_SCRATCH_CAP {
                        if len > pool_cap {
                            LARGE_SCRATCH_OVER_CAP_ALLOCS.fetch_add(1, Ordering::Relaxed);
                        } else {
                            LARGE_SCRATCH_ALLOCS.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                    AlignedBuf::new(want, align)?
                }
            }
        };
        self.in_use_bytes = self.in_use_bytes.saturating_add(len);
        self.tracker.note(self.in_use_bytes);
        Some(buf)
    }

    fn give_aligned(&mut self, buf: AlignedBuf, used_len: usize) {
        self.in_use_bytes = self.in_use_bytes.saturating_sub(used_len);
        let retain_cap = current_unbuf_retain_cap();
        let cap = buf.cap();
        if cap == 0 {
            return;
        }
        if cap <= SMALL_ALIGNED_MAX_BYTES {
            // Keep `<= 128 KiB` unbuffered batch buffers strictly local so they
            // never evict hot `8/16 MiB` slots or churn `shared_aligned_pool`.
            if self.small_aligned_bufs.len() < WORK_BATCH_BULK {
                self.small_aligned_bufs.push(buf);
            }
            return;
        }
        if cap > retain_cap {
            if cap == LARGE_UNBUFFERED_SCRATCH_CAP && shared_aligned_pool().allows_16m_slot() {
                shared_aligned_pool().give(buf);
            }
            return;
        }
        let is_large = cap > SHARED_POOL_STORE_4M_CLASS;
        // Keep-largest single >=8 MiB slot: hand incoming <= existing to the shared pool,
        // otherwise displace the smaller slot into the shared pool after preserving `buf`.
        let replace_idx = if is_large {
            match self
                .aligned_bufs
                .iter()
                .enumerate()
                .find(|(_, b)| b.cap() > SHARED_POOL_STORE_4M_CLASS)
            {
                Some((_, existing)) if existing.cap() >= cap => {
                    shared_aligned_pool().give(buf);
                    return;
                }
                Some((i, _)) => Some(i),
                None => None,
            }
        } else {
            None
        };
        let total_cap = batch_scratch_total_cap(retain_cap);
        if !is_large {
            if self.aligned_bufs.len() >= WORK_BATCH_BULK
                || self.total_capacity().saturating_add(cap) > total_cap
            {
                shared_aligned_pool().give(buf);
            } else {
                self.aligned_bufs.push(buf);
            }
            return;
        }
        if cap > total_cap {
            shared_aligned_pool().give(buf);
            return;
        }
        let displaced = replace_idx.map(|i| self.aligned_bufs.swap_remove(i));
        let mut projected_total = self.total_capacity().saturating_add(cap);
        // Evict plain `Vec<u8>` buffers first (smallest first) to keep aligned buffers warm.
        while projected_total > total_cap && !self.bufs.is_empty() {
            let victim = self
                .bufs
                .iter()
                .enumerate()
                .min_by_key(|&(i, b)| (b.capacity(), i))
                .map(|(i, _)| i)
                .unwrap();
            let removed = self.bufs.swap_remove(victim);
            projected_total = projected_total.saturating_sub(removed.capacity());
        }
        // Evict excess small (<= 4 MiB + 128 KiB) aligned slots (largest first) into the shared pool
        // instead of dropping the hot >= 8 MiB slot when `aligned_total + cap > total_cap`.
        while projected_total > total_cap || self.aligned_bufs.len() >= WORK_BATCH_BULK {
            let Some((victim, _)) = self
                .aligned_bufs
                .iter()
                .enumerate()
                .filter(|(_, b)| b.cap() <= SHARED_POOL_STORE_4M_CLASS)
                .max_by_key(|&(i, b)| (b.cap(), i))
            else {
                break;
            };
            let removed = self.aligned_bufs.swap_remove(victim);
            projected_total = projected_total.saturating_sub(removed.cap());
            shared_aligned_pool().give(removed);
        }
        if self.total_capacity().saturating_add(cap) <= total_cap
            && self.aligned_bufs.len() < WORK_BATCH_BULK
        {
            self.aligned_bufs.push(buf);
            if let Some(old) = displaced {
                shared_aligned_pool().give(old);
            }
        } else {
            if let Some(old) = displaced {
                self.aligned_bufs.push(old);
            }
            shared_aligned_pool().give(buf);
        }
    }

    pub(super) fn holding(&self) -> bool {
        !self.bufs.is_empty()
            || !self.aligned_bufs.is_empty()
            || !self.small_aligned_bufs.is_empty()
    }

    pub(super) fn total_capacity(&self) -> usize {
        let plain: usize = self.bufs.iter().map(Vec::capacity).sum();
        let aligned: usize = self.aligned_bufs.iter().map(AlignedBuf::cap).sum();
        let small: usize = self.small_aligned_bufs.iter().map(AlignedBuf::cap).sum();
        plain.saturating_add(aligned).saturating_add(small)
    }

    pub(super) fn after_batch(&mut self) {
        self.in_use_bytes = 0;
        let freed = self.trim_at(std::time::Instant::now());
        scratch::record_released(freed);
    }

    pub(super) fn trim_at(&mut self, now: std::time::Instant) -> usize {
        self.in_use_bytes = 0;
        let total = self.total_capacity();
        if total == 0 {
            return 0;
        }
        let Some(peak) = self.tracker.poll(now, total) else {
            return 0;
        };
        let budget = if peak == 0 {
            0
        } else {
            peak.saturating_mul(scratch::RATIO).max(scratch::FLOOR)
        };
        let mut kept = 0usize;
        let mut freed = 0usize;
        // Retain hot aligned unbuffered scratch before plain `Vec<u8>` buffers;
        // hand evicted reusable aligned buffers back to `shared_aligned_pool()`.
        if !self.aligned_bufs.is_empty() {
            let retain_cap = current_unbuf_retain_cap();
            let pool = shared_aligned_pool();
            let allow_16m = pool.allows_16m_slot();
            let mut idx = 0;
            while idx < self.aligned_bufs.len() {
                let cap = self.aligned_bufs[idx].cap();
                if cap <= budget && kept.saturating_add(cap) <= budget {
                    kept += cap;
                    idx += 1;
                } else {
                    let buf = self.aligned_bufs.remove(idx);
                    freed += cap;
                    if pool_accepts_returned_aligned(cap, retain_cap, allow_16m) {
                        pool.give(buf);
                    }
                }
            }
        }
        self.small_aligned_bufs.retain(|b| {
            let cap = b.cap();
            if cap <= budget && kept.saturating_add(cap) <= budget {
                kept += cap;
                true
            } else {
                freed += cap;
                false
            }
        });
        self.bufs.retain(|v| {
            let cap = v.capacity();
            if cap <= budget && kept.saturating_add(cap) <= budget {
                kept += cap;
                true
            } else {
                freed += cap;
                false
            }
        });
        freed
    }

    pub(super) fn release_idle(&mut self) -> usize {
        self.in_use_bytes = 0;
        let freed_plain: usize = self.bufs.drain(..).map(|v| v.capacity()).sum();
        let mut freed_aligned = 0usize;
        if !self.aligned_bufs.is_empty() {
            let retain_cap = current_unbuf_retain_cap();
            let pool = shared_aligned_pool();
            let allow_16m = pool.allows_16m_slot();
            for buf in self.aligned_bufs.drain(..) {
                let cap = buf.cap();
                freed_aligned = freed_aligned.saturating_add(cap);
                if pool_accepts_returned_aligned(cap, retain_cap, allow_16m) {
                    pool.give(buf);
                }
            }
        }
        let freed_small: usize = self.small_aligned_bufs.drain(..).map(|b| b.cap()).sum();
        let freed = freed_plain
            .saturating_add(freed_aligned)
            .saturating_add(freed_small);
        self.tracker.reset();
        scratch::record_released_idle(freed);
        freed
    }
}

#[inline]
fn record_zlib_cache_hit_io_skip(non_ioring: bool) {
    ZLIB_CACHE_IO_SKIPPED.fetch_add(1, Ordering::Relaxed);
    if non_ioring {
        ZLIB_CACHE_NON_IORING_IO_SKIPPED.fetch_add(1, Ordering::Relaxed);
    }
}

/// Returns `true` (and increments `ZLIB_CACHE_IO_SKIPPED`) when a file-backed
/// plain-`ZLIB` request is already resident in `cache`, so archive/disk-store I/O
/// can be skipped cleanly before issuing NVMe reads.
#[inline]
fn should_skip_zlib_cache_io(
    cache: &ZlibRamCache,
    request: &Request,
    fid: Option<&store::FileId>,
) -> bool {
    let options = request.options;
    if (options & (ZLIB | BCPACK) != ZLIB)
        || (options & (PAGE_DESTINATION | MEMORY_SOURCE) != 0)
        || !cache.accepts(request.destination_size as usize)
    {
        return false;
    }
    let Some(fid) = fid else {
        return false;
    };
    if cache.contains(&ZlibKey::File(store::Key::of(fid, request))) {
        ZLIB_CACHE_IO_SKIPPED.fetch_add(1, Ordering::Relaxed);
        return true;
    }
    false
}

/// Checks whether a job inside a worker batch should be pre-read concurrently
/// via `ioring::read_batch` (skipping memory sources, disk-store hits, and
/// zlib-RAM-cache hits so we never waste disk I/O on cached data).
fn batch_needs_archive_read(request: &Request, into: Option<&Destination>) -> bool {
    let options = request.options;
    if options & (PAGE_DESTINATION | MEMORY_SOURCE) != 0
        || options & !(ZLIB | BCPACK | MEMORY_SOURCE) != 0
        || request.source.is_null()
        || request.destination.is_null()
        || request.source_size == 0
    {
        return false;
    }
    if options & (ZLIB | BCPACK) == 0 {
        if request.source_size > request.destination_size {
            return false;
        }
        if !matches!(into, Some(Destination::Title | Destination::Buffer(_))) {
            return false;
        }
        return check_file_range(request).is_ok();
    }
    let bc = ((options & BCPACK) >> 1) as u8;
    if bc != 0 || ((options & ZLIB != 0) && store_zlib_enabled()) {
        if let Some(wanted) = store_wanted(request, file_id(request)) {
            if wanted.may_be_cached() {
                return false;
            }
        }
    }
    if should_skip_zlib_cache_io(zlib_ram_cache(), request, file_id(request)) {
        return false;
    }
    check_file_range(request).is_ok()
}

/// Per-batch read slot prepared concurrently in Phase 1+2 and consumed in Phase 3.
enum BatchSlot {
    Archive {
        buf: Vec<u8>,
        len: usize,
        op: usize,
    },
    ArchiveAligned {
        buf: AlignedBuf,
        range: AlignedRange,
        req_len: usize,
        op: usize,
    },
    PlainDirect(usize),
    StoreDirect {
        loc: store::Loc,
        head: Vec<u8>,
        head_len: usize,
        head_op: usize,
        body_op: usize,
    },
    StoreRecord {
        loc: store::Loc,
        buf: Vec<u8>,
        len: usize,
        op: usize,
    },
    /// SSD `FILE_FLAG_NO_BUFFERING` sector-aligned `data.bin` batch read (`>= 64 KiB`)
    /// bypassing the OS file cache directly into a 4 KiB-aligned `AlignedBuf` (`IORING_REF_RAW`).
    StoreRecordAligned {
        loc: store::Loc,
        buf: AlignedBuf,
        range: AlignedRange,
        len: usize,
        op: usize,
    },
    /// Slice of a coalesced adjacent same-file read owned by `coalesced_bufs` for Phase 3.
    Coalesced {
        run_idx: usize,
        off: usize,
        len: usize,
        op: usize,
    },
}

enum SlotGiveBack {
    None,
    Retained(Vec<u8>, usize),
    Aligned(AlignedBuf, usize),
}

#[inline]
fn is_parallel_bcpack_job(job: &Job, slot: Option<&BatchSlot>) -> bool {
    let bc = ((job.request.options & BCPACK) >> 1) as u8;
    matches!(bc, 6 | 7)
        && !job.request.source.is_null()
        && !job.request.destination.is_null()
        && matches!(
            slot,
            Some(BatchSlot::Archive { .. } | BatchSlot::ArchiveAligned { .. }) | None
        )
}

/// Work-sharing fan-out barrier used under `LARP_UNIFIED_WORK_POOL=1` to decode
/// multiple BC6H/BC7 BCPack jobs concurrently on `global_pool::submit_bg` without
/// spawning dedicated `larp bcpack` OS threads. Calling thread always helps drain
/// remaining items so refusal or saturation of `submit_bg` can never deadlock.
///
/// `V7-E6a`: guards against nested BG-pool self-starvation on 8C/16T hosts by
/// executing inline whenever already inside a BG/BCPack worker or when the
/// shared helper slot budget (`active_helpers < max_helpers`) is saturated.
fn try_reserve_helper_slot(active: &AtomicUsize, cap: usize) -> bool {
    active
        .fetch_update(Ordering::AcqRel, Ordering::Relaxed, |cur| {
            (cur < cap).then_some(cur + 1)
        })
        .is_ok()
}

struct HelperSlotGuard(&'static AtomicUsize);

impl Drop for HelperSlotGuard {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

fn run_parallel_bcpack_batch<T, R, S, F>(
    items: Vec<T>,
    max_helpers: usize,
    submit_bg: S,
    work: F,
) -> Vec<Option<R>>
where
    T: Send + 'static,
    R: Send + 'static,
    S: FnMut(Box<dyn FnOnce() + Send + 'static>) -> bool,
    F: Fn(T) -> R + Send + Sync + 'static,
{
    run_parallel_bcpack_batch_with_budget(
        items,
        max_helpers,
        &ACTIVE_UNIFIED_BCPACK_HELPERS,
        submit_bg,
        work,
    )
}

fn run_parallel_bcpack_batch_with_budget<T, R, S, F>(
    items: Vec<T>,
    max_helpers: usize,
    active_helpers: &'static AtomicUsize,
    mut submit_bg: S,
    work: F,
) -> Vec<Option<R>>
where
    T: Send + 'static,
    R: Send + 'static,
    S: FnMut(Box<dyn FnOnce() + Send + 'static>) -> bool,
    F: Fn(T) -> R + Send + Sync + 'static,
{
    let n = items.len();
    if n <= 1 || max_helpers == 0 {
        return items.into_iter().map(|item| Some(work(item))).collect();
    }
    if IN_BCPACK_POOL_JOB.with(|c| c.get()) || IN_BG_POOL_WORKER.with(|c| c.get() > 0) {
        BCPACK_NESTED_INLINE.fetch_add(1, Ordering::Relaxed);
        PAR_BCPACK_FALLBACKS.fetch_add(1, Ordering::Relaxed);
        return items
            .into_iter()
            .map(|item| std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| work(item))).ok())
            .collect();
    }

    struct Shared<T, R, F> {
        items: Vec<Mutex<Option<T>>>,
        results: Vec<Mutex<Option<R>>>,
        next: AtomicUsize,
        done: AtomicUsize,
        wait_lock: Mutex<()>,
        finished: Condvar,
        work: F,
    }

    fn drain_shared<T, R, F: Fn(T) -> R>(shared: &Shared<T, R, F>, from_helper: bool) {
        let total = shared.items.len();
        loop {
            let idx = shared.next.fetch_add(1, Ordering::Relaxed);
            if idx >= total {
                return;
            }
            if let Some(item) = shared.items[idx].lock().unwrap_or_else(|e| e.into_inner()).take() {
                if let Ok(val) =
                    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| (shared.work)(item)))
                {
                    *shared.results[idx].lock().unwrap_or_else(|e| e.into_inner()) = Some(val);
                    if from_helper {
                        BCPACK_UNIFIED_JOBS.fetch_add(1, Ordering::Relaxed);
                    }
                }
            }
            if shared.done.fetch_add(1, Ordering::AcqRel) + 1 == total {
                let _g = shared.wait_lock.lock().unwrap_or_else(|e| e.into_inner());
                shared.finished.notify_all();
                return;
            }
        }
    }

    let shared = Arc::new(Shared {
        items: items.into_iter().map(|item| Mutex::new(Some(item))).collect(),
        results: (0..n).map(|_| Mutex::new(None)).collect(),
        next: AtomicUsize::new(0),
        done: AtomicUsize::new(0),
        wait_lock: Mutex::new(()),
        finished: Condvar::new(),
        work,
    });
    BCPACK_PARALLEL_BATCHES.fetch_add(1, Ordering::Relaxed);
    let helpers = (n - 1).min(max_helpers);
    for _ in 0..helpers {
        if !try_reserve_helper_slot(active_helpers, max_helpers) {
            BCPACK_SATURATED_INLINE.fetch_add(1, Ordering::Relaxed);
            PAR_BCPACK_FALLBACKS.fetch_add(1, Ordering::Relaxed);
            break;
        }
        let slot = HelperSlotGuard(active_helpers);
        let s = Arc::clone(&shared);
        if !submit_bg(Box::new(move || {
            let _slot = slot;
            let _pool_guard = InBcpackPoolGuard::enter();
            let _bg_guard = BgPoolWorkerGuard::enter();
            drain_shared(&s, true);
        })) {
            PAR_BCPACK_FALLBACKS.fetch_add(1, Ordering::Relaxed);
            break;
        }
    }
    {
        let _self_guard = InBcpackPoolGuard::enter();
        drain_shared(&shared, false);
    }
    if shared.done.load(Ordering::Acquire) < n {
        let mut g = shared.wait_lock.lock().unwrap_or_else(|e| e.into_inner());
        while shared.done.load(Ordering::Acquire) < n {
            g = shared.finished.wait(g).unwrap_or_else(|e| e.into_inner());
        }
    }
    shared
        .results
        .iter()
        .map(|slot| slot.lock().unwrap_or_else(|e| e.into_inner()).take())
        .collect()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BcpackBatchMode {
    Unified,
    BcpackPool,
    Serial,
}

fn bcpack_batch_mode(
    par_large: bool,
    unified_installed: bool,
    has_bcpack_pool: bool,
    batch_len: usize,
    eligible: usize,
) -> BcpackBatchMode {
    if batch_len < 2 || eligible < 2 {
        return BcpackBatchMode::Serial;
    }
    if unified_installed {
        BcpackBatchMode::Unified
    } else if par_large && has_bcpack_pool {
        BcpackBatchMode::BcpackPool
    } else {
        BcpackBatchMode::Serial
    }
}

thread_local! {
    /// Marks threads currently executing a whole BCPack request inside `bcpack::Pool::run`
    /// or a unified BG helper so nested calls execute inline and never deadlock on the pool.
    static IN_BCPACK_POOL_JOB: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Nesting depth of unified BG pool worker callbacks on the current thread (`V7-E6a`).
    static IN_BG_POOL_WORKER: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

struct BgPoolWorkerGuard(usize);

impl BgPoolWorkerGuard {
    fn enter() -> Self {
        let prev = IN_BG_POOL_WORKER.with(|c| {
            let old = c.get();
            c.set(old + 1);
            old
        });
        Self(prev)
    }
}

impl Drop for BgPoolWorkerGuard {
    fn drop(&mut self) {
        IN_BG_POOL_WORKER.with(|c| c.set(self.0));
    }
}

struct InBcpackPoolGuard(bool);

impl InBcpackPoolGuard {
    fn enter() -> Self {
        Self(IN_BCPACK_POOL_JOB.with(|c| c.replace(true)))
    }
}

impl Drop for InBcpackPoolGuard {
    fn drop(&mut self) {
        IN_BCPACK_POOL_JOB.with(|c| c.set(self.0));
    }
}

/// Fans out `>= 2` BC6H/BC7 BCPack jobs across the existing `bcpack::Pool` threads
/// (`larp bcpack 0..N`) when `LARP_UNIFIED_WORK_POOL=0` (default) so rANS lanes,
/// block-resolve, and packing all run concurrently with zero extra OS threads.
/// Wraps every job in `catch_unwind` so `Pool::run` can never panic/abort.
fn run_parallel_bcpack_batch_with_pool<T, R, F>(
    pool: &bcpack::Pool,
    items: Vec<T>,
    work: F,
) -> Vec<Option<R>>
where
    T: Send + 'static,
    R: Send + 'static,
    F: Fn(T) -> R + Send + Sync + 'static,
{
    let n = items.len();
    if n <= 1 || pool.threads() == 0 {
        return items.into_iter().map(|item| Some(work(item))).collect();
    }
    let slots: Arc<Vec<Mutex<Option<T>>>> =
        Arc::new(items.into_iter().map(|item| Mutex::new(Some(item))).collect());
    let results: Arc<Vec<Mutex<Option<R>>>> =
        Arc::new((0..n).map(|_| Mutex::new(None)).collect());
    let work = Arc::new(work);
    let slots_run = Arc::clone(&slots);
    let results_run = Arc::clone(&results);
    let work_run = Arc::clone(&work);
    PAR_BCPACK_POOL_BATCHES.fetch_add(1, Ordering::Relaxed);
    pool.run(n, move |idx| {
        let Some(item) = slots_run[idx].lock().unwrap_or_else(|e| e.into_inner()).take() else {
            return;
        };
        let _guard = InBcpackPoolGuard::enter();
        if let Ok(val) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| work_run(item))) {
            *results_run[idx].lock().unwrap_or_else(|e| e.into_inner()) = Some(val);
            PAR_BCPACK_POOL_JOBS.fetch_add(1, Ordering::Relaxed);
        }
    });
    results
        .iter()
        .map(|slot| slot.lock().unwrap_or_else(|e| e.into_inner()).take())
        .collect()
}

fn execute_batch_slot(
    job: &Job,
    slot: Option<BatchSlot>,
    batch_op_results: &[Result<usize, HRESULT>],
    coalesced_bufs: &[CoalescedBuf],
    mip_normal: bool,
    cache_io_skipped: bool,
    non_ioring: bool,
) -> (Result<Served, HRESULT>, SlotGiveBack, u64) {
    let mut give_back = SlotGiveBack::None;
    let job_started = std::time::Instant::now();
    READ_FOREGROUND.set(read_is_foreground(mip_normal, job.class, job.into.as_ref()));
    let result = caught(&job.request, || match slot {
        Some(BatchSlot::PlainDirect(op_i)) => match batch_op_results[op_i] {
            Ok(_) => Ok(Served::Plain),
            Err(hr) => Err(fail(&job.request, hr, "reading the plain source")),
        },
        Some(BatchSlot::StoreDirect { loc, head, head_len, head_op, body_op }) => {
            let ok = batch_op_results[head_op].is_ok()
                && batch_op_results[body_op].is_ok()
                && store::wanted(&job.request, file_id(&job.request)).is_some_and(|w| {
                    // SAFETY: body was just read into `Destination::Buffer` of length `>= loc.decoded_len()`.
                    let body = unsafe {
                        std::slice::from_raw_parts(
                            job.request.destination.cast::<u8>(),
                            loc.decoded_len(),
                        )
                    };
                    w.verify_and_count_batch(loc, &head[..head_len], body)
                });
            give_back = SlotGiveBack::Retained(head, head_len);
            if ok {
                if (job.request.options & BCPACK == 0) && (job.request.options & ZLIB != 0) {
                    // SAFETY: owned `Destination::Buffer` holds `>= loc.decoded_len()` writable bytes.
                    let body = unsafe {
                        std::slice::from_raw_parts_mut(
                            job.request.destination.cast::<u8>(),
                            loc.decoded_len(),
                        )
                    };
                    crate::exitgame::patch_inflated(body);
                    if zlib_ram_cache().accepts(body.len())
                        && let Some(fid) = file_id(&job.request)
                    {
                        let key = ZlibKey::File(store::Key::of(fid, &job.request));
                        if matches!(
                            zlib_ram_cache().lookup_or_admit_from_store(&key, body.len()),
                            ZlibLookup::Admit
                        ) {
                            zlib_ram_cache().insert(key, Arc::from(&*body));
                        }
                    }
                }
                Ok(Served::Stored)
            } else {
                execute_with_preread(&job.request, job.into.as_ref(), None)
            }
        }
        Some(BatchSlot::StoreRecord { loc, buf, len, op }) => {
            let head_len = loc.head_len();
            let ok = batch_op_results[op].is_ok()
                && len >= head_len + loc.decoded_len()
                && store::wanted(&job.request, file_id(&job.request)).is_some_and(|w| {
                    w.verify_and_count_batch(
                        loc,
                        &buf[..head_len],
                        &buf[head_len..head_len + loc.decoded_len()],
                    )
                });
            let out = if ok {
                let size = job.request.destination_size as usize;
                let n = loc.decoded_len().min(size);
                let body = &buf[head_len..head_len + n];
                let plain_zlib = (job.request.options & BCPACK == 0) && (job.request.options & ZLIB != 0);
                let zlib_key = if plain_zlib && zlib_ram_cache().accepts(n) {
                    file_id(&job.request).map(|fid| ZlibKey::File(store::Key::of(fid, &job.request)))
                } else {
                    None
                };
                let admit = zlib_key
                    .as_ref()
                    .is_some_and(|k| matches!(zlib_ram_cache().lookup_or_admit_from_store(k, n), ZlibLookup::Admit));
                let mut promoted: Option<Arc<[u8]>> = None;
                let res = hitch_phase(larp_gpu::hitch::DstoragePhase::Write, || {
                    stats::timed(Phase::Write, || {
                        into_destination(&job.request, job.into.as_ref(), size, |dst| {
                            dst[..n].copy_from_slice(body);
                            if plain_zlib {
                                crate::exitgame::patch_inflated(&mut dst[..n]);
                                if admit {
                                    promoted = Some(Arc::from(&dst[..n]));
                                }
                            }
                            Ok(n)
                        })
                    })
                })
                .map(|()| Served::Stored);
                if res.is_ok()
                    && let (Some(key), Some(bytes)) = (zlib_key, promoted)
                {
                    zlib_ram_cache().insert(key, bytes);
                }
                res
            } else {
                execute_with_preread(&job.request, job.into.as_ref(), None)
            };
            give_back = SlotGiveBack::Retained(buf, len);
            out
        }
        Some(BatchSlot::StoreRecordAligned { loc, buf, range, len, op }) => {
            let head_len = loc.head_len();
            let req_end = range.head_skip + len;
            let rec_opt = (batch_op_results[op].is_ok()
                && len >= head_len + loc.decoded_len()
                && req_end <= buf.init_len())
            .then(|| &buf.as_slice(req_end)[range.head_skip..req_end]);
            let ok = rec_opt.is_some_and(|rec| {
                store::wanted(&job.request, file_id(&job.request)).is_some_and(|w| {
                    w.verify_and_count_batch(
                        loc,
                        &rec[..head_len],
                        &rec[head_len..head_len + loc.decoded_len()],
                    )
                })
            });
            let out = if ok {
                let rec = rec_opt.unwrap();
                let size = job.request.destination_size as usize;
                let n = loc.decoded_len().min(size);
                let body = &rec[head_len..head_len + n];
                let plain_zlib = (job.request.options & BCPACK == 0) && (job.request.options & ZLIB != 0);
                let zlib_key = if plain_zlib && zlib_ram_cache().accepts(n) {
                    file_id(&job.request).map(|fid| ZlibKey::File(store::Key::of(fid, &job.request)))
                } else {
                    None
                };
                let admit = zlib_key
                    .as_ref()
                    .is_some_and(|k| matches!(zlib_ram_cache().lookup_or_admit_from_store(k, n), ZlibLookup::Admit));
                let mut promoted: Option<Arc<[u8]>> = None;
                let res = hitch_phase(larp_gpu::hitch::DstoragePhase::Write, || {
                    stats::timed(Phase::Write, || {
                        into_destination(&job.request, job.into.as_ref(), size, |dst| {
                            dst[..n].copy_from_slice(body);
                            if plain_zlib {
                                crate::exitgame::patch_inflated(&mut dst[..n]);
                                if admit {
                                    promoted = Some(Arc::from(&dst[..n]));
                                }
                            }
                            Ok(n)
                        })
                    })
                })
                .map(|()| Served::Stored);
                if res.is_ok()
                    && let (Some(key), Some(bytes)) = (zlib_key, promoted)
                {
                    zlib_ram_cache().insert(key, bytes);
                }
                res
            } else {
                execute_with_preread(&job.request, job.into.as_ref(), None)
            };
            give_back = SlotGiveBack::Aligned(buf, range.len);
            out
        }
        Some(BatchSlot::Archive { buf, len, op: op_i }) => {
            let res = match batch_op_results[op_i] {
                Ok(_) => execute_with_preread_inner(
                    &job.request,
                    job.into.as_ref(),
                    Some(&buf[..len]),
                    cache_io_skipped,
                    non_ioring,
                ),
                Err(hr) => Err(fail(&job.request, hr, "reading the source")),
            };
            give_back = SlotGiveBack::Retained(buf, len);
            res
        }
        Some(BatchSlot::ArchiveAligned { buf, range, req_len, op: op_i }) => {
            let res = match batch_op_results[op_i] {
                Ok(_) => {
                    let end = range.head_skip + req_len;
                    let view = &buf.as_slice(end)[range.head_skip..end];
                    execute_with_preread_inner(
                        &job.request,
                        job.into.as_ref(),
                        Some(view),
                        cache_io_skipped,
                        non_ioring,
                    )
                }
                Err(hr) => Err(fail(&job.request, hr, "reading the source")),
            };
            give_back = SlotGiveBack::Aligned(buf, range.len);
            res
        }
        Some(BatchSlot::Coalesced { run_idx, off, len, op: op_i }) => {
            if batch_op_results.get(op_i).is_some_and(Result::is_ok)
                && let Some(cb) = coalesced_bufs.get(run_idx)
            {
                execute_with_preread_inner(
                    &job.request,
                    job.into.as_ref(),
                    Some(cb.backing.as_slice(off, len)),
                    cache_io_skipped,
                    non_ioring,
                )
            } else {
                // Safe per-request fallback if a combined read hit EOF or an I/O error.
                execute_with_preread_inner(
                    &job.request,
                    job.into.as_ref(),
                    None,
                    cache_io_skipped,
                    non_ioring,
                )
            }
        }
        None => execute_with_preread_inner(
            &job.request,
            job.into.as_ref(),
            None,
            cache_io_skipped,
            non_ioring,
        ),
    });
    READ_FOREGROUND.set(false);
    let elapsed_us = job_started.elapsed().as_micros() as u64;
    (result, give_back, elapsed_us)
}

/// A worker: pops batches of up to 16 ready requests in ONE `scheduler.lock()`,
/// submits all archive file reads concurrently in ONE Win11 `IoRing` batch
/// (`QD=16–64` per worker!), decompresses/writes destinations, and offloads
/// `mips::landed()` detiling to `dstorage-detile-*` so I/O workers stay saturated.
fn work(
    scheduler: &'static Scheduler,
    fast_only: bool,
    drop_in_play: bool,
    pin_bulk_ecores: bool,
    unpin_pending: usize,
    shield_burst: bool,
    shield_reader: usize,
) {
    static WORKER_IDX: AtomicUsize = AtomicUsize::new(0);
    if drop_in_play {
        crate::modules::placement::prefer_background_ideal_core(WORKER_IDX.fetch_add(1, Ordering::Relaxed));
    }
    let shield_on = shield_enabled() && !shield_burst && shield_reader < 2;
    let mut is_below_normal = false;
    let mut backlog_unpinned = false;
    let ntreadfile_hooked = ioring::ntreadfile_hooked();
    let use_ioring = !ntreadfile_hooked && ioring_v3_enabled();
    let mip_normal = mip_normal_priority_enabled();
    let par_large = !ntreadfile_hooked && par_large_enabled();
    let bulk_prio = bulk_prio_enabled();
    let usable_cpus = larp_gpu::cpus::usable();
    let unified_on = larp_gpu::gpu_decomp::global_pool::is_installed();
    let max_batch = if fast_only { WORK_BATCH_FAST } else { WORK_BATCH_BULK };
    let mut batch: Vec<Job> = Vec::with_capacity(max_batch);
    let mut done_now: Vec<(Job, Result<Served, HRESULT>)> = Vec::with_capacity(max_batch);
    let mut to_detile: Vec<(Job, Destination, Result<Served, HRESULT>)> = Vec::with_capacity(max_batch);
    let mut wakes: Vec<usize> = Vec::with_capacity(max_batch);
    let mut detile_staging: u64 = 0;
    let mut scratch = BatchScratch::new();
    let mut idle_since: Option<std::time::Instant> = None;
    loop {
        // Release `ZlibRamCache` off the present thread when low RAM or explicit
        // OOM pressure is signalled (`W14A-17`, `82-cal` `bd54146`).
        zlib_ram_cache().maybe_release_off_present();
        // Combine finishing the previous batch + releasing detile staging +
        // popping the next batch into ONE `scheduler.lock()` acquisition, with
        // ZERO `SetThreadPriority`, `WakeByAddressAll`, or `Condvar::notify_all`
        // syscalls while holding the mutex.
        let mut pending_starved = false;
        let mut pending_finished = false;
        let pending = {
            let mut lanes = scheduler.lock();
            if detile_staging > 0 {
                lanes.staged -= std::mem::take(&mut detile_staging);
                pending_finished = true;
            }
            if !done_now.is_empty() {
                for (job, result) in done_now.drain(..) {
                    lanes.finish_into(&job, result.map(drop), &mut wakes);
                }
                pending_finished = true;
            }
            if std::mem::take(&mut lanes.starved) {
                pending_starved = true;
            }
            batch.clear();
            // Keep full request batching active even when `!use_ioring` (Win10):
            // small reads coalesce into one `scheduler.lock()` + `was_batched=true`
            // (restoring `BcpackPool` batching & preventing shield churn), while
            // `coalesce_large=false` splits large ZLIB solo so Win32 direct
            // `AlignedBuf` streaming stays active.
            lanes.start_batch_with_policy_ex(
                fast_only,
                max_batch,
                par_large,
                unified_on,
                fast_worker_can_steal_bulk(fast_only, larp_gpu::hdr::world_drawn_for()),
                use_ioring,
                &mut batch,
            );
            if batch.is_empty() && (pending_starved || pending_finished || !wakes.is_empty()) {
                drop(lanes);
                wake_status_addrs(&mut wakes);
                if pending_starved {
                    scheduler.notify_starved();
                }
                if pending_finished {
                    scheduler.notify_finished();
                }
                continue;
            }
            while batch.is_empty() {
                if drop_in_play {
                    backlog_unpinned = false;
                }
                let holds_reuse = reuse::holding();
                let holds_local_scratch = scratch.holding() || scratch::holds_reader();
                let pool_left = shared_aligned_pool()
                    .idle_remaining(std::time::Instant::now(), scratch::IDLE);
                let holds_any_scratch = holds_local_scratch || pool_left.is_some();
                let work_cv = if fast_only {
                    &scheduler.work_fast
                } else {
                    &scheduler.work_bulk
                };
                if !holds_reuse && !holds_any_scratch {
                    idle_since = None;
                    if fast_only {
                        lanes.idle_fast += 1;
                    } else {
                        lanes.idle_bulk += 1;
                    }
                    lanes = work_cv.wait(lanes).unwrap_or_else(|e| e.into_inner());
                    if fast_only {
                        lanes.idle_fast = lanes.idle_fast.saturating_sub(1);
                    } else {
                        lanes.idle_bulk = lanes.idle_bulk.saturating_sub(1);
                    }
                } else {
                    let since = *idle_since.get_or_insert_with(std::time::Instant::now);
                    let elapsed = since.elapsed();
                    let drop_local = holds_local_scratch && elapsed >= scratch::IDLE;
                    let drop_pool = matches!(pool_left, Some(d) if d.is_zero());
                    let drop_reuse = holds_reuse && elapsed >= reuse::IDLE;
                    if drop_local || drop_pool || drop_reuse {
                        drop(lanes);
                        if drop_local {
                            scratch.release_idle();
                            scratch::release_reader_idle();
                        }
                        if drop_pool {
                            shared_aligned_pool()
                                .release_if_idle(std::time::Instant::now(), scratch::IDLE);
                        }
                        if drop_reuse {
                            reuse::hand_back();
                        }
                        if !reuse::holding()
                            && !scratch.holding()
                            && !scratch::holds_reader()
                            && !shared_aligned_pool().is_non_empty()
                        {
                            idle_since = None;
                        }
                        lanes = scheduler.lock();
                    } else {
                        let left_local = if holds_local_scratch {
                            scratch::IDLE.saturating_sub(elapsed)
                        } else {
                            std::time::Duration::MAX
                        };
                        let left_pool = pool_left.unwrap_or(std::time::Duration::MAX);
                        let left_reuse = if holds_reuse {
                            reuse::IDLE.saturating_sub(elapsed)
                        } else {
                            std::time::Duration::MAX
                        };
                        let left = left_local.min(left_pool).min(left_reuse);
                        if fast_only {
                            lanes.idle_fast += 1;
                        } else {
                            lanes.idle_bulk += 1;
                        }
                        lanes = match work_cv.wait_timeout(lanes, left) {
                            Ok((lanes, _)) => lanes,
                            Err(e) => e.into_inner().0,
                        };
                        if fast_only {
                            lanes.idle_fast = lanes.idle_fast.saturating_sub(1);
                        } else {
                            lanes.idle_bulk = lanes.idle_bulk.saturating_sub(1);
                        }
                    }
                }
                lanes.start_batch_with_policy_ex(
                    fast_only,
                    max_batch,
                    par_large,
                    unified_on,
                    fast_worker_can_steal_bulk(fast_only, larp_gpu::hdr::world_drawn_for()),
                    use_ioring,
                    &mut batch,
                );
            }
            let pending: usize = lanes.lanes.values().map(|l| l.reads.len()).sum();
            LAST_PENDING_READS.store(pending, Ordering::Relaxed);
            if drop_in_play {
                backlog_unpinned = next_backlog_unpinned(backlog_unpinned, pending, unpin_pending);
            }
            idle_since = None;
            pending
        };
        wake_status_addrs(&mut wakes);
        if pending_starved {
            scheduler.notify_starved();
        }
        if pending_finished {
            scheduler.notify_finished();
        }
        if drop_in_play {
            let holding_input = larp_gpu::pipeline::holding_input();
            let world_drawn = larp_gpu::hdr::world_drawn_for();
            // Never pin bulk workers onto slow/E-cores while loading the world (`world_drawn.is_none()`),
            // nor onto hybrid Intel CPUs with `< DEDICATED_ECORES` (4–7) E-cores (`W23C-5(c)`).
            if pin_bulk_ecores {
                crate::modules::placement::bulk_thread_dynamic(
                    "dstorage",
                    world_drawn.is_some() && !backlog_unpinned,
                );
            }
            let (want_below, rt_zlib_boost, backlog_boost) = bulk_want_below_normal_for_batch(
                burst_boost_mode(),
                holding_input,
                larp_gpu::frame::current(),
                world_drawn,
                pending,
                bulk_prio,
                batch_has_large_realtime_zlib(&batch),
                usable_cpus,
            );
            if rt_zlib_boost || backlog_boost {
                BULK_PRIO_BOOSTS.fetch_add(1, Ordering::Relaxed);
                if rt_zlib_boost {
                    BULK_PRIO_RT_ZLIB_BOOSTS.fetch_add(1, Ordering::Relaxed);
                }
                if backlog_boost {
                    BULK_PRIO_BACKLOG_BOOSTS.fetch_add(1, Ordering::Relaxed);
                }
            }
            if world_drawn.is_none() && !holding_input && pending < BURST_BOOST_PENDING && !want_below {
                BULK_PREWORLD_NORMAL_HOLDS.fetch_add(1, Ordering::Relaxed);
            }
            if want_below != is_below_normal {
                is_below_normal = want_below;
                // SAFETY: plain priority adjustment on our own worker thread.
                unsafe {
                    use windows_sys::Win32::System::Threading::{
                        GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_BELOW_NORMAL,
                        THREAD_PRIORITY_NORMAL,
                    };
                    let prio = if is_below_normal {
                        THREAD_PRIORITY_BELOW_NORMAL
                    } else {
                        THREAD_PRIORITY_NORMAL
                    };
                    let _ = SetThreadPriority(GetCurrentThread(), prio);
                }
            }
        }

        // Phase 1+2: When multiple jobs were popped and Win11 IoRing is active,
        // issue ALL archive reads, zero-copy plain `Destination::Buffer` reads, AND
        // BCPack store cache-hit reads concurrently in ONE batched `SubmitIoRing` (`V3-2.9`)!
        let mut batch_slots: Vec<Option<BatchSlot>> = Vec::new();
        let mut batch_op_results: Vec<Result<usize, HRESULT>> = Vec::new();
        let mut batch_cache_skipped: Vec<bool> = Vec::new();
        let mut coalesced_bufs: Vec<CoalescedBuf> = Vec::new();
        let mut rescued_direct: Option<(usize, u64)> = None;
        if batch.len() > 1 {
            batch_cache_skipped.resize(batch.len(), false);
            let mut coalesce_pieces: Vec<CoalescePiece> = Vec::new();
            for (idx, job) in batch.iter().enumerate() {
                let req = &job.request;
                if (req.options & (ZLIB | BCPACK) != 0)
                    && (req.options & (PAGE_DESTINATION | MEMORY_SOURCE) == 0)
                    && (req.options & !(ZLIB | BCPACK | MEMORY_SOURCE) == 0)
                    && !req.source.is_null()
                    && !req.destination.is_null()
                    && req.source_size != 0
                    && should_skip_zlib_cache_io(zlib_ram_cache(), req, file_id(req))
                {
                    batch_cache_skipped[idx] = true;
                    if !use_ioring {
                        record_zlib_cache_hit_io_skip(true);
                    }
                    continue;
                }
                if let Some(piece) = coalesce_piece(idx, req, job.into.as_ref()) {
                    coalesce_pieces.push(piece);
                }
            }
            let coalesced_runs = coalesce_runs_from_pieces(&coalesce_pieces);
            let mut coalesced_member = vec![false; batch.len()];
            if !coalesced_runs.is_empty() {
                batch_slots.resize_with(batch.len(), || None);
                coalesced_bufs.reserve(coalesced_runs.len());
                let mut merged_reqs = 0u64;
                for run in coalesced_runs {
                    let run_idx = coalesced_bufs.len();
                    let rep_idx = run.members[0].batch_idx;
                    let rep_req = &batch[rep_idx].request;
                    // SAFETY: `coalesce_piece` verified a live file-backed `QueuedRequest` ref.
                    let entry = &unsafe { &*rep_req.source.cast::<Instance<File>>() }.state;
                    let backing = if let Some((_, sector)) = entry.active_unbuffered(run.span)
                        && entry.probe_unbuffered()
                        && let Some(range) = align_unbuffered_range(run.offset, run.span, sector)
                        && let Some(buf) = scratch.take_aligned(range.len, sector)
                    {
                        CoalescedBacking::Aligned { buf, range }
                    } else {
                        CoalescedBacking::Retained(scratch.take_retained(run.span))
                    };
                    coalesced_bufs.push(CoalescedBuf {
                        backing,
                        span: run.span,
                        offset: run.offset,
                        batch_idx: rep_idx,
                    });
                    merged_reqs += run.members.len() as u64;
                    for member in run.members {
                        coalesced_member[member.batch_idx] = true;
                        batch_slots[member.batch_idx] = Some(BatchSlot::Coalesced {
                            run_idx,
                            off: member.off,
                            len: member.len,
                            op: run_idx,
                        });
                    }
                }
                COALESCED_READ_RUNS.fetch_add(coalesced_bufs.len() as u64, Ordering::Relaxed);
                COALESCED_READ_REQS.fetch_add(merged_reqs, Ordering::Relaxed);
            }
            if !use_ioring && !coalesced_bufs.is_empty() {
                let _zone = larp_tracy::zone!("dstorage: read coalesced");
                batch_op_results.reserve(coalesced_bufs.len());
                hitch_phase(larp_gpu::hitch::DstoragePhase::Read, || {
                    stats::timed(Phase::Read, || {
                        for cb in coalesced_bufs.iter_mut() {
                            let rep_req = &batch[cb.batch_idx].request;
                            // SAFETY: representative job holds a live `QueuedRequest` ref on `File`.
                            let entry = &unsafe { &*rep_req.source.cast::<Instance<File>>() }.state;
                            let res = match &mut cb.backing {
                                CoalescedBacking::Retained(buf) => {
                                    read_entry_into(entry, cb.offset, &mut buf[..cb.span], false)
                                        .map(|()| cb.span)
                                }
                                CoalescedBacking::Aligned { buf, range } => {
                                    let fg = read_is_foreground(
                                        mip_normal,
                                        batch[cb.batch_idx].class,
                                        batch[cb.batch_idx].into.as_ref(),
                                    );
                                    if let Some((ub, sector)) =
                                        entry.active_unbuffered_for(cb.span, fg)
                                    {
                                        let _drive_wait = DriveWaitGuard::raise(range.len);
                                        match read_unbuffered_aligned_buf(
                                            entry,
                                            ub,
                                            sector,
                                            range.offset,
                                            buf,
                                            range.len,
                                            range.head_skip + cb.span,
                                            false,
                                        ) {
                                            Some(Ok(())) => Ok(range.head_skip + cb.span),
                                            Some(Err(hr)) => Err(hr),
                                            None => Err(E_FAIL),
                                        }
                                    } else {
                                        Err(E_FAIL)
                                    }
                                }
                            };
                            batch_op_results.push(res);
                        }
                    })
                });
            }
            if use_ioring {
            if batch_slots.is_empty() {
                batch_slots.resize_with(batch.len(), || None);
            }
            let store_handles = store::batch_read_handles();
            let store_direct_ok = store::direct() && !store::check();
            let mut planned_ops = coalesced_bufs.len();

            let plan_archive_slot =
                |req: &Request, scratch: &mut BatchScratch, op: usize, allow_plain_direct: bool| -> BatchSlot {
                    // SAFETY: caller verified `req` is a live file-backed request holding a `QueuedRequest` ref.
                    let entry = &unsafe { &*req.source.cast::<Instance<File>>() }.state;
                    let req_len = req.source_size as usize;
                    if let Some((_, sector)) = entry.active_unbuffered(req_len)
                        && entry.probe_unbuffered()
                    {
                        if allow_plain_direct
                            && is_unbuffered_aligned(req.destination as usize, req.offset, req_len, sector)
                        {
                            return BatchSlot::PlainDirect(op);
                        }
                        if let Some(range) = align_unbuffered_range(req.offset, req_len, sector)
                            && let Some(buf) = scratch.take_aligned(range.len, sector)
                        {
                            return BatchSlot::ArchiveAligned { buf, range, req_len, op };
                        }
                    }
                    if allow_plain_direct {
                        BatchSlot::PlainDirect(op)
                    } else {
                        BatchSlot::Archive { buf: scratch.take_retained(req_len), len: req_len, op }
                    }
                };
            for (idx, job) in batch.iter().enumerate() {
                if coalesced_member[idx] || batch_cache_skipped[idx] {
                    continue;
                }
                let req = &job.request;
                let opts = req.options;
                if opts & (PAGE_DESTINATION | MEMORY_SOURCE) != 0
                    || opts & !(ZLIB | BCPACK | MEMORY_SOURCE) != 0
                    || req.source.is_null()
                    || req.destination.is_null()
                    || req.source_size == 0
                {
                    continue;
                }
                let bc = ((opts & BCPACK) >> 1) as u8;
                if opts & (ZLIB | BCPACK) == 0 {
                    if req.source_size <= req.destination_size && check_file_range(req).is_ok() {
                        match job.into.as_ref() {
                            Some(Destination::Buffer(_)) => {
                                batch_slots[idx] = Some(plan_archive_slot(req, &mut scratch, planned_ops, true));
                                planned_ops += 1;
                            }
                            Some(Destination::Title) => {
                                batch_slots[idx] = Some(plan_archive_slot(req, &mut scratch, planned_ops, false));
                                planned_ops += 1;
                            }
                            _ => {}
                        }
                    }
                    continue;
                }
                if bc != 0 || ((opts & ZLIB != 0) && store_zlib_enabled()) {
                    if let (Some(_), Some(wanted)) = (store_handles, store_wanted(req, file_id(req)))
                        && let Some(loc) = stats::timed(Phase::Store, || wanted.find())
                    {
                        if store_direct_ok
                            && loc.decoded_len() <= req.destination_size as usize
                            && matches!(job.into.as_ref(), Some(Destination::Buffer(_)))
                        {
                            let head_len = loc.head_len();
                            let head = scratch.take_retained(head_len);
                            let head_op = planned_ops;
                            let body_op = planned_ops + 1;
                            batch_slots[idx] = Some(BatchSlot::StoreDirect {
                                loc,
                                head,
                                head_len,
                                head_op,
                                body_op,
                            });
                            planned_ops += 2;
                        } else if !store::check() {
                            let len = loc.record_len_usize();
                            if len >= UNBUFFERED_MIN_BYTES
                                && let Some((_, sector)) = store::batch_nobuf_handle()
                                && let Some(range) = align_unbuffered_range(loc.offset(), len, sector)
                                && let Some(buf) = scratch.take_aligned(range.len, sector)
                            {
                                batch_slots[idx] = Some(BatchSlot::StoreRecordAligned {
                                    loc,
                                    buf,
                                    range,
                                    len,
                                    op: planned_ops,
                                });
                            } else {
                                let buf = scratch.take_retained(len);
                                batch_slots[idx] = Some(BatchSlot::StoreRecord {
                                    loc,
                                    buf,
                                    len,
                                    op: planned_ops,
                                });
                            }
                            planned_ops += 1;
                        }
                        continue;
                    }
                }
                if batch_needs_archive_read(req, job.into.as_ref()) {
                    batch_slots[idx] = Some(plan_archive_slot(req, &mut scratch, planned_ops, false));
                    planned_ops += 1;
                }
            }

            if planned_ops >= 2 || !coalesced_bufs.is_empty() {
                let _zone = larp_tracy::zone!("dstorage: read");
                let store_nobuf = store::batch_nobuf_handle();
                hitch_phase(larp_gpu::hitch::DstoragePhase::Read, || stats::timed(Phase::Read, || {
                    let mut ops: Vec<ioring::BatchReadOp<'_>> = Vec::with_capacity(planned_ops);
                    let mut op_min_bytes: Vec<usize> = Vec::with_capacity(planned_ops);
                    let mut op_is_store_nobuf: Vec<bool> = Vec::with_capacity(planned_ops);
                    // Push coalesced adjacent-read runs first so `op_idx == run_idx`.
                    for cb in coalesced_bufs.iter_mut() {
                        let req = &batch[cb.batch_idx].request;
                        let foreground = read_is_foreground(
                            mip_normal,
                            batch[cb.batch_idx].class,
                            batch[cb.batch_idx].into.as_ref(),
                        );
                        // SAFETY: representative job holds a live `QueuedRequest` ref on `File`.
                        let entry = unsafe { &*req.source.cast::<Instance<File>>() };
                        let sync_file = &entry.state.file;
                        match &mut cb.backing {
                            CoalescedBacking::Retained(buf) => {
                                // SAFETY: `buf` is unique to this run with `buf.len() >= cb.span`.
                                let out =
                                    unsafe { std::slice::from_raw_parts_mut(buf.as_mut_ptr(), cb.span) };
                                let ioring_file =
                                    entry.state.overlapped_for(foreground).unwrap_or(sync_file);
                                op_min_bytes.push(out.len());
                                op_is_store_nobuf.push(false);
                                ops.push(ioring::BatchReadOp {
                                    ioring_file,
                                    fallback_file: sync_file,
                                    offset: cb.offset,
                                    zero_copy: out.len() > IORING_REG_BOUNCE_MAX,
                                    unbuf_sector: None,
                                    out,
                                    done: 0,
                                    err: None,
                                });
                            }
                            CoalescedBacking::Aligned { buf, range } => {
                                let buf_align = buf.align();
                                let use_ub =
                                    entry.state.active_unbuffered(cb.span).is_some_and(|(_, s)| {
                                        entry.state.is_unbuffered_probed()
                                            && buf_align.is_multiple_of(s)
                                            && is_unbuffered_aligned(
                                                buf.as_ptr() as usize,
                                                range.offset,
                                                range.len,
                                                s,
                                            )
                                    });
                                // SAFETY: `ioring::read_batch` writes `[0..done]`; marked init below.
                                let out = unsafe { buf.as_mut_io_buf(0, range.len) };
                                let ioring_file = if use_ub {
                                    entry.state.unbuffered_for(foreground).unwrap()
                                } else {
                                    entry.state.overlapped_for(foreground).unwrap_or(sync_file)
                                };
                                op_min_bytes.push(range.head_skip + cb.span);
                                op_is_store_nobuf.push(false);
                                ops.push(ioring::BatchReadOp {
                                    ioring_file,
                                    fallback_file: sync_file,
                                    offset: range.offset,
                                    zero_copy: use_ub || out.len() > IORING_REG_BOUNCE_MAX,
                                    unbuf_sector: None,
                                    out,
                                    done: 0,
                                    err: None,
                                });
                            }
                        }
                    }
                    for (idx, slot) in batch_slots.iter_mut().enumerate() {
                        let req = &batch[idx].request;
                        let foreground = read_is_foreground(mip_normal, batch[idx].class, batch[idx].into.as_ref());
                        match slot {
                            Some(BatchSlot::Archive { buf, len, .. }) => {
                                // SAFETY: job holds `QueuedRequest` ref on `File`; `buf` is unique to `idx` with `buf.len() >= *len`.
                                let entry = unsafe { &*req.source.cast::<Instance<File>>() };
                                let sync_file = &entry.state.file;
                                let ioring_file = entry.state.overlapped_for(foreground).unwrap_or(sync_file);
                                let out = unsafe { std::slice::from_raw_parts_mut(buf.as_mut_ptr(), *len) };
                                op_min_bytes.push(out.len());
                                op_is_store_nobuf.push(false);
                                ops.push(ioring::BatchReadOp {
                                    ioring_file,
                                    fallback_file: sync_file,
                                    offset: req.offset,
                                    zero_copy: out.len() > IORING_REG_BOUNCE_MAX,
                                    unbuf_sector: None,
                                    out,
                                    done: 0,
                                    err: None,
                                });
                            }
                            Some(BatchSlot::ArchiveAligned { buf, range, req_len, .. }) => {
                                // SAFETY: job holds `QueuedRequest` ref on `File`; `buf` is unique to `idx`.
                                let entry = unsafe { &*req.source.cast::<Instance<File>>() };
                                let sync_file = &entry.state.file;
                                let buf_align = buf.align();
                                let use_ub = entry.state.active_unbuffered(*req_len).is_some_and(|(_, s)| {
                                    entry.state.is_unbuffered_probed()
                                        && buf_align.is_multiple_of(s)
                                        && is_unbuffered_aligned(buf.as_ptr() as usize, range.offset, range.len, s)
                                });
                                // SAFETY: `ioring::read_batch` only writes into `out`; we mark
                                // `[0..done]` initialized immediately after `read_batch` returns.
                                let out = unsafe { buf.as_mut_io_buf(0, range.len) };
                                let ioring_file = if use_ub {
                                    entry.state.unbuffered_for(foreground).unwrap()
                                } else {
                                    entry.state.overlapped_for(foreground).unwrap_or(sync_file)
                                };
                                // On EOF tails, Windows returns `file_len - range.offset < range.len`;
                                // require only `head_skip + req_len` bytes to satisfy the request.
                                op_min_bytes.push(range.head_skip + *req_len);
                                op_is_store_nobuf.push(false);
                                ops.push(ioring::BatchReadOp {
                                    ioring_file,
                                    fallback_file: sync_file,
                                    offset: range.offset,
                                    // `ArchiveAligned` already owns a 4 KiB-aligned `AlignedBuf`
                                    // (`is_unbuffered_aligned` verified above): DMA directly via
                                    // `IORING_REF_RAW` with `unbuf_sector: None` to skip redundant
                                    // 4 MiB `reg_bounce` copies and 512 KiB slab splits.
                                    zero_copy: use_ub || out.len() > IORING_REG_BOUNCE_MAX,
                                    unbuf_sector: None,
                                    out,
                                    done: 0,
                                    err: None,
                                });
                            }
                            Some(BatchSlot::PlainDirect(_)) => {
                                // SAFETY: owned transient `Destination::Buffer` holds `destination_size >= source_size`
                                // bytes uniquely for this `job` until Phase 3/4 releases `job.into`.
                                let entry = unsafe { &*req.source.cast::<Instance<File>>() };
                                let sync_file = &entry.state.file;
                                let out = unsafe {
                                    std::slice::from_raw_parts_mut(
                                        req.destination.cast::<u8>(),
                                        req.source_size as usize,
                                    )
                                };
                                let use_ub = entry.state.active_unbuffered(out.len()).is_some_and(|(_, s)| {
                                    entry.state.is_unbuffered_probed()
                                        && is_unbuffered_aligned(out.as_ptr() as usize, req.offset, out.len(), s)
                                });
                                let ioring_file = if use_ub {
                                    entry.state.unbuffered_for(foreground).unwrap()
                                } else {
                                    entry.state.overlapped_for(foreground).unwrap_or(sync_file)
                                };
                                op_min_bytes.push(out.len());
                                op_is_store_nobuf.push(false);
                                ops.push(ioring::BatchReadOp {
                                    ioring_file,
                                    fallback_file: sync_file,
                                    offset: req.offset,
                                    // `PlainDirect` with `use_ub` already verified 4 KiB alignment:
                                    // DMA directly into destination buffer with zero `reg_bounce` copy.
                                    zero_copy: true,
                                    unbuf_sector: None,
                                    out,
                                    done: 0,
                                    err: None,
                                });
                            }
                            Some(BatchSlot::StoreDirect { loc, head, head_len, .. }) => {
                                let (ov, sync) = store_handles.unwrap();
                                // SAFETY: `head` is unique to `idx` with `head.len() >= *head_len`, `req.destination` is an owned transient buffer.
                                let head_out =
                                    unsafe { std::slice::from_raw_parts_mut(head.as_mut_ptr(), *head_len) };
                                let body_out = unsafe {
                                    std::slice::from_raw_parts_mut(
                                        req.destination.cast::<u8>(),
                                        loc.decoded_len(),
                                    )
                                };
                                let body_off = loc.offset() + loc.head_len() as u64;
                                let body_nobuf = store_nobuf.filter(|&(_, s)| {
                                    body_out.len() >= UNBUFFERED_MIN_BYTES
                                        && is_unbuffered_aligned(
                                            body_out.as_ptr() as usize,
                                            body_off,
                                            body_out.len(),
                                            s,
                                        )
                                });
                                if body_nobuf.is_some() {
                                    STORE_DIRECT_BODY_NOBUF_HITS.fetch_add(1, Ordering::Relaxed);
                                } else if body_out.len() >= UNBUFFERED_MIN_BYTES
                                    && let Some((_, s)) = store_nobuf
                                {
                                    if (body_off & (s as u64 - 1)) != 0 {
                                        STORE_DIRECT_BODY_UNALIGNED_OFF
                                            .fetch_add(1, Ordering::Relaxed);
                                    } else {
                                        STORE_DIRECT_BODY_UNALIGNED_DST
                                            .fetch_add(1, Ordering::Relaxed);
                                    }
                                }
                                op_min_bytes.push(head_out.len());
                                op_is_store_nobuf.push(false);
                                ops.push(ioring::BatchReadOp {
                                    ioring_file: ov,
                                    fallback_file: sync,
                                    offset: loc.offset(),
                                    zero_copy: false,
                                    unbuf_sector: None,
                                    out: head_out,
                                    done: 0,
                                    err: None,
                                });
                                op_min_bytes.push(body_out.len());
                                op_is_store_nobuf.push(body_nobuf.is_some());
                                ops.push(ioring::BatchReadOp {
                                    ioring_file: body_nobuf.map_or(ov, |(f, _)| f),
                                    fallback_file: sync,
                                    offset: body_off,
                                    zero_copy: true,
                                    unbuf_sector: None,
                                    out: body_out,
                                    done: 0,
                                    err: None,
                                });
                            }
                            Some(BatchSlot::StoreRecord { loc, buf, len, .. }) => {
                                let (ov, sync) = store_handles.unwrap();
                                // SAFETY: `buf` is unique to `idx` with `buf.len() >= *len`.
                                let out = unsafe { std::slice::from_raw_parts_mut(buf.as_mut_ptr(), *len) };
                                let rec_nobuf = store_nobuf.filter(|&(_, s)| {
                                    out.len() >= UNBUFFERED_MIN_BYTES
                                        && is_unbuffered_aligned(
                                            out.as_ptr() as usize,
                                            loc.offset(),
                                            out.len(),
                                            s,
                                        )
                                });
                                op_min_bytes.push(out.len());
                                op_is_store_nobuf.push(rec_nobuf.is_some());
                                ops.push(ioring::BatchReadOp {
                                    ioring_file: rec_nobuf.map_or(ov, |(f, _)| f),
                                    fallback_file: sync,
                                    offset: loc.offset(),
                                    zero_copy: out.len() > IORING_REG_BOUNCE_MAX,
                                    unbuf_sector: None,
                                    out,
                                    done: 0,
                                    err: None,
                                });
                            }
                            Some(BatchSlot::StoreRecordAligned { buf, range, len, .. }) => {
                                let (ov, sync) = store_handles.unwrap();
                                let buf_align = buf.align();
                                let rec_nobuf = store_nobuf.filter(|&(_, s)| {
                                    buf_align.is_multiple_of(s)
                                        && is_unbuffered_aligned(
                                            buf.as_ptr() as usize,
                                            range.offset,
                                            range.len,
                                            s,
                                        )
                                });
                                // SAFETY: `ioring::read_batch` only writes into `out`; we mark
                                // `[0..done]` initialized immediately after `read_batch` returns.
                                let out = unsafe { buf.as_mut_io_buf(0, range.len) };
                                op_min_bytes.push(range.head_skip + *len);
                                op_is_store_nobuf.push(rec_nobuf.is_some());
                                ops.push(ioring::BatchReadOp {
                                    ioring_file: rec_nobuf.map_or(ov, |(f, _)| f),
                                    fallback_file: sync,
                                    offset: range.offset,
                                    zero_copy: true,
                                    unbuf_sector: None,
                                    out,
                                    done: 0,
                                    err: None,
                                });
                            }
                            Some(BatchSlot::Coalesced { .. }) | None => {}
                        }
                    }
                    let total_batch_bytes: usize =
                        ops.iter().fold(0usize, |acc, op| acc.saturating_add(op.out.len()));
                    let _drive_wait = DriveWaitGuard::raise(total_batch_bytes);
                    let _io_guard = larp_gpu::watchdog::IoGuard::enter();
                    ioring::read_batch(&mut ops);
                    drop(_io_guard);
                    drop(_drive_wait);
                    batch_op_results.reserve(ops.len());
                    for ((op, min_bytes), is_nobuf) in ops.iter().zip(op_min_bytes).zip(op_is_store_nobuf) {
                        batch_op_results.push(if let Some(ref e) = op.err {
                            Err(from_win32(e))
                        } else if op.done < min_bytes {
                            Err(END_OF_FILE)
                        } else {
                            if is_nobuf {
                                store::note_nobuf_read();
                            }
                            Ok(op.done)
                        });
                    }
                    drop(ops);
                    for (run_idx, cb) in coalesced_bufs.iter_mut().enumerate() {
                        if let CoalescedBacking::Aligned { buf, range } = &mut cb.backing
                            && let Some(Ok(done)) = batch_op_results.get(run_idx).copied()
                        {
                            // SAFETY: `ioring::read_batch` wrote contiguous bytes `[0..done]`.
                            unsafe { buf.assume_init(done.min(range.len)) };
                        }
                    }
                    for (idx, slot) in batch_slots.iter_mut().enumerate() {
                        match slot {
                            Some(BatchSlot::ArchiveAligned { buf, range, op, .. }) => {
                                if let Some(Ok(done)) = batch_op_results.get(*op).copied() {
                                    // SAFETY: `ioring::read_batch` wrote contiguous bytes `[0..done]`.
                                    unsafe { buf.assume_init(done.min(range.len)) };
                                    if is_large_solo_zlib(&batch[idx].request) {
                                        LARGE_ZLIB_BATCH_DIRECT_HITS.fetch_add(1, Ordering::Relaxed);
                                    }
                                }
                            }
                            Some(BatchSlot::StoreRecordAligned { buf, range, op, .. }) => {
                                if let Some(Ok(done)) = batch_op_results.get(*op).copied() {
                                    // SAFETY: `ioring::read_batch` wrote contiguous bytes `[0..done]`.
                                    unsafe { buf.assume_init(done.min(range.len)) };
                                    if is_large_zlib_dst(
                                        batch[idx].request.options,
                                        batch[idx].request.destination_size as usize,
                                    ) {
                                        LARGE_ZLIB_BATCH_DIRECT_HITS.fetch_add(1, Ordering::Relaxed);
                                        LARGE_ZLIB_STORE_BATCH_HITS.fetch_add(1, Ordering::Relaxed);
                                    }
                                }
                            }
                            _ => {}
                        }
                    }
                }));
            } else {
                // Only 0 or 1 batchable read; rescue a lone large ZLIB `ArchiveAligned`
                // or `StoreRecordAligned` slot under `par_large` instead of discarding it
                // to buffered staging or sync `seek_read` (common when sibling small reads
                // hit `zlib_ram_cache`).
                enum RescuedLone {
                    Archive {
                        idx: usize,
                        buf: AlignedBuf,
                        range: AlignedRange,
                        req_len: usize,
                    },
                    Store {
                        idx: usize,
                        loc: store::Loc,
                        buf: AlignedBuf,
                        range: AlignedRange,
                        len: usize,
                    },
                }
                let mut rescued_slot: Option<RescuedLone> = None;
                for (idx, slot) in batch_slots.iter_mut().enumerate() {
                    match slot.take() {
                        Some(BatchSlot::ArchiveAligned { buf, range, req_len, op: _ }) => {
                            let req = &batch[idx].request;
                            if rescued_slot.is_none()
                                && should_rescue_lone_aligned_slot(
                                    par_large,
                                    planned_ops,
                                    req.options,
                                    req.destination_size as usize,
                                )
                            {
                                rescued_slot = Some(RescuedLone::Archive { idx, buf, range, req_len });
                            } else {
                                scratch.give_aligned(buf, range.len);
                            }
                        }
                        Some(BatchSlot::StoreRecordAligned { loc, buf, range, len, op: _ }) => {
                            let req = &batch[idx].request;
                            if rescued_slot.is_none()
                                && should_rescue_lone_aligned_slot(
                                    par_large,
                                    planned_ops,
                                    req.options,
                                    req.destination_size as usize,
                                )
                            {
                                rescued_slot = Some(RescuedLone::Store { idx, loc, buf, range, len });
                            } else {
                                scratch.give_aligned(buf, range.len);
                            }
                        }
                        Some(BatchSlot::Archive { buf, len, .. })
                        | Some(BatchSlot::StoreRecord { buf, len, .. }) => {
                            scratch.give_retained(buf, len);
                        }
                        Some(BatchSlot::StoreDirect { head, head_len, .. }) => {
                            scratch.give_retained(head, head_len);
                        }
                        Some(BatchSlot::PlainDirect(_)) | Some(BatchSlot::Coalesced { .. }) | None => {}
                    }
                }
                match rescued_slot {
                    Some(RescuedLone::Archive { idx, mut buf, range, req_len }) => {
                        let job = &batch[idx];
                        let req = &job.request;
                        let foreground = read_is_foreground(mip_normal, job.class, job.into.as_ref());
                        // SAFETY: `job` holds a `QueuedRequest` ref on `File` (`plan_archive_slot` verified non-null file source).
                        let entry = &unsafe { &*req.source.cast::<Instance<File>>() }.state;
                        if let Some((ub, sector)) = entry.active_unbuffered_for(req_len, foreground) {
                            let read_started = std::time::Instant::now();
                            let outcome = hitch_phase(larp_gpu::hitch::DstoragePhase::Read, || {
                                stats::timed(Phase::Read, || {
                                    read_unbuffered_aligned_buf(
                                        entry,
                                        ub,
                                        sector,
                                        range.offset,
                                        &mut buf,
                                        range.len,
                                        range.head_skip + req_len,
                                        use_ioring,
                                    )
                                })
                            });
                            let read_us = read_started.elapsed().as_micros() as u64;
                            if matches!(outcome, Some(Ok(()))) {
                                batch_op_results.push(Ok(range.head_skip + req_len));
                                batch_slots[idx] = Some(BatchSlot::ArchiveAligned {
                                    buf,
                                    range,
                                    req_len,
                                    op: 0,
                                });
                                rescued_direct = Some((idx, read_us));
                                LARGE_ZLIB_DIRECT_HITS.fetch_add(1, Ordering::Relaxed);
                                LARGE_ZLIB_SOLO_RESCUE_HITS.fetch_add(1, Ordering::Relaxed);
                                if !use_ioring {
                                    LARGE_ZLIB_DIRECT_WIN32_HITS.fetch_add(1, Ordering::Relaxed);
                                }
                            } else {
                                scratch.give_aligned(buf, range.len);
                            }
                        } else {
                            scratch.give_aligned(buf, range.len);
                        }
                    }
                    Some(RescuedLone::Store { idx, loc, mut buf, range, len }) => {
                        if let Some((ub, sector)) = store::batch_nobuf_handle() {
                            let read_started = std::time::Instant::now();
                            let outcome = hitch_phase(larp_gpu::hitch::DstoragePhase::Read, || {
                                stats::timed(Phase::Read, || {
                                    read_store_nobuf_aligned_buf(
                                        ub,
                                        sector,
                                        range.offset,
                                        &mut buf,
                                        range.len,
                                        range.head_skip + len,
                                    )
                                })
                            });
                            let read_us = read_started.elapsed().as_micros() as u64;
                            if let Some(Ok(done)) = outcome {
                                batch_op_results.push(Ok(done));
                                batch_slots[idx] = Some(BatchSlot::StoreRecordAligned {
                                    loc,
                                    buf,
                                    range,
                                    len,
                                    op: 0,
                                });
                                rescued_direct = Some((idx, read_us));
                                store::note_nobuf_read();
                                LARGE_ZLIB_DIRECT_HITS.fetch_add(1, Ordering::Relaxed);
                                LARGE_ZLIB_SOLO_RESCUE_HITS.fetch_add(1, Ordering::Relaxed);
                                LARGE_ZLIB_STORE_RESCUE_HITS.fetch_add(1, Ordering::Relaxed);
                                if !use_ioring {
                                    LARGE_ZLIB_DIRECT_WIN32_HITS.fetch_add(1, Ordering::Relaxed);
                                }
                            } else {
                                scratch.give_aligned(buf, range.len);
                            }
                        } else {
                            scratch.give_aligned(buf, range.len);
                        }
                    }
                    None => {}
                }
            }
            }
        }

        // Single-job zero-copy `AlignedBuf` path for large `ZLIB` chunks (`>= 1 MiB` src,
        // `>= 4 MiB` dst, e.g. `0xcc0000`) when `LARP_DSTORAGE_PAR_LARGE` is enabled:
        // reads straight from `FILE_FLAG_NO_BUFFERING` (Win11 IoRing OR Win10/Win32
        // `FILE_FLAG_OVERLAPPED` `ReadFile`) into one warm thread-local/batch `AlignedBuf`
        // and feeds `libdeflate` directly, skipping `reuse::Slot` allocation and the
        // redundant `4..12 MiB` `memcpy` from `UNBUF_SCRATCH`.
        let mut single_read_us = 0u64;
        let mut single_direct_hit = false;
        let mut single_cache_skip = false;
        if par_large && batch.len() == 1 {
            let job = &batch[0];
            let req = &job.request;
            let req_len = req.source_size as usize;
            let mut single_store_hit = false;
            if par_large
                && store_zlib_enabled()
                && !store::check()
                && is_large_zlib_dst(req.options, req.destination_size as usize)
                && (req.options & (PAGE_DESTINATION | MEMORY_SOURCE) == 0)
                && !req.source.is_null()
                && !req.destination.is_null()
                && !should_skip_zlib_cache_io(zlib_ram_cache(), req, file_id(req))
                && let Some((ub, sector)) = store::batch_nobuf_handle()
                && let Some(wanted) = store_wanted(req, file_id(req))
                && let Some(loc) = stats::timed(Phase::Store, || wanted.find())
                && should_rescue_single_store_record(
                    par_large,
                    true,
                    false,
                    req.options,
                    req.destination_size as usize,
                    loc.record_len_usize(),
                )
                && let Some(range) =
                    align_unbuffered_range(loc.offset(), loc.record_len_usize(), sector)
                && let Some(mut buf) = scratch.take_aligned(range.len, sector)
            {
                let len = loc.record_len_usize();
                let read_started = std::time::Instant::now();
                let outcome = hitch_phase(larp_gpu::hitch::DstoragePhase::Read, || {
                    stats::timed(Phase::Read, || {
                        read_store_nobuf_aligned_buf(
                            ub,
                            sector,
                            range.offset,
                            &mut buf,
                            range.len,
                            range.head_skip + len,
                        )
                    })
                });
                single_read_us = read_started.elapsed().as_micros() as u64;
                if let Some(Ok(done)) = outcome {
                    batch_op_results.push(Ok(done));
                    batch_slots.push(Some(BatchSlot::StoreRecordAligned {
                        loc,
                        buf,
                        range,
                        len,
                        op: 0,
                    }));
                    single_direct_hit = true;
                    single_store_hit = true;
                    store::note_nobuf_read();
                    LARGE_ZLIB_DIRECT_HITS.fetch_add(1, Ordering::Relaxed);
                    LARGE_ZLIB_SOLO_RESCUE_HITS.fetch_add(1, Ordering::Relaxed);
                    LARGE_ZLIB_STORE_RESCUE_HITS.fetch_add(1, Ordering::Relaxed);
                    if !use_ioring {
                        LARGE_ZLIB_DIRECT_WIN32_HITS.fetch_add(1, Ordering::Relaxed);
                    }
                } else {
                    single_read_us = 0;
                    scratch.give_aligned(buf, range.len);
                }
            }
            if !single_store_hit
                && par_large_direct_eligible(
                par_large,
                batch.len(),
                req.options,
                req_len,
                req.destination_size as usize,
                !req.source.is_null() && !req.destination.is_null(),
            ) {
                if should_skip_zlib_cache_io(zlib_ram_cache(), req, file_id(req)) {
                    single_cache_skip = true;
                    if !use_ioring {
                        ZLIB_CACHE_NON_IORING_IO_SKIPPED.fetch_add(1, Ordering::Relaxed);
                    }
                } else if batch_needs_archive_read(req, job.into.as_ref()) {
                    let foreground = read_is_foreground(mip_normal, job.class, job.into.as_ref());
                    // SAFETY: `job` holds a `QueuedRequest` ref on `File`.
                    let entry = &unsafe { &*req.source.cast::<Instance<File>>() }.state;
                    if let Some((ub, sector)) = entry.active_unbuffered_for(req_len, foreground)
                        && let Some(range) = align_unbuffered_range(req.offset, req_len, sector)
                        && let Some(mut buf) = scratch.take_aligned(range.len, sector)
                    {
                        let read_started = std::time::Instant::now();
                        let outcome = hitch_phase(larp_gpu::hitch::DstoragePhase::Read, || {
                            stats::timed(Phase::Read, || {
                                read_unbuffered_aligned_buf(
                                    entry,
                                    ub,
                                    sector,
                                    range.offset,
                                    &mut buf,
                                    range.len,
                                    range.head_skip + req_len,
                                    use_ioring,
                                )
                            })
                        });
                        single_read_us = read_started.elapsed().as_micros() as u64;
                        if matches!(outcome, Some(Ok(()))) {
                            batch_op_results.push(Ok(range.head_skip + req_len));
                            batch_slots.push(Some(BatchSlot::ArchiveAligned {
                                buf,
                                range,
                                req_len,
                                op: 0,
                            }));
                            single_direct_hit = true;
                            LARGE_ZLIB_DIRECT_HITS.fetch_add(1, Ordering::Relaxed);
                            if !use_ioring {
                                LARGE_ZLIB_DIRECT_WIN32_HITS.fetch_add(1, Ordering::Relaxed);
                            }
                        } else {
                            scratch.give_aligned(buf, range.len);
                        }
                    }
                }
            }
        }

        // Phase 3: Decompress + write destinations for every job in the batch.
        // Under `LARP_UNIFIED_WORK_POOL=1`, fan out `>= 2` BC6H/BC7 BCPack jobs
        // across `global_pool::submit_bg`; under default mode (`LARP_DSTORAGE_PAR_LARGE!=0`),
        // fan out across the existing `bcpack::Pool` threads (with `InBcpackPoolGuard`
        // preventing recursive pool submission) so lanes/resolve/pack all run in parallel
        // with zero extra OS threads.
        done_now.clear();
        to_detile.clear();
        let was_batched = batch.len() > 1;
        let mut record_completed = |mut job: Job,
                                    result: Result<Served, HRESULT>,
                                    give_back: SlotGiveBack,
                                    decode_us: u64,
                                    read_us: u64,
                                    direct_aligned: bool,
                                    cache_skipped: bool| {
            let elapsed_us = decode_us.saturating_add(read_us);
            DSTORAGE_WAIT_US_TOTAL.fetch_add(elapsed_us, Ordering::Relaxed);
            DSTORAGE_WAIT_US_MAX.fetch_max(elapsed_us, Ordering::Relaxed);
            let is_large_zlib = is_large_zlib_dst(job.request.options, job.request.destination_size as usize);
            let mut true_decode_us = if matches!(result, Ok(Served::Decoded)) { decode_us } else { 0 };
            let mut stored_hit_us = if matches!(result, Ok(Served::Stored)) { decode_us } else { 0 };
            if is_large_zlib {
                (true_decode_us, stored_hit_us) =
                    record_large_zlib_latency(&result, decode_us, read_us, direct_aligned);
                if !direct_aligned {
                    LARGE_ZLIB_NON_DIRECT_REQS.fetch_add(1, Ordering::Relaxed);
                    let has_unbuf_probed = (job.request.options & (MEMORY_SOURCE | PAGE_DESTINATION) == 0)
                        && !job.request.source.is_null()
                        && {
                            // SAFETY: file-backed request holds a `QueuedRequest` ref until below.
                            let entry = &unsafe { &*job.request.source.cast::<Instance<File>>() }.state;
                            entry.active_unbuffered(job.request.source_size as usize).is_some()
                                && entry.is_unbuffered_probed()
                        };
                    match classify_large_zlib_non_direct(
                        cache_skipped,
                        job.request.options,
                        job.request.source_size as usize,
                        has_unbuf_probed,
                    ) {
                        NonDirectReason::SmallSrc => LARGE_ZLIB_ND_SMALL_SRC.fetch_add(1, Ordering::Relaxed),
                        NonDirectReason::CacheSkip => LARGE_ZLIB_ND_CACHE_SKIP.fetch_add(1, Ordering::Relaxed),
                        NonDirectReason::NoUnbuf => LARGE_ZLIB_ND_NO_UNBUF.fetch_add(1, Ordering::Relaxed),
                        NonDirectReason::Other => LARGE_ZLIB_ND_OTHER.fetch_add(1, Ordering::Relaxed),
                    };
                }
                if elapsed_us >= 20_000
                    && LARGE_ZLIB_SLOW_LOGS.fetch_add(1, Ordering::Relaxed)
                        < LARGE_ZLIB_SLOW_DIAG_LIMIT
                {
                    let path = if job.request.options & MEMORY_SOURCE != 0 {
                        "(memory)"
                    } else {
                        source_path(&job.request)
                    };
                    tracing::info!(
                        path,
                        offset = job.request.offset,
                        source_size = job.request.source_size,
                        destination_size = job.request.destination_size,
                        options = format_args!("{:#x}", job.request.options),
                        class = job.class,
                        batched = was_batched,
                        direct_aligned,
                        read_ms = read_us / 1000,
                        decode_ms = true_decode_us / 1000,
                        stored_ms = stored_hit_us / 1000,
                        total_ms = elapsed_us / 1000,
                        served = ?result.as_ref().ok(),
                        "dstorage: large zlib slow request breakdown (sample)"
                    );
                }
            }
            if elapsed_us >= 100_000 {
                let elapsed_ms = elapsed_us / 1000;
                larp_gpu::watchdog::io_slow(elapsed_ms);
                let slow_n = DSTORAGE_SLOW_COUNT.fetch_add(1, Ordering::Relaxed) + 1;
                let path = if job.request.options & MEMORY_SOURCE != 0 {
                    "(memory)"
                } else {
                    source_path(&job.request)
                };
                if elapsed_ms >= 5_000 {
                    tracing::warn!(
                        path,
                        elapsed_ms,
                        "dstorage: severe storage stall (>=5 s; check System Event Log iaStorVD/stornvme 129/153; bisect with LARP_DSTORAGE_IORING=0 or LARP_DSTORAGE_STORE_ZLIB=0)"
                    );
                }
                tracing::warn!(
                    path,
                    offset = job.request.offset,
                    source_size = job.request.source_size,
                    destination_size = job.request.destination_size,
                    options = format_args!("{:#x}", job.request.options),
                    class = job.class,
                    batched = was_batched,
                    direct_aligned,
                    is_bcpack = (job.request.options & BCPACK) != 0,
                    read_ms = read_us / 1000,
                    decode_ms = true_decode_us / 1000,
                    stored_ms = stored_hit_us / 1000,
                    elapsed_ms = elapsed_us / 1000,
                    served = ?result.as_ref().ok(),
                    slow_n,
                    "dstorage: slow request (>=100 ms) breakdown"
                );
            }
            match give_back {
                SlotGiveBack::Retained(v, used_len) => scratch.give_retained(v, used_len),
                SlotGiveBack::Aligned(buf, used_len) => scratch.give_aligned(buf, used_len),
                SlotGiveBack::None => {}
            }
            if matches!(job.into, Some(Destination::Buffer(_))) {
                let into = job.into.take().unwrap();
                to_detile.push((job, into, result));
            } else {
                if let Some(into) = job.into.take() {
                    larp_gpu::mips::landed(into, result.is_ok());
                }
                stats::finished(&job.request, *result.as_ref().unwrap_or(&Served::Failed));
                job.request.release_file();
                done_now.push((job, result));
            }
        };
        let parallel_eligible = if batch.len() >= 2 && (unified_on || par_large) {
            batch
                .iter()
                .enumerate()
                .filter(|(idx, job)| {
                    is_parallel_bcpack_job(job, batch_slots.get(*idx).and_then(Option::as_ref))
                })
                .count()
        } else {
            0
        };
        let pool_for_batch = if !unified_on && par_large && parallel_eligible >= 2 {
            bcpack_helpers()
        } else {
            None
        };
        let mode = bcpack_batch_mode(
            par_large,
            unified_on,
            pool_for_batch.is_some(),
            batch.len(),
            parallel_eligible,
        );
        if mode != BcpackBatchMode::Serial {
            let mut parallel_items: Vec<(Job, Option<BatchSlot>, Arc<Vec<Result<usize, HRESULT>>>, bool)> =
                Vec::with_capacity(parallel_eligible);
            let mut serial_items: Vec<(usize, Job, Option<BatchSlot>, bool)> =
                Vec::with_capacity(batch.len() - parallel_eligible);
            let op_results = Arc::new(batch_op_results.clone());
            for (idx, job) in batch.drain(..).enumerate() {
                let slot = batch_slots.get_mut(idx).and_then(Option::take);
                let skipped = batch_cache_skipped.get(idx).copied().unwrap_or(false);
                if is_parallel_bcpack_job(&job, slot.as_ref()) {
                    parallel_items.push((job, slot, Arc::clone(&op_results), skipped));
                } else {
                    serial_items.push((idx, job, slot, skipped));
                }
            }
            let done_parallel = match mode {
                BcpackBatchMode::Unified => {
                    let max_helpers = unified_bg_workers(
                        larp_gpu::cpus::usable(),
                        larp_gpu::cpus::this_pc().fast_cores,
                    )
                    .saturating_sub(1)
                    .max(1);
                    run_parallel_bcpack_batch(
                        parallel_items,
                        max_helpers,
                        |f| larp_gpu::gpu_decomp::global_pool::submit_bg(f),
                        move |(job, slot, ops, skipped)| {
                            let (result, give_back, elapsed_us) = execute_batch_slot(
                                &job,
                                slot,
                                &ops,
                                &[],
                                mip_normal,
                                skipped,
                                !use_ioring,
                            );
                            (job, result, give_back, elapsed_us)
                        },
                    )
                }
                BcpackBatchMode::BcpackPool => run_parallel_bcpack_batch_with_pool(
                    pool_for_batch.expect("BcpackPool mode requires pool"),
                    parallel_items,
                    move |(job, slot, ops, skipped)| {
                        let (result, give_back, elapsed_us) = execute_batch_slot(
                            &job,
                            slot,
                            &ops,
                            &[],
                            mip_normal,
                            skipped,
                            !use_ioring,
                        );
                        (job, result, give_back, elapsed_us)
                    },
                ),
                BcpackBatchMode::Serial => unreachable!(),
            };
            for (idx, job, slot, skipped) in serial_items {
                stats::started(job.queued);
                let direct_aligned = matches!(
                    slot.as_ref(),
                    Some(
                        BatchSlot::ArchiveAligned { .. }
                            | BatchSlot::StoreRecordAligned { .. }
                            | BatchSlot::StoreDirect { .. }
                    )
                );
                let read_us = match rescued_direct {
                    Some((ri, us)) if ri == idx => us,
                    _ => 0,
                };
                let (result, give_back, elapsed_us) = execute_batch_slot(
                    &job,
                    slot,
                    &batch_op_results,
                    &coalesced_bufs,
                    mip_normal,
                    skipped,
                    !use_ioring,
                );
                record_completed(job, result, give_back, elapsed_us, read_us, direct_aligned, skipped);
            }
            for finished in done_parallel.into_iter().flatten() {
                let (job, result, give_back, elapsed_us) = finished;
                stats::started(job.queued);
                record_completed(job, result, give_back, elapsed_us, 0, false, false);
            }
        } else {
            if parallel_eligible >= 2 && par_large {
                PAR_BCPACK_FALLBACKS.fetch_add(1, Ordering::Relaxed);
            }
            for (idx, job) in batch.drain(..).enumerate() {
                stats::started(job.queued);
                let slot = batch_slots.get_mut(idx).and_then(Option::take);
                let mut cache_skipped = single_cache_skip
                    || batch_cache_skipped.get(idx).copied().unwrap_or(false);
                let direct_aligned = single_direct_hit
                    || matches!(
                        slot.as_ref(),
                        Some(
                            BatchSlot::ArchiveAligned { .. }
                                | BatchSlot::StoreRecordAligned { .. }
                                | BatchSlot::StoreDirect { .. }
                        )
                    );
                // Keep priority shield strictly scoped to a single eligible,
                // non-tiny, uncached job on a primary reader (`!burst && reader < 2`).
                // Always drop before any contended lock, detile push, or diagnostics mutex.
                let shield_candidate = shield_on
                    && !was_batched
                    && !cache_skipped
                    && !(fast_only && is_bulk_request(&job.request))
                    && shield::eligible(shield_burst, shield_reader, &job);
                if shield_candidate
                    && slot.is_none()
                    && should_skip_zlib_cache_io(zlib_ram_cache(), &job.request, file_id(&job.request))
                {
                    cache_skipped = true;
                    if !use_ioring {
                        ZLIB_CACHE_NON_IORING_IO_SKIPPED.fetch_add(1, Ordering::Relaxed);
                    }
                }
                let protection = (shield_candidate && !cache_skipped).then(shield::raise);
                let (result, give_back, elapsed_us) = execute_batch_slot(
                    &job,
                    slot,
                    &batch_op_results,
                    &coalesced_bufs,
                    mip_normal,
                    cache_skipped,
                    !use_ioring,
                );
                drop(protection);
                let read_us = match rescued_direct {
                    Some((ri, us)) if ri == idx => us,
                    _ => single_read_us,
                };
                record_completed(job, result, give_back, elapsed_us, read_us, direct_aligned, cache_skipped);
            }
        }
        for cb in coalesced_bufs.drain(..) {
            match cb.backing {
                CoalescedBacking::Retained(buf) => scratch.give_retained(buf, cb.span),
                CoalescedBacking::Aligned { buf, range } => scratch.give_aligned(buf, range.len),
            }
        }
        maybe_log_stage0_stats();

        // Phase 4: Push detile tasks in ONE unlocked batch (zeroing their
        // `job.staging` into `detile_staging`), then let the top of the next
        // iteration finish `done_now`, release `detile_staging`, and pop the
        // next batch inside ONE single `scheduler.lock()` acquisition!
        if !to_detile.is_empty() {
            detile_staging = enqueue_detile_batch(scheduler, &mut to_detile);
        }
        scratch.after_batch();
        scratch::after_job();
    }
}

/// `E_FAIL`: a request whose work panicked.
const E_FAIL: HRESULT = 0x8000_4005_u32 as i32;

/// Runs a request's work under `catch_unwind` so a panic fails only that
/// request with `E_FAIL` instead of unwinding the worker and hanging the title.
fn caught(request: &Request, run: impl FnOnce() -> Result<Served, HRESULT>) -> Result<Served, HRESULT> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(run)).unwrap_or_else(|panic| {
        let why = panic
            .downcast_ref::<&str>()
            .map(|s| (*s).to_owned())
            .or_else(|| panic.downcast_ref::<String>().cloned())
            .unwrap_or_else(|| "a panic".to_owned());
        Err(fail(request, E_FAIL, &format!("the request's work panicked: {why}")))
    })
}

#[inline]
fn ranges_overlap(a: (usize, usize), b: (usize, usize)) -> bool {
    a.1 > 0 && b.1 > 0 && a.0 < b.0.saturating_add(b.1) && b.0 < a.0.saturating_add(a.1)
}

#[inline]
fn conflicts_with_running(l: &Lane, req: &QueuedRequest) -> bool {
    if l.running.is_empty() {
        return false;
    }
    let dst = req.address_destination();
    let mem_src = if (req.options & MEMORY_SOURCE != 0) && !req.source.is_null() && req.source_size > 0 {
        Some((req.source as usize, req.source_size as usize))
    } else {
        None
    };
    if dst.is_none() && mem_src.is_none() {
        return false;
    }
    l.running.values().flatten().any(|&running_dst| {
        dst.is_some_and(|d| ranges_overlap(d, running_dst))
            || mem_src.is_some_and(|s| ranges_overlap(s, running_dst))
    })
}

fn drop_unrun_command(command: Command) {
    if let Command::Read(_, Some(into)) = command {
        larp_gpu::mips::landed(into, false);
    }
}

/// Express-lane ceilings for small UI/Scaleform (`<=256 KiB`) and radar/minimap
/// (`<=64 KiB`) reads so they preempt bulk world-texture bursts inside the same
/// lane without violating in-order status completion.
const EXPRESS_MAX_BYTES: u32 = 256 << 10;
const EXPRESS_SMALL_MIP_BYTES: u32 = 64 << 10;
const EXPRESS_SCAN_WINDOW: usize = 16;
/// Deeper scan window exclusively for dedicated `dstorage-fast-*` workers so
/// `costliest_first` sorting huge BCPack textures to the head of a batch never
/// hides trailing Express / non-bulk reads (map, animations, UI, small entities)
/// from the fast lane while still checking WAW/RAW/WAR against every earlier read.
const FAST_LANE_SCAN_WINDOW: usize = 256;
/// Staging headroom reserved for Express reads while bulk world reads run.
const EXPRESS_STAGING_RESERVE: u64 = 8 << 20;

#[inline]
fn is_express_read(request: &Request, has_mip_dest: bool) -> bool {
    let size = request.destination_size.max(request.source_size);
    if size <= EXPRESS_SMALL_MIP_BYTES {
        return true;
    }
    size <= EXPRESS_MAX_BYTES && (!has_mip_dest || (request.options & BCPACK) == 0)
}

#[inline]
fn memory_source_range(req: &Request) -> Option<(usize, usize)> {
    if (req.options & MEMORY_SOURCE != 0) && !req.source.is_null() && req.source_size > 0 {
        Some((req.source as usize, req.source_size as usize))
    } else {
        None
    }
}

#[inline]
fn requests_conflict(earlier: &QueuedRequest, later: &QueuedRequest) -> bool {
    let e_dst = earlier.address_destination();
    let l_dst = later.address_destination();
    let e_src = memory_source_range(earlier);
    let l_src = memory_source_range(later);
    (match (e_dst, l_dst) {
        (Some(a), Some(b)) => ranges_overlap(a, b),
        _ => false,
    }) || (match (e_dst, l_src) {
        (Some(a), Some(b)) => ranges_overlap(a, b),
        _ => false,
    }) || (match (e_src, l_dst) {
        (Some(a), Some(b)) => ranges_overlap(a, b),
        _ => false,
    })
}

impl Lanes {
    /// Finds the highest-priority non-overlapping Express-eligible read within
    /// the scan window (`EXPRESS_SCAN_WINDOW` for bulk workers, `FAST_LANE_SCAN_WINDOW`
    /// for dedicated `fast_only` workers so `costliest_first` bulk heads never
    /// starve trailing urgent reads) without breaking WAW/RAW/WAR ordering
    /// against earlier queued or running reads.
    fn pick_express(&self, fast_only: bool, saw_blocked: &mut bool) -> Option<(u64, usize)> {
        let window = if fast_only {
            FAST_LANE_SCAN_WINDOW
        } else {
            EXPRESS_SCAN_WINDOW
        };
        let mut best: Option<(std::cmp::Reverse<usize>, u64, u64, u64, usize)> = None;
        for (&id, lane) in &self.lanes {
            let scan = lane.reads.len().min(window);
            for pos in 0..scan {
                let (seq, ref req, _, ref into) = lane.reads[pos];
                if fast_only && is_bulk_request(req) {
                    continue;
                }
                if !is_express_read(req, into.is_some()) {
                    continue;
                }
                let staging = staging_bytes(req);
                if self.staged > 0 && self.staged.saturating_add(staging) > self.staging {
                    *saw_blocked = true;
                    continue;
                }
                if conflicts_with_running(lane, req)
                    || (0..pos).any(|i| requests_conflict(&lane.reads[i].1, req))
                {
                    *saw_blocked = true;
                    continue;
                }
                let rank = (std::cmp::Reverse(lane.class), self.clock[lane.class], seq);
                let replace = best.is_none_or(|(bc, bclk, bseq, _, _)| rank < (bc, bclk, bseq));
                if replace {
                    best = Some((rank.0, rank.1, rank.2, id, pos));
                }
                break;
            }
        }
        best.map(|(_, _, _, id, pos)| (id, pos))
    }

    /// Fallback scan for dedicated `fast_only` workers when no Express read is
    /// ready: locates the highest-priority non-conflicting non-bulk read within
    /// [`FAST_LANE_SCAN_WINDOW`] past leading bulk reads while respecting
    /// `bulk_limit` (`EXPRESS_STAGING_RESERVE`) and WAW/RAW/WAR hazards.
    fn pick_fast_non_bulk(&self, bulk_limit: u64, saw_blocked: &mut bool) -> Option<(u64, usize)> {
        let clock = self.clock;
        let staged = self.staged;
        let staging = self.staging;
        let oldest = self.oldest;
        let barrier_prio = self.barrier_prio;
        let mut best: Option<((u64, usize, u64, u64), u64, usize)> = None;
        for (&id, lane) in &self.lanes {
            let scan = lane.reads.len().min(FAST_LANE_SCAN_WINDOW);
            for pos in 0..scan {
                let (seq, ref req, _, ref into) = lane.reads[pos];
                if is_bulk_request(req) {
                    continue;
                }
                let bytes = staging_bytes(req);
                let limit = if is_express_read(req, into.is_some()) || bytes == 0 {
                    staging
                } else {
                    bulk_limit
                };
                if staged > 0 && staged.saturating_add(bytes) > limit {
                    *saw_blocked = true;
                    continue;
                }
                if conflicts_with_running(lane, req)
                    || (0..pos).any(|i| requests_conflict(&lane.reads[i].1, req))
                {
                    *saw_blocked = true;
                    continue;
                }
                // Order realtime (class 3) queues FIFO by submission sequence when `barrier_prio`
                // is active so the title's 16-slot streaming ring drains in retirement order
                // (`01-vodka e06be485`; `LARP_DSTORAGE_BARRIER_PRIO=0` reverts).
                let within = if oldest || (barrier_prio && lane.class == 3) {
                    0
                } else {
                    lane.clock
                };
                let rank = (clock[lane.class], lane_tie_order(lane.class, urgent_roads_first()), within, seq);
                if best.is_none_or(|(b, _, _)| rank < b) {
                    best = Some((rank, id, pos));
                }
                break;
            }
        }
        best.map(|(_, id, pos)| (id, pos))
    }

    // Only lane fronts can move. Reads behind the first status do not help it
    // complete. Any other polled class-3 lane is a synchronous packfile read
    // and runs immediately without blocking behind the ordinary winner (#3791).
    fn polled_realtime(&self, winner: u64, fits: impl Fn(u64) -> bool) -> Option<u64> {
        let (_, _, id) = self
            .lanes
            .iter()
            .filter_map(|(&id, lane)| {
                if lane.class != 3 || id == winner {
                    return None;
                }
                let (seq, request, ..) = lane.reads.front()?;
                let (barrier, status) = lane.statuses.front()?;
                if seq >= barrier
                    || conflicts_with_running(lane, request)
                    || !fits(staging_bytes(request))
                {
                    return None;
                }
                Some((status.first_poll()?, *seq, id))
            })
            .min()?;
        Some(id)
    }

    /// Starts the next read: prefers non-overlapping Express UI/minimap reads
    /// within the lane scan window (backed by [`EXPRESS_STAGING_RESERVE`]),
    /// otherwise selects the class with the least virtual time, from its oldest
    /// batch (`oldest`) or least-bytes lane (`fair`), preserving ButterCream's
    /// split-lane `fast_only` isolation and bounded `MAX_HOL_BYPASS` when the
    /// winning read temporarily exceeds remaining staging space.
    #[cfg(test)]
    fn start(&mut self, fast_only: bool) -> Option<Job> {
        self.start_inner(fast_only, false, false)
    }

    fn start_inner(
        &mut self,
        fast_only: bool,
        stop_before_large_zlib: bool,
        allow_fast_steal_bulk: bool,
    ) -> Option<Job> {
        if let Some(blocked) = self.blocked {
            let still_front = self
                .lanes
                .get(&blocked.lane)
                .and_then(|l| l.reads.front())
                .is_some_and(|(seq, ..)| *seq == blocked.seq);
            if !still_front {
                self.blocked = None;
            }
        }

        let staging = self.staging;
        let bulk_limit = staging.saturating_sub(EXPRESS_STAGING_RESERVE).max(staging / 2);
        let mut saw_blocked = false;
        let mut clear_blocked_for_fit = false;
        let mut inc_bypass = false;
        let mut barrier_override = None;
        let mut reset_barrier_overrides = false;
        let mut from_express = false;
        let mut from_fast_non_bulk = false;
        let mut from_fast_steal = false;
        let (id, pos, arrival_floor) = if let Some((id, pos)) = self.pick_express(fast_only, &mut saw_blocked) {
            from_express = true;
            (id, pos, None)
        } else if fast_only && let Some((id, pos)) = self.pick_fast_non_bulk(bulk_limit, &mut saw_blocked) {
            from_fast_non_bulk = true;
            (id, pos, None)
        } else if fast_only && !allow_fast_steal_bulk {
            if saw_blocked {
                self.starved = true;
            }
            return None;
        } else {
            from_fast_steal = fast_only;
            let clock = self.clock;
            let staged = self.staged;
            let oldest = self.oldest;
            let barrier_prio = self.barrier_prio;
            let urgent = urgent_roads_first();
            let key = |l: &Lane, seq: u64| {
                // Order realtime (class 3) queues FIFO by submission sequence when `barrier_prio`
                // is active so the title's 16-slot streaming ring drains in retirement order
                // (`01-vodka e06be485`; `LARP_DSTORAGE_BARRIER_PRIO=0` reverts).
                let within = if oldest || (barrier_prio && l.class == 3) {
                    0
                } else {
                    l.clock
                };
                // On virtual-clock ties (boot/idle wake), higher priority class wins
                // (Realtime=3 > High=2 > Normal=1 > Low=0; `LARP_DSTORAGE_URGENT_ROADS=0` reverts).
                (clock[l.class], lane_tie_order(l.class, urgent), within, seq)
            };
            let fits = |bytes: u64, req: &Request, has_mip: bool| {
                let limit = if is_express_read(req, has_mip) || bytes == 0 {
                    staging
                } else {
                    bulk_limit
                };
                staged == 0 || staged.saturating_add(bytes) <= limit
            };
            let winner = self
                .lanes
                .iter()
                .filter_map(|(&id, l)| {
                    let (seq, req, _, into) = l.reads.front()?;
                    if conflicts_with_running(l, req) {
                        saw_blocked = true;
                        return None;
                    }
                    Some((key(l, *seq), id, *seq, staging_bytes(req), is_express_read(req, into.is_some())))
                })
                .min_by_key(|&(k, _, _, _, _)| k);
            let Some((_, winner_id, winner_seq, winner_staging, winner_express)) = winner else {
                if saw_blocked {
                    self.starved = true;
                }
                return None;
            };
            let winner_limit = if winner_express || winner_staging == 0 { staging } else { bulk_limit };
            let winner_fits = staged == 0 || staged.saturating_add(winner_staging) <= winner_limit;

            let (ordinary_id, winner_overridden) = if winner_fits {
                if self.blocked.is_some_and(|b| b.seq == winner_seq) {
                    clear_blocked_for_fit = true;
                }
                (winner_id, false)
            } else {
                let bypasses = self.blocked.map_or(0, |b| b.bypasses);
                if self.blocked.is_none_or(|b| b.seq != winner_seq) {
                    self.blocked = Some(BlockedWinner {
                        lane: winner_id,
                        seq: winner_seq,
                        bypasses,
                    });
                }
                if bypasses >= MAX_HOL_BYPASS {
                    self.starved = true;
                    stats::refused();
                    larp_gpu::hitch::record_dstorage_refusal();
                    return None;
                }
                let Some(bypass_id) = self
                    .lanes
                    .iter()
                    .filter_map(|(&id, l)| {
                        let (seq, req, _, into) = l.reads.front()?;
                        (!conflicts_with_running(l, req)
                            && fits(staging_bytes(req), req, into.is_some()))
                            .then_some((key(l, *seq), id))
                    })
                    .min_by_key(|&(k, _)| k)
                    .map(|(_, id)| id)
                else {
                    self.starved = true;
                    stats::refused();
                    larp_gpu::hitch::record_dstorage_refusal();
                    return None;
                };
                inc_bypass = true;
                (bypass_id, true)
            };
            let mut id = ordinary_id;
            let mut arrival_floor = None;
            if self.barrier_prio && !winner_overridden {
                // Allow a polled realtime (class 3) lane to overtake either another
                // class-3 queue or a lower-class background winner up to
                // `MAX_BARRIER_OVERRIDES` times without starving lower lanes
                // (`NS3-9.4` / `20-tequila 6e7e433b`).
                if let Some((win_class, ordinary_clock)) =
                    self.lanes.get(&id).map(|l| (l.class, l.clock))
                {
                    if self.barrier_overrides < MAX_BARRIER_OVERRIDES
                        && let Some(candidate) = self.polled_realtime(id, |bytes| {
                            staged == 0 || staged.saturating_add(bytes) <= staging
                        })
                    {
                        id = candidate;
                        if win_class == 3 {
                            arrival_floor = Some(ordinary_clock);
                        } else {
                            arrival_floor = Some(self.lane_now[3]);
                        }
                        barrier_override = Some(candidate);
                    } else {
                        reset_barrier_overrides = true;
                    }
                }
            }
            (id, 0, arrival_floor)
        };
        if stop_before_large_zlib
            && self
                .lanes
                .get(&id)
                .and_then(|l| l.reads.get(pos))
                .is_some_and(|(_, req, _, _)| {
                    is_large_solo_zlib(req)
                        || ((req.options & (ZLIB | BCPACK) == ZLIB)
                            && (req.destination_size as usize) >= LARGE_ZLIB_DST_BYTES)
                })
        {
            SOLO_PRECHECK_SPLITS.fetch_add(1, Ordering::Relaxed);
            return None;
        }
        if clear_blocked_for_fit {
            self.blocked = None;
        }
        if inc_bypass && let Some(blocked) = &mut self.blocked {
            blocked.bypasses += 1;
        }
        if let Some(candidate) = barrier_override {
            self.barrier_overrides += 1;
            notice::barrier_override(candidate);
        } else if reset_barrier_overrides {
            self.barrier_overrides = 0;
        }
        let lane = self.lanes.get_mut(&id)?;
        let class = lane.class;
        if barrier_override.is_some() || ((from_express || from_fast_non_bulk) && pos > 0) {
            URGENT_READS_OVERTOOK.fetch_add(1, Ordering::Relaxed);
        }
        if !from_express && self.barrier_prio && class == 3 && barrier_override.is_none() {
            CLASS3_FIFO_PICKS.fetch_add(1, Ordering::Relaxed);
        }
        let (seq, request, queued, into) = if pos == 0 {
            lane.reads.pop_front()?
        } else {
            lane.reads.remove(pos)?
        };
        if from_fast_steal {
            FAST_BULK_STEALS.fetch_add(1, Ordering::Relaxed);
        }
        if pos == 0 && self.blocked.is_some_and(|b| b.seq == seq) {
            self.blocked = None;
        }
        let staging = staging_bytes(&request);
        lane.running.insert(seq, request.address_destination());
        self.staged += staging;
        let size = u64::from(request.destination_size.max(request.source_size)).max(1);
        self.now = self.clock[class];
        self.clock[class] += size * COST[class];
        self.lane_now[class] = arrival_floor.unwrap_or(lane.clock);
        lane.clock += size;
        Some(Job {
            lane: id,
            seq,
            class,
            request,
            into,
            staging,
            queued,
            aged: false,
        })
    }

    /// Pops up to `max_batch` non-conflicting eligible jobs in ONE lock
    /// acquisition, bounded by `WORK_BATCH_MAX_SRC_BYTES`, `max_bcpack_dst`,
    /// and (under `LARP_DSTORAGE_PAR_LARGE!=0`) `max_zlib_dst` so no single
    /// worker hoards medium/large BCPack or `0xcc0000` ZLIB decodes from peers.
    #[cfg(test)]
    fn start_batch(&mut self, fast_only: bool, max_batch: usize, out: &mut Vec<Job>) {
        self.start_batch_with_limits(fast_only, max_batch, par_large_enabled(), false, out);
    }

    #[cfg(test)]
    fn start_batch_with_limits(
        &mut self,
        fast_only: bool,
        max_batch: usize,
        par_large: bool,
        unified_installed: bool,
        out: &mut Vec<Job>,
    ) {
        self.start_batch_with_policy(fast_only, max_batch, par_large, unified_installed, false, out);
    }

    fn start_batch_with_policy(
        &mut self,
        fast_only: bool,
        max_batch: usize,
        par_large: bool,
        unified_installed: bool,
        allow_fast_steal_bulk: bool,
        out: &mut Vec<Job>,
    ) {
        self.start_batch_with_policy_ex(
            fast_only,
            max_batch,
            par_large,
            unified_installed,
            allow_fast_steal_bulk,
            true,
            out,
        );
    }

    fn start_batch_with_policy_ex(
        &mut self,
        fast_only: bool,
        max_batch: usize,
        par_large: bool,
        unified_installed: bool,
        allow_fast_steal_bulk: bool,
        coalesce_large: bool,
        out: &mut Vec<Job>,
    ) {
        let (max_src, max_bcpack_dst, max_zlib_dst) = start_batch_limits(par_large, unified_installed);
        let mut bytes = 0u64;
        let mut bcpack_dst = 0u64;
        let mut zlib_dst = 0u64;
        let mut has_heavy_job = false;
        for _ in 0..max_batch.max(1) {
            // Under `par_large`, coalesce small plain/ZLIB reads with one large ZLIB
            // read ONLY when IoRing (`coalesce_large=true`) can submit them in a
            // single `ArchiveAligned` `SubmitIoRing`. On Win10 (`coalesce_large=false`),
            // split BEFORE popping a large ZLIB job whenever `out` is non-empty so
            // large chunks still hit the solo Win32 direct `AlignedBuf` path.
            let stop_before_large_zlib =
                par_large && (has_heavy_job || (!coalesce_large && !out.is_empty()));
            let Some(job) =
                self.start_inner(fast_only, stop_before_large_zlib, allow_fast_steal_bulk)
            else {
                break;
            };
            let solo_zlib = par_large && is_large_solo_zlib(&job.request);
            let src_sz = u64::from(job.request.source_size);
            let opts = job.request.options;
            if (opts & BCPACK) != 0 {
                bcpack_dst = bcpack_dst.saturating_add(u64::from(job.request.destination_size));
                has_heavy_job = true;
            } else if (opts & ZLIB) != 0 {
                zlib_dst = zlib_dst.saturating_add(u64::from(job.request.destination_size));
                if zlib_dst >= LARGE_ZLIB_DST_BYTES as u64 {
                    has_heavy_job = true;
                }
            }
            if solo_zlib {
                has_heavy_job = true;
            }
            bytes = bytes.saturating_add(src_sz);
            out.push(job);
            // BCPack textures and multi-MiB ZLIB chunks (`0xcc0000` = 12.75 MiB)
            // take milliseconds of CPU decode; break immediately after pushing one
            // large ZLIB job or hitting cumulative caps so peer workers grab the next
            // heavy chunk immediately while trailing reads remain unblocked.
            if solo_zlib
                || bcpack_dst >= max_bcpack_dst
                || zlib_dst >= max_zlib_dst
                || bytes >= max_src
            {
                break;
            }
        }
    }

    fn finish_into(&mut self, job: &Job, result: Result<(), HRESULT>, wakes: &mut Vec<usize>) {
        self.staged -= job.staging;
        if let Some(lane) = self.lanes.get_mut(&job.lane) {
            if let Some(dest) = lane.running.remove(&job.seq) {
                self.destinations.remove(dest);
            }
            if let Err(hr) = result {
                lane.failures.insert(job.seq, hr);
            }
            lane.flush_into(wakes);
            lane.sync_submitted_count();
        }
    }

    #[cfg(test)]
    fn finish(&mut self, job: &Job, result: Result<(), HRESULT>) {
        let mut wakes = Vec::new();
        self.finish_into(job, result, &mut wakes);
        wake_status_addrs(&mut wakes);
    }

    /// Moves a queue's enqueued commands (both COM-local and lane-buffered)
    /// to the workers (on the title's Submit, or because the queue fills),
    /// returning per-class read counts submitted and collecting any
    /// immediately-flushed status addresses into `wakes`.
    fn submit_into_counted(&mut self, id: u64, wakes: &mut Vec<usize>) -> SubmitWake {
        // Drain COM-local unsubmitted batch first so all 4,095 enqueue calls
        // amortize into this single `scheduler.lanes` acquisition!
        let drained_local = self.lanes.get(&id).map(|l| {
            let mut local = l.local.lock().unwrap_or_else(|e| e.into_inner());
            std::mem::take(&mut local.commands)
        });
        if let Some(local_cmds) = drained_local {
            if !local_cmds.is_empty() {
                let Lanes { lanes: queues, destinations, .. } = self;
                if let Some(lane) = queues.get_mut(&id) {
                    lane.unsubmitted.reserve(local_cmds.len());
                    for cmd in local_cmds {
                        if let Command::Read(r, _) = &cmd {
                            destinations.add(r.address_destination());
                        }
                        lane.unsubmitted.push(cmd);
                    }
                }
            }
        }
        let Some(class) = self.lanes.get(&id).map(|l| l.class) else {
            return SubmitWake::default();
        };
        // A class that had nothing waiting starts from now, not from the
        // credit it left behind.
        if !self
            .lanes
            .values()
            .any(|l| l.class == class && !l.reads.is_empty())
        {
            self.clock[class] = self.clock[class].max(self.now);
        }
        let Some(lane) = self.lanes.get_mut(&id) else {
            return SubmitWake::default();
        };
        if lane.reads.is_empty() {
            lane.clock = lane.clock.max(self.lane_now[class]);
        }
        let now = Stamp::now();
        let oldest = self.oldest;
        let mut batch = lane.reads.len();
        let costliest_first = |reads: &mut VecDeque<Waiting>, from: usize| {
            if oldest && reads.len() - from > 1 {
                reads.make_contiguous()[from..]
                    .sort_by_key(|(_, r, ..)| std::cmp::Reverse(cost(r)));
            }
        };
        let mut added = SubmitWake::default();
        for command in std::mem::take(&mut lane.unsubmitted) {
            let seq = self.next_seq;
            self.next_seq += 1;
            match command {
                Command::Read(request, into) => {
                    if is_bulk_request(&request) {
                        added.bulk_added += 1;
                    } else {
                        added.fast_added += 1;
                    }
                    lane.reads.push_back((seq, request, now, into));
                }
                Command::Status(mut status) => {
                    costliest_first(&mut lane.reads, batch);
                    batch = lane.reads.len();
                    status.submitted = now;
                    lane.statuses.push_back((seq, status));
                }
            }
        }
        costliest_first(&mut lane.reads, batch);
        lane.flush_into(wakes);
        lane.sync_submitted_count();
        let depth = self.lanes.values().map(|l| l.reads.len()).sum();
        stats::depth(depth);
        larp_gpu::hitch::record_dstorage_depth(depth as u64);
        if notice::queue_clock_active() {
            let oldest = (depth > 0).then(std::time::Instant::now);
            notice::publish_oldest(oldest);
        }
        added
    }

    #[cfg(test)]
    fn submit(&mut self, id: u64) {
        let mut wakes = Vec::new();
        let _ = self.submit_into_counted(id, &mut wakes);
        wake_status_addrs(&mut wakes);
    }
}

impl Lane {
    fn new(priority: i8, capacity: u16) -> Lane {
        Lane {
            class: priority.clamp(-1, 2).wrapping_add(1) as usize,
            capacity: usize::from(capacity),
            clock: 0,
            local: Arc::new(Mutex::new(LocalQueue {
                commands: Vec::new(),
                closed: false,
            })),
            submitted_entries: Arc::new(AtomicUsize::new(0)),
            unsubmitted: Vec::new(),
            reads: VecDeque::new(),
            statuses: VecDeque::new(),
            running: BTreeMap::new(),
            failures: BTreeMap::new(),
            closed: false,
        }
    }

    #[inline]
    fn sync_submitted_count(&self) {
        let count = self.unsubmitted.len() + self.reads.len() + self.statuses.len() + self.running.len();
        self.submitted_entries.store(count, Ordering::Relaxed);
    }

    /// Requests and status entries held, submitted or not (including COM-local batch).
    fn entries(&self) -> usize {
        let local_len = self.local.lock().unwrap_or_else(|e| e.into_inner()).commands.len();
        local_len + self.unsubmitted.len() + self.reads.len() + self.statuses.len() + self.running.len()
    }

    fn local_meets_dest(&self, at: usize, len: usize) -> bool {
        let query = (at, len.max(1));
        let local = self.local.lock().unwrap_or_else(|e| e.into_inner());
        local.commands.iter().any(|cmd| match cmd {
            Command::Read(r, _) => r
                .address_destination()
                .is_some_and(|(a, n)| ranges_overlap((a, n.max(1)), query)),
            Command::Status(_) => false,
        })
    }

    /// Writes the status entries whose earlier reads have all finished, pushing
    /// their addresses into `wakes` so `WakeByAddressAll` runs after `lanes` drops.
    fn flush_into(&mut self, wakes: &mut Vec<usize>) {
        while let Some(&(seq, _)) = self.statuses.front() {
            let waiting = self.reads.front().map(|r| r.0);
            if waiting.into_iter().chain(self.running.first_key_value().map(|r| *r.0)).any(|s| s < seq) {
                return;
            }
            let Some((_, status)) = self.statuses.pop_front() else {
                return;
            };
            let later = self.failures.split_off(&seq);
            let first = std::mem::replace(&mut self.failures, later)
                .into_values()
                .next();
            let result = first.unwrap_or(S_OK);
            let done_us = if status.notice_gen != 0 {
                poll_clock_us()
            } else {
                0
            };
            status.notice_publish(done_us, result);
            let entry = status.entry();
            entry.store(result, Ordering::Release);
            wakes.push((entry as *const AtomicI32) as usize);
            stats::status_written(status.submitted);
        }
    }
}

fn charge_plain_reads() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("LARP_DSTORAGE_CHARGE_PLAIN")
            .is_ok_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true" | "yes"))
    })
}

/// Staging bytes a request holds while it runs: what it buffers between
/// the file and the destination. Plain uncompressed reads reuse per-worker
/// scratch or read directly into transient buffers, so they are skipped by
/// default (`17-revive 9eb20e8`; set `LARP_DSTORAGE_CHARGE_PLAIN=1` to charge);
/// zlib before BCPack also holds the inflated source alongside the input.
fn staging_bytes_with(request: &Request, charge_plain: bool) -> u64 {
    let compressed = request.options & (ZLIB | BCPACK) != 0;
    let file = request.options & MEMORY_SOURCE == 0 && (compressed || charge_plain);
    let two_stages = request.options & ZLIB != 0 && request.options & BCPACK != 0;
    u64::from(file) * u64::from(request.source_size)
        + u64::from(two_stages) * u64::from(request.intermediate_size)
}

fn staging_bytes(request: &Request) -> u64 {
    staging_bytes_with(request, charge_plain_reads())
}

/// Ends a queue: what was not started is dropped, and this waits for the
/// reads already running (they write title memory).
fn close_lane(id: u64) {
    let Some(scheduler) = scheduler() else {
        return;
    };
    let mut dropped = Vec::new();
    let mut dropped_requests = Vec::new();
    let mut lanes = scheduler.lock();
    let Lanes { lanes: queues, destinations, .. } = &mut *lanes;
    let Some(lane) = queues.get_mut(&id) else {
        return;
    };
    lane.closed = true;
    {
        let mut local = lane.local.lock().unwrap_or_else(|e| e.into_inner());
        local.closed = true;
        for command in local.commands.drain(..) {
            if let Command::Read(r, into) = command {
                dropped_requests.push(r);
                if let Some(into) = into {
                    dropped.push(into);
                }
            }
        }
    }
    for command in lane.unsubmitted.drain(..) {
        if let Command::Read(r, into) = command {
            destinations.remove(r.address_destination());
            dropped_requests.push(r);
            if let Some(into) = into {
                dropped.push(into);
            }
        }
    }
    for (_, r, _, into) in lane.reads.drain(..) {
        destinations.remove(r.address_destination());
        dropped_requests.push(r);
        if let Some(into) = into {
            dropped.push(into);
        }
    }
    lane.statuses.clear(); // releases their arrays
    lane.sync_submitted_count();
    while lanes.lanes.get(&id).is_some_and(|l| !l.running.is_empty()) {
        lanes = scheduler.wait_finished(lanes);
    }
    lanes.lanes.remove(&id);
    scheduler.notify_finished();
    drop(lanes);
    drop(dropped_requests);
    for into in dropped {
        larp_gpu::mips::landed(into, false);
    }
}

/// A read request as the title builds it, 0x48 bytes.
#[repr(C)]
#[derive(Clone, Copy)]
struct Request {
    options: u64,
    /// An address, or with `PAGE_DESTINATION` an array of 64 KiB page
    /// numbers (such a request fails, [`execute`]).
    destination: *mut c_void,
    /// With `PAGE_DESTINATION`, the low 16 bits are where in the first page
    /// the destination starts.
    _page_offset: u64,
    destination_size: u32,
    /// Our file object, or with `MEMORY_SOURCE` an address.
    source: *const c_void,
    offset: u64,
    source_size: u32,
    /// Compressed size between two decompression stages; unused here.
    intermediate_size: u32,
    /// Matched by cancellation; the title leaves it 0.
    tag: u64,
    name: *const c_char,
}

impl Request {
    /// The range of title memory the read writes, if it names it by address
    /// (not with `PAGE_DESTINATION`).
    fn address_destination(&self) -> Option<(usize, usize)> {
        (self.options & PAGE_DESTINATION == 0).then_some((self.destination as usize, self.destination_size as usize))
    }

    /// Our file object for a file-backed request (`None` for memory sources,
    /// unsupported options that never dereference `source`, or null).
    fn file_source(&self) -> Option<*mut Instance<File>> {
        (self.options & !(ZLIB | BCPACK) == 0 && !self.source.is_null())
            .then(|| self.source.cast_mut().cast())
    }
}

/// A queued read request, holding a reference on its file source (if any) so
/// releasing an `IDStorageFile` after enqueueing cannot free it while the
/// request is still queued or running.
/// Live count of `QueuedRequest`s whose destination is a title memory address
/// (`address_destination().is_some()`). Maintained via RAII (`new`/`Drop`) alongside a
/// refcounted 256-bucket 64 KiB page-range Bloom filter (`V3-2.9`) so
/// `destination_in_flight()` returns `false` lock-free even during streaming bursts!
static ACTIVE_ADDR_REQUESTS: AtomicUsize = AtomicUsize::new(0);
const DEST_BLOOM_BUCKETS: usize = 256;
const DEST_BLOOM_SHIFT: u32 = 16; // 64 KiB pages
const DEST_BLOOM_MAX_PAGES: usize = 64; // spans > 4 MiB use overflow counter
static DEST_BLOOM: [std::sync::atomic::AtomicU32; DEST_BLOOM_BUCKETS] =
    [const { std::sync::atomic::AtomicU32::new(0) }; DEST_BLOOM_BUCKETS];
static DEST_BLOOM_OVERFLOW: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

#[inline]
fn dest_bloom_bucket(page: usize) -> usize {
    (page.wrapping_mul(0x9E37_79B9_7F4A_7C15usize) >> 56) & (DEST_BLOOM_BUCKETS - 1)
}

#[inline]
fn dest_bloom_adjust(at: usize, len: usize, add: bool) {
    if len == 0 {
        return;
    }
    let first = at >> DEST_BLOOM_SHIFT;
    let last = at.saturating_add(len - 1) >> DEST_BLOOM_SHIFT;
    let pages = last.saturating_sub(first) + 1;
    if pages <= DEST_BLOOM_MAX_PAGES {
        for p in first..=last {
            let slot = &DEST_BLOOM[dest_bloom_bucket(p)];
            if add {
                slot.fetch_add(1, Ordering::Release);
            } else {
                slot.fetch_sub(1, Ordering::Release);
            }
        }
    } else if add {
        DEST_BLOOM_OVERFLOW.fetch_add(1, Ordering::Release);
    } else {
        DEST_BLOOM_OVERFLOW.fetch_sub(1, Ordering::Release);
    }
}

struct QueuedRequest {
    request: Request,
}

impl QueuedRequest {
    fn new(request: Request) -> Self {
        if let Some(file) = request.file_source() {
            add_ref_instance(file);
        }
        if let Some((at, len)) = request.address_destination() {
            dest_bloom_adjust(at, len, true);
            ACTIVE_ADDR_REQUESTS.fetch_add(1, Ordering::Release);
        }
        Self { request }
    }

    /// Releases the held file reference early (outside the scheduler lock and
    /// before status completion is published).
    fn release_file(&mut self) {
        if let Some(file) = self.request.file_source() {
            self.request.source = std::ptr::null();
            release(file);
        }
    }
}

impl Drop for QueuedRequest {
    fn drop(&mut self) {
        self.release_file();
        if let Some((at, len)) = self.request.address_destination() {
            ACTIVE_ADDR_REQUESTS.fetch_sub(1, Ordering::Release);
            dest_bloom_adjust(at, len, false);
        }
    }
}

impl std::ops::Deref for QueuedRequest {
    type Target = Request;

    fn deref(&self) -> &Request {
        &self.request
    }
}

/// Whether a read the layer serves, enqueued and not finished or dropped,
/// writes title memory in `[at, at + len)` by address: the streaming
/// allocator's question before it hands a released block out again
/// (`larp_gpu::pager` `install`).
pub fn destination_in_flight(at: usize, len: usize) -> bool {
    if len == 0 || ACTIVE_ADDR_REQUESTS.load(Ordering::Acquire) == 0 {
        return false;
    }
    if DEST_BLOOM_OVERFLOW.load(Ordering::Acquire) == 0 {
        let first = at >> DEST_BLOOM_SHIFT;
        let last = at.saturating_add(len - 1) >> DEST_BLOOM_SHIFT;
        if last.saturating_sub(first) + 1 <= DEST_BLOOM_MAX_PAGES {
            let mut hit = false;
            for p in first..=last {
                if DEST_BLOOM[dest_bloom_bucket(p)].load(Ordering::Acquire) != 0 {
                    hit = true;
                    break;
                }
            }
            if !hit {
                return false;
            }
        }
    }
    let Some(scheduler) = scheduler() else {
        return false;
    };
    let lanes = scheduler.lock();
    lanes.destinations.meets(at, len)
        || lanes.lanes.values().any(|l| l.local_meets_dest(at, len))
}

// Request options.
/// Inflate zlib (RFC 1950) data.
const ZLIB: u64 = 1;
/// Bits 1-4: decode BCPack data of this BC format number (0: none).
const BCPACK: u64 = 0xf << 1;
/// The destination is physical pages: the title's streaming pager's pool
/// named its pages so, and it does not run (`larp_gpu::pager`), so every
/// read names its destination by address. A request with it fails, said
/// once ([`execute`]).
const PAGE_DESTINATION: u64 = 1 << 21;
const MEMORY_SOURCE: u64 = 1 << 22;
// Bits 5-20 select a further transform, bit 23 a source in physical pages;
// The title's packages need neither, so requests with them fail.

enum Command {
    /// A read, with where its address destination lies, asked at its
    /// enqueue (`larp_gpu::mips::destination`; none for page
    /// destinations): from then on the request names that memory, and one
    /// in a mip handle's transient buffer holds the buffer's memory until
    /// the request has run (`larp_gpu::mips::landed`) or is dropped
    /// unrun (a queue closed).
    Read(QueuedRequest, Option<Destination>),
    Status(Status),
}


/// A status entry to write, holding a reference on its array.
struct Status {
    array: Array,
    index: u32,
    /// When the title submitted it.
    submitted: Stamp,
    /// Independent notice generation sampled at enqueue (`notice.rs`).
    notice_gen: u64,
}

impl Drop for Status {
    fn drop(&mut self) {
        release(self.array);
    }
}

impl Status {
    fn state(&self) -> &StatusArray {
        // SAFETY: we hold a reference; the index was checked when enqueued.
        &unsafe { &*self.array }.state
    }

    fn entry(&self) -> &AtomicI32 {
        &self.state().entries[self.index as usize]
    }

    fn first_poll(&self) -> Option<u64> {
        let stamp = self
            .state()
            .first_poll
            .get(self.index as usize)?
            .load(Ordering::Relaxed);
        (stamp != 0 && stamp & 1 == 0).then_some(stamp >> 1)
    }

    fn notice_publish(&self, done_us: u64, result: HRESULT) {
        if self.notice_gen != 0
            && let Some(slot) = self.state().notices.get(self.index as usize)
        {
            slot.publish(self.notice_gen, done_us, result, poll_clock_us);
        }
    }
}

extern "system" fn enqueue_request(this: QueueRef, request: *const Request) {
    // SAFETY: the title passes its request (null tolerated).
    let Some(&request) = (unsafe { request.as_ref() }) else {
        return;
    };
    let into = request
        .address_destination()
        .map(|(at, len)| larp_gpu::mips::destination(at, len));
    queue(this, Command::Read(QueuedRequest::new(request), into));
}

extern "system" fn enqueue_status(this: QueueRef, array: Array, index: u32) {
    // SAFETY: the title passes an array we created (null tolerated).
    let Some(state) = (unsafe { array.as_ref() }).map(|a| &a.state) else {
        return;
    };
    let Some(notice_gen) = state.begin(index as usize) else {
        tracing::warn!(index, "dstorage: status entry out of range");
        return;
    };
    add_ref_instance(array);
    queue(
        this,
        Command::Status(Status {
            array,
            index,
            submitted: Stamp::now(),
            notice_gen,
        }),
    );
}

/// Adds a command to the queue; blocks while the queue is full. A queue's
/// requests start at the title's Submit and not before.
///
/// The title fills a batch of up to 4,095 requests into a queue of 4,159
/// (`g_xmem_stream_batch_request_limit` 4095, set by `sub_1428CB7D0`; the
/// queue line in the log says its capacity) and only at its own Submit
/// (`xmem_pager_submit_vfn`, RVA `0x000e_88f0`) makes their destinations: first
/// `xmem_pager_flush` (RVA `0x00f2_c470`) maps the batch's pages in its CPU window
/// (`XMemMapPhysicalPagesScatter`) and its GPU window (the page-mapping
/// copies) and writes each mapped page's physical frame into
/// `g_xmem_pager_page_frames` (`xmem_pager_set_page_frame`, RVA `0x055a_a6a0`,
/// called only there), the array a page-destination request names; then
/// it enqueues the status entry and submits. A request started before
/// that reads the page array of the last mapping of those pages (no code
/// clears an entry when a page is unmapped: `xmem_pager_take_page_frame`,
/// RVA `0x0221_ba60`, leaves it) or zeros (`filled`), and an address destination
/// in the CPU window is written before its pages are mapped there: the
/// bytes go to the pages of the range's previous owner, and the pages the
/// title's resource gets keep what they held. The title sees the request
/// complete all the same and places the resource.
///
/// A queue submits on its own only when it is full and the title could
/// otherwise wait for room forever (never with the title's batches, which
/// fit).
fn queue(this: QueueRef, command: Command) {
    // SAFETY: a queue we created and the title still holds.
    let q = &unsafe { &*this }.state;
    // Wave B.4 (Wall V2-17): Fast path pushes into the COM queue's local Vec
    // without touching `Scheduler::lanes`, dropping 4,095 global locks/burst -> 1!
    {
        let mut local = q.local.lock().unwrap_or_else(|e| e.into_inner());
        if local.closed {
            drop(local);
            drop_unrun_command(command);
            return;
        }
        let approx = q.submitted_entries.load(Ordering::Relaxed) + local.commands.len();
        if approx + 1 < q.capacity.max(2) {
            local.commands.push(command);
            return;
        }
    }
    let id = q.id;
    let Some(scheduler) = scheduler() else {
        drop_unrun_command(command);
        return;
    };
    let mut lanes = scheduler.lock();
    loop {
        let Some(lane) = lanes.lanes.get(&id).filter(|l| !l.closed) else {
            drop(lanes);
            drop_unrun_command(command);
            return; // closed: dropped (a status releases its array; mip buffer landed false)
        };
        // One slot stays free, as the console's count of empty slots says.
        if lane.entries() + 1 < lane.capacity.max(2) {
            break;
        }
        // Full with commands the title has not submitted: nothing would
        // ever make room. They go now.
        let has_unsubmitted = !lane.unsubmitted.is_empty()
            || !lane.local.lock().unwrap_or_else(|e| e.into_inner()).commands.is_empty();
        if has_unsubmitted {
            let mut wakes = Vec::new();
            let added = lanes.submit_into_counted(id, &mut wakes);
            let (idle_fast, idle_bulk, starved) = (lanes.idle_fast, lanes.idle_bulk, lanes.starved);
            drop(lanes);
            wake_status_addrs(&mut wakes);
            scheduler.wake_for(added, idle_fast, idle_bulk, starved, larp_gpu::hdr::world_drawn_for());
            lanes = scheduler.lock();
            continue;
        }
        lanes = scheduler.wait_finished(lanes);
    }
    let Lanes { lanes: queues, destinations, .. } = &mut *lanes;
    let Some(lane) = queues.get_mut(&id) else {
        drop(lanes);
        drop_unrun_command(command);
        return;
    };
    if let Command::Read(r, _) = &command { destinations.add(r.address_destination()); }
    lane.unsubmitted.push(command);
    lane.sync_submitted_count();
}

extern "system" fn submit(this: QueueRef) {
    let _zone = larp_tracy::zone!("dstorage: the title submits");
    // SAFETY: as above.
    let id = unsafe { &*this }.state.id;
    let Some(scheduler) = scheduler() else {
        return;
    };
    let mut wakes = Vec::new();
    let (added, idle_fast, idle_bulk, starved) = {
        let mut lanes = scheduler.lock();
        let added = lanes.submit_into_counted(id, &mut wakes);
        (added, lanes.idle_fast, lanes.idle_bulk, lanes.starved)
    };
    tracing::trace!(fast_added = added.fast_added, bulk_added = added.bulk_added, "dstorage: submit");
    wake_status_addrs(&mut wakes);
    scheduler.wake_for(added, idle_fast, idle_bulk, starved, larp_gpu::hdr::world_drawn_for());
}

/// Ends the queue whatever its reference count: what was not started never
/// completes, and this returns once the reads already running have
/// finished. The title calls this, not `Release`.
extern "system" fn close(this: QueueRef) {
    // SAFETY: as above.
    close_lane(unsafe { &*this }.state.id);
}

const ZLIB_STAGE: &str = "zlib";

/// Flags corrupt/truncated game files when a file-backed DirectStorage read
/// fails zlib inflation or hits unexpected EOF (`44-lumegx-rdna1 #14`).
fn damage_note(hr: HRESULT, from_file: bool, why: &str) -> &'static str {
    match hr {
        INVALID_DATA if from_file && why == ZLIB_STAGE => {
            "; the game file's bytes there do not inflate: the file is most likely damaged (check the game's files, or copy this one again)"
        }
        END_OF_FILE if from_file => {
            "; the game file ends before the read: it may be cut short (check the game's files, or copy this one again)"
        }
        _ => "",
    }
}

/// Says why a request failed, and the file it read (`44-lumegx-rdna1 #14`); its result.
fn fail(request: &Request, hr: HRESULT, why: &str) -> HRESULT {
    let from_file = request.options & MEMORY_SOURCE == 0 && !request.source.is_null();
    let file = if from_file {
        file_id(request).map_or("(a file the host could not read the size of)", store::FileId::path)
    } else {
        "(memory)"
    };
    tracing::warn!(
        options = format_args!("{:#x}", request.options),
        file,
        offset = request.offset,
        source_size = request.source_size,
        destination_size = request.destination_size,
        intermediate_size = request.intermediate_size,
        tag = request.tag,
        name = text(request.name),
        hr = format_args!("{:#010x}", hr as u32),
        "dstorage: request failed: {why}{}",
        damage_note(hr, from_file, why)
    );
    hr
}

/// Reads, inflates and/or unpacks, and writes one request; how it was
/// served. When `preread` is `Some(bytes)`, the archive bytes were already
/// fetched concurrently via `ioring::read_batch` (saving a serial disk read).
fn execute_with_preread(
    request: &Request,
    into: Option<&Destination>,
    preread: Option<&[u8]>,
) -> Result<Served, HRESULT> {
    execute_with_preread_inner(request, into, preread, false, false)
}

fn execute_with_preread_inner(
    request: &Request,
    into: Option<&Destination>,
    preread: Option<&[u8]>,
    cache_io_skipped: bool,
    non_ioring: bool,
) -> Result<Served, HRESULT> {
    let _zone = larp_tracy::zone!("dstorage: request", "{} B", request.destination_size);
    let options = request.options;
    let fail = |hr: HRESULT, why: &str| fail(request, hr, why);
    if options & PAGE_DESTINATION != 0 {
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            tracing::error!(
                options = format_args!("{options:#x}"),
                destination_size = request.destination_size,
                name = text(request.name),
                "dstorage: requests that name their destination by physical pages are not supported: they fail \
                 with their destinations unwritten"
            );
        });
        return Err(E_NOTIMPL);
    }
    if options & !(ZLIB | BCPACK | MEMORY_SOURCE) != 0 {
        return Err(fail(E_NOTIMPL, "unsupported options"));
    }
    if request.source.is_null() || request.destination.is_null() {
        return Err(fail(E_INVALIDARG, "no source or destination"));
    }
    let bc = ((options & BCPACK) >> 1) as u8;
    let size = request.destination_size as usize;
    let mut buffers = reuse::Kept::start();
    let (mut source_slot, mut bounce_slot, mut records) = buffers.slots();
    if options & (ZLIB | BCPACK) == 0 {
        if request.source_size > request.destination_size {
            return Err(fail(E_INVALIDARG, "source larger than destination"));
        }
        let size = request.source_size as usize;
        if !matches!(into, Some(Destination::Title | Destination::Buffer(_))) {
            return Err(fail(E_INVALIDARG, "copying"));
        }
        if let Some(bytes) = preread {
            return hitch_phase(larp_gpu::hitch::DstoragePhase::Write, || {
                stats::timed(Phase::Write, || {
                    into_destination(request, into, size, |out| {
                        out.copy_from_slice(&bytes[..size]);
                        Ok(size)
                    })
                })
            })
            .map(|()| Served::Plain)
            .map_err(|hr| fail(hr, "copying"));
        }
        // A file read into a title address is the kernel's write, and the
        // kernel does not fault into the GPU side's guard: a block guarded
        // again between `kernel_write_begins` and the read (the guard over all
        // the views of a page protects other views from other threads) made
        // the read fail with ERROR_INVALID_USER_BUFFER, and the title stops
        // at the failed request (runs amd-C and amd-C2, seconds after the
        // world's first frame). It is read beside and copied in: our copy
        // faults into the guard like the title's own writes.
        // Opening title pages before file I/O leaves them exposed throughout
        // the disk wait, and reports a write even if no bytes could be read.
        // Into a transient mip buffer (`Destination::Buffer`), read directly from
        // the file without a bounce buffer or extra memcpy (`LARP_DSTORAGE_DIRECT_PLAIN_MIP=0`
        // bounces). Title addresses keep the bounce copy so the kernel never hits
        // our write-watch guard pages.
        let direct_mip =
            direct_plain_mip_enabled() && matches!(into, Some(Destination::Buffer(_)));
        let need_bounce = (options & MEMORY_SOURCE == 0) && !direct_mip;
        if options & MEMORY_SOURCE == 0 {
            check_file_range(request).map_err(|hr| fail(hr, "reading the plain source"))?;
        }
        let bytes = if need_bounce {
            let mut data = bounce_slot
                .try_get(size)
                .map_err(|()| fail(E_OUTOFMEMORY, "allocating the plain bounce buffer"))?;
            read_into(request, &mut data).map_err(|hr| fail(hr, "reading the plain source"))?;
            Some(data)
        } else { None };
        return hitch_phase(larp_gpu::hitch::DstoragePhase::Write, || {
            stats::timed(Phase::Write, || {
                into_destination(request, into, size, |out| {
                    if let Some(data) = &bytes { out.copy_from_slice(data); }
                    else { read_into(request, out)?; }
                    Ok(size)
                })
            })
        })
        .map(|()| Served::Plain)
        .map_err(|hr| fail(hr, "copying"));
    }
    let tables = if bc != 0 { Some(bcpack_tables()?) } else { None };
    let plain_zlib = bc == 0 && (options & ZLIB != 0);
    // Hot zlib-only chunk RAM cache (checked BEFORE the disk store so hot
    // repeated chunks serve from RAM with zero disk syscalls even when
    // `LARP_DSTORAGE_STORE_ZLIB=1` is enabled).
    let zlib_only_key = if plain_zlib && zlib_ram_cache().accepts(size) {
        if options & MEMORY_SOURCE != 0 {
            if request.source_size > 0 && size >= 4096 {
                // SAFETY: request source pointer validated non-null above; lifetime matches `read_source`.
                let bytes = unsafe {
                    std::slice::from_raw_parts(request.source.cast::<u8>(), request.source_size as usize)
                };
                Some(ZlibKey::Memory(*blake3::hash(bytes).as_bytes(), request.destination_size))
            } else {
                None
            }
        } else {
            file_id(request).map(|fid| ZlibKey::File(store::Key::of(fid, request)))
        }
    } else {
        None
    };
    let mut zlib_admit = false;
    if let Some(key) = zlib_only_key {
        match zlib_ram_cache().lookup_or_admit(&key, size) {
            ZlibLookup::Hit(cached) => {
                if !cache_io_skipped
                    && preread.is_none()
                    && (options & MEMORY_SOURCE == 0)
                    && matches!(key, ZlibKey::File(_))
                {
                    record_zlib_cache_hit_io_skip(non_ioring);
                }
                let n = cached.len().min(size);
                hitch_phase(larp_gpu::hitch::DstoragePhase::Write, || {
                    stats::timed(Phase::Write, || {
                        into_destination(request, into, size, |out| {
                            out[..n].copy_from_slice(&cached[..n]);
                            Ok(n)
                        })
                    })
                })?;
                return Ok(Served::Stored);
            }
            ZlibLookup::Admit => zlib_admit = true,
            ZlibLookup::Skip => {}
        }
    }
    // The store: a BCPack (or opt-in plain-ZLIB) request from a file it holds
    // is written from there, through the same destination path as a decode.
    let wanted = store_wanted(request, file_id(request));
    let found = wanted.as_ref().and_then(|w| stats::timed(Phase::Store, || w.find()));
    if let (Some(found_in), Some(loc)) = (&wanted, found) {
        // (`LARP_DSTORAGE_HIT_DIRECT`) Into a transient buffer, our own memory,
        // the record is read straight in (a bad one is decoded over). A title
        // address keeps the copy: the kernel's read does not fault into the
        // guards (see the plain reads in `execute`).
        if store::direct() && !store::check() && loc.decoded_len() <= size && matches!(into, Some(Destination::Buffer(_))) {
            let mut promoted: Option<Arc<[u8]>> = None;
            let read = stats::timed(Phase::Store, || {
                into_destination(request, into, size, |out| {
                    let n = found_in.fetch_into(loc, out).ok_or(INVALID_DATA)?;
                    if plain_zlib {
                        crate::exitgame::patch_inflated(&mut out[..n]);
                        if zlib_admit && zlib_ram_cache().accepts(n) {
                            promoted = Some(Arc::from(&out[..n]));
                        }
                    }
                    Ok(n)
                })
            });
            if read.is_ok() {
                if let (Some(key), Some(bytes)) = (zlib_only_key, promoted) {
                    zlib_ram_cache().insert(key, bytes);
                }
                return Ok(Served::Stored);
            }
        } else if let Some(stored) = stats::timed(Phase::Store, || found_in.fetch(loc)) {
            let bytes = stored.bytes();
            if store::check()
                && let Ok(mut decoded) = alloc_zeroed(size)
            {
                let n = unpacked_source(request, bc, &mut reuse::Slot::fresh(), &mut reuse::Slot::fresh())
                    .and_then(|source| unpack(request, bc, tables, &source, &mut decoded, None))
                    .ok();
                found_in.checked(request, bytes, n.map(|n| &decoded[..n]));
            }
            let n = bytes.len().min(size);
            let mut promoted: Option<Arc<[u8]>> = None;
            hitch_phase(larp_gpu::hitch::DstoragePhase::Write, || {
                stats::timed(Phase::Write, || {
                    into_destination(request, into, size, |out| {
                        out[..n].copy_from_slice(&bytes[..n]);
                        if plain_zlib {
                            crate::exitgame::patch_inflated(&mut out[..n]);
                            if zlib_admit && zlib_ram_cache().accepts(n) {
                                promoted = Some(Arc::from(&out[..n]));
                            }
                        }
                        Ok(n)
                    })
                })
            })?;
            if let (Some(key), Some(bytes)) = (zlib_only_key, promoted) {
                zlib_ram_cache().insert(key, bytes);
            }
            return Ok(Served::Stored);
        }
    }
    let mut kept = None;
    let mut cache_bytes: Option<Arc<[u8]>> = None;
    let mut preread_once = preread;
    let mut decode = |raw_override: Option<&[u8]>, allow_adler_retry: bool| -> Result<(), HRESULT> {
        kept = None;
        cache_bytes = None;
        let raw_opt = raw_override.or_else(|| preread_once.take());
        let source = if let Some(raw) = raw_opt {
            if bc != 0 && request.options & ZLIB != 0 {
                inflate_intermediate(raw, request.intermediate_size as usize, &mut bounce_slot)
                    .map_err(|hr| fail(hr, "zlib"))?
            } else {
                reuse::Source::Title(raw)
            }
        } else {
            unpacked_source(request, bc, &mut source_slot, &mut bounce_slot)?
        };
        let records = bcpack::records_len(bc, size).and_then(|len| records.get(len));
        stats::timed(Phase::Write, || {
            into_destination(request, into, size, |out| {
                let n = match unpack(request, bc, tables, &source, out, records) {
                    Ok(n) => n,
                    Err(INVALID_DATA)
                        if allow_adler_retry
                            && plain_zlib
                            && options & MEMORY_SOURCE == 0 =>
                    {
                        // SAFETY: `MEMORY_SOURCE` is clear and `request.source` is an open `File` instance.
                        let entry = unsafe { &*request.source.cast::<Instance<File>>() };
                        retry::try_recover_adler_trailer(
                            &entry.state.file,
                            &entry.state.path,
                            request.offset,
                            entry.state.file_len,
                            &source,
                            out,
                        )?
                    }
                    Err(hr) => return Err(hr),
                };
                // Persist canonical unpatched bytes to the disk store BEFORE applying
                // `exitgame::patch_inflated` so toggling `LARP_EXIT_GAME` across runs
                // stays consistent when `LARP_DSTORAGE_STORE_ZLIB=1`.
                if let Some(wanted) = &wanted {
                    kept = stats::timed(Phase::Store, || wanted.keep(&out[..n]));
                }
                if plain_zlib {
                    crate::exitgame::patch_inflated(&mut out[..n]);
                }
                if zlib_admit && zlib_ram_cache().accepts(n) {
                    cache_bytes = Some(Arc::from(&out[..n]));
                }
                Ok(n)
            })
        })
    };
    if let Err(hr) = decode(None, false) {
        if hr != INVALID_DATA || options & MEMORY_SOURCE != 0 {
            return Err(hr);
        }
        let path = source_path(request);
        let mut uncached_bytes: Option<PageAlignedBuf> = None;
        if uncached_retry() && request.source_size > 0 {
            // SAFETY: `MEMORY_SOURCE` is clear and `request.source` is an open `File` instance.
            let entry = unsafe { &*request.source.cast::<Instance<File>>() };
            match read_uncached_at(
                &entry.state.file,
                request.offset,
                request.source_size as usize,
            ) {
                Ok(buf) => {
                    tracing::warn!(
                        path,
                        offset = request.offset,
                        source_size = request.source_size,
                        "dstorage: file bytes did not decode: retrying once via uncached ReOpenFile(FILE_FLAG_NO_BUFFERING)"
                    );
                    uncached_bytes = Some(buf);
                }
                Err(hr) => {
                    tracing::warn!(
                        path,
                        offset = request.offset,
                        source_size = request.source_size,
                        hr = format_args!("{:#010x}", hr as u32),
                        "dstorage: uncached retry read unavailable; retrying cached read once"
                    );
                }
            }
        } else {
            tracing::warn!(
                path,
                offset = request.offset,
                source_size = request.source_size,
                "dstorage: file bytes did not decode: retrying read once"
            );
        }
        if let Err(hr) = decode(uncached_bytes.as_deref(), true) {
            tracing::error!(
                path,
                offset = request.offset,
                source_size = request.source_size,
                uncached = uncached_bytes.is_some(),
                "dstorage: file bytes failed to decode after retry: archive may be damaged; verify game files"
            );
            return Err(hr);
        }
        tracing::warn!(
            path,
            offset = request.offset,
            uncached = uncached_bytes.is_some(),
            "dstorage: second read decoded cleanly"
        );
    }
    if let (Some(key), Some(bytes)) = (zlib_only_key, cache_bytes) {
        zlib_ram_cache().insert(key, bytes);
    }
    if let (Some(wanted), Some(kept)) = (wanted, kept) {
        wanted.put(kept);
    }
    tracing::trace!(
        options = format_args!("{options:#x}"),
        offset = request.offset,
        size,
        "dstorage: request done"
    );
    Ok(Served::Decoded)
}

/// The archive path for a file-backed request.
fn source_path(request: &Request) -> &str {
    // SAFETY: caller only calls this when `MEMORY_SOURCE` is clear and `request.source` is valid.
    &unsafe { &*request.source.cast::<Instance<File>>() }.state.path
}

/// The store's name for a request's file (none for a memory source).
fn file_id(request: &Request) -> Option<&store::FileId> {
    if request.options & MEMORY_SOURCE != 0 {
        return None;
    }
    // SAFETY: a file object we created; the title keeps it open until the
    // request completes.
    unsafe { &*request.source.cast::<Instance<File>>() }
        .state
        .id
        .as_ref()
}

/// A compressed request's source as the last stage takes it: read (into
/// `slot`'s buffer from a file), and with zlib before BCPack (the console's
/// order) inflated.
fn unpacked_source<'a>(
    request: &Request,
    bc: u8,
    slot: &'a mut reuse::Slot<'_>,
    inflate_slot: &'a mut reuse::Slot<'_>,
) -> Result<reuse::Source<'a>, HRESULT> {
    let source = read_source(request, slot).map_err(|hr| fail(request, hr, "reading the source"))?;
    if bc != 0 && request.options & ZLIB != 0 {
        return inflate_intermediate(&source, request.intermediate_size as usize, inflate_slot)
            .map_err(|hr| fail(request, hr, "zlib"));
    }
    Ok(source)
}

/// The last stage into `out` (the destination's size): BCPack with
/// `tables` (its records in `records` when given, `reuse`), else zlib.
/// Returns the bytes it produced.
fn unpack(
    request: &Request,
    bc: u8,
    tables: Option<&Tables>,
    source: &[u8],
    out: &mut [u8],
    records: Option<&mut Vec<u8>>,
) -> Result<usize, HRESULT> {
    // FN2-IO.1 route split: only GPU-bound BCPack texture payloads (`tables.is_some() && bc != 0`)
    // enter the 2-stage Async Compute pipeline (`LARP_GPU_DECOMP=1`); small CPU-destined `.rpf`
    // metadata/script reads stay directly on zero-bounce SIMD `zlib-rs` into destination.
    if larp_gpu::gpu_decomp::enabled() {
        if tables.is_some() && bc != 0 {
            // `mips::Hold` carries no `texture::Layout` and `mips::landed()` expects tiled
            // bytes after all requests finish, so keep linear GPU BCPack here (direct tiled
            // callers fuse `gpu_detile::export_addrlib_map` via `try_decode_xbox_bcpack_with_layout`).
            // Do not also call `observe_dstorage_request` on fallback (avoids double-counting).
            if let Ok(Some(written)) = larp_gpu::gpu_decomp::try_decode_xbox_bcpack(bc, source, out) {
                return Ok(written);
            }
        } else {
            let hint = if request.options & ZLIB != 0 {
                larp_gpu::gpu_decomp::DstorageHint::Zlib
            } else {
                larp_gpu::gpu_decomp::DstorageHint::Raw
            };
            let _ = larp_gpu::gpu_decomp::observe_dstorage_request(hint, source.len(), out.len());
        }
    }
    hitch_phase(larp_gpu::hitch::DstoragePhase::Decode, || match tables {
        Some(tables) => stats::timed(Phase::Unpack, || unpack_bcpack(bc, source, out, tables, records))
            .map_err(|e| fail(request, INVALID_DATA, &e.to_string())),
        None => inflate(source, out).map_err(|hr| fail(request, hr, "zlib")),
    })
}

/// Whether BCPack data is unpacked by `bcpack::unpack` (default) or, with
/// `LARP_BCPACK_FAST=0` (`off`), by `bcpack::decode`.
pub(crate) fn bcpack_fast() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = bcpack_fast_asked(std::env::var("LARP_BCPACK_FAST").ok().as_deref());
        tracing::info!(
            on,
            "dstorage: BCPack unpacked a round of lanes at once where the processor allows (LARP_BCPACK_FAST=0: not)"
        );
        on
    })
}

fn bcpack_fast_asked(value: Option<&str>) -> bool {
    !value.is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"))
}

#[inline]
fn is_large_solo_zlib(req: &Request) -> bool {
    (req.options & (ZLIB | BCPACK) == ZLIB)
        && (req.source_size as usize) >= LARGE_ZLIB_DIRECT_MIN_SRC
        && (req.destination_size as usize) >= LARGE_ZLIB_DST_BYTES
}

fn start_batch_limits(par_large: bool, unified_installed: bool) -> (u64, u64, u64) {
    if !par_large {
        return (WORK_BATCH_MAX_SRC_BYTES, WORK_BATCH_MAX_BCPACK_DST_BYTES, u64::MAX);
    }
    let bcpack_cap = if unified_installed {
        WORK_BATCH_MAX_BCPACK_DST_UNIFIED
    } else {
        WORK_BATCH_MAX_BCPACK_DST_BYTES
    };
    (WORK_BATCH_MAX_SRC_BYTES, bcpack_cap, WORK_BATCH_MAX_ZLIB_DST_BYTES)
}

fn unpack_bcpack(
    bc: u8,
    source: &[u8],
    out: &mut [u8],
    tables: &Tables,
    records: Option<&mut Vec<u8>>,
) -> Result<usize, bcpack::Error> {
    if bcpack_fast() {
        let helpers = if IN_BCPACK_POOL_JOB.with(|c| c.get()) {
            None
        } else {
            bcpack_helpers()
        };
        bcpack::unpack_in(bc, source, out, tables, helpers, records)
    } else {
        bcpack::decode_streaming(bc, source, out, tables)
    }
}

/// Wave B.4 (Wall V2-17): Scale parallel BCPack helpers with CPU topology
/// `(cpus / 4).clamp(2, 6)` at Tier 3 `BELOW_NORMAL` priority (4 helpers on
/// 16T 7700X, 6 on 24T+ CPUs) so big BC6H/BC7 texture bursts unpack fast
/// without preempting Tier 1 render/recording threads.
fn bcpack_helpers() -> Option<&'static bcpack::Pool> {
    if larp_gpu::gpu_decomp::global_pool::is_installed() {
        static AVOIDED: OnceLock<()> = OnceLock::new();
        AVOIDED.get_or_init(|| {
            let cpus = larp_gpu::cpus::usable();
            let threads = (cpus / 4).clamp(2, 6);
            larp_gpu::gpu_decomp::global_pool::note_threads_avoided(threads as u64);
            tracing::info!(
                avoided = threads,
                "dstorage: BCPack helper OS threads skipped under UnifiedWorkPool (batch fan-out on bg tier; intra-texture chunk hook requires larp-formats)"
            );
        });
        return None;
    }
    static POOL: OnceLock<bcpack::Pool> = OnceLock::new();
    let pool = POOL.get_or_init(|| {
        let cpus = larp_gpu::cpus::usable();
        let threads = (cpus / 4).clamp(2, 6);
        let pool = bcpack::Pool::new(threads, "larp bcpack", below_normal);
        tracing::info!(helpers = pool.threads(), "dstorage: BCPack helpers");
        pool
    });
    (pool.threads() > 0).then_some(pool)
}

fn below_normal() {
    use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_BELOW_NORMAL};
    // SAFETY: a plain call on the calling thread's pseudo handle.
    unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL) };
}

/// Bounded 16-shard second-chance CLOCK + 2-hit-admitted in-memory cache for
/// repeated zlib-only file and memory chunks (`LARP_INFLATE_CACHE_MB` /
/// `LARP_DSTORAGE_ZLIB_CACHE_MB`; RAM-scaled default `0 / 192 / 512 / 1024 MiB`
/// for `<15 / 15..23 / 24..47 / >=48 GiB`, `0` disables).
/// Combines BC's 2-hit set-associative admission ring (preventing one-shot
/// streaming scans from churning heap allocations) with `01-vodka`'s CLOCK
/// second-chance eviction, 4 MiB max entry, RAM-scaled budget, and BLAKE3
/// `MEMORY_SOURCE` support.
const ZLIB_CACHE_SHARDS: usize = 16;
const ZLIB_CACHE_MID_SHARDS: usize = 4;
const ZLIB_CACHE_MAX_ENTRY: usize = 4 << 20;
const ZLIB_CACHE_MAX_ENTRY_MID: usize = 20 << 20;
const ZLIB_CACHE_MAX_ENTRY_LARGE: usize = 32 << 20;
const ZLIB_CACHE_MAX_ENTRIES_PER_SHARD: usize = 4096;

/// `LARP_DSTORAGE_LARGE_ZLIB_CACHE` (default ON; `=0|off|false|no` burn-in kill-switch):
/// allows `ZlibRamCache` entries up to `32 MiB` on calm `>= 24 GiB` hosts and up to
/// `20 MiB` (inside the existing `96 MiB` total budget via 4 active shards = `24 MiB/shard`)
/// on calm `14..=23 GiB` (16 GiB-class) hosts, still gated by 2-hit admission and cleared
/// immediately under low-RAM / commit pressure.
fn large_zlib_cache_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = default_on_flag(std::env::var("LARP_DSTORAGE_LARGE_ZLIB_CACHE").ok().as_deref());
        tracing::info!(
            on,
            max_entry_mib = zlib_cache_max_entry_for_host(
                total_ram_gib(),
                current_pressure_low(),
                on,
            ) >> 20,
            "dstorage: RAM-scaled large zlib cache entries on >=14 GiB calm hosts (LARP_DSTORAGE_LARGE_ZLIB_CACHE=0: 4 MiB cap)"
        );
        on
    })
}

#[inline]
fn zlib_cache_max_entry_for_host(
    ram_gib: Option<u64>,
    under_pressure: bool,
    enabled: bool,
) -> usize {
    if !enabled || under_pressure {
        return ZLIB_CACHE_MAX_ENTRY;
    }
    match ram_gib {
        Some(24..) => ZLIB_CACHE_MAX_ENTRY_LARGE,
        Some(14..=23) => ZLIB_CACHE_MAX_ENTRY_MID,
        _ => ZLIB_CACHE_MAX_ENTRY,
    }
}

#[inline]
fn zlib_cache_active_shards_for(
    total_bytes: usize,
    ram_gib: Option<u64>,
    large_entry_enabled: bool,
) -> usize {
    if !large_entry_enabled || total_bytes == 0 {
        return ZLIB_CACHE_SHARDS;
    }
    // Ensure each active shard can hold at least 2x `max_entry` so large chunks
    // (12..32 MiB) don't single-entry thrash on 16 GiB (`192/4 = 48 MiB/shard`)
    // OR 32 GiB (`512/16 = 32 MiB/shard` -> `512/4 = 128 MiB/shard`; fixes the
    // 32 GiB shard-budget inversion spotted by `5060ti-lead` in `NS3-2.5`).
    let max_entry = zlib_cache_max_entry_for_host(ram_gib, false, true);
    if max_entry > ZLIB_CACHE_MAX_ENTRY
        && total_bytes / ZLIB_CACHE_SHARDS < max_entry.saturating_mul(2)
    {
        ZLIB_CACHE_MID_SHARDS
    } else {
        ZLIB_CACHE_SHARDS
    }
}
const ZLIB_ADMIT_SETS: usize = 128;
const ZLIB_ADMIT_WAYS: usize = 4;
const UNCACHED_RETRY_SECTOR: usize = 4096;
/// Maximum record size reread past the OS file cache after a failed decode
/// (`W23A-10(a)`, ref `11-larp-rtx a97e4e32`). Decoupled from `ZLIB_CACHE_MAX_ENTRY`
/// (`4 MiB`) because retries are rare and freed immediately (`#5035`: `5.7 MiB` record).
const UNCACHED_RETRY_MAX: usize = 16 << 20;
const LOW_RAM_ENGAGE_BYTES: u64 = 3 << 30;
const LOW_RAM_RELEASE_BYTES: u64 = 5 << 30;
const LOW_RAM_CHECK_MS: u64 = 250;

static DSTORAGE_SLOW_COUNT: AtomicU64 = AtomicU64::new(0);
static DSTORAGE_WAIT_US_TOTAL: AtomicU64 = AtomicU64::new(0);
static DSTORAGE_WAIT_US_MAX: AtomicU64 = AtomicU64::new(0);

/// Snapshot of DStorage hitch/latency metrics for telemetry (`W14E-3`, `WL-E7`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DstorageHitchSnapshot {
    pub slow_requests_100ms: u64,
    pub wait_us_total: u64,
    pub wait_us_max: u64,
    pub zlib_cache_bytes: u64,
    pub zlib_cache_low_ram: bool,
}

pub fn dstorage_hitch_snapshot() -> DstorageHitchSnapshot {
    DstorageHitchSnapshot {
        slow_requests_100ms: DSTORAGE_SLOW_COUNT.load(Ordering::Relaxed),
        wait_us_total: DSTORAGE_WAIT_US_TOTAL.load(Ordering::Relaxed),
        wait_us_max: DSTORAGE_WAIT_US_MAX.load(Ordering::Relaxed),
        zlib_cache_bytes: zlib_ram_cache().cached_bytes.load(Ordering::Relaxed) as u64,
        zlib_cache_low_ram: low_ram(),
    }
}

/// Whether `LARP_DSTORAGE_RETRY_UNCACHED` (default ON; `0`/`off`/`false`/`no`
/// disables) retries `INVALID_DATA` file decodes once via `FILE_FLAG_NO_BUFFERING`
/// (`WL-A3`, `26-mandy` `e3340e3b5`).
fn uncached_retry() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("LARP_DSTORAGE_RETRY_UNCACHED")
                .ok()
                .as_deref()
                .map(|s| s.trim().to_ascii_lowercase())
                .as_deref(),
            Some("0" | "off" | "false" | "no")
        )
    })
}

/// Sector-aligned `(aligned_offset, aligned_len, head_skip)` for `read_uncached_at`,
/// capped at [`UNCACHED_RETRY_MAX`] (`16 MiB`).
fn sector_span(offset: u64, len: usize, sector: usize) -> Option<(u64, usize, usize)> {
    if len == 0 || sector == 0 || !sector.is_power_of_two() {
        return None;
    }
    let mask = (sector - 1) as u64;
    let aligned_offset = offset & !mask;
    let head_skip = (offset - aligned_offset) as usize;
    let total = head_skip.checked_add(len)?;
    let aligned_len = total.checked_next_multiple_of(sector)?;
    if aligned_len > UNCACHED_RETRY_MAX {
        return None;
    }
    Some((aligned_offset, aligned_len, head_skip))
}

struct PageAlignedBuf {
    ptr: *mut u8,
    layout: std::alloc::Layout,
    head_skip: usize,
    data_len: usize,
}

// SAFETY: uniquely owns the heap allocation produced by `std::alloc::alloc`.
unsafe impl Send for PageAlignedBuf {}

impl PageAlignedBuf {
    fn alloc(aligned_len: usize, align: usize, head_skip: usize, data_len: usize) -> Result<Self, HRESULT> {
        let layout = std::alloc::Layout::from_size_align(aligned_len, align).map_err(|_| E_INVALIDARG)?;
        // SAFETY: `aligned_len > 0` (checked by `sector_span`).
        let ptr = unsafe { std::alloc::alloc(layout) };
        if ptr.is_null() {
            return Err(E_OUTOFMEMORY);
        }
        Ok(Self { ptr, layout, head_skip, data_len })
    }

    fn as_mut_aligned(&mut self) -> &mut [u8] {
        // SAFETY: exclusive ownership of `layout.size()` bytes.
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.layout.size()) }
    }
}

impl std::ops::Deref for PageAlignedBuf {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        // SAFETY: `head_skip + data_len <= layout.size()` and fully read before returning.
        unsafe { std::slice::from_raw_parts(self.ptr.add(self.head_skip), self.data_len) }
    }
}

impl Drop for PageAlignedBuf {
    fn drop(&mut self) {
        // SAFETY: allocated with this exact `layout`.
        unsafe { std::alloc::dealloc(self.ptr, self.layout) };
    }
}

fn read_uncached_at(file: &std::fs::File, offset: u64, len: usize) -> Result<PageAlignedBuf, HRESULT> {
    use windows_sys::Win32::Storage::FileSystem::FILE_FLAG_NO_BUFFERING;
    let (aligned_offset, aligned_len, head_skip) =
        sector_span(offset, len, UNCACHED_RETRY_SECTOR).ok_or(E_INVALIDARG)?;
    let reopened = reopen_read_handle(file, FILE_FLAG_NO_BUFFERING).ok_or(E_FAIL)?;
    let mut buf = PageAlignedBuf::alloc(aligned_len, UNCACHED_RETRY_SECTOR, head_skip, len)?;
    let required = head_skip + len;
    let mut done = 0usize;
    while done < required {
        let slice = &mut buf.as_mut_aligned()[done..];
        let at = checked_read_offset(aligned_offset, done)?;
        match shield::file_read(|| reopened.seek_read(slice, at)) {
            Ok(0) => return Err(END_OF_FILE),
            Ok(n) if n > slice.len() => return Err(E_FAIL),
            Ok(n) => {
                done += n;
                if done < required && (n & (UNCACHED_RETRY_SECTOR - 1)) != 0 {
                    return Err(END_OF_FILE);
                }
            }
            Err(e) => return Err(from_win32(&e)),
        }
    }
    Ok(buf)
}

fn low_ram() -> bool {
    static LAST_MS: AtomicU64 = AtomicU64::new(0);
    static LAST_OS_PROBE_MS: AtomicU64 = AtomicU64::new(0);
    static START: OnceLock<std::time::Instant> = OnceLock::new();
    let now_ms = START.get_or_init(std::time::Instant::now).elapsed().as_millis() as u64;
    let prev = LAST_MS.load(Ordering::Relaxed);
    if now_ms.saturating_sub(prev) >= LOW_RAM_CHECK_MS
        && LAST_MS
            .compare_exchange(prev, now_ms, Ordering::Relaxed, Ordering::Relaxed)
            .is_ok()
    {
        // V7-A0b #4: prefer the lock-free commit headroom cached by `pipeline::make`'s
        // background progress thread (`0` syscalls on DStorage decoder threads!). Only
        // fall back to direct `EnumPageFilesW` / `GetDiskFreeSpaceExW` every 5 s before
        // that thread has published its first sample.
        let headroom = larp_gpu::commit_pressure::last_headroom_bytes().or_else(|| {
            let prev_os = LAST_OS_PROBE_MS.load(Ordering::Relaxed);
            if prev_os != 0 && now_ms.saturating_sub(prev_os) < 5_000 {
                return None;
            }
            if LAST_OS_PROBE_MS
                .compare_exchange(prev_os, now_ms.max(1), Ordering::Relaxed, Ordering::Relaxed)
                .is_err()
            {
                return None;
            }
            let c = larp_gpu::commit_pressure::system_commit()?;
            let files = larp_gpu::commit_pressure::page_files();
            let growth = larp_gpu::commit_pressure::usable_growth(
                files.as_deref().unwrap_or(&[]),
                larp_gpu::commit_pressure::drive_free,
                larp_gpu::commit_pressure::PAGE_FILE_DRIVE_RESERVE,
            );
            Some(c.limit.saturating_sub(c.used).saturating_add(growth))
        });
        if let Some(headroom) = headroom {
            let headroom_gib = headroom >> 30;
            let scale_on = commit_scale_enabled();
            let was = LOW_RAM_ACTIVE.load(Ordering::Relaxed);
            let is_low = if was {
                headroom < LOW_RAM_RELEASE_BYTES
            } else {
                headroom < LOW_RAM_ENGAGE_BYTES
            };
            if is_low != was {
                LOW_RAM_ACTIVE.store(is_low, Ordering::Release);
                if is_low {
                    request_zlib_cache_release();
                }
            }
            let pressure_low =
                is_low || (zlib_reclaim_enabled() && ZLIB_UNDER_PRESSURE.load(Ordering::Relaxed));
            reuse::update_budget_for_host(total_ram_gib(), Some(headroom_gib), scale_on);
            update_large_unbuf_cap_with_pressure(
                total_ram_gib(),
                Some(headroom_gib),
                scale_on,
                pressure_low,
            );
        }
    }
    LOW_RAM_ACTIVE.load(Ordering::Acquire)
}

/// Releases optional queued store copies and lock-free zlib RAM cache shards
/// before retrying a failed allocation (`20-tequila 5f62b8b`).
#[cold]
fn release_caches() {
    let _ = store::release_queued();
    let _ = shared_aligned_pool().drain();
    let _ = try_release_zlib_cache_on_oom();
}

fn try_reserve_recovering(
    buf: &mut Vec<u8>,
    len: usize,
    mut reserve: impl FnMut(&mut Vec<u8>, usize) -> Result<(), std::collections::TryReserveError>,
    release: impl FnOnce(),
) -> Result<(), HRESULT> {
    if reserve(buf, len).is_ok() {
        return Ok(());
    }
    release();
    reserve(buf, len).map_err(|_| E_OUTOFMEMORY)
}

fn maybe_release_pending_flag(flag: &AtomicBool) -> bool {
    // Relaxed load avoids bouncing the shared cache line with an AcqRel swap on
    // every worker batch iteration when no release has been requested.
    flag.load(Ordering::Relaxed) && flag.swap(false, Ordering::AcqRel)
}
static ZLIB_UNDER_PRESSURE: AtomicBool = AtomicBool::new(false);

/// Opt-in RAM-pressure hook gated by `LARP_DSTORAGE_ZLIB_RECLAIM=1`.
/// Keeps `LARP_DSTORAGE_STORE_ZLIB` default OFF and never blocks callers.
pub fn ram_pressure(low: bool) {
    if !zlib_reclaim_enabled() {
        return;
    }
    ZLIB_UNDER_PRESSURE.store(low, Ordering::Release);
    if low {
        zlib_ram_cache().release_pending.store(true, Ordering::Release);
    }
    update_large_unbuf_cap(
        total_ram_gib(),
        larp_gpu::commit_pressure::last_headroom_bytes().map(|b| b >> 30),
        commit_scale_enabled(),
    );
}

#[inline]
fn zlib_under_pressure() -> bool {
    low_ram() || (zlib_reclaim_enabled() && ZLIB_UNDER_PRESSURE.load(Ordering::Relaxed))
}

/// Signals DStorage workers to drop `ZlibRamCache` off the present thread (`W14A-17`).
pub fn request_zlib_cache_release() {
    zlib_ram_cache().release_pending.store(true, Ordering::Release);
}

/// Lock-free OOM reclaim hook (`WL-A9`): drains shards obtainable via `try_lock`
/// and drops all evicted `Arc<[u8]>` buffers outside the shard locks.
pub(crate) fn try_release_zlib_cache_on_oom() -> u64 {
    zlib_ram_cache().try_clear_lockfree()
}

/// Serializes unit tests that mutate or observe the process-global `zlib_ram_cache()`
/// against OOM-reclaim unit tests in `xmem` that invoke `try_release_zlib_cache_on_oom()`.
#[cfg(test)]
pub(crate) static GLOBAL_ZLIB_CACHE_TEST_LOCK: Mutex<()> = Mutex::new(());

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum ZlibKey {
    File(store::Key),
    Memory([u8; 32], u32),
}

impl ZlibKey {
    #[inline]
    fn shard_seed(&self) -> u64 {
        match self {
            Self::File(k) => k.shard_index() as u64,
            Self::Memory(hash, size) => {
                u64::from_le_bytes(hash[..8].try_into().unwrap_or_default())
                    ^ (u64::from(*size).rotate_left(13))
            }
        }
    }
}

enum ZlibLookup {
    Hit(Arc<[u8]>),
    Admit,
    Skip,
}

struct ZlibShard {
    map: std::collections::HashMap<ZlibKey, (Arc<[u8]>, bool)>,
    order: std::collections::VecDeque<ZlibKey>,
    bytes: usize,
    /// `ZLIB_ADMIT_SETS * (16 / active_shards)`-set × 4-way set-associative admission ring
    /// (preserves `8192` total slots when `active_shards` narrows to `4` for large chunks).
    seen: Vec<[u64; ZLIB_ADMIT_WAYS]>,
    seen_pos: Vec<u8>,
}

struct ZlibRamCache {
    active_shards: usize,
    max_entries_per_shard: usize,
    admit_sets: usize,
    shard_budget: usize,
    ram_gib: Option<u64>,
    large_entry_enabled: bool,
    cached_bytes: AtomicUsize,
    release_pending: AtomicBool,
    shards: [Mutex<ZlibShard>; ZLIB_CACHE_SHARDS],
}

impl ZlibRamCache {
    #[cfg(test)]
    fn new(total_bytes: usize) -> Self {
        Self::new_for_host(total_bytes, None, false)
    }

    fn new_for_host(total_bytes: usize, ram_gib: Option<u64>, large_entry_enabled: bool) -> Self {
        let active_shards = zlib_cache_active_shards_for(total_bytes, ram_gib, large_entry_enabled);
        let shard_scale = (ZLIB_CACHE_SHARDS / active_shards).max(1);
        let max_entries_per_shard = ZLIB_CACHE_MAX_ENTRIES_PER_SHARD * shard_scale;
        let admit_sets = ZLIB_ADMIT_SETS * shard_scale;
        debug_assert!(admit_sets.is_power_of_two());
        let shard_budget = total_bytes / active_shards;
        Self {
            active_shards,
            max_entries_per_shard,
            admit_sets,
            shard_budget,
            ram_gib,
            large_entry_enabled,
            cached_bytes: AtomicUsize::new(0),
            release_pending: AtomicBool::new(false),
            shards: std::array::from_fn(|i| {
                let sets = if i < active_shards { admit_sets } else { 0 };
                Mutex::new(ZlibShard {
                    map: std::collections::HashMap::new(),
                    order: std::collections::VecDeque::new(),
                    bytes: 0,
                    seen: vec![[0; ZLIB_ADMIT_WAYS]; sets],
                    seen_pos: vec![0; sets],
                })
            }),
        }
    }

    #[inline]
    fn accepts_at(&self, len: usize, low_ram: bool) -> bool {
        let max_entry = zlib_cache_max_entry_for_host(self.ram_gib, low_ram, self.large_entry_enabled);
        !low_ram
            && self.shard_budget > 0
            && len > 0
            && len <= max_entry
            && len <= self.shard_budget
    }

    #[inline]
    fn accepts(&self, len: usize) -> bool {
        self.accepts_at(len, zlib_under_pressure())
    }

    #[inline]
    fn shard_of(&self, key: &ZlibKey) -> usize {
        (key.shard_seed() as usize) & (self.active_shards - 1)
    }

    #[inline]
    fn key_tag(key: &ZlibKey) -> u64 {
        let mut h = key.shard_seed().wrapping_mul(0x9E37_79B9_7F4A_7C15);
        h ^= h >> 30;
        h.max(1)
    }

    /// Attempts to lock a speculative RAM-cache shard without blocking live demand
    /// traffic (`NS3-9.4` / `20-tequila 6e7e433b`). Returns `None` on contention
    /// (`WouldBlock`) so callers shed the speculative cache touch cleanly without
    /// dropping any demand read. Poisoned locks recover identically to `.lock()`.
    #[inline]
    fn try_lock_shard(&self, idx: usize) -> Option<MutexGuard<'_, ZlibShard>> {
        match self.shards[idx].try_lock() {
            Ok(guard) => Some(guard),
            Err(std::sync::TryLockError::Poisoned(e)) => Some(e.into_inner()),
            Err(std::sync::TryLockError::WouldBlock) => {
                PREFETCH_SHED_CONTENDED.fetch_add(1, Ordering::Relaxed);
                None
            }
        }
    }

    #[inline]
    fn contains(&self, key: &ZlibKey) -> bool {
        if self.shard_budget == 0 || zlib_under_pressure() {
            return false;
        }
        let Some(shard) = self.try_lock_shard(self.shard_of(key)) else {
            return false;
        };
        shard.map.contains_key(key)
    }

    fn lookup_or_admit_at(&self, key: &ZlibKey, entry_len: usize, low_ram: bool) -> ZlibLookup {
        self.lookup_or_admit_mode(key, entry_len, low_ram, false)
    }

    fn lookup_or_admit_from_store(&self, key: &ZlibKey, entry_len: usize) -> ZlibLookup {
        self.lookup_or_admit_mode(key, entry_len, zlib_under_pressure(), true)
    }

    fn lookup_or_admit_mode(
        &self,
        key: &ZlibKey,
        entry_len: usize,
        low_ram: bool,
        from_store: bool,
    ) -> ZlibLookup {
        if self.shard_budget == 0 || low_ram {
            return ZlibLookup::Skip;
        }
        let Some(mut shard) = self.try_lock_shard(self.shard_of(key)) else {
            return ZlibLookup::Skip;
        };
        if let Some((hit, referenced)) = shard.map.get_mut(key) {
            *referenced = true;
            if hit.len() > ZLIB_CACHE_MAX_ENTRY {
                ZLIB_CACHE_LARGE_HITS.fetch_add(1, Ordering::Relaxed);
            }
            return ZlibLookup::Hit(hit.clone());
        }
        let tag = Self::key_tag(key);
        let set = ((tag >> 8) as usize) & (self.admit_sets - 1);
        let pos = (shard.seen_pos[set] as usize) & (ZLIB_ADMIT_WAYS - 1);
        let ways = &mut shard.seen[set];
        if ways[0] == tag || ways[1] == tag || ways[2] == tag || ways[3] == tag {
            if entry_len > ZLIB_CACHE_MAX_ENTRY {
                ZLIB_CACHE_LARGE_REPEAT_SEEN.fetch_add(1, Ordering::Relaxed);
            }
            return ZlibLookup::Admit;
        }
        let calm_whale = !from_store
            && self.ram_gib.is_some_and(|g| g >= 24)
            && entry_len >= ZLIB_DIRECT_ADMIT_MIN_BYTES;
        if calm_whale && self.accepts_at(entry_len, low_ram) {
            ZLIB_RAM_DIRECT_ADMIT.fetch_add(1, Ordering::Relaxed);
            return ZlibLookup::Admit;
        }
        ways[pos] = tag;
        shard.seen_pos[set] = shard.seen_pos[set].wrapping_add(1);
        ZlibLookup::Skip
    }

    fn lookup_or_admit(&self, key: &ZlibKey, entry_len: usize) -> ZlibLookup {
        self.lookup_or_admit_at(key, entry_len, zlib_under_pressure())
    }

    fn insert_at(&self, key: ZlibKey, bytes: Arc<[u8]>, low_ram: bool) {
        let len = bytes.len();
        if !self.accepts_at(len, low_ram) {
            return;
        }
        let mut evicted: Vec<Arc<[u8]>> = Vec::new();
        {
            let Some(mut shard) = self.try_lock_shard(self.shard_of(&key)) else {
                return;
            };
            if shard.map.contains_key(&key) {
                return;
            }
            while shard.bytes + len > self.shard_budget
                || shard.order.len() >= self.max_entries_per_shard
            {
                let Some(old_key) = shard.order.pop_front() else {
                    break;
                };
                // Second-chance CLOCK: give hot referenced entries another pass before eviction.
                if let Some((_, referenced)) = shard.map.get_mut(&old_key)
                    && std::mem::take(referenced)
                {
                    shard.order.push_back(old_key);
                    continue;
                }
                if let Some((old_val, _)) = shard.map.remove(&old_key) {
                    let old_len = old_val.len();
                    shard.bytes = shard.bytes.saturating_sub(old_len);
                    self.cached_bytes.fetch_sub(old_len, Ordering::Relaxed);
                    evicted.push(old_val);
                }
            }
            shard.bytes += len;
            self.cached_bytes.fetch_add(len, Ordering::Relaxed);
            shard.map.insert(key, (bytes, false));
            shard.order.push_back(key);
            if len > ZLIB_CACHE_MAX_ENTRY {
                ZLIB_CACHE_LARGE_INSERTS.fetch_add(1, Ordering::Relaxed);
            }
        }
        drop(evicted);
    }

    fn insert(&self, key: ZlibKey, bytes: Arc<[u8]>) {
        self.insert_at(key, bytes, zlib_under_pressure());
    }

    /// Drops every cached chunk off the present thread; freed buffers drop outside shard locks.
    fn clear(&self) -> u64 {
        let mut freed = 0u64;
        for shard_lock in &self.shards {
            let (map, order) = {
                let mut shard = shard_lock.lock().unwrap_or_else(|e| e.into_inner());
                if shard.map.is_empty() && shard.bytes == 0 {
                    continue;
                }
                let bytes = std::mem::take(&mut shard.bytes);
                self.cached_bytes.fetch_sub(bytes, Ordering::Relaxed);
                freed += bytes as u64;
                (std::mem::take(&mut shard.map), std::mem::take(&mut shard.order))
            };
            drop(order);
            drop(map);
        }
        freed
    }

    /// Non-blocking clear for OOM commit retries (`try_lock` per shard; never blocks).
    fn try_clear_lockfree(&self) -> u64 {
        let mut freed = 0u64;
        for shard_lock in &self.shards {
            let Ok(mut shard) = shard_lock.try_lock() else {
                continue;
            };
            if shard.map.is_empty() && shard.bytes == 0 {
                continue;
            }
            let bytes = std::mem::take(&mut shard.bytes);
            self.cached_bytes.fetch_sub(bytes, Ordering::Relaxed);
            freed += bytes as u64;
            let map = std::mem::take(&mut shard.map);
            let order = std::mem::take(&mut shard.order);
            drop(shard);
            drop(order);
            drop(map);
        }
        freed
    }

    fn maybe_release_off_present(&self) {
        let pending = maybe_release_pending_flag(&self.release_pending);
        let pressure = zlib_under_pressure();
        if (pending || pressure) && self.cached_bytes.load(Ordering::Relaxed) > 0 {
            let freed = self.clear();
            if freed > 0 {
                tracing::info!(
                    freed_mb = freed >> 20,
                    low_ram = low_ram(),
                    reclaim_pressure = ZLIB_UNDER_PRESSURE.load(Ordering::Relaxed),
                    "dstorage: released zlib RAM cache off present thread"
                );
            }
        }
    }
}

#[cfg(test)]
fn default_zlib_cache_mb(ram_gib: Option<u64>) -> usize {
    default_zlib_cache_mb_scaled(ram_gib, None, false)
}

fn default_zlib_cache_mb_scaled(
    ram_gib: Option<u64>,
    headroom_gib: Option<u64>,
    scale_on: bool,
) -> usize {
    let base = match ram_gib {
        Some(48..) => 1024,
        Some(24..=47) => 512,
        Some(15..=23) | None => 192,
        Some(_) => 0,
    };
    if !scale_on {
        return base;
    }
    if let Some(h) = headroom_gib {
        if h < 2 {
            return 0;
        }
        if h < 4 {
            return base.min(64);
        }
    }
    if matches!(ram_gib, Some(..=16)) {
        return base.min(96);
    }
    base
}

fn current_commit_headroom_gib() -> Option<u64> {
    let c = larp_gpu::commit_pressure::system_commit()?;
    let files = larp_gpu::commit_pressure::page_files();
    let growth = larp_gpu::commit_pressure::usable_growth(
        files.as_deref().unwrap_or(&[]),
        larp_gpu::commit_pressure::drive_free,
        larp_gpu::commit_pressure::PAGE_FILE_DRIVE_RESERVE,
    );
    Some(c.limit.saturating_sub(c.used).saturating_add(growth) >> 30)
}

fn zlib_ram_cache() -> &'static ZlibRamCache {
    static CACHE: OnceLock<ZlibRamCache> = OnceLock::new();
    CACHE.get_or_init(|| {
        let ram = total_ram_gib();
        let headroom = current_commit_headroom_gib();
        let scale_on = commit_scale_enabled();
        let large_on = large_zlib_cache_enabled();
        reuse::update_budget_for_host(ram, headroom, scale_on);
        update_large_unbuf_cap(ram, headroom, scale_on);
        let mb = std::env::var("LARP_INFLATE_CACHE_MB").ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or_else(|| default_zlib_cache_mb_scaled(ram, headroom, scale_on))
            .min(2048);
        let active_shards = zlib_cache_active_shards_for(mb << 20, ram, large_on);
        let shard_scale = (ZLIB_CACHE_SHARDS / active_shards).max(1);
        let max_entries_per_shard = ZLIB_CACHE_MAX_ENTRIES_PER_SHARD * shard_scale;
        let admit_slots_total = active_shards * ZLIB_ADMIT_SETS * shard_scale * ZLIB_ADMIT_WAYS;
        tracing::info!(
            mb,
            ram_gib = ?ram,
            headroom_gib = ?headroom,
            commit_scale = scale_on,
            large_entry = large_on,
            active_shards,
            max_entries_per_shard,
            max_entries_total = active_shards * max_entries_per_shard,
            admit_slots_total,
            max_entry_mib = zlib_cache_max_entry_for_host(ram, current_pressure_low(), large_on) >> 20,
            "dstorage: in-memory second-chance CLOCK zlib chunk cache (LARP_INFLATE_CACHE_MB=0 disables)"
        );
        ZlibRamCache::new_for_host(mb << 20, ram, large_on)
    })
}

/// Inflates a zlib stream into `out`, returning the bytes written. A stream
/// that ends short of `out` passes: the title's chunks fill it exactly, and
/// nothing says that is required.
///
/// Fast path: standard non-dictionary RFC 1950 zlib streams (`CMF/FLG` header
/// valid, `FDICT == 0`) are inflated directly as raw RFC 1951 deflate, skipping
/// the per-byte Adler-32 checksum. Any framing mismatch or error falls back
/// cleanly to full zlib inflate.
#[inline]
fn should_skip_inflate_backoff(holding_input: bool, frame: u64, pending: usize) -> bool {
    holding_input || frame < 180 || pending >= BURST_BOOST_PENDING
}

static SHORT_INFLATE_WARNS: AtomicU64 = AtomicU64::new(0);
const SHORT_INFLATE_WARN_LIMIT: u64 = 8;

/// Records a short zlib inflate (`written < expected`) and returns whether to log (first 8).
#[inline]
fn note_short_inflate(written: usize, expected: usize) -> bool {
    written < expected && SHORT_INFLATE_WARNS.fetch_add(1, Ordering::Relaxed) < SHORT_INFLATE_WARN_LIMIT
}

fn inflate(source: &[u8], out: &mut [u8]) -> Result<usize, HRESULT> {
    let _zone = larp_tracy::zone!("dstorage: inflate");
    // W15C-7 (`L10-univied f69eb33`): yield briefly when frame-critical
    // encode/translator threads are waiting for work, EXCEPT during heavy
    // loading / world-entry backlog where stalling inflate prolongs entry.
    if larp_core::translators_awaited() > 0 {
        if should_skip_inflate_backoff(
            larp_gpu::pipeline::holding_input(),
            larp_gpu::frame::current(),
            LAST_PENDING_READS.load(Ordering::Relaxed),
        ) {
            INFLATE_BACKOFF_SKIPPED.fetch_add(1, Ordering::Relaxed);
        } else if larp_core::backoff_if_translators_awaited() {
            INFLATE_BACKOFF_YIELDS.fetch_add(1, Ordering::Relaxed);
        }
    }
    let expected = out.len();
    let written = stats::timed(Phase::Inflate, || inflate_into(source, out))?;
    if note_short_inflate(written, expected) {
        tracing::warn!(
            src_len = source.len(),
            written,
            expected,
            "dstorage: short zlib inflate output (first 8 warned)"
        );
    }
    Ok(written)
}

fn alloc_zeroed(size: usize) -> Result<Vec<u8>, HRESULT> {
    let mut buf = Vec::new();
    try_reserve_recovering(&mut buf, size, Vec::try_reserve_exact, release_caches)?;
    buf.resize(size, 0);
    Ok(buf)
}

fn checked_read_offset(base: u64, done: usize) -> Result<u64, HRESULT> {
    u64::try_from(done)
        .ok()
        .and_then(|n| base.checked_add(n))
        .ok_or(E_INVALIDARG)
}

fn inflate_run(state: &mut zlib_rs::Inflate, zlib_header: bool, source: &[u8], out: &mut [u8]) -> Result<usize, zlib_rs::Status> {
    state.reset(zlib_header);
    // `Inflate::decompress` cannot distinguish a valid empty stream or an
    // exact-fill trailer-only step (Adler-32 / empty sync-flush block) from an
    // insufficient buffer when `avail_out == 0`, so pass a 1-byte scratch
    // slice whenever `out_pos >= out_len` and reject any byte past `out_len`
    // (`51-larp-battlemage 32b5481`, W12A-22c).
    let out_len = out.len();
    let mut scratch = [0u8; 1];
    let (mut in_pos, mut out_pos) = (0usize, 0usize);
    let status = loop {
        let dest = if out_pos < out_len {
            &mut out[out_pos..]
        } else {
            &mut scratch[..]
        };
        match state.decompress(
            &source[in_pos..],
            dest,
            zlib_rs::InflateFlush::NoFlush,
        ) {
            Ok(zlib_rs::Status::StreamEnd) => break Ok(zlib_rs::Status::StreamEnd),
            Ok(zlib_rs::Status::Ok) => {
                let next_in = state.total_in() as usize;
                let next_out = state.total_out() as usize;
                if next_out > out_len {
                    break Ok(zlib_rs::Status::BufError);
                }
                if next_in == in_pos && next_out == out_pos {
                    break Ok(zlib_rs::Status::BufError);
                }
                in_pos = next_in;
                out_pos = next_out;
            }
            other => break other,
        }
    };
    let written = state.total_out() as usize;
    match status {
        Ok(zlib_rs::Status::StreamEnd) if written <= out_len => Ok(written),
        Ok(other) => Err(other),
        Err(_) => Err(zlib_rs::Status::BufError),
    }
}

/// Whether `libdeflate 1.27` is used for DirectStorage zlib/deflate inflation
/// (default ON; set `LARP_INFLATE=zlib` or `0` to fall back to `zlib-rs`).
fn use_libdeflate() -> bool {
    static USE: OnceLock<bool> = OnceLock::new();
    *USE.get_or_init(|| {
        let on = !matches!(
            std::env::var("LARP_INFLATE")
                .ok()
                .as_deref()
                .map(|s| s.trim().to_ascii_lowercase())
                .as_deref(),
            Some("zlib" | "zlib-rs" | "pure" | "0" | "off" | "false")
        );
        if on {
            tracing::info!("dstorage: zlib/deflate streams inflated with libdeflate 1.27 (set LARP_INFLATE=zlib for zlib-rs)");
        }
        on
    })
}

thread_local! {
    static LIBDEFLATE: std::cell::RefCell<Option<larp_deflate::Decompressor>> =
        std::cell::RefCell::new(larp_deflate::Decompressor::new());
}

/// Validates a 2-byte RFC 1950 zlib header (CM=8, CINFO<=7, FDICT=0, FCHECK).
#[inline]
fn has_valid_zlib_header(source: &[u8]) -> bool {
    source.len() >= 2 && {
        let cmf = source[0];
        let flg = source[1];
        (cmf & 0x0f) == 8
            && (cmf >> 4) <= 7
            && (flg & 0x20) == 0
            && (((u16::from(cmf) << 8) | u16::from(flg)) % 31) == 0
    }
}

/// Inflates into a freshly allocated `Vec<u8>` without pre-zeroing via
/// `libdeflate` (`skuza-oss/vodka` `2475487`, `LadrilloEnBici/Allan` `6dc4780`).
/// Valid RFC 1950 zlib streams (`len >= 6`) use `deflate_raw_uninit` over
/// `&source[2..len - 4]` to skip Adler-32 checksums on BCPack+ZLIB textures,
/// falling back to `zlib_uninit` on non-`Error(3)` failures (and then zero-filled
/// [`inflate_into`] for raw-deflate or missing-Adler-32 streams).
fn inflate_owned(source: &[u8], size: usize) -> Result<Vec<u8>, HRESULT> {
    let mut bytes = Vec::new();
    try_reserve_recovering(&mut bytes, size, Vec::try_reserve_exact, release_caches)?;
    if size != 0 && use_libdeflate() {
        let valid_hdr = has_valid_zlib_header(source);
        let decoded = LIBDEFLATE.with_borrow_mut(|slot| {
            let d = slot.as_mut()?;
            let out = &mut bytes.spare_capacity_mut()[..size];
            if valid_hdr {
                // Pass `&source[2..]` directly so libdeflate stops at the RFC 1951
                // EOB marker in a single pass even when a chunk omits its 4-byte
                // Adler-32 trailer or carries trailing zero padding.
                match d.deflate_raw_uninit(&source[2..], out) {
                    Ok(written) => return Some(written),
                    Err(larp_deflate::Error(3)) => return None,
                    Err(_) => return None,
                }
            }
            d.zlib_uninit(source, out).ok()
        });
        if let Some(written) = decoded
            && written <= size
        {
            // SAFETY: `deflate_raw_uninit`/`zlib_uninit` returned `Ok(written)` and initialized `..written`.
            unsafe { bytes.set_len(written) };
            if note_short_inflate(written, size) {
                tracing::warn!(
                    src_len = source.len(),
                    written,
                    expected = size,
                    "dstorage: short zlib inflate_owned output (first 8 warned)"
                );
            }
            return Ok(bytes);
        }
    }
    bytes.resize(size, 0);
    let written = inflate_into(source, &mut bytes)?;
    if note_short_inflate(written, size) {
        tracing::warn!(
            src_len = source.len(),
            written,
            expected = size,
            "dstorage: short zlib inflate_owned output (first 8 warned)"
        );
    }
    bytes.truncate(written);
    Ok(bytes)
}

fn inflate_intermediate<'a>(
    source: &[u8],
    size: usize,
    slot: &'a mut reuse::Slot<'_>,
) -> Result<reuse::Source<'a>, HRESULT> {
    if reuse::on()
        && let Some(packed) = slot.try_get_kept(size)
    {
        let n = inflate(source, packed)?;
        return Ok(reuse::Source::Inflated(reuse::Buf::Kept(packed), n));
    }
    let bytes = hitch_phase(larp_gpu::hitch::DstoragePhase::Decode, || {
        stats::timed(Phase::Inflate, || inflate_owned(source, size))
    })?;
    let n = bytes.len();
    Ok(reuse::Source::Inflated(reuse::Buf::Fresh(bytes), n))
}

fn inflate_into(source: &[u8], out: &mut [u8]) -> Result<usize, HRESULT> {
    inflate_into_mode(source, out, use_libdeflate())
}

fn inflate_into_mode(source: &[u8], out: &mut [u8], libdeflate: bool) -> Result<usize, HRESULT> {
    thread_local! {
        static RAW_INFLATE: std::cell::RefCell<zlib_rs::Inflate> =
            std::cell::RefCell::new(zlib_rs::Inflate::new(false, 15));
        static INFLATE: std::cell::RefCell<zlib_rs::Inflate> =
            std::cell::RefCell::new(zlib_rs::Inflate::new(true, 15));
    }
    let valid_hdr = has_valid_zlib_header(source);
    let raw_src = if valid_hdr { &source[2..] } else { source };
    if libdeflate && !out.is_empty() {
        let fast = LIBDEFLATE.with_borrow_mut(|slot| {
            let d = slot.as_mut()?;
            // Try `&source[2..]` directly when `valid_hdr` is set so RFC 1950 zlib
            // streams (standard, zero-padded, or missing their 4-byte Adler-32
            // trailer) decode in ONE pass instead of failing truncated and retrying
            // three times over multi-MiB chunks.
            match d.deflate_raw(raw_src, out) {
                Ok(written) => return Some(written),
                Err(larp_deflate::Error(3)) => return None,
                Err(_) => {}
            }
            if valid_hdr {
                // `libdeflate::zlib` parses the exact same 2-byte header and
                // `&source[2..]` stream before checking Adler-32, so only retry
                // from offset 0 (false-positive RFC 1950 header on a raw stream).
                return d.deflate_raw(source, out).ok();
            }
            match d.zlib(source, out) {
                Ok(written) => Some(written),
                Err(larp_deflate::Error(3)) => None,
                Err(_) => None,
            }
        });
        if let Some(written) = fast {
            return Ok(written);
        }
        ZLIB_RS_FALLBACKS.fetch_add(1, Ordering::Relaxed);
    }
    if let Ok(written) =
        RAW_INFLATE.with_borrow_mut(|state| inflate_run(state, false, raw_src, out))
    {
        return Ok(written);
    }
    if valid_hdr
        && let Ok(written) =
            RAW_INFLATE.with_borrow_mut(|state| inflate_run(state, false, source, out))
    {
        return Ok(written);
    }
    INFLATE.with_borrow_mut(|state| match inflate_run(state, true, source, out) {
        Ok(written) => Ok(written),
        Err(other) => {
            tracing::debug!(?other, "dstorage: zlib stream");
            Err(INVALID_DATA)
        }
    })
}

/// The BCPack format's constant tables, parsed once for the process. If
/// they do not parse every BCPack request fails: one warning, then debug.
fn bcpack_tables() -> Result<&'static Tables, HRESULT> {
    static TABLES: OnceLock<Result<Tables, String>> = OnceLock::new();
    static WARNED: AtomicBool = AtomicBool::new(false);
    match TABLES.get_or_init(load_bcpack_tables) {
        Ok(tables) => Ok(tables),
        Err(why) if !WARNED.swap(true, Ordering::Relaxed) => {
            tracing::warn!("dstorage: BCPack requests fail: {why}");
            Err(E_NOTIMPL)
        }
        Err(_) => {
            tracing::trace!("dstorage: BCPack request failed: no tables");
            Err(E_NOTIMPL)
        }
    }
}

/// The tables larp ships with.
fn load_bcpack_tables() -> Result<Tables, String> {
    Tables::builtin().map_err(|e| format!("the built-in BCPack tables: {e}"))
}

/// Verifies `[request.offset, request.offset + request.source_size)` lies
/// inside the backing file before allocating `source_size` bytes (`#5914`).
fn check_file_range(request: &Request) -> Result<(), HRESULT> {
    if request.source_size == 0 || request.options & MEMORY_SOURCE != 0 {
        return Ok(());
    }
    // SAFETY: a file object we created; the title keeps it open.
    let state = &unsafe { &*request.source.cast::<Instance<File>>() }.state;
    let file_len = match state.file_len {
        Some(len) => len,
        None => state.file.metadata().map_err(|error| from_win32(&error))?.len(),
    };
    if request
        .offset
        .checked_add(u64::from(request.source_size))
        .is_none_or(|end| end > file_len)
    {
        return Err(END_OF_FILE);
    }
    Ok(())
}

/// A compressed request's source: borrowed from memory, or read from the
/// file into `slot`'s buffer (read whole, or the request fails).
fn read_source<'a>(request: &Request, slot: &'a mut reuse::Slot<'_>) -> Result<reuse::Source<'a>, HRESULT> {
    let _zone = larp_tracy::zone!("dstorage: read the source");
    let size = request.source_size as usize;
    if request.options & MEMORY_SOURCE != 0 {
        // SAFETY: the title's source holds `size` bytes until completion.
        let bytes = unsafe { std::slice::from_raw_parts(request.source.cast(), size) };
        return Ok(reuse::Source::Title(bytes));
    }
    check_file_range(request)?;
    let mut bytes = if let Some(kept) = slot.try_get_kept(size) {
        reuse::Buf::Kept(kept)
    } else {
        let mut fresh = Vec::new();
        try_reserve_recovering(&mut fresh, size, Vec::try_reserve_exact, release_caches)?;
        fresh.resize(size, 0);
        reuse::Buf::Fresh(fresh)
    };
    read_into(request, &mut bytes)?;
    Ok(reuse::Source::Read(bytes))
}

/// Fills `out` (the source size) from the request's file or memory.
fn read_into(request: &Request, out: &mut [u8]) -> Result<(), HRESULT> {
    let _zone = larp_tracy::zone!("dstorage: read");
    hitch_phase(larp_gpu::hitch::DstoragePhase::Read, || {
        stats::timed(Phase::Read, || read_from(request, out))
    })
}

/// The waits between reads that Windows refused for want of a resource, in ms
/// (`17-revive c704d81` / `iceboerg00/larp-amd`, GPL-3.0-or-later).
const RETRY_WAITS: [u64; 8] = [2, 5, 10, 20, 50, 100, 300, 1000];

/// `ERROR_NO_SYSTEM_RESOURCES` (1450), `ERROR_NONPAGED_SYSTEM_RESOURCES` (1451),
/// `ERROR_PAGED_SYSTEM_RESOURCES` (1452), `ERROR_WORKING_SET_QUOTA` (1453),
/// `ERROR_COMMITMENT_LIMIT` (1455), `ERROR_NOT_ENOUGH_MEMORY` (8),
/// `ERROR_OUTOFMEMORY` (14): a read that may succeed a moment later.
fn transient_read_error(error: &std::io::Error) -> bool {
    matches!(error.raw_os_error(), Some(8 | 14 | 1450 | 1451 | 1452 | 1453 | 1455))
}

/// Win32 `ERROR_NO_SYSTEM_RESOURCES` (1450): transient kernel pool/MDL exhaustion.
const ERROR_NO_SYSTEM_RESOURCES: i32 = 1450;
/// Floor chunk size when halving reads on Win32 1450 (`larpcity/larp` `40614d5e`).
const MIN_READ_CHUNK: usize = 64 << 10;

/// Halves `want` down toward [`MIN_READ_CHUNK`] rounded to a multiple of `align`
/// (preserving sector alignment for unbuffered handles). Returns `None` once at
/// or below the floor so the caller proceeds to transient backoff retries.
fn shrink_chunk_on_1450(want: usize, align: usize) -> Option<usize> {
    let align = align.max(1);
    let floor = MIN_READ_CHUNK.next_multiple_of(align);
    if want <= floor {
        return None;
    }
    let half = (want / 2) / align * align;
    Some(half.max(floor))
}

fn note_retried_read(error: &std::io::Error) {
    static SAID: AtomicBool = AtomicBool::new(false);
    if !SAID.swap(true, Ordering::Relaxed) {
        tracing::warn!(
            %error,
            "dstorage: Windows refused a read for want of a resource; retrying after a short wait (said once)"
        );
    }
}

/// Maximum single-SQE payload kept on the `4 KiB`-aligned registered `IoRing` unbuffered slab;
/// larger `FILE_FLAG_NO_BUFFERING` reads (`> 512 KiB`) issue one single-IRP overlapped `ReadFile`
/// (up to `64 MiB`) instead of splitting across `512 KiB` `IoRing` SQEs (`27.5 -> 4.8 ms` avg on Win11).
const UNBUF_IORING_SLAB_MAX: usize = 512 * 1024;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum UnbufReadBackend {
    IoRingSlab,
    OverlappedDirect,
}

#[inline]
fn unbuf_read_backend(
    use_ioring: bool,
    probed: bool,
    slab_on: bool,
    sector: usize,
    want: usize,
) -> UnbufReadBackend {
    if use_ioring && probed && slab_on && sector <= 4096 && want <= UNBUF_IORING_SLAB_MAX {
        UnbufReadBackend::IoRingSlab
    } else {
        UnbufReadBackend::OverlappedDirect
    }
}

/// Reads at least `required` bytes (up to `buf_len`) from `entry.unbuffered` at `offset`
/// into raw pointer `ptr`, where `(ptr, offset, buf_len)` are strictly `sector`-aligned.
/// Returns `Some(Ok(done))` with `done >= required` initialized bytes, or `None` to fall
/// back cleanly to the buffered path (e.g. `ERROR_INVALID_PARAMETER`).
///
/// # Safety
/// `ptr` must be exclusively valid for writes of `buf_len` bytes for the duration of this call.
unsafe fn read_unbuffered_aligned_raw(
    entry: &File,
    ub: &std::fs::File,
    sector: usize,
    offset: u64,
    ptr: *mut u8,
    buf_len: usize,
    required: usize,
    use_ioring: bool,
) -> Option<Result<usize, HRESULT>> {
    if required == 0 {
        return Some(Ok(0));
    }
    if required > buf_len || !is_unbuffered_aligned(ptr as usize, offset, buf_len, sector) {
        return None;
    }
    let mut done = 0usize;
    let mut waited = 0usize;
    let mut chunk_cap = buf_len;
    while done < required {
        let at = match checked_read_offset(offset, done) {
            Ok(at) => at,
            Err(hr) => return Some(Err(hr)),
        };
        let want = (buf_len - done).min(chunk_cap);
        let backend = unbuf_read_backend(
            use_ioring,
            entry.is_unbuffered_probed(),
            ioring::unbuf_slab_on(),
            sector,
            want,
        );
        let _io_guard = larp_gpu::watchdog::IoGuard::enter();
        let read_res = match backend {
            UnbufReadBackend::IoRingSlab => {
                // <= 512 KiB unbuffered reads use one 4 KiB-aligned registered slab SQE
                // instead of falling back to synchronous ReadFile.
                // SAFETY: `[done..done + want]` is exclusively owned inside `buf_len`.
                let chunk = unsafe { std::slice::from_raw_parts_mut(ptr.add(done), want) };
                ioring::read_unbuf_slab(ub, &entry.file, chunk, at, sector)
            }
            UnbufReadBackend::OverlappedDirect => {
                // > 512 KiB `FILE_FLAG_NO_BUFFERING` reads (and non-IoRing / >4 KiB sector)
                // issue a single overlapped `ReadFile` IRP (up to 64 MiB) instead of chopping
                // across 512 KiB `IoRing` SQEs.
                // SAFETY: `ptr + done` is valid for writes of `want` bytes within `buf_len`.
                unsafe { read_overlapped_chunk_raw(ub.as_raw_handle(), ptr.add(done), want, at) }
            }
        };
        match read_res {
            Ok(0) => return Some(Err(END_OF_FILE)),
            Ok(n) if n > want => return Some(Err(E_FAIL)),
            Ok(n) => {
                if matches!(backend, UnbufReadBackend::OverlappedDirect) {
                    entry.mark_unbuffered_ok();
                }
                done += n;
                if done >= required {
                    return Some(Ok(done));
                }
                // A short read not on a sector boundary occurs at EOF (or an unusual FS);
                // avoid issuing a follow-up unaligned `NO_BUFFERING` read.
                if (n & (sector - 1)) != 0 {
                    return None;
                }
                waited = 0;
            }
            Err(error) if is_unbuffered_unsupported(&error) => {
                entry.disable_unbuffered(&error);
                return None;
            }
            Err(error) if error.raw_os_error() == Some(ERROR_NO_SYSTEM_RESOURCES)
                && shrink_chunk_on_1450(want, sector).is_some() =>
            {
                chunk_cap = shrink_chunk_on_1450(want, sector).unwrap();
            }
            Err(error) if transient_read_error(&error) && waited < RETRY_WAITS.len() => {
                note_retried_read(&error);
                shield::retry_wait(std::time::Duration::from_millis(RETRY_WAITS[waited]));
                waited += 1;
            }
            Err(error) => return Some(Err(from_win32(&error))),
        }
    }
    Some(Ok(done))
}

/// Executes a `FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED` read directly into
/// an aligned scratch buffer for rescued solo `StoreRecordAligned` hits (works on
/// both Win11 IoRing hosts and Win10 `!IoRing` hosts without blocking a shared sync handle).
fn read_store_nobuf_aligned_buf(
    ub: &std::fs::File,
    sector: usize,
    offset: u64,
    buf: &mut AlignedBuf,
    buf_len: usize,
    required: usize,
) -> Option<Result<usize, HRESULT>> {
    if required == 0 {
        return Some(Ok(0));
    }
    if required > buf_len
        || buf_len > buf.cap()
        || !is_unbuffered_aligned(buf.as_ptr() as usize, offset, buf_len, sector)
    {
        return None;
    }
    let ptr = buf.as_mut_ptr();
    let mut done = 0usize;
    let mut waited = 0usize;
    let mut chunk_cap = buf_len;
    while done < required {
        let at = match checked_read_offset(offset, done) {
            Ok(at) => at,
            Err(hr) => return Some(Err(hr)),
        };
        let want = (buf_len - done).min(chunk_cap);
        // SAFETY: `buf` exclusively owns `buf.cap() >= buf_len >= done + want` writable bytes.
        let read_res = unsafe { read_overlapped_chunk_raw(ub.as_raw_handle(), ptr.add(done), want, at) };
        match read_res {
            Ok(0) => return Some(Err(END_OF_FILE)),
            Ok(n) if n > want => return Some(Err(E_FAIL)),
            Ok(n) => {
                done += n;
                if done >= required {
                    // SAFETY: OS read initialized contiguous bytes `[0..done]`.
                    unsafe { buf.assume_init(done.min(buf_len)) };
                    return Some(Ok(done));
                }
                if (n & (sector - 1)) != 0 {
                    return None;
                }
                waited = 0;
            }
            Err(error) if is_unbuffered_unsupported(&error) => return None,
            Err(error) if error.raw_os_error() == Some(ERROR_NO_SYSTEM_RESOURCES)
                && shrink_chunk_on_1450(want, sector).is_some() =>
            {
                chunk_cap = shrink_chunk_on_1450(want, sector).unwrap();
            }
            Err(error) if transient_read_error(&error) && waited < RETRY_WAITS.len() => {
                note_retried_read(&error);
                shield::retry_wait(std::time::Duration::from_millis(RETRY_WAITS[waited]));
                waited += 1;
            }
            Err(error) => return Some(Err(from_win32(&error))),
        }
    }
    // SAFETY: OS read initialized contiguous bytes `[0..done]`.
    unsafe { buf.assume_init(done.min(buf_len)) };
    Some(Ok(done))
}

fn read_unbuffered_aligned_buf(
    entry: &File,
    ub: &std::fs::File,
    sector: usize,
    offset: u64,
    buf: &mut AlignedBuf,
    buf_len: usize,
    required: usize,
    use_ioring: bool,
) -> Option<Result<(), HRESULT>> {
    if buf_len > buf.cap() {
        return None;
    }
    let ptr = buf.as_mut_ptr();
    // SAFETY: `buf` exclusively owns `buf.cap() >= buf_len` writable bytes.
    let res = unsafe {
        read_unbuffered_aligned_raw(entry, ub, sector, offset, ptr, buf_len, required, use_ioring)
    }?;
    match res {
        Ok(done) => {
            // SAFETY: OS read initialized contiguous bytes `[0..done]`.
            unsafe { buf.assume_init(done.min(buf_len)) };
            Some(Ok(()))
        }
        Err(hr) => Some(Err(hr)),
    }
}

fn read_unbuffered_aligned(
    entry: &File,
    ub: &std::fs::File,
    sector: usize,
    offset: u64,
    buf: &mut [u8],
    required: usize,
    use_ioring: bool,
) -> Option<Result<(), HRESULT>> {
    // SAFETY: `buf` is uniquely valid for writes of `buf.len()` bytes.
    unsafe {
        read_unbuffered_aligned_raw(
            entry,
            ub,
            sector,
            offset,
            buf.as_mut_ptr(),
            buf.len(),
            required,
            use_ioring,
        )
    }
    .map(|r| r.map(|_| ()))
}

fn read_from_unbuffered(
    entry: &File,
    offset: u64,
    out: &mut [u8],
    use_ioring: bool,
    foreground: bool,
) -> Option<Result<(), HRESULT>> {
    let (ub, sector) = entry.active_unbuffered_for(out.len(), foreground)?;
    if is_unbuffered_aligned(out.as_ptr() as usize, offset, out.len(), sector) {
        return read_unbuffered_aligned(entry, ub, sector, offset, out, out.len(), use_ioring);
    }
    let range = align_unbuffered_range(offset, out.len(), sector)?;
    let required = range.head_skip + out.len();
    let res = with_tls_read_buf(range.len, sector, |scratch| {
        let outcome = read_unbuffered_aligned_buf(
            entry,
            ub,
            sector,
            range.offset,
            scratch,
            range.len,
            required,
            use_ioring,
        );
        if matches!(outcome, Some(Ok(()))) {
            out.copy_from_slice(&scratch.as_slice(required)[range.head_skip..required]);
        }
        outcome
    })?;
    res
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BufferedReadPath {
    IoRing,
    Win32Overlapped,
    Win32SyncReaderPool,
}

#[inline]
fn buffered_read_path(
    use_ioring: bool,
    overlapped_on: bool,
    has_ov: bool,
    len: usize,
) -> BufferedReadPath {
    if use_ioring {
        BufferedReadPath::IoRing
    } else if len < UNBUFFERED_MIN_BYTES {
        // On Win10 (`!use_ioring`), route `<64 KiB` OS-cached reads through the
        // per-worker synchronous handle pool (`ReOpenFile(&self.file, 0)`) instead
        // of the single shared `entry.file` handle (`FileObject->Lock` convoy across
        // all 4 workers; `435K-515K` calls, `41-48.5 s` `dstorage_wait` on 970M).
        // Avoids `entry.overlapped` (`FILE_FLAG_OVERLAPPED`), which triggered
        // `18.8-24.3 s` stalls in `02be4780`, while HDDs still fall back to `&self.file`.
        BufferedReadPath::Win32SyncReaderPool
    } else if overlapped_on && has_ov {
        BufferedReadPath::Win32Overlapped
    } else {
        BufferedReadPath::Win32SyncReaderPool
    }
}

fn read_entry_into(entry: &File, offset: u64, out: &mut [u8], use_ioring: bool) -> Result<(), HRESULT> {
    if out.is_empty() {
        return Ok(());
    }
    let _drive_wait = DriveWaitGuard::raise(out.len());
    let hooked = ioring::ntreadfile_hooked();
    let use_ioring = use_ioring && !hooked;
    let foreground = READ_FOREGROUND.get();
    if !hooked
        && let Some(res) = read_from_unbuffered(entry, offset, out, use_ioring, foreground)
    {
        if res.is_ok() || !should_retry_unbuffered_as_buffered(out.len()) {
            return res;
        }
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Ordering::Relaxed) {
            tracing::warn!(
                path = %entry.path,
                len = out.len(),
                err = ?res.err(),
                "dstorage: unbuffered read <=16 MiB failed; retrying once on buffered handle (said once)"
            );
        }
    }
    let small_non_ioring = !use_ioring && out.len() < UNBUFFERED_MIN_BYTES;
    let ov_handle = (!hooked && !small_non_ioring)
        .then(|| entry.overlapped_for(foreground))
        .flatten();
    let path = buffered_read_path(
        use_ioring,
        !hooked && overlapped_io_enabled(),
        ov_handle.is_some(),
        out.len(),
    );
    if small_non_ioring {
        NON_IORING_SMALL_SYNC_READS.fetch_add(1, Ordering::Relaxed);
    }
    let owned = match path {
        BufferedReadPath::IoRing => ov_handle.is_none().then(|| entry.reader_for(foreground)).flatten(),
        // Keep NORMAL I/O priority parity with `entry.file` on `<64 KiB` Win10 reads
        // so this strictly isolates removing `FileObject->Lock` contention.
        BufferedReadPath::Win32SyncReaderPool => entry.reader_for(foreground || small_non_ioring),
        BufferedReadPath::Win32Overlapped => None,
    };
    let sync_file = owned.as_ref().map_or(&entry.file, |(f, _)| f);
    let ioring_file = ov_handle.unwrap_or(sync_file);
    let mut done = 0;
    let mut waited = 0;
    let mut chunk_cap = out.len();
    let result = loop {
        if done == out.len() {
            break Ok(());
        }
        let at = match checked_read_offset(offset, done) {
            Ok(at) => at,
            Err(hr) => break Err(hr),
        };
        let want = (out.len() - done).min(chunk_cap);
        let _io_guard = larp_gpu::watchdog::IoGuard::enter();
        let read_res = match path {
            BufferedReadPath::IoRing => {
                ioring::read_with_fallback(ioring_file, sync_file, &mut out[done..done + want], at)
            }
            BufferedReadPath::Win32Overlapped => {
                let ov = ov_handle.expect("Win32Overlapped requires ov_handle");
                read_overlapped_chunk(ov.as_raw_handle(), &mut out[done..done + want], at)
            }
            BufferedReadPath::Win32SyncReaderPool => {
                shield::file_read(|| sync_file.seek_read(&mut out[done..done + want], at))
            }
        };
        match read_res {
            Ok(0) => break Err(END_OF_FILE),
            Ok(n) if n > want => break Err(E_FAIL),
            Ok(n) => {
                done += n;
                waited = 0;
            }
            Err(error) if error.raw_os_error() == Some(ERROR_NO_SYSTEM_RESOURCES)
                && shrink_chunk_on_1450(want, 1).is_some() =>
            {
                chunk_cap = shrink_chunk_on_1450(want, 1).unwrap();
            }
            Err(error) if transient_read_error(&error) && waited < RETRY_WAITS.len() => {
                note_retried_read(&error);
                shield::retry_wait(std::time::Duration::from_millis(RETRY_WAITS[waited]));
                waited += 1;
            }
            Err(error) => break Err(from_win32(&error)),
        }
    };
    if let Some((reader, low)) = owned {
        entry.return_reader(reader, low);
    }
    result
}

fn read_from(request: &Request, out: &mut [u8]) -> Result<(), HRESULT> {
    if request.options & MEMORY_SOURCE != 0 {
        // SAFETY: the title's source holds `out.len()` bytes until completion.
        out.copy_from_slice(unsafe { std::slice::from_raw_parts(request.source.cast(), out.len()) });
        return Ok(());
    }
    // SAFETY: a file object we created; the title keeps it open.
    let entry = &unsafe { &*request.source.cast::<Instance<File>>() }.state;
    read_entry_into(entry, request.offset, out, ioring_v3_enabled())
}

/// Runs `fill` on the destination's first `len` bytes; `fill` returns how
/// many it produced. GPU-visible destinations are host memory like the
/// rest (GPU address = CPU address), so the address is written in place.
/// `into` is where the destination lies, asked at the request's enqueue
/// ([`Command::Read`]). One inside a mip handle's transient buffer
/// (`larp_gpu::mips::read_into`) is the layer's own memory: written
/// there, with nothing announced. One that is a handle, or that runs past
/// such a buffer, is no memory to write: the request fails.
fn into_destination(
    request: &Request,
    into: Option<&Destination>,
    len: usize,
    fill: impl FnOnce(&mut [u8]) -> Result<usize, HRESULT>,
) -> Result<(), HRESULT> {
    let _zone = larp_tracy::zone!("dstorage: into the destination");
    match into {
        Some(Destination::Title) => {}
        Some(Destination::Buffer(_)) => {
            // SAFETY: the buffer holds the request's `destination_size`
            // bytes, at least `len`, and the request's hold keeps them until
            // it has run.
            let out = unsafe { std::slice::from_raw_parts_mut(request.destination.cast::<u8>(), len) };
            return fill(out).map(drop);
        }
        // (None: a page destination, which `execute` fails before.)
        Some(Destination::Refused) | None => {
            return Err(fail(request, E_INVALIDARG, "its destination is no memory to write"));
        }
    }
    // Opens the guarded blocks. `fill` writes from user mode (a file read is
    // read beside first, see `execute`), so a block guarded again meanwhile
    // faults into the guard instead of failing the write.
    larp_gpu::kernel_write_begins(request.destination as usize, len);
    // SAFETY: the title's destination holds `destination_size` bytes, at
    // least `len`, and nothing else writes it until completion.
    let out = unsafe { std::slice::from_raw_parts_mut(request.destination.cast::<u8>(), len) };
    // The GPU side is told the bytes changed once they are in on every exit
    // path — normal return, error, or panic unwind (`26-mandy 19efe699f`).
    let _wrote = WroteOnDrop {
        at: request.destination as usize,
        len,
        notify: larp_gpu::kernel_wrote,
    };
    fill(out).map(drop)
}

/// Calls `notify(at, len)` when dropped (`larp_gpu::kernel_wrote`) on normal
/// return, error, or unwind alike (`26-mandy 19efe699f`).
struct WroteOnDrop<F: Fn(usize, usize)> {
    at: usize,
    len: usize,
    notify: F,
}

impl<F: Fn(usize, usize)> Drop for WroteOnDrop<F> {
    fn drop(&mut self) {
        (self.notify)(self.at, self.len);
    }
}

/// Slots by the 2020 order, which the argument shapes at
/// the title's call sites match (0x18, 0x20, 0x30 and 0x40 are called).
static QUEUE_VTABLE: Methods<12> = Methods([
    missing::<0> as *const (),
    add_ref_instance::<Queue> as *const (),
    release::<Queue> as *const (),
    enqueue_request as *const (), // 0x18
    enqueue_status as *const (),  // 0x20
    missing::<5> as *const (),    // 0x28 (2020: fence signal)
    submit as *const (),          // 0x30
    missing::<7> as *const (),    // 0x38 (2020: cancel by tag)
    close as *const (),           // 0x40
    missing::<9> as *const (),    // 0x48 (2020: error event)
    missing::<10> as *const (),   // 0x50 (2020: error record)
    missing::<11> as *const (),   // 0x58 (2020: queue info)
]);

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "dstorage",
        dlls: &["xcrdapi.dll"],
        exports: vec![hle_export!(DStorageGetFactory)],
    }
}

#[cfg(test)]
mod queue_tests {
    use super::*;

    #[test]
    fn the_staging_gate_charges_compressed_files_and_skips_plain_by_default() {
        let base = Request {
            options: 0, destination: std::ptr::null_mut(), _page_offset: 0, destination_size: 64 << 20,
            source: std::ptr::null(), offset: 0, source_size: 8 << 20, intermediate_size: 24 << 20,
            tag: 0, name: std::ptr::null(),
        };
        let size = |options| staging_bytes_with(&Request { options, ..base }, false);
        assert_eq!(size(0), 0);
        assert_eq!(staging_bytes_with(&base, true) * 4, STAGING);
        assert_eq!(size(MEMORY_SOURCE), 0);
        assert_eq!(size(ZLIB), 8 << 20);
        assert_eq!(size(ZLIB | 2), STAGING);
        assert_eq!(size(MEMORY_SOURCE | ZLIB | 2), 24 << 20);

        assert_eq!(staging_floor(Some(8)), 32 << 20);
        assert_eq!(staging_floor(Some(15)), 64 << 20);
        assert_eq!(staging_floor(Some(32)), 128 << 20);
        assert_eq!(round_ram_gib(0), None);
        assert_eq!(round_ram_gib(8 << 30), Some(8));
        assert_eq!(round_ram_gib(16_200 << 20), Some(16));
        assert_eq!(round_ram_gib(24_514 << 20), Some(24)); // Laptop-970M (23.94 GiB usable)
        assert_eq!(round_ram_gib((23 << 30) + (400 << 20)), Some(23));
        assert_eq!(round_ram_gib(32_640 << 20), Some(32)); // pc-gtx1080 (31.88 GiB usable)
        assert_eq!(round_ram_gib(48_900 << 20), Some(48));
        // Rounded 24 GB host unlocks full calm >=24 GiB tiers across scratch, pool, and zlib cache.
        let r24 = round_ram_gib(24_514 << 20);
        assert_eq!(scratch_retain_cap_for_host(r24, Some(87), true, true, true, false), 16 << 20);
        assert_eq!(shared_pool_budget_for_host(r24, Some(87), true, false), 64 << 20);
        assert_eq!(shared_pool_max_16m_slots_for_host(r24, Some(87), true, true, true, false), usize::MAX);
        assert_eq!(zlib_cache_max_entry_for_host(r24, false, true), 32 << 20);
        assert_eq!(default_zlib_cache_mb_scaled(r24, Some(87), true), 512);
        // Rounded 16 GB host keeps 96 MiB total budget while unlocking calm 20 MiB entries
        // (via 4 active shards = 24 MiB/shard) and still falling back to 4 MiB under pressure/kill-switch.
        let r16 = round_ram_gib(16_200 << 20);
        assert_eq!(scratch_retain_cap_for_host(r16, Some(12), true, true, true, false), 8 << 20);
        assert_eq!(shared_pool_budget_for_host(r16, Some(12), true, false), 32 << 20);
        assert_eq!(zlib_cache_max_entry_for_host(r16, false, true), 20 << 20);
        assert_eq!(zlib_cache_max_entry_for_host(r16, true, true), 4 << 20);
        assert_eq!(zlib_cache_max_entry_for_host(r16, false, false), 4 << 20);
        assert_eq!(default_zlib_cache_mb_scaled(r16, Some(12), true), 96);
    }

    fn queue_for_test() -> *mut Instance<Queue> {
        let desc = QueueDesc { source_type: 0, capacity: 8, priority: 0, name: std::ptr::null(), unknown: 1 };
        let mut raw = std::ptr::null_mut();
        assert_eq!(create_queue(std::ptr::null(), &desc, std::ptr::null(), &mut raw), S_OK);
        raw.cast()
    }

    #[test]
    fn cancelling_a_queue_leaves_an_overlapping_running_read_protected() {
        let (a, b) = (queue_for_test(), queue_for_test());
        let mut bytes = [0u8; 96];
        let source = [1u8; 32];
        let at = bytes.as_ptr() as usize;
        let r = Request {
            options: MEMORY_SOURCE, destination: bytes.as_mut_ptr().cast(), _page_offset: 0, destination_size: 32,
            source: source.as_ptr().cast(), offset: 0, source_size: 32, intermediate_size: 0, tag: 0, name: std::ptr::null(),
        };
        enqueue_request(a, &r);
        enqueue_request(b, &r);
        enqueue_request(b, &Request { destination: bytes[64..].as_mut_ptr().cast(), ..r });
        assert!(destination_in_flight(at + 64, 32));

        let scheduler = scheduler().unwrap();
        let job = {
            let mut lanes = scheduler.lock();
            // SAFETY: the test holds its newly created queue until `release`.
            let id = unsafe { (*a).state.id };
            lanes.submit(id);
            assert!(lanes.destinations.meets(at, 32));
            let job = lanes.start(false).expect("the submitted read");
            assert_eq!(job.lane, id);
            job
        };
        close(b);
        assert!(!destination_in_flight(at + 64, 32));
        assert!(destination_in_flight(at + 31, 1));
        scheduler.lock().finish(&job, Err(E_INVALIDARG));
        assert!(!destination_in_flight(at, 32));
        release(a);
        release(b);
    }

    #[test]
    fn four_priority_classes_prefer_realtime_over_high_normal_low_on_ties_and_weights() {
        let mut lanes = Lanes {
            lanes: HashMap::new(),
            destinations: Default::default(),
            next_id: 4,
            next_seq: 0,
            staged: 0,
            staging: STAGING,
            starved: false,
            blocked: None,
            clock: [0; PRIORITY_CLASSES],
            now: 0,
            lane_now: [0; PRIORITY_CLASSES],
            oldest: true,
            barrier_prio: true,
            barrier_overrides: 0,
            idle_fast: 0,
            idle_bulk: 0,
        };
        for (id, prio) in [(0u64, -1i8), (1, 0), (2, 1), (3, 2)] {
            lanes.lanes.insert(id, Lane::new(prio, 16));
        }
        assert_eq!(lanes.lanes[&0].class, 0);
        assert_eq!(lanes.lanes[&1].class, 1);
        assert_eq!(lanes.lanes[&2].class, 2);
        assert_eq!(lanes.lanes[&3].class, 3);
        let mut dst = [0u8; 64];
        let src = [0u8; 64];
        let req = Request {
            options: MEMORY_SOURCE,
            destination: dst.as_mut_ptr().cast(),
            _page_offset: 0,
            destination_size: 64,
            source: src.as_ptr().cast(),
            offset: 0,
            source_size: 64,
            intermediate_size: 0,
            tag: 0,
            name: std::ptr::null(),
        };
        for id in 0..4u64 {
            lanes.lanes.get_mut(&id).unwrap().unsubmitted.push(Command::Read(QueuedRequest::new(req), None));
            lanes.submit(id);
        }
        // On equal initial virtual clocks (0), Realtime (3) > High (2) > Normal (1) > Low (0).
        let order: Vec<u64> = (0..4).map(|_| lanes.start(false).unwrap().lane).collect();
        assert_eq!(order, vec![3, 2, 1, 0]);
        // Virtual-clock advance reflects 10x per priority tier ([1000, 100, 10, 1]).
        assert_eq!(lanes.clock, [64 * 1000, 64 * 100, 64 * 10, 64]);
    }

    #[test]
    fn zlib_ram_cache_two_hit_admission_and_clock_second_chance() {
        let cache = ZlibRamCache::new(64 << 20);
        assert!(cache.accepts(1024));
        assert!(cache.accepts(4 << 20));
        let k1 = ZlibKey::File(store::Key::from_seed(1));
        let k2 = ZlibKey::File(store::Key::from_seed(2));
        // First sight is Skip (do not allocate/insert one-shot streaming chunks).
        assert!(matches!(cache.lookup_or_admit(&k1, 1024), ZlibLookup::Skip));
        assert!(matches!(cache.lookup_or_admit(&k2, 1024), ZlibLookup::Skip));
        // Second sight of k1 promotes to Admit; after insert, third sight Hits.
        assert!(matches!(cache.lookup_or_admit(&k1, 1024), ZlibLookup::Admit));
        cache.insert(k1, Arc::from([42u8; 1024].as_slice()));
        match cache.lookup_or_admit(&k1, 1024) {
            ZlibLookup::Hit(data) => assert_eq!(data.len(), 1024),
            _ => panic!("expected cache hit after 2-hit admission"),
        }
        assert_eq!(default_zlib_cache_mb(Some(8)), 0);
        assert_eq!(default_zlib_cache_mb(Some(16)), 192);
        assert_eq!(default_zlib_cache_mb(Some(32)), 512);
        assert_eq!(default_zlib_cache_mb(Some(64)), 1024);
    }

    #[test]
    fn zlib_ram_cache_low_ram_disables_and_try_clear_reclaims() {
        let cache = ZlibRamCache::new(64 << 20);
        let k1 = ZlibKey::File(store::Key::from_seed(7));
        assert!(!cache.accepts_at(1024, true));
        assert!(matches!(cache.lookup_or_admit_at(&k1, 1024, true), ZlibLookup::Skip));
        cache.insert_at(k1, Arc::from([9u8; 1024].as_slice()), true);
        assert_eq!(cache.cached_bytes.load(Ordering::Relaxed), 0);

        cache.insert_at(k1, Arc::from([9u8; 2048].as_slice()), false);
        assert_eq!(cache.cached_bytes.load(Ordering::Relaxed), 2048);
        assert!(matches!(cache.lookup_or_admit_at(&k1, 2048, true), ZlibLookup::Skip));
        assert_eq!(cache.try_clear_lockfree(), 2048);
        assert_eq!(cache.cached_bytes.load(Ordering::Relaxed), 0);
        assert!(matches!(cache.lookup_or_admit_at(&k1, 2048, false), ZlibLookup::Skip));
    }

    #[test]
    fn zlib_cache_max_entry_scales_on_calm_24gib_plus_and_tracks_large_counters() {
        assert_eq!(zlib_cache_max_entry_for_host(Some(32), false, true), 32 << 20);
        assert_eq!(zlib_cache_max_entry_for_host(Some(24), false, true), 32 << 20);
        assert_eq!(zlib_cache_max_entry_for_host(Some(23), false, true), 20 << 20);
        assert_eq!(zlib_cache_max_entry_for_host(Some(16), false, true), 20 << 20);
        assert_eq!(zlib_cache_max_entry_for_host(Some(14), false, true), 20 << 20);
        assert_eq!(zlib_cache_max_entry_for_host(Some(13), false, true), 4 << 20);
        assert_eq!(zlib_cache_max_entry_for_host(None, false, true), 4 << 20);
        assert_eq!(zlib_cache_max_entry_for_host(Some(32), true, true), 4 << 20);
        assert_eq!(zlib_cache_max_entry_for_host(Some(16), true, true), 4 << 20);
        assert_eq!(zlib_cache_max_entry_for_host(Some(32), false, false), 4 << 20);
        assert_eq!(zlib_cache_max_entry_for_host(Some(16), false, false), 4 << 20);

        const CHUNK: usize = 0xcc_0000; // 12.75 MiB
        // Calm 16 GiB-class host (`96 MiB` total budget -> 4 active shards = 24 MiB/shard):
        // accepts 12.75 MiB & 17.62 MiB repeats without raising total RAM cap; rejects >20 MiB
        // and rejects under pressure or when `LARP_DSTORAGE_LARGE_ZLIB_CACHE=0`.
        let mid_host = ZlibRamCache::new_for_host(96 << 20, Some(16), true);
        assert_eq!(mid_host.active_shards, ZLIB_CACHE_MID_SHARDS);
        assert_eq!(mid_host.shard_budget, 24 << 20);
        assert!(mid_host.accepts_at(CHUNK, false));
        assert!(mid_host.accepts_at(18 << 20, false));
        assert!(!mid_host.accepts_at(21 << 20, false));
        assert!(!mid_host.accepts_at(CHUNK, true));
        let mid_off = ZlibRamCache::new_for_host(96 << 20, Some(16), false);
        assert_eq!(mid_off.active_shards, ZLIB_CACHE_SHARDS);
        assert!(!mid_off.accepts_at(CHUNK, false));
        let small_host = ZlibRamCache::new_for_host(96 << 20, Some(12), true);
        assert_eq!(small_host.active_shards, ZLIB_CACHE_SHARDS);
        assert!(!small_host.accepts_at(CHUNK, false));
        let disabled = ZlibRamCache::new_for_host(512 << 20, Some(32), false);
        assert!(!disabled.accepts_at(CHUNK, false));

        // 512 MiB total -> 4 active shards = 128 MiB/shard on calm 32 GiB host
        // (avoids single-entry shard thrash when caching 12..32 MiB large chunks).
        let cache = ZlibRamCache::new_for_host(512 << 20, Some(32), true);
        assert_eq!(cache.active_shards, ZLIB_CACHE_MID_SHARDS);
        assert_eq!(cache.shard_budget, 128 << 20);
        assert!(cache.accepts_at(CHUNK, false));
        assert!(!cache.accepts_at(CHUNK, true));
        assert!(!cache.accepts_at((32 << 20) + 1, false));
        // Still clamped to shard_budget (80 MiB / 4 = 20 MiB/shard < 32 MiB max_entry).
        let narrow = ZlibRamCache::new_for_host(80 << 20, Some(32), true);
        assert_eq!(narrow.shard_budget, 20 << 20);
        assert!(narrow.accepts_at(20 << 20, false));
        assert!(!narrow.accepts_at(21 << 20, false));

        let k = ZlibKey::File(store::Key::from_seed(0xcc));
        let before_repeat = ZLIB_CACHE_LARGE_REPEAT_SEEN.load(Ordering::Relaxed);
        let before_inserts = ZLIB_CACHE_LARGE_INSERTS.load(Ordering::Relaxed);
        let before_hits = ZLIB_CACHE_LARGE_HITS.load(Ordering::Relaxed);

        // 12.75 MiB (<16 MiB) stays 2-hit on calm >=24 GiB to prevent HighwayGlide thrash
        // (16+ MiB mega-whales test 1-hit direct admit in `zlib_ram_cache_direct_admit_*`).
        assert!(matches!(cache.lookup_or_admit_at(&k, CHUNK, false), ZlibLookup::Skip));
        assert!(matches!(cache.lookup_or_admit_at(&k, CHUNK, false), ZlibLookup::Admit));
        assert!(ZLIB_CACHE_LARGE_REPEAT_SEEN.load(Ordering::Relaxed) >= before_repeat + 1);

        let payload: Arc<[u8]> = Arc::from(vec![0x5au8; CHUNK]);
        cache.insert_at(k, payload, false);
        assert!(ZLIB_CACHE_LARGE_INSERTS.load(Ordering::Relaxed) >= before_inserts + 1);
        assert_eq!(cache.cached_bytes.load(Ordering::Relaxed), CHUNK);

        match cache.lookup_or_admit_at(&k, CHUNK, false) {
            ZlibLookup::Hit(data) => assert_eq!(data.len(), CHUNK),
            _ => panic!("expected large 12.75 MiB cache hit after 2-hit admission"),
        }
        assert!(ZLIB_CACHE_LARGE_HITS.load(Ordering::Relaxed) >= before_hits + 1);

        // Under pressure, lookup/accepts stop and clear drops the large entry cleanly.
        assert!(matches!(cache.lookup_or_admit_at(&k, CHUNK, true), ZlibLookup::Skip));
        assert_eq!(cache.clear(), CHUNK as u64);
        assert_eq!(cache.cached_bytes.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn zlib_cache_preserves_entry_and_admit_capacity_with_fewer_shards() {
        let wide = ZlibRamCache::new_for_host(512 << 20, Some(32), false);
        assert_eq!(wide.active_shards, ZLIB_CACHE_SHARDS);
        assert_eq!(wide.max_entries_per_shard, ZLIB_CACHE_MAX_ENTRIES_PER_SHARD);
        assert_eq!(wide.admit_sets, ZLIB_ADMIT_SETS);

        let narrow = ZlibRamCache::new_for_host(512 << 20, Some(32), true);
        assert_eq!(narrow.active_shards, ZLIB_CACHE_MID_SHARDS);
        assert_eq!(
            narrow.active_shards * narrow.max_entries_per_shard,
            wide.active_shards * wide.max_entries_per_shard
        );
        assert_eq!(
            narrow.active_shards * narrow.admit_sets,
            wide.active_shards * wide.admit_sets
        );
        assert_eq!(narrow.shards[0].lock().unwrap().seen.len(), 512);
        assert!(narrow.shards[ZLIB_CACHE_MID_SHARDS].lock().unwrap().seen.is_empty());

        // Regression guard: >4096 distinct small entries in a single shard of a 4-shard cache
        // must all stay resident instead of prematurely evicting at the legacy 4096 cap.
        let payload: Arc<[u8]> = Arc::from([7u8; 16]);
        let mut inserted = 0usize;
        let mut seed = 1u64;
        while inserted < ZLIB_CACHE_MAX_ENTRIES_PER_SHARD + 200 {
            let mut hash = [0u8; 32];
            hash[..8].copy_from_slice(&seed.to_le_bytes());
            let k = ZlibKey::Memory(hash, seed as u32);
            seed += 1;
            if narrow.shard_of(&k) == 0 {
                narrow.insert_at(k, payload.clone(), false);
                inserted += 1;
            }
        }
        assert_eq!(narrow.shards[0].lock().unwrap().order.len(), inserted);
        assert_eq!(narrow.cached_bytes.load(Ordering::Relaxed), inserted * 16);
    }

    #[test]
    fn sector_span_and_read_uncached_at_handle_aligned_unaligned_eof_and_oversize() {
        assert_eq!(sector_span(0, 4096, 4096), Some((0, 4096, 0)));
        assert_eq!(sector_span(17, 100, 4096), Some((0, 4096, 17)));
        assert_eq!(sector_span(4095, 2, 4096), Some((0, 8192, 4095)));
        assert_eq!(sector_span(0, 0, 4096), None);
        assert_eq!(sector_span(0, UNCACHED_RETRY_MAX + 1, 4096), None);
        assert_eq!(sector_span(1, UNCACHED_RETRY_MAX, 4096), None);

        let dir = std::env::temp_dir().join(format!(
            "larp-uncached-retry-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("sample.bin");
        let payload: Vec<u8> = (0..10_000usize).map(|i| (i * 37 + 11) as u8).collect();
        std::fs::write(&path, &payload).unwrap();
        let file = std::fs::File::open(&path).unwrap();

        let aligned = read_uncached_at(&file, 0, 4096).unwrap();
        assert_eq!(&*aligned, &payload[0..4096]);

        let unaligned = read_uncached_at(&file, 17, 5000).unwrap();
        assert_eq!(&*unaligned, &payload[17..5017]);

        let eof_tail = read_uncached_at(&file, 9000, 1000).unwrap();
        assert_eq!(&*eof_tail, &payload[9000..10_000]);

        assert!(read_uncached_at(&file, 9500, 1000).is_err());
        assert!(read_uncached_at(&file, 0, UNCACHED_RETRY_MAX + 1).is_err());
        drop(file);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn uncached_retry_reads_up_to_16_mib_decoupled_from_zlib_cache_entry_cap() {
        // `#5035`: 5.7 MiB record exceeds `ZLIB_CACHE_MAX_ENTRY` (4 MiB) and must retry cleanly.
        const REPRO_5035_BYTES: usize = 5_963_776;
        const { assert!(REPRO_5035_BYTES > ZLIB_CACHE_MAX_ENTRY) };
        const { assert!(UNCACHED_RETRY_MAX == 16 << 20) };
        const { assert!(UNBUFFERED_RETRY_MAX_BYTES == 16 << 20) };

        assert_eq!(
            sector_span(0, REPRO_5035_BYTES, UNCACHED_RETRY_SECTOR),
            Some((0, REPRO_5035_BYTES.next_multiple_of(UNCACHED_RETRY_SECTOR), 0))
        );
        assert_eq!(
            sector_span(0, UNCACHED_RETRY_MAX, UNCACHED_RETRY_SECTOR),
            Some((0, UNCACHED_RETRY_MAX, 0))
        );
        assert_eq!(sector_span(1, UNCACHED_RETRY_MAX, UNCACHED_RETRY_SECTOR), None);
        assert!(PageAlignedBuf::alloc(UNCACHED_RETRY_MAX, UNCACHED_RETRY_SECTOR, 0, UNCACHED_RETRY_MAX).is_ok());

        let dir = std::env::temp_dir().join(format!(
            "larp-uncached-retry-16m-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("large.rpf");
        {
            use std::os::windows::fs::FileExt;
            let writer = std::fs::OpenOptions::new()
                .read(true)
                .write(true)
                .create(true)
                .truncate(true)
                .open(&path)
                .unwrap();
            writer.set_len(UNCACHED_RETRY_MAX as u64).unwrap();
            writer.seek_write(&[0x5A, 0xA5, 0x33, 0xCC], 0).unwrap();
            writer.seek_write(&[0x11, 0x22, 0x33, 0x44], (REPRO_5035_BYTES - 4) as u64).unwrap();
            writer.seek_write(&[0xDE, 0xAD, 0xBE, 0xEF], (UNCACHED_RETRY_MAX - 4) as u64).unwrap();
        }
        let file = std::fs::File::open(&path).unwrap();

        let mid = read_uncached_at(&file, 0, REPRO_5035_BYTES).expect("5.7 MiB retry must succeed");
        assert_eq!(mid.len(), REPRO_5035_BYTES);
        assert_eq!(&mid[0..4], &[0x5A, 0xA5, 0x33, 0xCC]);
        assert_eq!(&mid[REPRO_5035_BYTES - 4..], &[0x11, 0x22, 0x33, 0x44]);

        let full = read_uncached_at(&file, 0, UNCACHED_RETRY_MAX).expect("16 MiB retry must succeed");
        assert_eq!(full.len(), UNCACHED_RETRY_MAX);
        assert_eq!(&full[0..4], &[0x5A, 0xA5, 0x33, 0xCC]);
        assert_eq!(&full[UNCACHED_RETRY_MAX - 4..], &[0xDE, 0xAD, 0xBE, 0xEF]);

        assert!(read_uncached_at(&file, 0, UNCACHED_RETRY_MAX + 1).is_err());
        drop(file);
        let _ = std::fs::remove_dir_all(&dir);
    }

    // Standard RFC 1950 zlib encoding of b"hello world":
    // header: 0x78 0x9c, raw deflate: 0xcb 0x48 0xcd 0xc9 0xc9 0x57 0x28 0xcf 0x2f 0xca 0x49 0x01 0x00,
    // adler32: 0x1a 0x0b 0x04 0x5d.
    const ZLIB_HELLO: &[u8] = &[
        0x78, 0x9c, 0xcb, 0x48, 0xcd, 0xc9, 0xc9, 0x57, 0x28, 0xcf, 0x2f, 0xca, 0x49, 0x01, 0x00,
        0x1a, 0x0b, 0x04, 0x5d,
    ];

    fn assert_inflate_hello(source: &[u8]) {
        let mut out = [0u8; 32];
        let n = inflate_into(source, &mut out).expect("inflate_into (default/libdeflate)");
        assert_eq!(&out[..n], b"hello world");

        let mut fallback_out = [0u8; 32];
        let fallback_n =
            inflate_into_mode(source, &mut fallback_out, false).expect("inflate_into (zlib-rs)");
        assert_eq!(&fallback_out[..fallback_n], b"hello world");
    }

    #[test]
    fn inflate_into_handles_standard_rfc1950_zlib_stream() {
        assert_inflate_hello(ZLIB_HELLO);
    }

    #[test]
    fn inflate_into_handles_zlib_stream_with_64b_trailing_zero_padding() {
        let mut padded = Vec::with_capacity(ZLIB_HELLO.len() + 64);
        padded.extend_from_slice(ZLIB_HELLO);
        padded.extend_from_slice(&[0u8; 64]);
        assert_inflate_hello(&padded);
    }

    #[test]
    fn inflate_into_handles_zlib_stream_missing_adler32_trailer() {
        assert_inflate_hello(&ZLIB_HELLO[..ZLIB_HELLO.len() - 4]);
    }

    #[test]
    fn inflate_into_handles_raw_rfc1951_deflate_stream() {
        assert_inflate_hello(&ZLIB_HELLO[2..ZLIB_HELLO.len() - 4]);
    }

    #[test]
    fn inflate_owned_handles_zlib_padded_missing_trailer_raw_and_short_buf() {
        let mut padded = Vec::with_capacity(ZLIB_HELLO.len() + 64);
        padded.extend_from_slice(ZLIB_HELLO);
        padded.extend_from_slice(&[0u8; 64]);
        for source in [
            ZLIB_HELLO,
            padded.as_slice(),
            &ZLIB_HELLO[..ZLIB_HELLO.len() - 4],
            &ZLIB_HELLO[2..ZLIB_HELLO.len() - 4],
        ] {
            let out = inflate_owned(source, 32).expect("inflate_owned");
            assert_eq!(out, b"hello world");
        }
        assert_eq!(inflate_owned(ZLIB_HELLO, b"hello world".len() - 1), Err(INVALID_DATA));
    }

    fn test_lanes(staging: u64) -> Lanes {
        let mut lanes = Lanes {
            lanes: HashMap::new(),
            destinations: Default::default(),
            next_id: 1,
            next_seq: 0,
            staged: 0,
            staging,
            starved: false,
            blocked: None,
            clock: [0; PRIORITY_CLASSES],
            now: 0,
            lane_now: [0; PRIORITY_CLASSES],
            oldest: false,
            barrier_prio: true,
            barrier_overrides: 0,
            idle_fast: 0,
            idle_bulk: 0,
        };
        lanes.lanes.insert(0, Lane::new(0, 32));
        lanes
    }

    fn mem_req(dst: usize, dst_len: u32, src: usize, src_len: u32, options: u64, tag: u64) -> Request {
        Request {
            options,
            destination: dst as *mut c_void,
            _page_offset: 0,
            destination_size: dst_len,
            source: src as *const c_void,
            offset: 0,
            source_size: src_len,
            intermediate_size: 0,
            tag,
            name: std::ptr::null(),
        }
    }

    #[test]
    fn express_scan_preempts_bulk_within_window_and_respects_overlap_and_status_order() {
        let mut lanes = test_lanes(32 << 20);
        let status_arr: Array = Instance::create(
            Object::new("dstorage status array", &STATUS_VTABLE),
            StatusArray::test_pending(1),
        )
        .cast();
        let bulk = mem_req(0x10_0000, 1 << 20, 0x80_0000, 1 << 20, MEMORY_SOURCE, 1);
        let overlap_express = mem_req(0x10_0400, 16 << 10, 0x90_0000, 16 << 10, MEMORY_SOURCE, 2);
        let disjoint_express = mem_req(0x40_0000, 16 << 10, 0x91_0000, 16 << 10, MEMORY_SOURCE, 3);
        let lane = lanes.lanes.get_mut(&0).unwrap();
        lane.unsubmitted.push(Command::Read(QueuedRequest::new(bulk), None));
        lane.unsubmitted.push(Command::Read(QueuedRequest::new(overlap_express), None));
        lane.unsubmitted.push(Command::Read(QueuedRequest::new(disjoint_express), None));
        add_ref_instance(status_arr);
        lane.unsubmitted.push(Command::Status(Status {
            array: status_arr,
            index: 0,
            submitted: Stamp::now(),
            notice_gen: 0,
        }));
        lanes.submit(0);

        // Disjoint Express read skips both the 1 MiB bulk read and the overlapping Express read.
        let j1 = lanes.start(false).expect("disjoint express");
        assert_eq!(j1.request.tag, 3);
        // Overlapping Express read cannot pass the queued bulk read; bulk starts next.
        let j2 = lanes.start(false).expect("bulk");
        assert_eq!(j2.request.tag, 1);
        // While bulk is running, overlapping Express read stays blocked.
        assert!(lanes.start(false).is_none());
        // Finishing Express read early must NOT flip the status entry before bulk finishes.
        lanes.finish(&j1, Ok(()));
        // SAFETY: `status_arr` is alive until released below.
        assert_eq!(unsafe { (*status_arr).state.entries[0].load(Ordering::Acquire) }, E_PENDING);
        lanes.finish(&j2, Ok(()));
        let j3 = lanes.start(false).expect("overlap express after bulk");
        assert_eq!(j3.request.tag, 2);
        assert_eq!(unsafe { (*status_arr).state.entries[0].load(Ordering::Acquire) }, E_PENDING);
        lanes.finish(&j3, Ok(()));
        assert_eq!(unsafe { (*status_arr).state.entries[0].load(Ordering::Acquire) }, S_OK);
        release(status_arr);
    }

    #[test]
    fn express_staging_reserve_holds_headroom_from_bulk_reads() {
        let mut lanes = test_lanes(32 << 20);
        // Bulk limit is 32 - 8 = 24 MiB; with 22 MiB already staged, a 4 MiB compressed bulk read
        // waits while a 64 KiB compressed Express read fits inside the 8 MiB reserve.
        lanes.staged = 22 << 20;
        let bulk = mem_req(0x10_0000, 4 << 20, 0, 4 << 20, ZLIB, 10);
        let express = mem_req(0x80_0000, 64 << 10, 0, 64 << 10, ZLIB, 11);
        lanes.lanes.get_mut(&0).unwrap().reads.push_back((0, QueuedRequest::new(bulk), Stamp::now(), None));
        assert!(lanes.start(false).is_none(), "bulk must respect 8 MiB Express reserve");
        lanes.lanes.get_mut(&0).unwrap().reads.push_back((1, QueuedRequest::new(express), Stamp::now(), None));
        let job = lanes.start(false).expect("express uses reserved 8 MiB headroom");
        assert_eq!(job.request.tag, 11);

        // An Express read beyond EXPRESS_SCAN_WINDOW (pos 16) does not preempt pos 0.
        let mut win = test_lanes(64 << 20);
        for i in 0..EXPRESS_SCAN_WINDOW {
            let r = mem_req(0x100_0000 + i * 0x20_0000, 1 << 20, 0x800_0000, 1 << 20, MEMORY_SOURCE, i as u64);
            win.lanes.get_mut(&0).unwrap().reads.push_back((i as u64, QueuedRequest::new(r), Stamp::now(), None));
        }
        let far = mem_req(0x500_0000, 16 << 10, 0x900_0000, 16 << 10, MEMORY_SOURCE, 99);
        win.lanes.get_mut(&0).unwrap().reads.push_back((99, QueuedRequest::new(far), Stamp::now(), None));
        assert_eq!(win.start(false).unwrap().request.tag, 0);
    }

    #[test]
    fn overlapped_parallel_reads_match_file_bytes() {
        use windows_sys::Win32::Storage::FileSystem::{
            CreateFileW, FILE_FLAG_OVERLAPPED, FILE_FLAG_RANDOM_ACCESS, FILE_SHARE_READ, OPEN_EXISTING,
        };
        const GENERIC_READ: u32 = 0x8000_0000;
        let path = std::env::temp_dir().join(format!("larp-dstorage-ov-{}.bin", std::process::id()));
        let payload: Vec<u8> = (0..131_072usize).map(|i| ((i * 73) ^ (i >> 3)) as u8).collect();
        std::fs::write(&path, &payload).unwrap();
        let wide: Vec<u16> = path.to_string_lossy().encode_utf16().chain(Some(0)).collect();
        // SAFETY: valid path to temp file opened read-only with OVERLAPPED.
        let raw = unsafe {
            CreateFileW(
                wide.as_ptr(),
                GENERIC_READ,
                FILE_SHARE_READ,
                std::ptr::null(),
                OPEN_EXISTING,
                FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS,
                std::ptr::null_mut(),
            )
        };
        assert!(!raw.is_null() && raw as isize != -1);
        // SAFETY: owned handle just opened.
        let file = Arc::new(unsafe { std::fs::File::from_raw_handle(raw) });
        std::thread::scope(|s| {
            for t in 0..4usize {
                let f = file.clone();
                let payload = &payload;
                s.spawn(move || {
                    let off = t * 17_321;
                    let len = 19_000;
                    let mut got = vec![0u8; len];
                    let mut done = 0;
                    while done < len {
                        let n = read_overlapped_chunk(f.as_raw_handle(), &mut got[done..], (off + done) as u64)
                            .expect("overlapped read");
                        assert!(n > 0);
                        done += n;
                    }
                    assert_eq!(&got[..], &payload[off..off + len]);
                });
            }
        });
        let mut eof = [0u8; 32];
        assert_eq!(read_overlapped_chunk(file.as_raw_handle(), &mut eof, payload.len() as u64).unwrap(), 0);
        drop(file);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn cap_workers_for_discrete_vram_caps_only_discrete_2048_to_8704_mib() {
        for vram_mib in [0, 512, 1024, 2047, 8705, 10_240, 12_288, 24_576] {
            assert_eq!(cap_workers_for_discrete_vram(8, vram_mib, false), 8, "discrete {vram_mib}");
        }
        for vram_mib in [2048, 4096, 6144, 8192, 8704] {
            assert_eq!(cap_workers_for_discrete_vram(8, vram_mib, false), 4, "discrete {vram_mib}");
            assert_eq!(cap_workers_for_discrete_vram(6, vram_mib, false), 4, "discrete {vram_mib}");
            assert_eq!(cap_workers_for_discrete_vram(4, vram_mib, false), 4, "discrete {vram_mib}");
            assert_eq!(cap_workers_for_discrete_vram(3, vram_mib, false), 3, "discrete {vram_mib}");
            assert_eq!(cap_workers_for_discrete_vram(2, vram_mib, false), 2, "discrete {vram_mib}");
            assert_eq!(cap_workers_for_discrete_vram(8, vram_mib, true), 8, "uma {vram_mib}");
        }
    }

    #[test]
    fn unbuffered_mode_parses_env_values_and_defaults_to_auto() {
        assert_eq!(parse_unbuffered_mode(None), UnbufferedMode::Auto);
        assert_eq!(parse_unbuffered_mode(Some("")), UnbufferedMode::Auto);
        assert_eq!(parse_unbuffered_mode(Some("  AUTO ")), UnbufferedMode::Auto);
        assert_eq!(parse_unbuffered_mode(Some("bogus")), UnbufferedMode::Auto);
        for v in ["1", "on", "ON", "true", "yes", " 1 "] {
            assert_eq!(parse_unbuffered_mode(Some(v)), UnbufferedMode::On, "{v}");
        }
        for v in ["0", "off", "FALSE", "no", " 0 "] {
            assert_eq!(parse_unbuffered_mode(Some(v)), UnbufferedMode::Off, "{v}");
        }
    }

    #[test]
    fn unbuffered_sector_normalization_and_range_alignment() {
        assert_eq!(normalize_sector_size(0, 0), None);
        assert_eq!(normalize_sector_size(512, 512), Some(4096));
        assert_eq!(normalize_sector_size(512, 4096), Some(4096));
        assert_eq!(normalize_sector_size(4096, 4096), Some(4096));
        assert_eq!(normalize_sector_size(4096, 8192), Some(8192));
        // Oversized or non-power-of-two physical value falls back to valid logical size.
        assert_eq!(normalize_sector_size(4096, 1 << 20), Some(4096));
        assert_eq!(normalize_sector_size(512, 3000), Some(4096));
        assert_eq!(normalize_sector_size(3000, 3000), None);

        assert_eq!(align_unbuffered_range(0, 0, 4096), None);
        assert_eq!(align_unbuffered_range(0, 4096, 0), None);
        assert_eq!(align_unbuffered_range(0, 4096, 3000), None);
        assert_eq!(align_unbuffered_range(u64::MAX - 10, 100, 4096), None);
        assert_eq!(
            align_unbuffered_range(0, 4096, 4096),
            Some(AlignedRange { offset: 0, len: 4096, head_skip: 0 })
        );
        assert_eq!(
            align_unbuffered_range(100, 10, 4096),
            Some(AlignedRange { offset: 0, len: 4096, head_skip: 100 })
        );
        assert_eq!(
            align_unbuffered_range(4095, 2, 4096),
            Some(AlignedRange { offset: 0, len: 8192, head_skip: 4095 })
        );
        assert_eq!(
            align_unbuffered_range(30_000, 70_000, 4096),
            Some(AlignedRange { offset: 28_672, len: 73_728, head_skip: 1_328 })
        );

        assert!(is_unbuffered_aligned(0x10_0000, 4096, 8192, 4096));
        assert!(!is_unbuffered_aligned(0x10_0001, 4096, 8192, 4096));
        assert!(!is_unbuffered_aligned(0x10_0000, 4097, 8192, 4096));
        assert!(!is_unbuffered_aligned(0x10_0000, 4096, 8190, 4096));
        assert!(!is_unbuffered_aligned(0x10_0000, 4096, 0, 4096));
        assert!(is_invalid_parameter(&std::io::Error::from_raw_os_error(87)));
        assert!(!is_invalid_parameter(&std::io::Error::from_raw_os_error(2)));

        assert_eq!(
            unbuf_read_backend(true, true, true, 4096, UNBUF_IORING_SLAB_MAX),
            UnbufReadBackend::IoRingSlab
        );
        assert_eq!(
            unbuf_read_backend(true, true, true, 4096, UNBUF_IORING_SLAB_MAX + 4096),
            UnbufReadBackend::OverlappedDirect
        );
        assert_eq!(
            unbuf_read_backend(true, true, false, 4096, 65_536),
            UnbufReadBackend::OverlappedDirect
        );
        assert_eq!(
            unbuf_read_backend(true, false, true, 4096, 65_536),
            UnbufReadBackend::OverlappedDirect
        );
        assert_eq!(
            unbuf_read_backend(true, true, true, 8192, 65_536),
            UnbufReadBackend::OverlappedDirect
        );
        assert_eq!(
            unbuf_read_backend(false, true, true, 4096, 65_536),
            UnbufReadBackend::OverlappedDirect
        );
    }

    #[test]
    fn unbuffered_temp_file_parity_aligned_unaligned_eof_and_fallback() {
        let path = std::env::temp_dir().join(format!("larp-dstorage-unbuf-{}.bin", std::process::id()));
        // Intentionally not a multiple of 4096 to exercise EOF-tail reads.
        let total = 131_072usize + 137;
        let payload: Vec<u8> = (0..total).map(|i| ((i.wrapping_mul(131)) ^ (i >> 5) ^ 0xA5) as u8).collect();
        std::fs::write(&path, &payload).unwrap();
        let path_str = path.to_string_lossy().into_owned();

        let open_std = || {
            use std::os::windows::fs::OpenOptionsExt;
            std::fs::OpenOptions::new().read(true).share_mode(1).open(&path).unwrap()
        };

        // `Off` and `Auto` on HDD stay buffered.
        let f_off = File::new_with_mode(path_str.clone(), open_std(), Some(false), None, UnbufferedMode::Off);
        assert!(f_off.unbuffered.is_none());
        let f_hdd = File::new_with_mode(path_str.clone(), open_std(), Some(true), None, UnbufferedMode::Auto);
        assert!(f_hdd.unbuffered.is_none());

        // `Auto` on all Windows SSDs (`use_ioring = true` and `false`) routes all
        // non-empty sizes through unbuffered (min_bytes = 1).
        let f_auto = File::new_with_mode(path_str.clone(), open_std(), Some(false), None, UnbufferedMode::Auto);
        assert!(f_auto.unbuffered.is_some());
        assert_eq!(f_auto.unbuffered_min_bytes, 1);
        assert!(f_auto.active_unbuffered(1).is_some());
        assert!(f_auto.active_unbuffered(UNBUFFERED_MIN_BYTES - 1).is_some());
        assert!(f_auto.active_unbuffered(UNBUFFERED_MIN_BYTES).is_some());
        assert!(f_auto.probe_unbuffered());
        assert!(f_auto.is_unbuffered_probed());
        let f_auto_win10 =
            File::new_with_mode_io(path_str.clone(), open_std(), Some(false), None, UnbufferedMode::Auto, false);
        assert_eq!(f_auto_win10.unbuffered_min_bytes, 1);
        assert!(f_auto_win10.active_unbuffered(1).is_some());
        assert_eq!(unbuffered_min_bytes_for(UnbufferedMode::Auto, false, true), 1);
        assert_eq!(unbuffered_min_bytes_for(UnbufferedMode::Auto, true, true), UNBUFFERED_MIN_BYTES);
        assert_eq!(unbuffered_min_bytes_for(UnbufferedMode::Auto, true, false), UNBUFFERED_MIN_BYTES);
        assert_eq!(unbuffered_min_bytes_for(UnbufferedMode::Off, false, true), UNBUFFERED_MIN_BYTES);
        assert_eq!(unbuffered_min_bytes_for(UnbufferedMode::Off, false, false), UNBUFFERED_MIN_BYTES);

        // `On` routes all non-empty sizes through unbuffered (min_bytes = 1).
        let f_on = Arc::new(File::new_with_mode(path_str.clone(), open_std(), Some(false), None, UnbufferedMode::On));
        let sector = f_on.unbuffered_sector;
        assert!(sector >= 4096 && sector.is_power_of_two());
        let ub = f_on.unbuffered.as_ref().expect("unbuffered handle on local temp volume");
        let mut tiny = [0u8; 16];
        let raw_unaligned_rejected = matches!(
            read_overlapped_chunk(ub.as_raw_handle(), &mut tiny, 3),
            Err(ref e) if is_invalid_parameter(e)
        );

        // Zero-copy aligned read (> 64 KiB so IoRing raw path is also exercised).
        let aligned_len = 65_536 + sector;
        let mut abuf = AlignedBuf::new(aligned_len, sector).unwrap();
        abuf.zero_prefix(aligned_len);
        for use_ioring in [false, true] {
            let slice = abuf.as_mut_slice(aligned_len);
            slice.fill(0);
            assert_eq!(
                read_from_unbuffered(&f_on, sector as u64, slice, use_ioring, true),
                Some(Ok(())),
                "aligned direct use_ioring={use_ioring}"
            );
            assert_eq!(slice, &payload[sector..sector + aligned_len]);
        }

        // Unaligned caller buffer (`&mut storage[1..]`), exact 64 KiB (`== IORING_REG_BOUNCE_MAX`),
        // unaligned offsets, and EOF tails including the very last byte and entire file.
        let cases = [
            (0usize, 1usize),
            (0, 65_536),
            (1, 17),
            (4095, 2),
            (3_333, 65_536 + 777),
            (total - 70_000, 70_000),
            (total - 1, 1),
            (126_976, total - 126_976),
            (0, total),
        ];
        for use_ioring in [false, true] {
            for &(off, len) in &cases {
                let mut storage = vec![0xCCu8; len + 1];
                let out = &mut storage[1..];
                assert_eq!(
                    read_from_unbuffered(&f_on, off as u64, out, use_ioring, true),
                    Some(Ok(())),
                    "off={off} len={len} use_ioring={use_ioring}"
                );
                let mut buffered = vec![0u8; len];
                let mut done = 0;
                while done < len {
                    done += f_on.file.seek_read(&mut buffered[done..], (off + done) as u64).unwrap();
                }
                assert_eq!(out, &buffered[..], "parity vs buffered off={off} len={len}");
                assert_eq!(out, &payload[off..off + len], "parity vs payload off={off} len={len}");
            }
        }

        // Past-EOF returns END_OF_FILE cleanly (including non-sector-aligned file length).
        let mut eof = [0u8; 16];
        assert_eq!(read_entry_into(&f_on, total as u64, &mut eof, false), Err(END_OF_FILE));
        assert_eq!(read_entry_into(&f_on, (total - 4) as u64, &mut eof, false), Err(END_OF_FILE));

        // Parallel reads from 4 threads.
        std::thread::scope(|s| {
            for t in 0..4usize {
                let f = Arc::clone(&f_on);
                let payload = &payload;
                s.spawn(move || {
                    let off = t * 13_579 + 7;
                    let len = 69_000;
                    let mut got = vec![0u8; len];
                    assert_eq!(read_entry_into(&f, off as u64, &mut got, t % 2 == 1), Ok(()));
                    assert_eq!(&got[..], &payload[off..off + len]);
                });
            }
        });

        // Unbuffered `ERROR_INVALID_PARAMETER` fallback disables unbuffered and returns exact bytes.
        let mut f_bad = File::new_with_mode(path_str.clone(), open_std(), Some(false), None, UnbufferedMode::On);
        if raw_unaligned_rejected {
            f_bad.unbuffered_sector = 1;
            let mut got = vec![0u8; 32];
            assert_eq!(read_entry_into(&f_bad, 3, &mut got, false), Ok(()));
            assert_eq!(f_bad.unbuffered_state.load(Ordering::Acquire), UNBUF_DISABLED);
            assert_eq!(&got[..], &payload[3..35]);
        } else {
            f_bad.disable_unbuffered(&std::io::Error::from_raw_os_error(87));
            assert_eq!(f_bad.unbuffered_state.load(Ordering::Acquire), UNBUF_DISABLED);
            let mut got = vec![0u8; 32];
            assert_eq!(read_entry_into(&f_bad, 3, &mut got, false), Ok(()));
            assert_eq!(&got[..], &payload[3..35]);
        }

        // `BatchScratch` aligned pool accounting and idle release.
        let _pool_guard = LARGE_UNBUF_CAP_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mut bs = BatchScratch::new();
        let b = bs.take_aligned(70_000, sector).unwrap();
        assert!((b.as_ptr() as usize).is_multiple_of(sector));
        assert_eq!(b.cap(), SMALL_ALIGNED_MAX_BYTES);
        bs.give_aligned(b, 70_000);
        assert!(bs.holding());
        assert!(bs.total_capacity() >= 70_000);
        assert!(bs.release_idle() >= 70_000);
        assert!(!bs.holding());
        release_unbuf_scratch();
        assert!(!holds_unbuf_scratch());
        drop(_pool_guard);

        drop((f_off, f_hdd, f_auto, f_on, f_bad));
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn shrink_chunk_on_1450_halves_to_floor_and_keeps_alignment() {
        assert_eq!(shrink_chunk_on_1450(512 << 10, 1), Some(256 << 10));
        assert_eq!(shrink_chunk_on_1450(128 << 10, 1), Some(64 << 10));
        assert_eq!(shrink_chunk_on_1450(64 << 10, 1), None);
        assert_eq!(shrink_chunk_on_1450(16 << 10, 1), None);
        assert_eq!(shrink_chunk_on_1450(174_837, 1), Some(87_418));
        assert_eq!(shrink_chunk_on_1450(87_418, 1), Some(64 << 10));
        // Unbuffered 4 KiB alignment preserved on odd sector multiples.
        assert_eq!(shrink_chunk_on_1450(45 * 4096, 4096), Some(22 * 4096));
        assert_eq!(shrink_chunk_on_1450(17 * 4096, 4096), Some(16 * 4096));
        assert_eq!(shrink_chunk_on_1450(16 * 4096, 4096), None);
        // Oversized sector stays aligned to sector.
        assert_eq!(shrink_chunk_on_1450(256 << 10, 128 << 10), Some(128 << 10));
        assert_eq!(shrink_chunk_on_1450(128 << 10, 128 << 10), None);
    }

    #[test]
    fn foreground_io_priority_and_flag_helpers() {
        assert!(!read_is_foreground(true, 0, None));
        assert!(!read_is_foreground(true, 1, Some(&Destination::Title)));
        assert!(read_is_foreground(true, 2, None));
        assert!(read_is_foreground(true, 3, Some(&Destination::Title)));
        assert!(!read_is_foreground(false, 3, None));
        assert!(default_on_flag(None));
        assert!(default_on_flag(Some("1")));
        assert!(!default_on_flag(Some("0")));
        assert!(!default_on_flag(Some("off")));
        assert!(!opt_in_flag(None));
        assert!(!opt_in_flag(Some("0")));
        assert!(opt_in_flag(Some("1")));
        assert!(opt_in_flag(Some("on")));
    }

    #[test]
    fn commit_scale_and_urgent_road_tie_order_behave_cleanly() {
        assert_eq!(default_zlib_cache_mb_scaled(Some(64), Some(20), true), 1024);
        assert_eq!(default_zlib_cache_mb_scaled(Some(32), Some(16), true), 512);
        assert_eq!(default_zlib_cache_mb_scaled(Some(16), Some(12), true), 96);
        assert_eq!(default_zlib_cache_mb_scaled(Some(32), Some(3), true), 64);
        assert_eq!(default_zlib_cache_mb_scaled(Some(32), Some(1), true), 0);
        assert_eq!(default_zlib_cache_mb_scaled(Some(16), Some(1), false), 192);
        assert!(lane_tie_order(3, true) < lane_tie_order(1, true));
        assert!(lane_tie_order(1, false) < lane_tie_order(3, false));
    }

    #[test]
    fn factory_rejects_null_output_upfront() {
        let missing = [b'x' as u16, 0];
        assert_eq!(open_file(&FACTORY_OBJECT, missing.as_ptr(), std::ptr::null(), std::ptr::null_mut()), E_INVALIDARG);
        assert_eq!(create_status_array(&FACTORY_OBJECT, 4, std::ptr::null(), std::ptr::null(), std::ptr::null_mut()), E_INVALIDARG);
        let desc = QueueDesc { source_type: 0, capacity: 8, priority: 0, name: std::ptr::null(), unknown: 1 };
        assert_eq!(create_queue(&FACTORY_OBJECT, &desc, std::ptr::null(), std::ptr::null_mut()), E_INVALIDARG);
    }

    #[test]
    fn batch_scratch_retained_picks_best_fit_without_rezeroing_warm_pages() {
        let mut s = BatchScratch::new();
        let mut big = s.take_retained(256 << 10);
        let small = s.take_retained(16 << 10);
        big[200_000] = 0xAB;
        let big_ptr = big.as_ptr();
        let small_ptr = small.as_ptr();
        s.give_retained(big, 256 << 10);
        s.give_retained(small, 16 << 10);

        // Requesting 200 KiB must select the 256 KiB buffer (not pop the 16 KiB one)
        // and preserve warm bytes without re-zeroing.
        let reused = s.take_retained(200_000);
        assert_eq!(reused.as_ptr(), big_ptr);
        assert!(reused.len() >= 256 << 10);
        assert_eq!(reused[200_000], 0xAB);
        s.give_retained(reused, 200_000);

        // Requesting 8 KiB selects the smaller 16 KiB buffer.
        let reused_small = s.take_retained(8 << 10);
        assert_eq!(reused_small.as_ptr(), small_ptr);
        s.give_retained(reused_small, 8 << 10);
    }

    #[test]
    fn ram_aware_worker_count_split_lane_detile_and_backlog_hysteresis() {
        // Nominal >= 16 GiB host RAM (`>= 14 GiB` usable after reservation, incl. 15 GiB
        // 16 GB PCs and 23 GiB 24 GB laptops) keeps full CPU-scaled workers even on
        // <= 8.5 GiB discrete GPUs.
        assert_eq!(default_worker_count(8, 7899, false, Some(31)), 8);
        assert_eq!(default_worker_count(8, 8192, false, Some(24)), 8);
        assert_eq!(default_worker_count(6, 8192, false, Some(31)), 6);
        assert_eq!(default_worker_count(6, 8192, false, Some(15)), 6);
        assert_eq!(default_worker_count(4, 3072, false, Some(23)), 4);
        assert_eq!(default_worker_count(8, 7899, false, Some(14)), 8);
        // Tight (< 14 GiB usable) or unknown host RAM preserves the 4-worker V4-B1 guard.
        assert_eq!(default_worker_count(8, 7899, false, Some(13)), 4);
        assert_eq!(default_worker_count(8, 7899, false, Some(8)), 4);
        assert_eq!(default_worker_count(8, 7899, false, None), 4);
        // UMA APUs and > 8.5 GiB discrete GPUs keep existing uncapped behavior.
        assert_eq!(default_worker_count(8, 7899, true, Some(12)), 8);
        assert_eq!(default_worker_count(8, 12_288, false, Some(12)), 8);

        // Split-lane fast worker counts & detile scaling.
        assert_eq!(split_lane_fast_workers(8), 2);
        assert_eq!(split_lane_fast_workers(6), 2);
        assert_eq!(split_lane_fast_workers(4), 1);
        assert_eq!(split_lane_fast_workers(2), 0);
        assert_eq!(detile_worker_count(8), 2);
        assert_eq!(detile_worker_count(16), 3);
        assert_eq!(detile_worker_count(24), 4);

        // Backlog E-core relief hysteresis (`[4, 32]`).
        assert!(!next_backlog_unpinned(false, 10, BACKLOG_UNPIN_PENDING));
        assert!(next_backlog_unpinned(false, 32, BACKLOG_UNPIN_PENDING));
        assert!(next_backlog_unpinned(true, 10, BACKLOG_UNPIN_PENDING));
        assert!(!next_backlog_unpinned(true, 4, BACKLOG_UNPIN_PENDING));

        // Hybrid Intel < 14T P-core guard (`20-tequila c174109b`): caps auto workers to 2
        // and disables automatic Full ReaderShield unless LARP_DSTORAGE_SHIELD is set.
        assert_eq!(effective_default_worker_count(8, 16_384, false, Some(32), true), 2);
        assert_eq!(effective_default_worker_count(4, 8192, false, Some(16), true), 2);
        assert_eq!(effective_default_worker_count(1, 8192, false, Some(16), true), 1);
        assert_eq!(effective_default_worker_count(8, 16_384, false, Some(32), false), 8);
        assert!(effective_shield_burst(0, 0, true, false));
        assert!(effective_shield_burst(0, 1, true, false));
        assert!(effective_shield_burst(1, 0, true, false));
        // Explicit LARP_DSTORAGE_SHIELD override restores normal reader shielding.
        assert!(!effective_shield_burst(0, 0, true, true));
        assert!(!effective_shield_burst(1, 0, true, true));
        assert!(effective_shield_burst(1, 1, true, true));
    }

    #[test]
    fn fast_lane_reaches_express_zlib_and_non_bulk_past_costliest_first_bulk_batch() {
        let mut lanes = test_lanes(128 << 20);
        lanes.oldest = true;
        let status_arr: Array = Instance::create(
            Object::new("dstorage status array", &STATUS_VTABLE),
            StatusArray::test_pending(1),
        )
        .cast();
        let lane = lanes.lanes.get_mut(&0).unwrap();
        // Enqueue 24 huge BCPack textures (> EXPRESS_SCAN_WINDOW = 16) plus
        // trailing urgent reads: 128 KiB plain-ZLIB (map/animation), 48 KiB
        // small BCPack mip, 320 KiB plain read, and a conflicting 16 KiB Express
        // read that overlaps bulk read 0.
        for i in 0..24usize {
            let bulk = mem_req(
                0x100_0000 + i * 0x40_0000,
                2 << 20,
                0x8000_0000 + i * 0x10_0000,
                1 << 20,
                MEMORY_SOURCE | (7 << 1),
                i as u64,
            );
            lane.unsubmitted.push(Command::Read(QueuedRequest::new(bulk), None));
        }
        let zlib_128k = mem_req(0x2000_0000, 128 << 10, 0x9000_0000, 64 << 10, MEMORY_SOURCE | ZLIB, 101);
        let small_bcpack = mem_req(0x2010_0000, 48 << 10, 0x9010_0000, 24 << 10, MEMORY_SOURCE | (7 << 1), 102);
        let plain_320k = mem_req(0x2020_0000, 320 << 10, 0x9020_0000, 320 << 10, MEMORY_SOURCE, 103);
        let conflict_16k = mem_req(0x100_0400, 16 << 10, 0x9030_0000, 16 << 10, MEMORY_SOURCE, 104);
        assert!(!is_bulk_request(&zlib_128k));
        assert!(!is_bulk_request(&small_bcpack));
        assert!(!is_bulk_request(&plain_320k));
        assert!(is_bulk_request(&mem_req(0x2030_0000, 512 << 10, 0x9040_0000, 256 << 10, MEMORY_SOURCE | ZLIB, 105)));
        lane.unsubmitted.push(Command::Read(QueuedRequest::new(zlib_128k), None));
        lane.unsubmitted.push(Command::Read(QueuedRequest::new(small_bcpack), None));
        lane.unsubmitted.push(Command::Read(QueuedRequest::new(plain_320k), None));
        lane.unsubmitted.push(Command::Read(QueuedRequest::new(conflict_16k), None));
        add_ref_instance(status_arr);
        lane.unsubmitted.push(Command::Status(Status {
            array: status_arr,
            index: 0,
            submitted: Stamp::now(),
            notice_gen: 0,
        }));
        lanes.submit(0);

        // `costliest_first` places all 24 huge BCPack textures at indices 0..24.
        assert!(is_bulk_request(&lanes.lanes[&0].reads[0].1));
        assert!(is_bulk_request(&lanes.lanes[&0].reads[23].1));

        // Bulk worker still honors `EXPRESS_SCAN_WINDOW = 16` and starts bulk read 0.
        let b0 = lanes.start(false).expect("bulk worker starts head bulk read");
        assert_eq!(b0.request.tag, 0);

        // Fast worker reaches right past the 23 remaining bulk reads to drain
        // the 48 KiB small BCPack (higher cost, sorted first among Express),
        // 128 KiB plain-ZLIB, and 320 KiB non-bulk plain reads.
        let f1 = lanes.start(true).expect("fast worker picks 48 KiB small BCPack Express");
        let f2 = lanes.start(true).expect("fast worker picks 128 KiB ZLIB Express");
        let f3 = lanes.start(true).expect("fast worker picks 320 KiB non-bulk plain");
        assert_eq!([f1.request.tag, f2.request.tag, f3.request.tag], [102, 101, 103]);

        // Conflicting 16 KiB Express read stays blocked while bulk read 0 runs
        // and marks `starved` so fast workers wake when bulk read 0 finishes.
        lanes.starved = false;
        assert!(lanes.start(true).is_none());
        assert!(lanes.starved);

        // Completing fast reads early must NOT flip the status entry before bulk finishes.
        lanes.finish(&f1, Ok(()));
        lanes.finish(&f2, Ok(()));
        lanes.finish(&f3, Ok(()));
        // SAFETY: `status_arr` is alive until released below.
        assert_eq!(unsafe { (*status_arr).state.entries[0].load(Ordering::Acquire) }, E_PENDING);

        // Once bulk read 0 finishes, conflicting 16 KiB Express read is unblocked.
        lanes.finish(&b0, Ok(()));
        let f4 = lanes.start(true).expect("conflicting express runs after bulk 0 finishes");
        assert_eq!(f4.request.tag, 104);
        lanes.finish(&f4, Ok(()));
        // Drain remaining 23 bulk reads and confirm status flips to S_OK at the end.
        while let Some(job) = lanes.start(false) {
            lanes.finish(&job, Ok(()));
        }
        assert_eq!(unsafe { (*status_arr).state.entries[0].load(Ordering::Acquire) }, S_OK);
        release(status_arr);
    }

    #[test]
    fn start_batch_caps_cumulative_bcpack_output_to_avoid_worker_hoarding() {
        let mut lanes = test_lanes(128 << 20);
        let lane = lanes.lanes.get_mut(&0).unwrap();
        for i in 0..16usize {
            let r = mem_req(
                0x100_0000 + i * 0x10_0000,
                512 << 10,
                0x8000_0000 + i * 0x8_0000,
                200 << 10,
                MEMORY_SOURCE | (7 << 1),
                i as u64,
            );
            lane.unsubmitted.push(Command::Read(QueuedRequest::new(r), None));
        }
        lanes.submit(0);

        let mut batch = Vec::new();
        lanes.start_batch(false, WORK_BATCH_BULK, &mut batch);
        assert_eq!(batch.len(), 2, "two 512 KiB BCPack reads hit the 1 MiB batch cap");
        assert_eq!(lanes.lanes[&0].reads.len(), 14, "remaining 14 stay available to peer workers");
        for job in batch {
            lanes.finish(&job, Ok(()));
        }
    }

    #[test]
    fn worker_priority_defaults_normal_on_small_cpus_and_honors_overrides() {
        assert!(small_cpu_keeps_normal_priority(4));
        assert!(small_cpu_keeps_normal_priority(6));
        assert!(!small_cpu_keeps_normal_priority(8));
        assert!(!small_cpu_keeps_normal_priority(12));
        assert!(!small_cpu_keeps_normal_priority(16));
        assert!(!small_cpu_keeps_normal_priority(24));
        assert!(worker_priority_keep_normal(None, true));
        assert!(!worker_priority_keep_normal(None, false));
        assert!(!worker_priority_keep_normal(
            None,
            small_cpu_keeps_normal_priority(12)
        ));
        assert!(worker_priority_keep_normal(
            None,
            small_cpu_keeps_normal_priority(6)
        ));
        assert!(worker_priority_keep_normal(Some("normal"), false));
        assert!(worker_priority_keep_normal(Some("0"), false));
        assert!(!worker_priority_keep_normal(Some("below"), true));
        assert!(!worker_priority_keep_normal(Some("-1"), true));
        assert!(worker_priority_keep_normal(Some("unknown"), true));
        assert!(!worker_priority_keep_normal(Some("unknown"), false));
    }

    #[test]
    fn inflate_run_accepts_exact_fill_sync_flush_and_trailer() {
        // Build a valid zlib stream whose payload fills `out` to the exact byte,
        // followed by a sync-flush stored block and final empty block + Adler-32 trailer.
        let payload = b"exact-fill-zlib-trailer-payload!";
        let mut def = zlib_rs::Deflate::new(6, true, 15);
        let mut compressed = vec![0u8; 256];
        let mut pos = 0usize;
        let _ = def
            .compress(payload, &mut compressed[pos..], zlib_rs::DeflateFlush::SyncFlush)
            .unwrap();
        pos = def.total_out() as usize;
        let status = def
            .compress(&[], &mut compressed[pos..], zlib_rs::DeflateFlush::Finish)
            .unwrap();
        assert_eq!(status, zlib_rs::Status::StreamEnd);
        compressed.truncate(def.total_out() as usize);

        let mut inf = zlib_rs::Inflate::new(true, 15);
        let mut out = vec![0u8; payload.len()];
        assert_eq!(inflate_run(&mut inf, true, &compressed, &mut out), Ok(payload.len()));
        assert_eq!(&out, payload);

        // Overflow by 1 byte must fail cleanly instead of panicking or succeeding.
        let mut too_small = vec![0u8; payload.len() - 1];
        assert!(inflate_run(&mut inf, true, &compressed, &mut too_small).is_err());
    }

    #[test]
    fn read_offset_overflow_and_oom_allocation_fail_cleanly() {
        assert_eq!(checked_read_offset(u64::MAX - 4, 4), Ok(u64::MAX));
        assert_eq!(checked_read_offset(u64::MAX - 4, 5), Err(E_INVALIDARG));
        assert_eq!(checked_read_offset(u64::MAX, 1), Err(E_INVALIDARG));
        assert_eq!(alloc_zeroed(usize::MAX), Err(E_OUTOFMEMORY));
        assert!(reuse::Slot::fresh().try_get(usize::MAX).is_err());

        // `20-tequila 5f62b8b`: OOM reservation reclaims optional caches once and retries.
        for succeed in [true, false] {
            let mut buf = Vec::new();
            let mut attempts = 0usize;
            let mut releases = 0usize;
            let res = try_reserve_recovering(
                &mut buf,
                64,
                |v, n| {
                    attempts += 1;
                    v.try_reserve_exact(if succeed && attempts == 2 { n } else { usize::MAX })
                },
                || releases += 1,
            );
            assert_eq!(res.is_ok(), succeed);
            assert_eq!((attempts, releases), (2, 1));
        }

        // Idle fast-path does not swap/clear unless a release is signalled.
        let flag = AtomicBool::new(false);
        assert!(!maybe_release_pending_flag(&flag));
        flag.store(true, Ordering::Release);
        assert!(maybe_release_pending_flag(&flag));
        assert!(!maybe_release_pending_flag(&flag));
    }

    #[test]
    fn open_limit_slot_cap_and_unbuffered_retry_guards() {
        let counter = AtomicUsize::new(0);
        for _ in 0..READER_OPEN_LIMIT {
            assert!(try_acquire_idle_slot(&counter, READER_OPEN_LIMIT));
        }
        assert!(!try_acquire_idle_slot(&counter, READER_OPEN_LIMIT));
        assert_eq!(counter.load(Ordering::Relaxed), READER_OPEN_LIMIT);

        assert!(is_unbuffered_unsupported(&std::io::Error::from_raw_os_error(87)));
        assert!(is_unbuffered_unsupported(&std::io::Error::from_raw_os_error(1)));
        assert!(is_unbuffered_unsupported(&std::io::Error::from_raw_os_error(27)));
        assert!(is_unbuffered_unsupported(&std::io::Error::from_raw_os_error(50)));
        assert!(!is_unbuffered_unsupported(&std::io::Error::from_raw_os_error(5)));

        assert!(!should_retry_unbuffered_as_buffered(0));
        assert!(should_retry_unbuffered_as_buffered(4 << 20));
        assert!(should_retry_unbuffered_as_buffered(5_963_776));
        assert!(should_retry_unbuffered_as_buffered(16 << 20));
        assert!(!should_retry_unbuffered_as_buffered((16 << 20) + 1));
    }

    #[test]
    fn gpu_decomp_bridge_parity_and_batch_ring_framing() {
        use larp_gpu::gpu_decomp::{
            BatchRing, DecompCodec, decode_job_cpu, encode_bcpack_tile, encode_lz_block,
        };

        // Bit-exact parity between CPU zlib/libdeflate round-trip and GPU decomp CPU mirror.
        let mut payload = Vec::new();
        for i in 0..64u8 {
            payload.extend_from_slice(&[i, i.wrapping_mul(3), 0x42, 0x99]);
            payload.extend_from_slice(b"directstorage-gpu-decomp-parity!");
        }
        let mut def = zlib_rs::Deflate::new(6, true, 15);
        let mut zbuf = vec![0u8; payload.len() + 256];
        assert_eq!(
            def.compress(&payload, &mut zbuf, zlib_rs::DeflateFlush::Finish).unwrap(),
            zlib_rs::Status::StreamEnd
        );
        zbuf.truncate(def.total_out() as usize);

        let mut cpu_out = vec![0u8; payload.len()];
        assert_eq!(inflate_into(&zbuf, &mut cpu_out), Ok(payload.len()));
        assert_eq!(cpu_out, payload);

        let lz_enc = encode_lz_block(&payload);
        let mut lz_out = vec![0u8; payload.len()];
        assert_eq!(decode_job_cpu(DecompCodec::LzBlock, 0, &lz_enc, &mut lz_out), Ok(payload.len()));
        assert_eq!(lz_out, cpu_out, "LZ block decoder must match CPU inflate byte-for-byte");

        let bc_src = payload[..512].to_vec();
        let bc_enc = encode_bcpack_tile(&bc_src, true).unwrap();
        let mut bc_out = vec![0u8; bc_src.len()];
        assert_eq!(
            decode_job_cpu(
                DecompCodec::BcPackTile,
                larp_gpu::gpu_decomp::BCPACK_FLAG_16B,
                &bc_enc,
                &mut bc_out
            ),
            Ok(bc_src.len())
        );
        assert_eq!(bc_out, bc_src);

        let mut ring = BatchRing::new(2, 4, 64 * 1024, 64 * 1024);
        ring.push_job(DecompCodec::LzBlock, 0, &lz_enc, payload.len(), 1).unwrap();
        ring.push_job(DecompCodec::BcPackTile, larp_gpu::gpu_decomp::BCPACK_FLAG_16B, &bc_enc, bc_src.len(), 2).unwrap();
        let batch = ring.seal_batch().unwrap().expect("framed batch");
        assert_eq!(batch.jobs.len(), 2);
        assert_eq!(batch.jobs[0].src_offset % 4, 0);
        assert_eq!(batch.jobs[1].src_offset % 4, 0);
        assert_eq!(batch.jobs[1].dst_offset % 4, 0);
        ring.release_slot(batch.slot_index);
    }

    #[test]
    fn ioring_v3_override_and_probe_fallback() {
        assert!(!parse_ioring_v3_override(Some("0"), true));
        assert!(!parse_ioring_v3_override(Some("off"), true));
        assert!(parse_ioring_v3_override(Some("1"), false));
        assert!(parse_ioring_v3_override(Some("true"), false));
        assert!(parse_ioring_v3_override(None, true));
        assert!(!parse_ioring_v3_override(None, false));
        assert!(parse_ioring_v3_override(Some(" "), true));
        assert!(effective_ioring_v3(true, true));
        assert!(!effective_ioring_v3(true, false));
        assert!(!effective_ioring_v3(false, true));
        assert!(!effective_ioring_v3(false, false));

        // Probe native kernel IoRing v3 safely; regardless of OS support, reading
        // a temp file via `ioring::read_with_fallback` must return exact bytes.
        let _avail = ioring::available();
        let path = std::env::temp_dir().join(format!("larp_ioring_v3_test_{}.bin", std::process::id()));
        let expected: Vec<u8> = (0..131_072usize).map(|i| (i.wrapping_mul(31) ^ (i >> 7)) as u8).collect();
        std::fs::write(&path, &expected).unwrap();
        let file = std::fs::File::open(&path).unwrap();
        let mut got = vec![0u8; expected.len()];
        let n = ioring::read_with_fallback(&file, &file, &mut got, 0).unwrap();
        let _ = std::fs::remove_file(&path);
        assert_eq!(n, expected.len());
        assert_eq!(got, expected);
    }

    #[test]
    fn store_zlib_defaults_on_and_respects_overrides() {
        assert!(decide_store_zlib(None, false));
        assert!(decide_store_zlib(None, true));
        assert!(decide_store_zlib(Some(""), false));
        assert!(decide_store_zlib(Some("auto"), true));
        assert!(!decide_store_zlib(Some("0"), false));
        assert!(!decide_store_zlib(Some("0"), true));
        assert!(!decide_store_zlib(Some(" off "), false));
        assert!(!decide_store_zlib(Some("false"), false));
        assert!(!decide_store_zlib(Some("no"), false));
        assert!(decide_store_zlib(Some("1"), true));
        assert!(decide_store_zlib(Some(" ON "), true));
        assert!(decide_store_zlib(Some("true"), true));
        assert!(decide_store_zlib(Some("yes"), true));
    }

    #[test]
    fn unified_detile_drainer_slices_fairly_and_strands_zero_items() {
        assert_eq!(unified_subsystem_drainer_cap(16, 8), 3);
        assert_eq!(unified_subsystem_drainer_cap(24, 12), 4);
        assert_eq!(unified_subsystem_drainer_cap(32, 16), 5);
        assert_eq!(unified_subsystem_drainer_cap(4, 4), 1);

        const PRODUCERS: usize = 4;
        const PER_PRODUCER: usize = 250;
        const TOTAL: usize = PRODUCERS * PER_PRODUCER;
        const MAX_DRAINERS: usize = 2;

        struct Mock {
            queue: Mutex<VecDeque<usize>>,
            active: AtomicUsize,
            processed: AtomicUsize,
            max_slice: AtomicUsize,
            slices: AtomicUsize,
            tx: Mutex<Option<std::sync::mpsc::Sender<()>>>,
        }

        fn kick(m: &Arc<Mock>) {
            std::sync::atomic::fence(Ordering::SeqCst);
            loop {
                let cur = m.active.load(Ordering::Acquire);
                if cur >= MAX_DRAINERS {
                    return;
                }
                if m.active
                    .compare_exchange_weak(cur, cur + 1, Ordering::AcqRel, Ordering::Relaxed)
                    .is_ok()
                {
                    if let Some(tx) = m.tx.lock().unwrap().as_ref() {
                        let _ = tx.send(());
                    }
                    return;
                }
            }
        }

        let (tx, rx) = std::sync::mpsc::channel::<()>();
        let mock = Arc::new(Mock {
            queue: Mutex::new(VecDeque::new()),
            active: AtomicUsize::new(0),
            processed: AtomicUsize::new(0),
            max_slice: AtomicUsize::new(0),
            slices: AtomicUsize::new(0),
            tx: Mutex::new(Some(tx)),
        });
        let rx = Arc::new(Mutex::new(rx));
        let workers: Vec<_> = (0..2)
            .map(|_| {
                let m = Arc::clone(&mock);
                let rx = Arc::clone(&rx);
                std::thread::spawn(move || {
                    while rx.lock().unwrap().recv().is_ok() {
                        let m_kick = Arc::clone(&m);
                        let ran = drain_detile_slice(
                            &m.queue,
                            &m.active,
                            MAX_DETILE_TASKS_PER_SLICE,
                            |_| {
                                m.processed.fetch_add(1, Ordering::Relaxed);
                            },
                            move || kick(&m_kick),
                        );
                        if ran > 0 {
                            m.slices.fetch_add(1, Ordering::Relaxed);
                            m.max_slice.fetch_max(ran, Ordering::Relaxed);
                        }
                    }
                })
            })
            .collect();
        let producers: Vec<_> = (0..PRODUCERS)
            .map(|p| {
                let m = Arc::clone(&mock);
                std::thread::spawn(move || {
                    for i in 0..PER_PRODUCER {
                        {
                            let mut q = m.queue.lock().unwrap();
                            q.push_back(p * PER_PRODUCER + i);
                        }
                        kick(&m);
                    }
                })
            })
            .collect();
        for p in producers {
            p.join().unwrap();
        }
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while mock.processed.load(Ordering::Acquire) < TOTAL
            && std::time::Instant::now() < deadline
        {
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        assert_eq!(mock.processed.load(Ordering::Acquire), TOTAL);
        assert_eq!(mock.active.load(Ordering::Acquire), 0);
        assert!(mock.max_slice.load(Ordering::Relaxed) <= MAX_DETILE_TASKS_PER_SLICE);
        assert!(mock.slices.load(Ordering::Relaxed) >= TOTAL / MAX_DETILE_TASKS_PER_SLICE);
        mock.tx.lock().unwrap().take();
        drop(mock);
        drop(rx);
        for w in workers {
            let _ = w.join();
        }
    }

    #[test]
    fn parallel_bcpack_batch_runs_concurrently_and_survives_refusal_and_panic() {
        // 1. Concurrent fan-out executes across helper threads and waits for all items.
        let before_jobs = global_pool_bcpack_unified_jobs();
        let before_batches = global_pool_bcpack_parallel_batches();
        let helpers = Arc::new(Mutex::new(Vec::new()));
        let helpers_ref = Arc::clone(&helpers);
        let out = run_parallel_bcpack_batch(
            vec![10usize, 20, 30, 40, 50, 60],
            3,
            move |f| {
                helpers_ref.lock().unwrap().push(std::thread::spawn(f));
                true
            },
            |v| {
                std::thread::sleep(std::time::Duration::from_millis(5));
                v * 2
            },
        );
        for h in helpers.lock().unwrap().drain(..) {
            h.join().unwrap();
        }
        assert_eq!(
            out,
            vec![Some(20), Some(40), Some(60), Some(80), Some(100), Some(120)]
        );
        assert!(global_pool_bcpack_parallel_batches() > before_batches);
        assert!(global_pool_bcpack_unified_jobs() > before_jobs);

        // 2. When `submit_bg` refuses, caller still drains every item without deadlock.
        let fallback = run_parallel_bcpack_batch(vec![1usize, 2, 3, 4], 3, |_| false, |v| v + 1);
        assert_eq!(fallback, vec![Some(2), Some(3), Some(4), Some(5)]);

        // 3. A panicking item does not deadlock the barrier; sibling items still succeed.
        let partial = run_parallel_bcpack_batch(
            vec![1usize, 2, 3],
            2,
            |f| {
                std::thread::spawn(f);
                true
            },
            |v| {
                if v == 2 {
                    panic!("simulated bcpack panic");
                }
                v * 10
            },
        );
        assert_eq!(partial, vec![Some(10), None, Some(30)]);
    }

    #[test]
    fn inflate_backoff_skips_during_world_entry_and_heavy_backlog() {
        assert!(should_skip_inflate_backoff(true, 1000, 0));
        assert!(should_skip_inflate_backoff(false, 0, 0));
        assert!(should_skip_inflate_backoff(false, 179, 0));
        assert!(should_skip_inflate_backoff(false, 1000, BURST_BOOST_PENDING));
        assert!(!should_skip_inflate_backoff(false, 180, BURST_BOOST_PENDING - 1));
        assert!(!should_skip_inflate_backoff(false, 1000, 0));
    }

    #[test]
    fn burst_boost_stays_active_during_world_load_and_early_bursts() {
        use std::time::Duration;
        // Mode 0 disables unconditionally; mode 2 forces always-on.
        assert!(!burst_boost_enabled_for(0, true, 0, None, 64));
        assert!(burst_boost_enabled_for(2, false, 10_000, Some(Duration::from_secs(60)), 0));
        // Default mode 1: stays active past frame 180 while `!world_entered`.
        assert!(burst_boost_enabled_for(1, false, 500, None, 0));
        assert!(burst_boost_enabled_for(1, false, 10, Some(Duration::from_secs(30)), 0));
        assert!(burst_boost_enabled_for(1, true, 500, Some(Duration::from_secs(30)), 0));
        // First 5 s after entering world: boosts only on active bursts (`pending >= 8`).
        assert!(!burst_boost_enabled_for(1, false, 500, Some(Duration::from_secs(2)), 7));
        assert!(burst_boost_enabled_for(1, false, 500, Some(Duration::from_secs(2)), 8));
        // Settled gameplay (`>= 5 s`): drops back to BELOW_NORMAL even with queued reads.
        assert!(!burst_boost_enabled_for(1, false, 500, Some(WORLD_LOAD_SETTLE), 32));
    }

    #[test]
    fn preworld_bulk_priority_and_fast_steal_and_win32_par_large_eligibility() {
        use std::time::Duration;
        // Pre-world load (`world_drawn == None`) stays NORMAL even when `pending == 0..3`
        // (fixes the stale `pending >= BURST_BOOST_PENDING` drop during 29 s WorldLoad).
        for pending in [0, 1, 3, 4, 16] {
            assert!(!bulk_want_below_normal(1, false, 500, None, pending));
        }
        // Explicit `LARP_DSTORAGE_BOOST=0` override still drops to BELOW_NORMAL when !holding_input.
        assert!(bulk_want_below_normal(0, false, 500, None, 16));
        assert!(!bulk_want_below_normal(0, true, 500, None, 0));
        // Mode 2 forces NORMAL even in settled gameplay.
        assert!(!bulk_want_below_normal(2, false, 500, Some(Duration::from_secs(60)), 0));
        // Early world settle (< 5 s): NORMAL only when pending >= 8.
        assert!(bulk_want_below_normal(1, false, 500, Some(Duration::from_secs(2)), 7));
        assert!(!bulk_want_below_normal(1, false, 500, Some(Duration::from_secs(2)), 8));
        // Settled gameplay (>= 5 s): drops cleanly to BELOW_NORMAL so 1% lows never regress.
        assert!(bulk_want_below_normal(1, false, 500, Some(WORLD_LOAD_SETTLE), 64));

        // Dynamic `LARP_DSTORAGE_BULK_PRIO` gameplay boost (`c89-boost` + `pw4k-ds-4way`):
        // - all CPU tiers (4C/8T Win10, 6C/12T Win11, 8C/16T Win11, 17T+) stay NORMAL
        //   with zero per-batch `SetThreadPriority` toggles (`bulk_prio_boosts = 0`)
        // - kill-switch (`bulk_prio_on = false`) and `LARP_DSTORAGE_BOOST=0` disable unconditionally.
        for cpus in [8usize, 12, 13, 16, 17, 24, 32] {
            assert_eq!(
                bulk_want_below_normal_for_batch(1, false, 500, Some(WORLD_LOAD_SETTLE), 0, true, false, cpus),
                (false, false, false)
            );
            assert_eq!(
                bulk_want_below_normal_for_batch(1, false, 500, Some(WORLD_LOAD_SETTLE), 72, true, true, cpus),
                (false, false, false)
            );
        }
        assert_eq!(
            bulk_want_below_normal_for_batch(1, false, 500, Some(WORLD_LOAD_SETTLE), 72, false, true, 16),
            (true, false, false)
        );
        assert_eq!(
            bulk_want_below_normal_for_batch(1, false, 500, Some(WORLD_LOAD_SETTLE), 72, false, true, 12),
            (true, false, false)
        );
        assert_eq!(
            bulk_want_below_normal_for_batch(0, false, 500, Some(WORLD_LOAD_SETTLE), 72, true, true, 12),
            (true, false, false)
        );
        assert_eq!(
            bulk_want_below_normal_for_batch(0, false, 500, Some(WORLD_LOAD_SETTLE), 72, true, true, 8),
            (true, false, false)
        );
        assert_eq!(
            bulk_want_below_normal_for_batch(1, false, 500, Some(WORLD_LOAD_SETTLE), 72, false, true, 8),
            (true, false, false)
        );
        assert!(!effective_bulk_below_normal(false, true, 16));
        assert!(!effective_bulk_below_normal(false, true, 8));
        assert!(effective_bulk_below_normal(false, false, 16));
        assert!(!effective_bulk_below_normal(true, false, 16));

        // Hybrid E-core pinning policy (`W23C-5(c)`, ref `11-larp-rtx ca1c2b60`):
        // - uniform / dual-CCD non-hybrid CPUs (`is_hybrid = false`): preserve existing placement
        // - hybrid with 4-7 E-cores (e.g. 6P+4E i5-13400F 16T): DO NOT pin bulk readers
        // - hybrid with >=8 E-cores (e.g. 8P+8E i7-14650HX 24T): allow E-core pinning
        assert!(should_pin_bulk_ecores(false, 0));
        assert!(!should_pin_bulk_ecores(true, 4));
        assert!(!should_pin_bulk_ecores(true, 7));
        assert!(should_pin_bulk_ecores(true, 8));
        assert!(should_pin_bulk_ecores(true, 16));

        // Lone large-ZLIB aligned slot rescue (`batch.len() > 1 && planned_ops == 1`),
        // single-job store-record rescue, & non-direct reason classification.
        assert!(should_rescue_lone_aligned_slot(true, 1, ZLIB, 4 << 20));
        assert!(!should_rescue_lone_aligned_slot(false, 1, ZLIB, 4 << 20));
        assert!(!should_rescue_lone_aligned_slot(true, 2, ZLIB, 4 << 20));
        assert!(!should_rescue_lone_aligned_slot(true, 1, ZLIB | BCPACK, 4 << 20));
        assert!(!should_rescue_lone_aligned_slot(true, 1, ZLIB, (4 << 20) - 1));
        assert!(should_rescue_single_store_record(true, true, false, ZLIB, 4 << 20, 4 << 20));
        assert!(!should_rescue_single_store_record(false, true, false, ZLIB, 4 << 20, 4 << 20));
        assert!(!should_rescue_single_store_record(true, false, false, ZLIB, 4 << 20, 4 << 20));
        assert!(!should_rescue_single_store_record(true, true, true, ZLIB, 4 << 20, 4 << 20));
        assert!(!should_rescue_single_store_record(true, true, false, ZLIB | BCPACK, 4 << 20, 4 << 20));
        assert!(!should_rescue_single_store_record(true, true, false, ZLIB, (4 << 20) - 1, 4 << 20));
        assert!(!should_rescue_single_store_record(true, true, false, ZLIB, 4 << 20, UNBUFFERED_MIN_BYTES - 1));
        assert_eq!(classify_large_zlib_non_direct(true, ZLIB, 2 << 20, true), NonDirectReason::CacheSkip);
        assert_eq!(classify_large_zlib_non_direct(false, ZLIB | MEMORY_SOURCE, 2 << 20, false), NonDirectReason::Other);
        assert_eq!(classify_large_zlib_non_direct(false, ZLIB, (1 << 20) - 1, true), NonDirectReason::SmallSrc);
        assert_eq!(classify_large_zlib_non_direct(false, ZLIB, 2 << 20, false), NonDirectReason::NoUnbuf);
        assert_eq!(classify_large_zlib_non_direct(false, ZLIB, 2 << 20, true), NonDirectReason::Other);

        // Fast-lane workers may steal bulk work ONLY during pre-world load (`world_drawn == None`).
        assert!(fast_worker_can_steal_bulk(true, None));
        assert!(!fast_worker_can_steal_bulk(true, Some(Duration::from_secs(1))));
        assert!(!fast_worker_can_steal_bulk(false, None));

        // `par_large_direct_eligible` works independently of `use_ioring` (Win10 ReadFile path).
        assert!(par_large_direct_eligible(true, 1, ZLIB, 1 << 20, 4 << 20, true));
        assert!(par_large_direct_eligible(true, 1, ZLIB, 6 << 20, 18 << 20, true));
        assert!(!par_large_direct_eligible(false, 1, ZLIB, 6 << 20, 18 << 20, true));
        assert!(!par_large_direct_eligible(true, 2, ZLIB, 6 << 20, 18 << 20, true));
        assert!(!par_large_direct_eligible(true, 1, ZLIB | BCPACK, 6 << 20, 18 << 20, true));
        assert!(!par_large_direct_eligible(true, 1, ZLIB | MEMORY_SOURCE, 6 << 20, 18 << 20, true));
        assert!(!par_large_direct_eligible(true, 1, ZLIB | PAGE_DESTINATION, 6 << 20, 18 << 20, true));
        assert!(!par_large_direct_eligible(true, 1, ZLIB, (1 << 20) - 1, 18 << 20, true));
        assert!(!par_large_direct_eligible(true, 1, ZLIB, 6 << 20, (4 << 20) - 1, true));
        assert!(!par_large_direct_eligible(true, 1, ZLIB, 6 << 20, 18 << 20, false));

        // Scheduler: fast_only worker steals bulk ONLY when allow_fast_steal=true and no fast/express
        // read is ready; Express/non-bulk always wins over stolen bulk; increments FAST_BULK_STEALS.
        let mut lanes = test_lanes(128 << 20);
        let lane = lanes.lanes.get_mut(&0).unwrap();
        let bulk_a = mem_req(0x100_0000, 18 << 20, 0x8000_0000, 6 << 20, MEMORY_SOURCE | ZLIB, 1);
        let bulk_b = mem_req(0x300_0000, 18 << 20, 0x8100_0000, 6 << 20, MEMORY_SOURCE | ZLIB, 2);
        let express = mem_req(0x500_0000, 32 << 10, 0x8200_0000, 16 << 10, MEMORY_SOURCE | ZLIB, 3);
        for r in [bulk_a, bulk_b, express] {
            lane.unsubmitted.push(Command::Read(QueuedRequest::new(r), None));
        }
        lanes.submit(0);

        // Gameplay mode (`allow_fast_steal = false`): picks express, then refuses both bulk chunks.
        let mut out = Vec::new();
        lanes.start_batch_with_policy(true, 1, true, false, false, &mut out);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].request.tag, 3, "express read must run first on fast lane");
        lanes.finish(&out.pop().unwrap(), Ok(()));

        lanes.start_batch_with_policy(true, 1, true, false, false, &mut out);
        assert!(out.is_empty(), "fast lane must stay isolated from bulk once in gameplay");

        // Pre-world load (`allow_fast_steal = true`): steals bulk chunks one per batch.
        let steals_before = FAST_BULK_STEALS.load(Ordering::Relaxed);
        lanes.start_batch_with_policy(true, WORK_BATCH_FAST, true, false, true, &mut out);
        assert_eq!(out.len(), 1, "stolen 18 MiB zlib chunk must still split 1 per batch");
        assert_eq!(out[0].request.tag, 1);
        assert!(FAST_BULK_STEALS.load(Ordering::Relaxed) >= steals_before + 1);
        let job1 = out.pop().unwrap();

        // While bulk_a runs, a second worker steals bulk_b concurrently.
        lanes.start_batch_with_policy(true, WORK_BATCH_FAST, true, false, true, &mut out);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].request.tag, 2);
        lanes.finish(&out.pop().unwrap(), Ok(()));
        lanes.finish(&job1, Ok(()));

        // Express still preempts stolen bulk when both are queued with allow_fast_steal=true.
        let lane = lanes.lanes.get_mut(&0).unwrap();
        lane.unsubmitted.push(Command::Read(QueuedRequest::new(bulk_a), None));
        lane.unsubmitted.push(Command::Read(QueuedRequest::new(express), None));
        lanes.submit(0);
        lanes.start_batch_with_policy(true, 1, true, false, true, &mut out);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].request.tag, 3, "express must beat bulk even when stealing enabled");
        lanes.finish(&out.pop().unwrap(), Ok(()));
        lanes.start_batch_with_policy(true, 1, true, false, true, &mut out);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].request.tag, 1);
        lanes.finish(&out.pop().unwrap(), Ok(()));

        // Heavy collision split also catches `< 1 MiB src` huge-dst (`>= 4 MiB`) ZLIB chunks.
        let mut heavy = test_lanes(128 << 20);
        let lane = heavy.lanes.get_mut(&0).unwrap();
        let bcp = mem_req(0x100_0000, 512 << 10, 0x8000_0000, 256 << 10, MEMORY_SOURCE | (7 << 1), 41);
        let big_dst_zlib = mem_req(0x200_0000, 18 << 20, 0x8100_0000, 600 << 10, MEMORY_SOURCE | ZLIB, 51);
        for r in [bcp, big_dst_zlib] {
            lane.unsubmitted.push(Command::Read(QueuedRequest::new(r), None));
        }
        heavy.submit(0);
        let before_splits = SOLO_PRECHECK_SPLITS.load(Ordering::Relaxed);
        let mut h1 = Vec::new();
        heavy.start_batch_with_policy(false, WORK_BATCH_BULK, true, false, false, &mut h1);
        assert_eq!(h1.len(), 1);
        assert_eq!(h1[0].request.tag, 41);
        assert!(SOLO_PRECHECK_SPLITS.load(Ordering::Relaxed) >= before_splits + 1);
        let mut h2 = Vec::new();
        heavy.start_batch_with_policy(false, WORK_BATCH_BULK, true, false, false, &mut h2);
        assert_eq!(h2.len(), 1);
        assert_eq!(h2[0].request.tag, 51);
        for job in h1.into_iter().chain(h2) {
            heavy.finish(&job, Ok(()));
        }
    }

    #[test]
    fn par_large_batch_mode_and_ram_scaled_scratch_caps_lock_invariants() {
        // Kill-switch (`=0`/`off`) falls back cleanly on both batch mode and scratch caps.
        assert!(default_on_flag(None));
        assert!(!default_on_flag(Some("0")));
        assert!(!default_on_flag(Some("off")));

        // `bcpack_batch_mode` routing across UnifiedWorkPool, default bcpack::Pool, and serial.
        assert_eq!(bcpack_batch_mode(true, true, false, 2, 2), BcpackBatchMode::Unified);
        assert_eq!(bcpack_batch_mode(false, true, false, 2, 2), BcpackBatchMode::Unified);
        assert_eq!(bcpack_batch_mode(true, false, true, 2, 2), BcpackBatchMode::BcpackPool);
        assert_eq!(bcpack_batch_mode(false, false, true, 2, 2), BcpackBatchMode::Serial);
        assert_eq!(bcpack_batch_mode(true, false, false, 2, 2), BcpackBatchMode::Serial);
        assert_eq!(bcpack_batch_mode(true, true, true, 1, 1), BcpackBatchMode::Serial);
        assert_eq!(bcpack_batch_mode(true, false, true, 4, 1), BcpackBatchMode::Serial);

        // 16 GiB RAM (pc-6700xt) gets 8 MiB calm reuse when `uninit_scratch` is ON; tight
        // headroom (<4 GiB), pressure, `uninit_scratch=false`, `<14 GiB`, unknown RAM, and
        // `par_large=false` MUST stay strictly at 4 MiB; ample RAM (>=24 GiB) gets 16 MiB.
        assert_eq!(scratch_retain_cap_for_host(Some(16), Some(12), true, true, true, false), 8 << 20);
        assert_eq!(scratch_retain_cap_for_host(Some(15), Some(10), true, true, true, false), 8 << 20);
        assert_eq!(scratch_retain_cap_for_host(Some(15), None, true, true, true, false), 8 << 20);
        assert_eq!(scratch_retain_cap_for_host(Some(14), Some(4), true, true, true, false), 8 << 20);
        assert_eq!(scratch_retain_cap_for_host(Some(23), Some(4), true, true, true, false), 8 << 20);
        assert_eq!(scratch_retain_cap_for_host(Some(15), Some(3), true, true, true, false), 4 << 20);
        assert_eq!(scratch_retain_cap_for_host(Some(16), Some(12), true, true, true, true), 4 << 20);
        assert_eq!(scratch_retain_cap_for_host(Some(16), Some(12), true, true, false, false), 4 << 20);
        assert_eq!(scratch_retain_cap_for_host(Some(13), Some(12), true, true, true, false), 4 << 20);
        assert_eq!(scratch_retain_cap_for_host(None, Some(20), true, true, true, false), 4 << 20);
        assert_eq!(scratch_retain_cap_for_host(Some(32), Some(3), true, true, true, false), 4 << 20);
        assert_eq!(scratch_retain_cap_for_host(Some(32), Some(12), true, true, true, true), 4 << 20);
        assert_eq!(scratch_retain_cap_for_host(Some(32), Some(64), true, false, true, false), 4 << 20);
        assert_eq!(scratch_retain_cap_for_host(Some(31), Some(64), true, true, true, false), 16 << 20);
        assert_eq!(scratch_retain_cap_for_host(Some(24), Some(4), true, true, true, false), 16 << 20);
        assert_eq!(scratch_retain_cap_for_host(Some(16), Some(12), false, true, true, false), 16 << 20);
        assert_eq!(batch_scratch_total_cap(4 << 20), 8 << 20);
        assert_eq!(batch_scratch_total_cap(8 << 20), 12 << 20);
        assert_eq!(batch_scratch_total_cap(16 << 20), 24 << 20);

        // `BatchScratch` retains at most ONE large (>4 MiB) aligned or plain buffer per worker,
        // keeping the larger aligned buffer when a bigger >4 MiB bucket arrives.
        let _cap_guard = LARGE_UNBUF_CAP_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let prev_cap = LARGE_UNBUF_CAP.swap(LARGE_UNBUFFERED_SCRATCH_CAP, Ordering::Relaxed);
        let prev_pool = shared_aligned_pool().config();
        let prev_max_16m = shared_aligned_pool().max_16m_slots.load(Ordering::Acquire);
        shared_aligned_pool().drain();
        shared_aligned_pool().configure(SHARED_POOL_MAX_BYTES_AMPLE, LARGE_UNBUFFERED_SCRATCH_CAP);
        let mut bs = BatchScratch::new();
        let a1 = bs.take_aligned(7 << 20, 4096).unwrap();
        let a2 = bs.take_aligned(9 << 20, 4096).unwrap();
        assert_eq!(a1.cap(), 8 << 20, "7 MiB read buckets to 8 MiB");
        assert_eq!(a2.cap(), 16 << 20, "9 MiB read buckets to 16 MiB");
        let a2_ptr = a2.as_ptr();
        bs.give_aligned(a1, 7 << 20);
        bs.give_aligned(a2, 9 << 20);
        assert_eq!(bs.aligned_bufs.len(), 1, "at most 1 >4 MiB aligned buf retained per worker");
        assert_eq!(bs.aligned_bufs[0].cap(), 16 << 20, "give_aligned ratchets up to larger 16 MiB buf");
        assert!(bs.total_capacity() <= BATCH_SCRATCH_MAX_BYTES_AMPLE);
        let smaller = bs.take_aligned(5 << 20, 4096).unwrap();
        assert_eq!(smaller.as_ptr(), a2_ptr, "smaller large read reuses warm 16 MiB buf");
        bs.give_aligned(smaller, 5 << 20);
        let extra_8m = bs.take_aligned(5 << 20, 4096).unwrap();
        assert_eq!(extra_8m.as_ptr(), a2_ptr);
        let extra_small = bs.take_aligned(6 << 20, 4096).unwrap();
        assert_eq!(extra_small.cap(), 8 << 20);
        bs.give_aligned(extra_8m, 5 << 20);
        bs.give_aligned(extra_small, 6 << 20);
        assert_eq!(bs.aligned_bufs.len(), 1);
        assert_eq!(bs.aligned_bufs[0].as_ptr(), a2_ptr, "smaller 8 MiB buf must not replace 16 MiB");
        let v1 = bs.take_retained(6 << 20);
        let v2 = bs.take_retained(6 << 20);
        bs.give_retained(v1, 6 << 20);
        bs.give_retained(v2, 6 << 20);
        assert_eq!(bs.bufs.len(), 1, "at most 1 >4 MiB retained Vec per worker");
        assert!(bs.total_capacity() <= BATCH_SCRATCH_MAX_BYTES_AMPLE);
        assert!(bs.release_idle() > 0);
        assert!(!bs.holding());

        // Calm 16 GiB cap (8 MiB, without shared 16 MiB slot): retains up to 1 <= 8 MiB
        // AlignedBuf with 12 MiB total cap, drops > 8 MiB immediately, and releases
        // immediately on `release_idle()`.
        LARGE_UNBUF_CAP.store(MID_UNBUFFERED_SCRATCH_CAP, Ordering::Relaxed);
        shared_aligned_pool().configure(SHARED_POOL_MAX_BYTES_MID, MID_UNBUFFERED_SCRATCH_CAP);
        let m1 = bs.take_aligned(7 << 20, 4096).unwrap();
        let m2 = bs.take_aligned(8 << 20, 4096).unwrap();
        let m3 = bs.take_aligned(9 << 20, 4096).unwrap();
        assert_eq!(m1.cap(), 8 << 20, "7 MiB buckets to 8 MiB under 16 GiB calm cap");
        assert_eq!(m2.cap(), 8 << 20);
        assert_eq!(m3.cap(), 9 << 20, "over-cap 9 MiB read stays unbucketed");
        let m1_ptr = m1.as_ptr();
        bs.give_aligned(m3, 9 << 20);
        assert!(!bs.holding(), "8 MiB mid cap must drop 9 MiB aligned buf immediately");
        bs.give_aligned(m1, 7 << 20);
        bs.give_aligned(m2, 8 << 20);
        assert_eq!(bs.aligned_bufs.len(), 1, "16 GiB calm retains at most 1 <=8 MiB aligned buf");
        assert!(bs.total_capacity() <= BATCH_SCRATCH_MAX_BYTES_MID);
        let m_reused = bs.take_aligned(5 << 20, 4096).unwrap();
        assert_eq!(m_reused.as_ptr(), m1_ptr, "16 GiB calm reuses warm 8 MiB buf");
        bs.give_aligned(m_reused, 5 << 20);
        assert!(bs.release_idle() > 0);
        assert!(!bs.holding());

        // Tight cap (4 MiB) drops >4 MiB buffers immediately (pressure/tight-headroom safety).
        LARGE_UNBUF_CAP.store(UNBUFFERED_SCRATCH_CAP, Ordering::Relaxed);
        shared_aligned_pool().configure(SHARED_POOL_MAX_BYTES_TIGHT, UNBUFFERED_SCRATCH_CAP);
        let big = bs.take_aligned(6 << 20, 4096).unwrap();
        assert_eq!(big.cap(), 6 << 20, "over-cap 6 MiB read stays unbucketed under 4 MiB cap");
        bs.give_aligned(big, 6 << 20);
        assert!(!bs.holding(), "4 MiB tight cap must drop 6 MiB aligned buf immediately");

        // Plain `Vec<u8>` buffers must NOT starve a single hot large `AlignedBuf`:
        // `give_aligned` evicts excess plain buffers (keeping `total_capacity() <= total_cap`),
        // and `trim_at` retains `aligned_bufs` before `bufs`.
        LARGE_UNBUF_CAP.store(MID_UNBUFFERED_SCRATCH_CAP, Ordering::Relaxed);
        shared_aligned_pool().configure(SHARED_POOL_MAX_BYTES_MID, MID_UNBUFFERED_SCRATCH_CAP);
        let mut bs_evict = BatchScratch::new();
        for sz in [4 << 20, 4 << 20, 2 << 20] {
            let mut v = Vec::with_capacity(sz);
            v.resize(sz, 0x33);
            bs_evict.give_retained(v, sz);
        }
        assert_eq!(bs_evict.bufs.len(), 3);
        assert_eq!(bs_evict.total_capacity(), 10 << 20);
        let hot = bs_evict.take_aligned(6 << 20, 4096).unwrap();
        let hot_ptr = hot.as_ptr();
        bs_evict.give_aligned(hot, 6 << 20);
        assert_eq!(bs_evict.aligned_bufs.len(), 1, "bucketed 8 MiB AlignedBuf must be retained despite plain bufs");
        assert!(
            bs_evict.total_capacity() <= BATCH_SCRATCH_MAX_BYTES_MID,
            "evicting plain bufs must enforce 12 MiB total cap"
        );
        let hot_reused = bs_evict.take_aligned(6 << 20, 4096).unwrap();
        assert_eq!(hot_reused.as_ptr(), hot_ptr, "re-take must reuse retained 8 MiB AlignedBuf");
        bs_evict.give_aligned(hot_reused, 6 << 20);
        assert!(bs_evict.release_idle() > 0);

        // Small aligned slots must NOT drop a hot large `AlignedBuf`:
        // `give_aligned` evicts plain buffers and then small <=4 MiB aligned slots into
        // `SharedAlignedPool` so the 8 MiB slot stays warm inside `total_cap`.
        let mut bs_nofit = BatchScratch::new();
        let p_keep = Vec::with_capacity(2 << 20);
        bs_nofit.give_retained(p_keep, 0);
        let al1 = bs_nofit.take_aligned(4 << 20, 4096).unwrap();
        let al2 = bs_nofit.take_aligned(4 << 20, 4096).unwrap();
        bs_nofit.give_aligned(al1, 4 << 20);
        bs_nofit.give_aligned(al2, 4 << 20);
        shared_aligned_pool().drain();
        let al_big = bs_nofit.take_aligned(6 << 20, 4096).unwrap();
        let al_big_ptr = al_big.as_ptr();
        bs_nofit.give_aligned(al_big, 6 << 20);
        assert_eq!(bs_nofit.bufs.len(), 0, "plain buf evicted before dropping large aligned slot");
        assert_eq!(bs_nofit.aligned_bufs.len(), 2, "retains 8 MiB large + 4 MiB small aligned slot");
        assert!(bs_nofit.aligned_bufs.iter().any(|b| b.as_ptr() == al_big_ptr));
        assert_eq!(shared_aligned_pool().total_bytes(), 4 << 20, "evicted 4 MiB slot handed to shared pool");
        assert!(bs_nofit.total_capacity() <= BATCH_SCRATCH_MAX_BYTES_MID);
        assert!(bs_nofit.release_idle() > 0);
        shared_aligned_pool().drain();

        // `trim_at` retains `aligned_bufs` BEFORE `bufs` when budget only fits one.
        let mut bs_trim = BatchScratch::new();
        let t_plain = Vec::with_capacity(4 << 20);
        bs_trim.give_retained(t_plain, 0);
        let t_aligned = bs_trim.take_aligned(6 << 20, 4096).unwrap();
        let t_aligned_ptr = t_aligned.as_ptr();
        bs_trim.give_aligned(t_aligned, 6 << 20);
        let t0 = std::time::Instant::now();
        let mut freed = 0usize;
        for w in 0..4u32 {
            bs_trim.tracker.note(2 << 20);
            freed += bs_trim.trim_at(t0 + scratch::WINDOW * (w + 1));
        }
        assert_eq!(freed, 4 << 20, "trim_at must drop 4 MiB plain Vec before 8 MiB AlignedBuf");
        assert_eq!(bs_trim.bufs.len(), 0);
        assert_eq!(bs_trim.aligned_bufs.len(), 1);
        assert_eq!(bs_trim.aligned_bufs[0].as_ptr(), t_aligned_ptr);
        assert!(bs_trim.release_idle() > 0);

        LARGE_UNBUF_CAP.store(prev_cap, Ordering::Relaxed);
        shared_aligned_pool().drain();
        shared_aligned_pool().configure_with_16m_cap(prev_pool.0, prev_pool.1, prev_max_16m);
    }

    static LARGE_UNBUF_CAP_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    #[test]
    fn small_aligned_batch_slab_stays_local_and_avoids_shared_pool_evicts() {
        let mut bs = BatchScratch::new();
        let mut held = Vec::new();
        let mut warm_ptrs = std::collections::HashSet::new();
        for i in 0..WORK_BATCH_BULK {
            let len = if i % 2 == 0 { 4096 } else { 32768 };
            let b = bs.take_aligned(len, 4096).unwrap();
            assert_eq!(b.cap(), SMALL_ALIGNED_BASE_BYTES);
            assert!(b.fits(len, 4096));
            warm_ptrs.insert(b.as_ptr() as usize);
            held.push((b, len));
        }
        assert_eq!(bs.small_aligned_bufs.len(), 0);
        for (b, len) in held.drain(..) {
            bs.give_aligned(b, len);
        }
        assert_eq!(bs.small_aligned_bufs.len(), WORK_BATCH_BULK);
        assert_eq!(bs.aligned_bufs.len(), 0);
        assert_eq!(bs.total_capacity(), WORK_BATCH_BULK * SMALL_ALIGNED_BASE_BYTES);

        // Subsequent 4 KiB..64 KiB batches reuse the exact 16 warm pointers (0 new OS allocs).
        for _ in 0..4 {
            let mut reuse_ptrs = std::collections::HashSet::new();
            for _ in 0..WORK_BATCH_BULK {
                let b = bs.take_aligned(12288, 4096).unwrap();
                reuse_ptrs.insert(b.as_ptr() as usize);
                held.push((b, 12288));
            }
            assert_eq!(reuse_ptrs, warm_ptrs);
            for (b, len) in held.drain(..) {
                bs.give_aligned(b, len);
            }
        }

        // Overflow beyond `WORK_BATCH_BULK` drops locally without touching `aligned_bufs`.
        let extra = bs.take_aligned(68 << 10, 4096).unwrap();
        assert_eq!(extra.cap(), SMALL_ALIGNED_MAX_BYTES);
        bs.give_aligned(extra, 68 << 10);
        assert_eq!(bs.small_aligned_bufs.len(), WORK_BATCH_BULK);
        assert_eq!(bs.aligned_bufs.len(), 0);

        // Idle release drains all 16 x 64 KiB = 1 MiB.
        assert_eq!(bs.release_idle(), WORK_BATCH_BULK * SMALL_ALIGNED_BASE_BYTES);
        assert!(!bs.holding());

        // Unaligned 64 KiB read (`range.len = 68 KiB`) buckets to 128 KiB and stays local.
        let b68 = bs.take_aligned(68 << 10, 4096).unwrap();
        assert_eq!(b68.cap(), SMALL_ALIGNED_MAX_BYTES);
        bs.give_aligned(b68, 68 << 10);
        assert_eq!(bs.small_aligned_bufs.len(), 1);
        assert_eq!(bs.aligned_bufs.len(), 0);
        assert_eq!(bs.release_idle(), SMALL_ALIGNED_MAX_BYTES);
        assert!(!bs.holding());
    }

    #[test]
    fn batch_scratch_large_pow2_bucket_and_over_cap_stats() {
        let _cap_guard = LARGE_UNBUF_CAP_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let prev_cap = LARGE_UNBUF_CAP.swap(LARGE_UNBUFFERED_SCRATCH_CAP, Ordering::Relaxed);
        let prev_pool = shared_aligned_pool().config();
        shared_aligned_pool().drain();
        shared_aligned_pool().configure(SHARED_POOL_MAX_BYTES_AMPLE, LARGE_UNBUFFERED_SCRATCH_CAP);
        let mut bs = BatchScratch::new();

        // 32 GiB calm (retain_cap = 16 MiB, total_cap = 24 MiB).
        let h0 = LARGE_SCRATCH_HITS.load(Ordering::Relaxed);
        let a0 = LARGE_SCRATCH_ALLOCS.load(Ordering::Relaxed);
        let o0 = LARGE_SCRATCH_OVER_CAP_ALLOCS.load(Ordering::Relaxed);

        let b_4_1 = bs.take_aligned((4 << 20) + (100 << 10), 4096).unwrap();
        assert_eq!(
            b_4_1.cap(),
            SHARED_POOL_STORE_4M_CLASS,
            "4.1 MiB fits 4 MiB + 128 KiB store-header bucket without doubling to 8 MiB"
        );
        bs.give_aligned(b_4_1, (4 << 20) + (100 << 10));
        assert!(bs.total_capacity() <= BATCH_SCRATCH_MAX_BYTES_AMPLE);
        assert_eq!(LARGE_SCRATCH_ALLOCS.load(Ordering::Relaxed) - a0, 1);
        assert_eq!(LARGE_SCRATCH_HITS.load(Ordering::Relaxed) - h0, 0);
        assert_eq!(LARGE_SCRATCH_OVER_CAP_ALLOCS.load(Ordering::Relaxed) - o0, 0);

        let b_4_2 = bs.take_aligned((4 << 20) + (200 << 10), 4096).unwrap();
        assert_eq!(b_4_2.cap(), 8 << 20, "4.2 MiB buckets to 8 MiB");
        let ptr_8m = b_4_2.as_ptr();
        bs.give_aligned(b_4_2, (4 << 20) + (200 << 10));
        assert!(bs.total_capacity() <= BATCH_SCRATCH_MAX_BYTES_AMPLE);
        assert_eq!(LARGE_SCRATCH_ALLOCS.load(Ordering::Relaxed) - a0, 2);
        assert_eq!(LARGE_SCRATCH_HITS.load(Ordering::Relaxed) - h0, 0);
        assert_eq!(LARGE_SCRATCH_OVER_CAP_ALLOCS.load(Ordering::Relaxed) - o0, 0);

        let b_6_5 = bs.take_aligned((6 << 20) + (512 << 10), 4096).unwrap();
        assert_eq!(b_6_5.as_ptr(), ptr_8m, "6.5 MiB hits warm 8 MiB bucket");
        assert_eq!(LARGE_SCRATCH_HITS.load(Ordering::Relaxed) - h0, 1);
        assert_eq!(LARGE_SCRATCH_ALLOCS.load(Ordering::Relaxed) - a0, 2);

        let b_9_3 = bs.take_aligned((9 << 20) + (300 << 10), 4096).unwrap();
        assert_eq!(b_9_3.cap(), 16 << 20, "9.3 MiB buckets to 16 MiB");
        let ptr_16m = b_9_3.as_ptr();
        assert_eq!(LARGE_SCRATCH_ALLOCS.load(Ordering::Relaxed) - a0, 3);
        assert_eq!(LARGE_SCRATCH_OVER_CAP_ALLOCS.load(Ordering::Relaxed) - o0, 0);

        bs.give_aligned(b_6_5, (6 << 20) + (512 << 10));
        bs.give_aligned(b_9_3, (9 << 20) + (300 << 10));
        assert_eq!(bs.aligned_bufs.len(), 2, "4.125 MiB store slot stays warm beside 16 MiB");
        assert!(bs.aligned_bufs.iter().any(|b| b.cap() == SHARED_POOL_STORE_4M_CLASS));
        assert!(bs.aligned_bufs.iter().any(|b| b.cap() == 16 << 20), "give_aligned replaces 8 MiB with 16 MiB");
        assert!(bs.aligned_bufs.iter().all(|b| b.cap() != (8 << 20)));
        assert!(bs.total_capacity() <= BATCH_SCRATCH_MAX_BYTES_AMPLE);

        let b_12 = bs.take_aligned(12 << 20, 4096).unwrap();
        assert_eq!(b_12.as_ptr(), ptr_16m, "12 MiB hits warm 16 MiB bucket");
        assert_eq!(LARGE_SCRATCH_HITS.load(Ordering::Relaxed) - h0, 2);
        assert_eq!(LARGE_SCRATCH_ALLOCS.load(Ordering::Relaxed) - a0, 3);
        bs.give_aligned(b_12, 12 << 20);
        assert!(bs.total_capacity() <= BATCH_SCRATCH_MAX_BYTES_AMPLE);

        // Over-cap request (17.56 MiB > 16 MiB) counts in OVER_CAP, stays unbucketed,
        // and is dropped immediately without evicting the warm 16 MiB slot.
        let over_len: usize = (17 << 20) + (573 << 10);
        let expected_over = over_len.next_multiple_of(4096);
        let b_over = bs.take_aligned(over_len, 4096).unwrap();
        assert_eq!(b_over.cap(), expected_over);
        assert_eq!(LARGE_SCRATCH_ALLOCS.load(Ordering::Relaxed) - a0, 3);
        assert_eq!(LARGE_SCRATCH_OVER_CAP_ALLOCS.load(Ordering::Relaxed) - o0, 1);
        bs.give_aligned(b_over, over_len);
        assert_eq!(bs.aligned_bufs.len(), 2);
        assert!(bs.aligned_bufs.iter().any(|b| b.as_ptr() == ptr_16m));
        assert!(bs.aligned_bufs.iter().any(|b| b.cap() == SHARED_POOL_STORE_4M_CLASS));
        assert!(bs.total_capacity() <= BATCH_SCRATCH_MAX_BYTES_AMPLE);
        assert!(bs.release_idle() > 0);

        // Replacing 8 MiB -> 16 MiB accounts for freed 8 MiB:
        // (1) No plain eviction when 8 + 4 + 4 -> 16 + 4 + 4 = 24 MiB fits exactly.
        let mut bs_exact = BatchScratch::new();
        for sz in [4 << 20, 4 << 20] {
            bs_exact.give_retained(Vec::with_capacity(sz), 0);
        }
        let ex_8m = bs_exact.take_aligned(5 << 20, 4096).unwrap();
        let ex_16m = bs_exact.take_aligned(9 << 20, 4096).unwrap();
        bs_exact.give_aligned(ex_8m, 5 << 20);
        bs_exact.give_aligned(ex_16m, 9 << 20);
        assert_eq!(bs_exact.bufs.len(), 2, "must not evict plain bufs when replacement fits total_cap");
        assert_eq!(bs_exact.aligned_bufs.len(), 1);
        assert_eq!(bs_exact.aligned_bufs[0].cap(), 16 << 20);
        assert_eq!(bs_exact.total_capacity(), BATCH_SCRATCH_MAX_BYTES_AMPLE);
        assert!(bs_exact.release_idle() > 0);

        // (2) Evicts only minimal plain bufs when small aligned + replacement exceed total_cap.
        let mut bs_rep_evict = BatchScratch::new();
        for sz in [4 << 20, 4 << 20, 2 << 20] {
            bs_rep_evict.give_retained(Vec::with_capacity(sz), 0);
        }
        let re_2m = bs_rep_evict.take_aligned(2 << 20, 4096).unwrap();
        let re_8m = bs_rep_evict.take_aligned(5 << 20, 4096).unwrap();
        let re_16m = bs_rep_evict.take_aligned(9 << 20, 4096).unwrap();
        bs_rep_evict.give_aligned(re_2m, 2 << 20);
        bs_rep_evict.give_aligned(re_8m, 5 << 20);
        bs_rep_evict.give_aligned(re_16m, 9 << 20);
        assert_eq!(bs_rep_evict.aligned_bufs.len(), 2);
        assert!(bs_rep_evict.aligned_bufs.iter().any(|b| b.cap() == 16 << 20));
        assert_eq!(bs_rep_evict.bufs.len(), 1, "only minimal plain bufs evicted to stay <= 24 MiB");
        assert!(bs_rep_evict.total_capacity() <= BATCH_SCRATCH_MAX_BYTES_AMPLE);
        assert!(bs_rep_evict.release_idle() > 0);

        // (3) Replacement evicts plain buf + excess 4 MiB aligned slot to shared pool so
        // the incoming 16 MiB slot is preserved while the displaced 8 MiB moves to the pool.
        shared_aligned_pool().drain();
        let mut bs_rep_nofit = BatchScratch::new();
        bs_rep_nofit.give_retained(Vec::with_capacity(2 << 20), 0);
        let nf_4a = bs_rep_nofit.take_aligned(4 << 20, 4096).unwrap();
        let nf_4b = bs_rep_nofit.take_aligned(4 << 20, 4096).unwrap();
        let nf_2 = bs_rep_nofit.take_aligned(2 << 20, 4096).unwrap();
        let nf_8 = bs_rep_nofit.take_aligned(5 << 20, 4096).unwrap();
        let nf_16 = bs_rep_nofit.take_aligned(9 << 20, 4096).unwrap();
        let nf_16_ptr = nf_16.as_ptr();
        bs_rep_nofit.give_aligned(nf_4a, 4 << 20);
        bs_rep_nofit.give_aligned(nf_4b, 4 << 20);
        bs_rep_nofit.give_aligned(nf_2, 2 << 20);
        bs_rep_nofit.give_aligned(nf_8, 5 << 20);
        shared_aligned_pool().drain();
        bs_rep_nofit.give_aligned(nf_16, 9 << 20);
        assert_eq!(bs_rep_nofit.bufs.len(), 0, "plain buf evicted before dropping 16 MiB slot");
        assert!(bs_rep_nofit.aligned_bufs.iter().any(|b| b.as_ptr() == nf_16_ptr));
        assert!(bs_rep_nofit.aligned_bufs.iter().all(|b| b.cap() != (8 << 20)));
        assert_eq!(
            shared_aligned_pool().total_bytes(),
            12 << 20,
            "evicted 4 MiB + displaced 8 MiB handed to shared pool"
        );
        assert!(bs_rep_nofit.total_capacity() <= BATCH_SCRATCH_MAX_BYTES_AMPLE);
        assert!(bs_rep_nofit.release_idle() > 0);

        // 16 GiB calm (retain_cap = 8 MiB, total_cap = 12 MiB).
        LARGE_UNBUF_CAP.store(MID_UNBUFFERED_SCRATCH_CAP, Ordering::Relaxed);
        shared_aligned_pool().drain();
        shared_aligned_pool().configure(SHARED_POOL_MAX_BYTES_MID, MID_UNBUFFERED_SCRATCH_CAP);
        let a_mid = LARGE_SCRATCH_ALLOCS.load(Ordering::Relaxed);
        let o_mid = LARGE_SCRATCH_OVER_CAP_ALLOCS.load(Ordering::Relaxed);
        let mid_ok = bs.take_aligned((4 << 20) + (100 << 10), 4096).unwrap();
        assert_eq!(mid_ok.cap(), SHARED_POOL_STORE_4M_CLASS);
        bs.give_aligned(mid_ok, (4 << 20) + (100 << 10));
        assert!(bs.total_capacity() <= BATCH_SCRATCH_MAX_BYTES_MID);
        let mid_over = bs.take_aligned(9 << 20, 4096).unwrap();
        assert_eq!(mid_over.cap(), 9 << 20);
        bs.give_aligned(mid_over, 9 << 20);
        assert_eq!(LARGE_SCRATCH_ALLOCS.load(Ordering::Relaxed) - a_mid, 1);
        assert_eq!(LARGE_SCRATCH_OVER_CAP_ALLOCS.load(Ordering::Relaxed) - o_mid, 1);
        assert!(bs.total_capacity() <= BATCH_SCRATCH_MAX_BYTES_MID);
        assert!(bs.release_idle() > 0);

        // Pressure / tight host (retain_cap = 4 MiB, total_cap = 8 MiB): >4 MiB never pooled,
        // <=4 MiB uses coarse power-of-two bucketing ([256 KiB .. 4 MiB]).
        LARGE_UNBUF_CAP.store(UNBUFFERED_SCRATCH_CAP, Ordering::Relaxed);
        shared_aligned_pool().drain();
        shared_aligned_pool().configure(SHARED_POOL_MAX_BYTES_TIGHT, UNBUFFERED_SCRATCH_CAP);
        let a_tight = LARGE_SCRATCH_ALLOCS.load(Ordering::Relaxed);
        let o_tight = LARGE_SCRATCH_OVER_CAP_ALLOCS.load(Ordering::Relaxed);
        let tight_small = bs.take_aligned((3 << 20) + (900 << 10), 4096).unwrap();
        assert_eq!(tight_small.cap(), 4 << 20, "<=4 MiB uses coarse pow2 bucketing");
        bs.give_aligned(tight_small, (3 << 20) + (900 << 10));
        let tight_over = bs.take_aligned((4 << 20) + (100 << 10), 4096).unwrap();
        assert_eq!(tight_over.cap(), (4 << 20) + (100 << 10));
        bs.give_aligned(tight_over, (4 << 20) + (100 << 10));
        assert_eq!(LARGE_SCRATCH_ALLOCS.load(Ordering::Relaxed) - a_tight, 0);
        assert_eq!(LARGE_SCRATCH_OVER_CAP_ALLOCS.load(Ordering::Relaxed) - o_tight, 1);
        assert!(bs.total_capacity() <= BATCH_SCRATCH_MAX_BYTES_TIGHT);
        assert!(bs.release_idle() > 0);

        LARGE_UNBUF_CAP.store(prev_cap, Ordering::Relaxed);
        shared_aligned_pool().drain();
        shared_aligned_pool().configure(prev_pool.0, prev_pool.1);
    }

    #[test]
    fn aligned_buf_uninit_partial_write_and_bounds() {
        let before_allocs = UNINIT_ALIGNED_ALLOCS.load(Ordering::Relaxed);
        let before_bytes = UNINIT_ALIGNED_BYTES.load(Ordering::Relaxed);
        let mut buf = AlignedBuf::new_with_mode(5000, 4096, true).unwrap();
        assert_eq!(buf.cap(), 8192);
        assert_eq!(buf.init_len(), 0);
        assert!(UNINIT_ALIGNED_ALLOCS.load(Ordering::Relaxed) >= before_allocs + 1);
        assert!(UNINIT_ALIGNED_BYTES.load(Ordering::Relaxed) >= before_bytes + 8192);

        // Reading past `init_len` (0) panics instead of forming `&[u8]` over uninit bytes.
        let past_init = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| buf.as_slice(1)));
        assert!(past_init.is_err());

        // Simulate raw OS partial write into `[0..128]` and verify slice bounds.
        let payload = [0xA5u8; 128];
        // SAFETY: `buf` exclusively owns `cap == 8192 >= 128` writable bytes.
        unsafe {
            std::ptr::copy_nonoverlapping(payload.as_ptr(), buf.as_mut_ptr(), payload.len());
            buf.assume_init(payload.len());
        }
        assert_eq!(buf.init_len(), 128);
        assert_eq!(buf.as_slice(128), &payload);
        let past_partial = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| buf.as_slice(129)));
        assert!(past_partial.is_err());

        // Zeroed fallback mode initializes the entire allocation immediately.
        let zeroed = AlignedBuf::new_with_mode(5000, 4096, false).unwrap();
        assert_eq!(zeroed.cap(), 8192);
        assert_eq!(zeroed.init_len(), 8192);
        assert!(zeroed.as_slice(8192).iter().all(|&b| b == 0));
    }

    #[test]
    fn zlib_rs_fallback_counter_increments_on_libdeflate_failure() {
        let mut out = [0u8; 32];
        let bad_zlib = b"\x78\x9c\xff\xff\xff\xff\xff\xff";

        // `libdeflate = false` must NOT count as a libdeflate -> zlib-rs fallback.
        let b0 = ZLIB_RS_FALLBACKS.load(Ordering::Relaxed);
        let _ = inflate_into_mode(bad_zlib, &mut out, false);
        assert_eq!(ZLIB_RS_FALLBACKS.load(Ordering::Relaxed), b0);

        // `libdeflate = true` rejecting corrupt/unsupported bytes MUST increment fallback counter.
        let _ = inflate_into_mode(bad_zlib, &mut out, true);
        assert!(
            ZLIB_RS_FALLBACKS.load(Ordering::Relaxed) >= b0 + 1,
            "expected ZLIB_RS_FALLBACKS increment when libdeflate falls back to zlib-rs"
        );
    }

    #[test]
    fn start_batch_splits_large_zlib_and_batches_unified_bcpack_without_ordering_loss() {
        // Two 12.75 MiB (`0xcc0000`) ZLIB chunks (6 MiB compressed each):
        // - `par_large=true` splits into 1 per batch so peer bulk workers run concurrently.
        // - `par_large=false` (kill-switch) restores legacy batching (both in one batch).
        assert_eq!(
            start_batch_limits(false, false),
            (WORK_BATCH_MAX_SRC_BYTES, WORK_BATCH_MAX_BCPACK_DST_BYTES, u64::MAX)
        );
        assert_eq!(
            start_batch_limits(true, false),
            (WORK_BATCH_MAX_SRC_BYTES, WORK_BATCH_MAX_BCPACK_DST_BYTES, WORK_BATCH_MAX_ZLIB_DST_BYTES)
        );
        assert_eq!(
            start_batch_limits(true, true),
            (WORK_BATCH_MAX_SRC_BYTES, WORK_BATCH_MAX_BCPACK_DST_UNIFIED, WORK_BATCH_MAX_ZLIB_DST_BYTES)
        );

        let mut lanes = test_lanes(128 << 20);
        let status_arr: Array = Instance::create(
            Object::new("dstorage status array", &STATUS_VTABLE),
            StatusArray::test_pending(1),
        )
        .cast();
        let lane = lanes.lanes.get_mut(&0).unwrap();
        for i in 0..2usize {
            let r = mem_req(
                0x100_0000 + i * 0x100_0000,
                0xcc_0000,
                0x8000_0000 + i * 0x80_0000,
                6 << 20,
                MEMORY_SOURCE | ZLIB,
                i as u64,
            );
            lane.unsubmitted.push(Command::Read(QueuedRequest::new(r), None));
        }
        add_ref_instance(status_arr);
        lane.unsubmitted.push(Command::Status(Status {
            array: status_arr,
            index: 0,
            submitted: Stamp::now(),
            notice_gen: 0,
        }));
        lanes.submit(0);

        let mut b1 = Vec::new();
        lanes.start_batch_with_limits(false, WORK_BATCH_BULK, true, false, &mut b1);
        assert_eq!(b1.len(), 1, "first 0xcc0000 ZLIB read must not hoard the second");
        let mut b2 = Vec::new();
        lanes.start_batch_with_limits(false, WORK_BATCH_BULK, true, false, &mut b2);
        assert_eq!(b2.len(), 1, "second 0xcc0000 ZLIB read stays available to peer worker");

        // Completing second before first must NOT publish status until both finish.
        lanes.finish(&b2[0], Ok(()));
        assert_eq!(unsafe { (*status_arr).state.entries[0].load(Ordering::Acquire) }, E_PENDING);
        lanes.finish(&b1[0], Ok(()));
        assert_eq!(unsafe { (*status_arr).state.entries[0].load(Ordering::Acquire) }, S_OK);
        release(status_arr);

        // Legacy kill-switch batches both 6 MiB-src ZLIB chunks together (<= 16 MiB src).
        let mut legacy = test_lanes(128 << 20);
        let lane = legacy.lanes.get_mut(&0).unwrap();
        for i in 0..2usize {
            let r = mem_req(
                0x100_0000 + i * 0x100_0000,
                0xcc_0000,
                0x8000_0000 + i * 0x80_0000,
                6 << 20,
                MEMORY_SOURCE | ZLIB,
                i as u64,
            );
            lane.unsubmitted.push(Command::Read(QueuedRequest::new(r), None));
        }
        legacy.submit(0);
        let mut bl = Vec::new();
        legacy.start_batch_with_limits(false, WORK_BATCH_BULK, false, false, &mut bl);
        assert_eq!(bl.len(), 2);
        for job in bl {
            legacy.finish(&job, Ok(()));
        }

        // Under UnifiedWorkPool, two 1 MiB BC7 reads batch together for parallel fan-out.
        let mut uni = test_lanes(128 << 20);
        let lane = uni.lanes.get_mut(&0).unwrap();
        for i in 0..4usize {
            let r = mem_req(
                0x100_0000 + i * 0x20_0000,
                1 << 20,
                0x8000_0000 + i * 0x10_0000,
                400 << 10,
                MEMORY_SOURCE | (7 << 1),
                i as u64,
            );
            lane.unsubmitted.push(Command::Read(QueuedRequest::new(r), None));
        }
        uni.submit(0);
        let mut bu = Vec::new();
        uni.start_batch_with_limits(false, WORK_BATCH_BULK, true, true, &mut bu);
        assert_eq!(bu.len(), 4, "4x1 MiB BC7 batch together under UnifiedWorkPool 4 MiB cap");
        for job in bu {
            uni.finish(&job, Ok(()));
        }
    }

    #[test]
    fn start_batch_coalesces_small_with_one_large_zlib_and_splits_heavy_collisions() {
        let reqs = [
            // Non-Express (> EXPRESS_MAX_BYTES = 256 KiB) so FIFO order applies.
            mem_req(0x100_0000, 512 << 10, 0x8000_0000, 256 << 10, MEMORY_SOURCE, 10),
            mem_req(0x200_0000, 0xcc_0000, 0x8100_0000, 6 << 20, MEMORY_SOURCE | ZLIB, 20),
            mem_req(0x400_0000, 0xcc_0000, 0x8800_0000, 6 << 20, MEMORY_SOURCE | ZLIB, 30),
        ];
        let mut lanes = test_lanes(128 << 20);
        let lane = lanes.lanes.get_mut(&0).unwrap();
        for r in reqs {
            lane.unsubmitted.push(Command::Read(QueuedRequest::new(r), None));
        }
        lanes.submit(0);

        let mut b1 = Vec::new();
        lanes.start_batch_with_limits(false, WORK_BATCH_BULK, true, false, &mut b1);
        assert_eq!(b1.len(), 2, "[512 KiB small, 12.75 MiB large_1] must coalesce into one IoRing batch");
        assert_eq!(b1[0].request.tag, 10);
        assert_eq!(b1[1].request.tag, 20);

        let mut b2 = Vec::new();
        lanes.start_batch_with_limits(false, WORK_BATCH_BULK, true, false, &mut b2);
        assert_eq!(b2.len(), 1, "second 12.75 MiB ZLIB must split into batch 2 for peer worker");
        assert_eq!(b2[0].request.tag, 30);

        for job in b1.into_iter().chain(b2) {
            lanes.finish(&job, Ok(()));
        }

        // Heavy collision: when batch 1 already holds a BCPack job, pre-split BEFORE
        // popping a large solo ZLIB job and increment `SOLO_PRECHECK_SPLITS`.
        let mut heavy = test_lanes(128 << 20);
        let lane = heavy.lanes.get_mut(&0).unwrap();
        let heavy_reqs = [
            mem_req(0x100_0000, 512 << 10, 0x8000_0000, 256 << 10, MEMORY_SOURCE | (7 << 1), 40),
            mem_req(0x200_0000, 0xcc_0000, 0x8100_0000, 6 << 20, MEMORY_SOURCE | ZLIB, 50),
        ];
        for r in heavy_reqs {
            lane.unsubmitted.push(Command::Read(QueuedRequest::new(r), None));
        }
        heavy.submit(0);

        let before_splits = SOLO_PRECHECK_SPLITS.load(Ordering::Relaxed);
        let mut h1 = Vec::new();
        heavy.start_batch_with_limits(false, WORK_BATCH_BULK, true, false, &mut h1);
        assert_eq!(h1.len(), 1, "large ZLIB must not collide with an already-queued BCPack job");
        assert_eq!(h1[0].request.tag, 40);
        assert!(SOLO_PRECHECK_SPLITS.load(Ordering::Relaxed) >= before_splits + 1);

        let mut h2 = Vec::new();
        heavy.start_batch_with_limits(false, WORK_BATCH_BULK, true, false, &mut h2);
        assert_eq!(h2.len(), 1);
        assert_eq!(h2[0].request.tag, 50);
        for job in h1.into_iter().chain(h2) {
            heavy.finish(&job, Ok(()));
        }

        // Legacy kill-switch (`par_large = false`) keeps all 3 in one batch.
        let mut legacy = test_lanes(128 << 20);
        let lane = legacy.lanes.get_mut(&0).unwrap();
        for r in reqs {
            lane.unsubmitted.push(Command::Read(QueuedRequest::new(r), None));
        }
        legacy.submit(0);
        let mut bl = Vec::new();
        legacy.start_batch_with_limits(false, WORK_BATCH_BULK, false, false, &mut bl);
        assert_eq!(bl.len(), 3);
        for job in bl {
            legacy.finish(&job, Ok(()));
        }
    }

    #[test]
    fn zlib_cache_io_skip_helper_skips_cached_file_and_counts() {
        let path = std::env::temp_dir().join(format!(
            "larp-dstorage-zlib-skip-{}.bin",
            std::process::id()
        ));
        std::fs::write(&path, vec![0u8; 4096]).unwrap();
        let file = std::fs::File::open(&path).unwrap();
        let fid = store::FileId::of(path.to_str().unwrap(), &file).expect("FileId");
        drop(file);
        let _ = std::fs::remove_file(&path);

        let cache = ZlibRamCache::new_for_host(256 << 20, Some(32), true);
        let req = mem_req(0x100_0000, 6 << 20, 0x8000_0000, 2 << 20, ZLIB, 77);
        let key = ZlibKey::File(store::Key::of(&fid, &req));
        let before = ZLIB_CACHE_IO_SKIPPED.load(Ordering::Relaxed);

        // Cache miss -> must not skip NVMe read or bump counter.
        assert!(!should_skip_zlib_cache_io(&cache, &req, Some(&fid)));
        assert_eq!(ZLIB_CACHE_IO_SKIPPED.load(Ordering::Relaxed), before);

        // Populate cache with 6 MiB entry and verify solo/batch helper skips I/O & counts.
        cache.insert_at(key, Arc::from(vec![0x5Au8; 6 << 20]), false);
        assert!(should_skip_zlib_cache_io(&cache, &req, Some(&fid)));
        assert!(ZLIB_CACHE_IO_SKIPPED.load(Ordering::Relaxed) >= before + 1);

        // `MEMORY_SOURCE`, `BCPACK`, or missing `FileId` must never trigger file-key skip.
        let mem = mem_req(0x100_0000, 6 << 20, 0x8000_0000, 2 << 20, MEMORY_SOURCE | ZLIB, 78);
        let bcp = mem_req(0x100_0000, 6 << 20, 0x8000_0000, 2 << 20, ZLIB | (7 << 1), 79);
        let after = ZLIB_CACHE_IO_SKIPPED.load(Ordering::Relaxed);
        assert!(!should_skip_zlib_cache_io(&cache, &mem, Some(&fid)));
        assert!(!should_skip_zlib_cache_io(&cache, &bcp, Some(&fid)));
        assert!(!should_skip_zlib_cache_io(&cache, &req, None));
        assert_eq!(ZLIB_CACHE_IO_SKIPPED.load(Ordering::Relaxed), after);
    }

    #[test]
    fn run_parallel_bcpack_batch_with_pool_is_concurrent_and_panic_safe() {
        let pool = bcpack::Pool::new(2, "larp bcpack test", || {});
        let before_batches = PAR_BCPACK_POOL_BATCHES.load(Ordering::Relaxed);
        let before_jobs = PAR_BCPACK_POOL_JOBS.load(Ordering::Relaxed);
        let out = run_parallel_bcpack_batch_with_pool(&pool, vec![1usize, 2, 3, 4], |v| {
            assert!(IN_BCPACK_POOL_JOB.with(|c| c.get()), "recursion guard must be set");
            if v == 2 {
                panic!("simulated bcpack pool panic");
            }
            std::thread::sleep(std::time::Duration::from_millis(2));
            v * 10
        });
        assert_eq!(out, vec![Some(10), None, Some(30), Some(40)]);
        assert!(PAR_BCPACK_POOL_BATCHES.load(Ordering::Relaxed) > before_batches);
        assert!(PAR_BCPACK_POOL_JOBS.load(Ordering::Relaxed) >= before_jobs + 3);
        assert!(!IN_BCPACK_POOL_JOB.with(|c| c.get()), "recursion guard must reset after batch");
    }

    #[test]
    fn first_poll_and_barrier_override_kill_switch_and_env_guards() {
        for off in ["0", "off", "FALSE", "no"] {
            assert!(!storage_opt_in(Some(off)));
        }
        assert!(!storage_opt_in(None));
        assert!(storage_opt_in(Some("1")));
        assert!(storage_opt_in(Some("ON")));

        assert!(shield_from_env(|_| None));
        assert!(!shield_from_env(|k| (k == "LARP_DSTORAGE_PRIORITY").then(|| "normal".into())));
        assert!(!shield_from_env(|k| (k == "LARP_AUDIO_PRIORITY").then(|| "off".into())));

        let state = StatusArray::new(2, true);
        let _ = state.begin(0);
        assert_eq!(state.first_poll[0].load(Ordering::Relaxed) & 1, 1);
        assert_eq!(state.result(0, || 10), E_PENDING);
        assert_eq!(state.first_poll[0].load(Ordering::Relaxed), 20);
        // Second poll does not overwrite the original first-poll timestamp.
        assert_eq!(state.result(0, || 99), E_PENDING);
        assert_eq!(state.first_poll[0].load(Ordering::Relaxed), 20);
        let off = StatusArray::new(2, false);
        assert!(off.first_poll.is_empty());
    }

    #[test]
    fn polled_realtime_lanes_override_up_to_limit_then_reset_and_preserve_arrival_floor() {
        let mut lanes = test_lanes(64 << 20);
        lanes.oldest = true;
        lanes.barrier_prio = true;
        lanes.lanes.insert(0, Lane::new(2, 16));
        lanes.lanes.insert(1, Lane::new(2, 16));
        lanes.lanes.get_mut(&0).unwrap().clock = 500;
        let arr: Array = Instance::create(
            Object::new("dstorage status array", &STATUS_VTABLE),
            StatusArray::new(1, true),
        )
        .cast();
        let _ = unsafe { &*arr }.state.begin(0);
        assert_eq!(unsafe { &*arr }.state.result(0, || 42), E_PENDING);

        // Enqueue 4 ordinary class-3 reads (> EXPRESS_MAX_BYTES) on lane 0, and 4 polled class-3 reads on lane 1.
        for i in 0..4usize {
            let r0 = mem_req(0x100_0000 + i * 0x10_0000, 512 << 10, 0x800_0000, 512 << 10, MEMORY_SOURCE, 10 + i as u64);
            lanes.lanes.get_mut(&0).unwrap().unsubmitted.push(Command::Read(QueuedRequest::new(r0), None));
        }
        lanes.submit(0);
        for i in 0..4usize {
            let r1 = mem_req(0x200_0000 + i * 0x10_0000, 512 << 10, 0x900_0000, 512 << 10, MEMORY_SOURCE, 20 + i as u64);
            lanes.lanes.get_mut(&1).unwrap().unsubmitted.push(Command::Read(QueuedRequest::new(r1), None));
        }
        add_ref_instance(arr);
        lanes.lanes.get_mut(&1).unwrap().unsubmitted.push(Command::Status(Status {
            array: arr,
            index: 0,
            submitted: Stamp::now(),
            notice_gen: 0,
        }));
        lanes.submit(1);
        lanes.lanes.get_mut(&1).unwrap().clock = 900;

        // First 3 starts override to polled lane 1 and keep lane_now[3] at ordinary floor (500).
        let mut tags = Vec::new();
        for _ in 0..3 {
            let job = lanes.start(false).expect("override start");
            tags.push(job.request.tag);
            assert_eq!(lanes.lane_now[3], 500);
            lanes.finish(&job, Ok(()));
        }
        assert_eq!(tags, vec![20, 21, 22]);
        assert_eq!(lanes.barrier_overrides, MAX_BARRIER_OVERRIDES);

        // 4th start yields to ordinary lane 0 and resets override streak.
        let ordinary = lanes.start(false).expect("ordinary start");
        assert_eq!(ordinary.lane, 0);
        assert_eq!(lanes.barrier_overrides, 0);
        lanes.finish(&ordinary, Ok(()));

        // 5th start may override again.
        let resumed = lanes.start(false).expect("resumed override");
        assert_eq!(resumed.lane, 1);
        assert_eq!(resumed.request.tag, 23);
        lanes.finish(&resumed, Ok(()));
        release(arr);
    }

    #[test]
    fn class3_fifo_under_fair_mode_and_kill_switch_restores_lane_clock() {
        let push_plain = |lanes: &mut Lanes, id: u64, dst: usize, src: usize, len: u32, tag: u64| {
            let r = mem_req(dst, len, src, len, MEMORY_SOURCE, tag);
            lanes
                .lanes
                .get_mut(&id)
                .unwrap()
                .unsubmitted
                .push(Command::Read(QueuedRequest::new(r), None));
        };

        // 1. Ordinary path (`start(false)`): with `oldest = false` (`fair`) and `barrier_prio = true`,
        //    class-3 lane 1 keeps winning by `seq` even after accruing `lane.clock`.
        let mut fifo = test_lanes(64 << 20);
        fifo.barrier_prio = true;
        fifo.lanes.insert(1, Lane::new(2, 16));
        fifo.lanes.insert(2, Lane::new(2, 16));
        push_plain(&mut fifo, 1, 0x100_0000, 0x800_0000, 512 << 10, 1);
        push_plain(&mut fifo, 1, 0x110_0000, 0x810_0000, 512 << 10, 2);
        fifo.submit(1);
        let before_picks = CLASS3_FIFO_PICKS.load(Ordering::Relaxed);
        let first = fifo.start(false).expect("first class-3 read");
        assert_eq!((first.lane, first.request.tag), (1, 1));
        fifo.finish(&first, Ok(()));
        push_plain(&mut fifo, 2, 0x200_0000, 0x900_0000, 512 << 10, 3);
        fifo.submit(2);
        let second = fifo.start(false).expect("second class-3 read stays FIFO on lane 1");
        assert_eq!((second.lane, second.request.tag), (1, 2));
        fifo.finish(&second, Ok(()));
        assert!(CLASS3_FIFO_PICKS.load(Ordering::Relaxed) >= before_picks + 2);

        // 2. `pick_fast_non_bulk` path (`start(true)`): 300 KiB plain reads are neither Express
        //    (`> 256 KiB`) nor bulk (`< 512 KiB`), so `within` controls cross-lane tie-breaking.
        let mut fast = test_lanes(64 << 20);
        fast.barrier_prio = true;
        fast.lanes.insert(1, Lane::new(2, 16));
        fast.lanes.insert(2, Lane::new(2, 16));
        push_plain(&mut fast, 1, 0x100_0000, 0x800_0000, 300 << 10, 10);
        push_plain(&mut fast, 1, 0x110_0000, 0x810_0000, 300 << 10, 11);
        fast.submit(1);
        let fast_before = CLASS3_FIFO_PICKS.load(Ordering::Relaxed);
        let f1 = fast.start(true).expect("first fast non-bulk class-3 read");
        assert_eq!((f1.lane, f1.request.tag), (1, 10));
        fast.finish(&f1, Ok(()));
        push_plain(&mut fast, 2, 0x200_0000, 0x900_0000, 300 << 10, 12);
        fast.submit(2);
        let f2 = fast.start(true).expect("second fast non-bulk class-3 read stays FIFO");
        assert_eq!((f2.lane, f2.request.tag), (1, 11));
        fast.finish(&f2, Ok(()));
        assert!(CLASS3_FIFO_PICKS.load(Ordering::Relaxed) >= fast_before + 2);

        // 3. Non-class-3 (`priority = 1`, class 2) keeps byte-fair `lane.clock` order under `fair`.
        let mut high = test_lanes(64 << 20);
        high.barrier_prio = true;
        high.lanes.insert(1, Lane::new(1, 16));
        high.lanes.insert(2, Lane::new(1, 16));
        push_plain(&mut high, 1, 0x100_0000, 0x800_0000, 512 << 10, 20);
        push_plain(&mut high, 1, 0x110_0000, 0x810_0000, 512 << 10, 21);
        high.submit(1);
        let h1 = high.start(false).expect("first class-2 read");
        assert_eq!((h1.lane, h1.request.tag), (1, 20));
        high.finish(&h1, Ok(()));
        push_plain(&mut high, 2, 0x200_0000, 0x900_0000, 512 << 10, 22);
        high.submit(2);
        // Raise lane 1's clock past lane 2's arrival floor so byte-fair picks lane 2.
        high.lanes.get_mut(&1).unwrap().clock += 1024;
        let h2 = high.start(false).expect("class-2 stays byte-fair");
        assert_eq!((h2.lane, h2.request.tag), (2, 22));
        high.finish(&h2, Ok(()));

        // 4. Kill-switch (`barrier_prio = false`, `LARP_DSTORAGE_BARRIER_PRIO=0`) restores
        //    byte-fair `lane.clock` ordering for class 3 on both `start(false)` and `start(true)`
        //    and does not increment `CLASS3_FIFO_PICKS`.
        for (fast_only, size) in [(false, 512 << 10), (true, 300 << 10)] {
            let mut wrr = test_lanes(64 << 20);
            wrr.barrier_prio = false;
            wrr.lanes.insert(1, Lane::new(2, 16));
            wrr.lanes.insert(2, Lane::new(2, 16));
            push_plain(&mut wrr, 1, 0x100_0000, 0x800_0000, size, 30);
            push_plain(&mut wrr, 1, 0x110_0000, 0x810_0000, size, 31);
            wrr.submit(1);
            let off_before = CLASS3_FIFO_PICKS.load(Ordering::Relaxed);
            let w1 = wrr.start(fast_only).expect("first wrr read");
            assert_eq!((w1.lane, w1.request.tag), (1, 30));
            wrr.finish(&w1, Ok(()));
            push_plain(&mut wrr, 2, 0x200_0000, 0x900_0000, size, 32);
            wrr.submit(2);
            wrr.lanes.get_mut(&1).unwrap().clock += 1024;
            let w2 = wrr.start(fast_only).expect("second wrr read picks lower lane clock");
            assert_eq!((w2.lane, w2.request.tag), (2, 32));
            wrr.finish(&w2, Ok(()));
            assert_eq!(CLASS3_FIFO_PICKS.load(Ordering::Relaxed), off_before);
        }
    }

    #[test]
    fn shield_eligibility_matches_primary_reader_and_job_policy() {
        let small_req = mem_req(0x10_0000, 12 << 10, 0x80_0000, 12 << 10, MEMORY_SOURCE, 1);
        let large_req = mem_req(0x10_0000, 64 << 10, 0x80_0000, 64 << 10, MEMORY_SOURCE, 2);
        let mk = |req: Request, class, aged, into| Job {
            lane: 0,
            seq: 0,
            class,
            request: QueuedRequest::new(req),
            into,
            staging: 0,
            queued: Stamp::now(),
            aged,
        };
        let small_skipped_before = shield::stats()[3];
        // Tiny non-aged reads (<64 KiB) are suppressed to prevent `SetThreadPriority` storms.
        assert!(!shield::eligible(false, 0, &mk(small_req, 2, false, Some(Destination::Title))));
        assert!(!shield::eligible(false, 1, &mk(small_req, 3, false, Some(Destination::Title))));
        assert!(!shield::eligible_flags(false, 1, 0, false, true, 12 << 10));
        assert!(shield::stats()[3] >= small_skipped_before + 3);
        // Aged reads bypass the size floor so starved requests stay protected.
        assert!(shield::eligible(false, 1, &mk(small_req, 1, true, Some(Destination::Title))));
        // Genuine >=64 KiB heavy/urgent/buffer reads remain shielded on primary readers only.
        assert!(!shield::eligible(false, 0, &mk(large_req, 1, false, Some(Destination::Title))));
        assert!(!shield::eligible(false, 2, &mk(large_req, 3, true, Some(Destination::Title))));
        assert!(!shield::eligible(true, 0, &mk(large_req, 3, true, Some(Destination::Title))));
        assert!(shield::eligible(false, 0, &mk(large_req, 2, false, Some(Destination::Title))));
        assert!(shield::eligible(false, 1, &mk(large_req, 1, true, Some(Destination::Title))));
        assert!(shield::eligible_flags(false, 1, 0, false, true, 64 << 10));
        assert!(!shield::eligible_flags(true, 0, 0, false, true, 64 << 10));
        assert!(!shield::eligible_flags(false, 2, 0, false, true, 64 << 10));
    }

    #[test]
    fn read_overlapped_chunk_accounts_wait_under_shield_file_read() {
        use windows_sys::Win32::Storage::FileSystem::FILE_FLAG_OVERLAPPED;
        let path = std::env::temp_dir().join(format!(
            "larp-dstorage-ov-shield-{}.bin",
            std::process::id()
        ));
        let payload = vec![0x3Cu8; 16 << 10];
        std::fs::write(&path, &payload).unwrap();
        let sync = std::fs::File::open(&path).unwrap();
        let ov = reopen_read_handle(&sync, FILE_FLAG_OVERLAPPED).expect("OVERLAPPED handle");
        let _ = std::fs::remove_file(&path);
        std::thread::spawn(move || {
            use windows_sys::Win32::System::Threading::{
                GetCurrentThread, GetThreadPriority, THREAD_PRIORITY_NORMAL,
            };
            assert!(set_worker_priority(THREAD_PRIORITY_NORMAL, false));
            let calls_before = shield::file_read_calls();
            let guard = shield::raise_with_for_test(true);
            let mut got = vec![0u8; payload.len()];
            let n = read_overlapped_chunk(ov.as_raw_handle(), &mut got, 0).expect("ov read");
            assert_eq!(n, payload.len());
            assert_eq!(got, payload);
            assert!(shield::file_read_calls() > calls_before);
            assert!(shield::active_file_duration().is_some());
            drop(guard);
            // SAFETY: pseudo-handle denotes the isolated test thread.
            assert_eq!(unsafe { GetThreadPriority(GetCurrentThread()) }, THREAD_PRIORITY_NORMAL);
        })
        .join()
        .unwrap();
    }

    #[test]
    fn non_ioring_batch_coalesces_small_and_splits_large_zlib_for_direct_win32() {
        let mut lanes = test_lanes(128 << 20);
        let lane = lanes.lanes.get_mut(&0).unwrap();
        let small1 = mem_req(0x100_0000, 12 << 10, 0x8000_0000, 6 << 10, MEMORY_SOURCE | ZLIB, 1);
        let small2 = mem_req(0x200_0000, 12 << 10, 0x8100_0000, 6 << 10, MEMORY_SOURCE | ZLIB, 2);
        let large = mem_req(0x300_0000, 12 << 20, 0x8200_0000, 4 << 20, MEMORY_SOURCE | ZLIB, 3);
        for r in [small1, small2, large] {
            lane.unsubmitted.push(Command::Read(QueuedRequest::new(r), None));
        }
        lanes.submit(0);

        let mut b1 = Vec::new();
        lanes.start_batch_with_policy_ex(false, WORK_BATCH_BULK, true, false, false, false, &mut b1);
        assert_eq!(b1.len(), 2, "Win10 non-IoRing must coalesce small reads into was_batched=true");
        assert!(b1.iter().all(|j| j.request.tag <= 2));
        let mut b2 = Vec::new();
        lanes.start_batch_with_policy_ex(false, WORK_BATCH_BULK, true, false, false, false, &mut b2);
        assert_eq!(b2.len(), 1, "Win10 non-IoRing must keep large ZLIB solo for direct Win32");
        assert_eq!(b2[0].request.tag, 3);

        // Win11 IoRing (`coalesce_large=true`) still coalesces [small, large] in one batch.
        let mut io_lanes = test_lanes(128 << 20);
        let lane = io_lanes.lanes.get_mut(&0).unwrap();
        for r in [small1, large] {
            lane.unsubmitted.push(Command::Read(QueuedRequest::new(r), None));
        }
        io_lanes.submit(0);
        let mut b_io = Vec::new();
        io_lanes.start_batch_with_policy_ex(false, WORK_BATCH_BULK, true, false, false, true, &mut b_io);
        assert_eq!(b_io.len(), 2);
    }

    #[test]
    fn non_ioring_zlib_cache_hit_skips_io_and_counts_once() {
        let _zlib_guard = GLOBAL_ZLIB_CACHE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let skipped0 = ZLIB_CACHE_IO_SKIPPED.load(Ordering::Relaxed);
        let non_io0 = ZLIB_CACHE_NON_IORING_IO_SKIPPED.load(Ordering::Relaxed);
        record_zlib_cache_hit_io_skip(false);
        assert_eq!(ZLIB_CACHE_IO_SKIPPED.load(Ordering::Relaxed), skipped0 + 1);
        assert_eq!(ZLIB_CACHE_NON_IORING_IO_SKIPPED.load(Ordering::Relaxed), non_io0);
        record_zlib_cache_hit_io_skip(true);
        assert_eq!(ZLIB_CACHE_IO_SKIPPED.load(Ordering::Relaxed), skipped0 + 2);
        assert_eq!(ZLIB_CACHE_NON_IORING_IO_SKIPPED.load(Ordering::Relaxed), non_io0 + 1);

        // Verify `execute_with_preread_inner` serves a file-backed plain-ZLIB hit
        // from `zlib_ram_cache()` without issuing disk I/O and respects `cache_io_skipped`.
        let path = std::env::temp_dir().join(format!(
            "larp-dstorage-non-io-skip-{}.bin",
            std::process::id()
        ));
        std::fs::write(&path, vec![0u8; 4096]).unwrap();
        let raw_file = std::fs::File::open(&path).unwrap();
        let fid = store::FileId::of(path.to_str().unwrap(), &raw_file).expect("FileId");
        let _ = std::fs::remove_file(&path);
        let cache = zlib_ram_cache();
        if cache.shard_budget > 0 && !zlib_under_pressure() {
            let file_inst = Instance::create(
                Object::new("dstorage file", &FILE_VTABLE),
                File::new("test.rpf".to_owned(), raw_file, Some(true), Some(fid)),
            );
            let payload = vec![0xA5u8; 16 << 10];
            let mut dst = vec![0u8; payload.len()];
            let req = Request {
                options: ZLIB,
                destination: dst.as_mut_ptr().cast(),
                _page_offset: 0,
                destination_size: dst.len() as u32,
                source: file_inst.cast(),
                offset: 0x2000,
                source_size: 4096,
                intermediate_size: 0,
                tag: 99,
                name: std::ptr::null(),
            };
            let key = ZlibKey::File(store::Key::of(file_id(&req).expect("file_id"), &req));
            cache.insert_at(key, Arc::from(payload.as_slice()), false);
            let before_s = ZLIB_CACHE_IO_SKIPPED.load(Ordering::Relaxed);
            let before_n = ZLIB_CACHE_NON_IORING_IO_SKIPPED.load(Ordering::Relaxed);
            // Unskipped call increments both `ZLIB_CACHE_IO_SKIPPED` and non-IoRing counter once.
            let res = execute_with_preread_inner(
                &req,
                Some(&Destination::Title),
                None,
                false,
                true,
            );
            assert!(matches!(res, Ok(Served::Stored)));
            assert_eq!(dst, payload);
            assert!(ZLIB_CACHE_IO_SKIPPED.load(Ordering::Relaxed) >= before_s + 1);
            assert!(ZLIB_CACHE_NON_IORING_IO_SKIPPED.load(Ordering::Relaxed) >= before_n + 1);
            // Already-skipped call (`cache_io_skipped=true`) must NOT double-count.
            let mid_s = ZLIB_CACHE_IO_SKIPPED.load(Ordering::Relaxed);
            let mid_n = ZLIB_CACHE_NON_IORING_IO_SKIPPED.load(Ordering::Relaxed);
            let res2 = execute_with_preread_inner(
                &req,
                Some(&Destination::Title),
                None,
                true,
                true,
            );
            assert!(matches!(res2, Ok(Served::Stored)));
            assert_eq!(ZLIB_CACHE_IO_SKIPPED.load(Ordering::Relaxed), mid_s);
            assert_eq!(ZLIB_CACHE_NON_IORING_IO_SKIPPED.load(Ordering::Relaxed), mid_n);
            release::<File>(file_inst.cast());
        }
    }

    #[test]
    fn large_zlib_missing_trailer_decodes_single_pass_without_fallback() {
        // Build a valid >=4 MiB RFC 1950 zlib stream using non-compressed RFC 1951
        // stored blocks (no external compressor dependency), then strip its 4-byte
        // Adler-32 trailer and verify single-pass libdeflate decode without falling
        // back to zlib-rs.
        let total_len = (4 << 20) + 1234;
        let expected: Vec<u8> =
            (0..total_len).map(|i: usize| (i.wrapping_mul(31) ^ (i >> 7)) as u8).collect();
        let mut zlib = Vec::with_capacity(total_len + 1024);
        zlib.extend_from_slice(&[0x78, 0x01]);
        let mut pos = 0usize;
        while pos < expected.len() {
            let chunk = (expected.len() - pos).min(0xFFFF);
            let is_last = pos + chunk == expected.len();
            zlib.push(u8::from(is_last));
            let len = chunk as u16;
            zlib.extend_from_slice(&len.to_le_bytes());
            zlib.extend_from_slice(&(!len).to_le_bytes());
            zlib.extend_from_slice(&expected[pos..pos + chunk]);
            pos += chunk;
        }
        let no_trailer = zlib.as_slice(); // trailer intentionally omitted

        let fallbacks_before = ZLIB_RS_FALLBACKS.load(Ordering::Relaxed);
        let mut out = vec![0u8; total_len];
        let n = inflate_into_mode(no_trailer, &mut out, true).expect("large zlib no trailer");
        assert_eq!(n, total_len);
        assert_eq!(out, expected);
        assert_eq!(
            ZLIB_RS_FALLBACKS.load(Ordering::Relaxed),
            fallbacks_before,
            "single-pass libdeflate must decode >=4 MiB trailerless zlib with 0 zlib-rs fallbacks"
        );
        let owned = inflate_owned(no_trailer, total_len).expect("inflate_owned large no trailer");
        assert_eq!(owned, expected);
    }

    #[test]
    fn shared_aligned_pool_pow2_bucketing_ram_caps_and_idle_drain() {
        // Host RAM & commit-pressure budgets.
        assert_eq!(shared_pool_budget_for_host(Some(32), Some(20), true, false), 64 << 20);
        assert_eq!(shared_pool_budget_for_host(Some(24), Some(4), true, false), 64 << 20);
        assert_eq!(shared_pool_budget_for_host(Some(16), Some(12), true, false), 32 << 20);
        assert_eq!(shared_pool_budget_for_host(Some(14), None, true, false), 32 << 20);
        assert_eq!(shared_pool_budget_for_host(Some(12), Some(8), true, false), 24 << 20);
        assert_eq!(shared_pool_budget_for_host(None, Some(8), true, false), 24 << 20);
        assert_eq!(shared_pool_budget_for_host(Some(32), Some(3), true, false), 0);
        assert_eq!(shared_pool_budget_for_host(Some(16), Some(12), true, true), 0);
        assert_eq!(shared_pool_budget_for_host(Some(16), Some(12), false, false), 64 << 20);

        // Coarse pow2 bucketing across [256 KiB .. 16 MiB] (over-cap stays unbucketed).
        assert_eq!(bucket_aligned_len(0, 16 << 20), 0);
        assert_eq!(bucket_aligned_len(4096, 4 << 20), 256 << 10);
        assert_eq!(bucket_aligned_len(256 << 10, 4 << 20), 256 << 10);
        assert_eq!(bucket_aligned_len((256 << 10) + 1, 4 << 20), 512 << 10);
        assert_eq!(bucket_aligned_len(700 << 10, 4 << 20), 1 << 20);
        assert_eq!(bucket_aligned_len(1500 << 10, 4 << 20), 2 << 20);
        assert_eq!(bucket_aligned_len((3 << 20) + (900 << 10), 4 << 20), 4 << 20);
        assert_eq!(bucket_aligned_len((4 << 20) + 1, 4 << 20), (4 << 20) + 1);
        assert_eq!(bucket_aligned_len((4 << 20) + 1, 8 << 20), SHARED_POOL_STORE_4M_CLASS);
        assert_eq!(bucket_aligned_len(SHARED_POOL_STORE_4M_CLASS, 8 << 20), SHARED_POOL_STORE_4M_CLASS);
        assert_eq!(bucket_aligned_len(SHARED_POOL_STORE_4M_CLASS + 1, 8 << 20), 8 << 20);
        assert_eq!(bucket_aligned_len((8 << 20) + 1, 16 << 20), 16 << 20);
        assert_eq!(bucket_aligned_len((16 << 20) + 1, 16 << 20), (16 << 20) + 1);

        // Isolated pool checks: eviction keeps large slots, never exceeds budget,
        // `configure` shrinks/drains on pressure, and `release_if_idle` respects elapsed time.
        let pool = SharedAlignedPool::new(32 << 20, MID_UNBUFFERED_SCRATCH_CAP);
        for _ in 0..3 {
            let b = AlignedBuf::new_with_mode(8 << 20, 4096, true).unwrap();
            assert!(pool.give_with_max_cap(b, MID_UNBUFFERED_SCRATCH_CAP));
        }
        assert_eq!(pool.total_bytes(), 24 << 20, "3x 8 MiB fills 75% large cap on 32 MiB pool");
        let extra_large = AlignedBuf::new_with_mode(8 << 20, 4096, true).unwrap();
        assert!(!pool.give_with_max_cap(extra_large, MID_UNBUFFERED_SCRATCH_CAP));
        for _ in 0..2 {
            let s = AlignedBuf::new_with_mode(4 << 20, 4096, true).unwrap();
            assert!(pool.give_with_max_cap(s, MID_UNBUFFERED_SCRATCH_CAP));
        }
        assert_eq!(pool.total_bytes(), 32 << 20);
        // Duplicate 4 MiB CAN make room for a distinct 2 MiB slot (32 - 4 + 2 = 30 MiB).
        let e0 = SHARED_POOL_EVICTS.load(Ordering::Relaxed);
        let extra_small = AlignedBuf::new_with_mode(2 << 20, 4096, true).unwrap();
        assert!(pool.give_with_max_cap(extra_small, MID_UNBUFFERED_SCRATCH_CAP));
        assert!(SHARED_POOL_EVICTS.load(Ordering::Relaxed) >= e0 + 1);
        assert_eq!(pool.total_bytes(), 30 << 20);
        // With no duplicate small slots left (3x 8M + 1x 4M + 1x 2M), a 4 MiB overflow
        // cannot evict large 8 MiB slots or unique small classes.
        let extra_4m = AlignedBuf::new_with_mode(4 << 20, 4096, true).unwrap();
        assert!(!pool.give_with_max_cap(extra_4m, MID_UNBUFFERED_SCRATCH_CAP));
        assert_eq!(pool.total_bytes(), 30 << 20);
        // 256 KiB fits cleanly in the remaining 2 MiB headroom.
        let tiny = AlignedBuf::new_with_mode(256 << 10, 4096, true).unwrap();
        assert!(pool.give_with_max_cap(tiny, MID_UNBUFFERED_SCRATCH_CAP));
        assert_eq!(pool.total_bytes(), (30 << 20) + (256 << 10));

        // Large (8 MiB) insert must NOT wipe unique small classes when only unique small
        // slots remain inside a full pool (prevents 8 MiB store records from thrashing
        // <= 4 MiB OS allocations).
        let unique_guard_pool = SharedAlignedPool::new(32 << 20, MID_UNBUFFERED_SCRATCH_CAP);
        for _ in 0..2 {
            let b = AlignedBuf::new_with_mode(8 << 20, 4096, true).unwrap();
            assert!(unique_guard_pool.give_with_max_cap(b, MID_UNBUFFERED_SCRATCH_CAP));
        }
        for sz in [4 << 20, 2 << 20, 1 << 20, 512 << 10, 256 << 10] {
            let s = AlignedBuf::new_with_mode(sz, 4096, true).unwrap();
            assert!(unique_guard_pool.give_with_max_cap(s, MID_UNBUFFERED_SCRATCH_CAP));
        }
        // Pool holds 2x 8M (16M) + 5 unique small (7.75M) = 23.75M; fits 3rd 8M (31.75M) with 0 evicts!
        let ev_before = SHARED_POOL_EVICTS.load(Ordering::Relaxed);
        let third_8m = AlignedBuf::new_with_mode(8 << 20, 4096, true).unwrap();
        assert!(unique_guard_pool.give_with_max_cap(third_8m, MID_UNBUFFERED_SCRATCH_CAP));
        assert_eq!(SHARED_POOL_EVICTS.load(Ordering::Relaxed), ev_before);
        assert_eq!(unique_guard_pool.total_bytes(), (31 << 20) + (768 << 10));
        // Now pop 1x 8M, add 2x 4M (now 2x 8M + 3x 4M + 3.75M = 31.75M), verify a 3rd 8M
        // evicts ONLY duplicate 4M slots and keeps all 5 unique small classes alive.
        let popped = unique_guard_pool.take(8 << 20, 4096, MID_UNBUFFERED_SCRATCH_CAP).unwrap();
        for _ in 0..2 {
            let dup = AlignedBuf::new_with_mode(4 << 20, 4096, true).unwrap();
            assert!(unique_guard_pool.give_with_max_cap(dup, MID_UNBUFFERED_SCRATCH_CAP));
        }
        assert!(unique_guard_pool.give_with_max_cap(popped, MID_UNBUFFERED_SCRATCH_CAP));
        assert_eq!(unique_guard_pool.total_bytes(), (31 << 20) + (768 << 10));
        for sz in [4 << 20, 2 << 20, 1 << 20, 512 << 10, 256 << 10] {
            assert!(
                unique_guard_pool.take(sz, 4096, MID_UNBUFFERED_SCRATCH_CAP).is_some(),
                "unique small class {sz} must survive 8 MiB insert"
            );
        }

        // Idle drain respects `scratch::IDLE`.
        let now = std::time::Instant::now();
        assert!(pool.idle_remaining(now, scratch::IDLE).is_some_and(|d| d > std::time::Duration::ZERO));
        assert_eq!(pool.release_if_idle(now, scratch::IDLE), 0);
        assert!(pool.release_if_idle(now + scratch::IDLE + std::time::Duration::from_secs(1), scratch::IDLE) > 0);
        assert_eq!(pool.total_bytes(), 0);
        assert!(pool.idle_remaining(now, scratch::IDLE).is_none());

        // Pressure shrink/drain via `configure`.
        let b16 = AlignedBuf::new_with_mode(16 << 20, 4096, true).unwrap();
        let b8 = AlignedBuf::new_with_mode(8 << 20, 4096, true).unwrap();
        pool.configure(64 << 20, LARGE_UNBUFFERED_SCRATCH_CAP);
        assert!(pool.give_with_max_cap(b16, LARGE_UNBUFFERED_SCRATCH_CAP));
        assert!(pool.give_with_max_cap(b8, LARGE_UNBUFFERED_SCRATCH_CAP));
        assert_eq!(pool.total_bytes(), 24 << 20);
        let freed_mid = pool.configure(32 << 20, MID_UNBUFFERED_SCRATCH_CAP);
        assert_eq!(freed_mid, 16 << 20, "lowering retain_cap to 8 MiB must evict 16 MiB");
        assert_eq!(pool.total_bytes(), 8 << 20);
        let freed_zero = pool.configure(0, UNBUFFERED_SCRATCH_CAP);
        assert_eq!(freed_zero, 8 << 20, "pressure budget 0 must drain entire pool");
        assert_eq!(pool.total_bytes(), 0);
    }

    #[test]
    fn shared_aligned_pool_reuses_across_threads_and_unbuf_aligned() {
        let _cap_guard = LARGE_UNBUF_CAP_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let prev_cap = LARGE_UNBUF_CAP.swap(MID_UNBUFFERED_SCRATCH_CAP, Ordering::Relaxed);
        let prev_pool = shared_aligned_pool().config();
        shared_aligned_pool().drain();
        shared_aligned_pool().configure(SHARED_POOL_MAX_BYTES_MID, MID_UNBUFFERED_SCRATCH_CAP);

        let hits0 = SHARED_POOL_HITS.load(Ordering::Relaxed);
        let rets0 = SHARED_POOL_RETURNS.load(Ordering::Relaxed);
        let small0 = OS_ALIGNED_ALLOCS_SMALL.load(Ordering::Relaxed);
        let large0 = OS_ALIGNED_ALLOCS_LARGE.load(Ordering::Relaxed);

        // `with_unbuf_aligned` populates the shared pool; a second thread's `BatchScratch`
        // reuses the exact same 8 MiB allocation with zero extra OS allocation!
        let unbuf_ptr = with_unbuf_aligned(6 << 20, 4096, |buf| {
            assert_eq!(buf.cap(), 8 << 20);
            buf.as_ptr() as usize
        })
        .expect("unbuf 6 MiB");
        assert_eq!(OS_ALIGNED_ALLOCS_LARGE.load(Ordering::Relaxed) - large0, 1);
        assert_eq!(SHARED_POOL_RETURNS.load(Ordering::Relaxed) - rets0, 1);

        let peer_ptr = std::thread::spawn(|| {
            let mut peer = BatchScratch::new();
            let buf = peer.take_aligned(5 << 20, 4096).expect("peer 5 MiB");
            assert_eq!(buf.cap(), 8 << 20);
            let p = buf.as_ptr() as usize;
            peer.give_aligned(buf, 5 << 20);
            let mut peer_extra = BatchScratch::new();
            // Returning into a full-large peer hands it back to the shared pool.
            let b_other = peer_extra.take_aligned(5 << 20, 4096).unwrap();
            peer.give_aligned(b_other, 5 << 20);
            peer.release_idle();
            p
        })
        .join()
        .unwrap();
        assert_eq!(peer_ptr, unbuf_ptr, "worker thread must reuse unbuf_aligned 8 MiB buffer");
        assert!(SHARED_POOL_HITS.load(Ordering::Relaxed) >= hits0 + 1);
        assert_eq!(OS_ALIGNED_ALLOCS_LARGE.load(Ordering::Relaxed) - large0, 2);

        // Small pow2 read (300 KiB -> 512 KiB) shares between `with_unbuf_aligned` and `BatchScratch`.
        let small_ptr = with_unbuf_aligned(300 << 10, 4096, |buf| {
            assert_eq!(buf.cap(), 512 << 10);
            buf.as_ptr() as usize
        })
        .unwrap();
        let mut bs = BatchScratch::new();
        let small_hit = bs.take_aligned(400 << 10, 4096).unwrap();
        assert_eq!(small_hit.as_ptr() as usize, small_ptr);
        assert_eq!(OS_ALIGNED_ALLOCS_SMALL.load(Ordering::Relaxed) - small0, 1);
        bs.give_aligned(small_hit, 400 << 10);
        bs.release_idle();

        // Panic inside `with_unbuf_aligned` still returns the buffer to the shared pool via RAII.
        let before_panic_ret = SHARED_POOL_RETURNS.load(Ordering::Relaxed);
        let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            with_unbuf_aligned(512 << 10, 4096, |_buf| -> () {
                panic!("simulated unbuf panic");
            });
        }));
        assert!(panicked.is_err());
        assert!(SHARED_POOL_RETURNS.load(Ordering::Relaxed) >= before_panic_ret + 1);

        LARGE_UNBUF_CAP.store(prev_cap, Ordering::Relaxed);
        shared_aligned_pool().drain();
        shared_aligned_pool().configure(prev_pool.0, prev_pool.1);
    }

    #[test]
    fn calm_mid_ram_hosts_allow_single_bounded_16m_shared_slot() {
        // Policy gating across RAM, headroom, pressure, par_large, and uninit_scratch.
        assert_eq!(shared_pool_max_16m_slots_for_host(Some(31), Some(20), true, true, true, false), usize::MAX);
        assert_eq!(shared_pool_max_16m_slots_for_host(Some(24), Some(4), true, true, true, false), usize::MAX);
        assert_eq!(shared_pool_max_16m_slots_for_host(Some(23), Some(12), true, true, true, false), 1);
        assert_eq!(shared_pool_max_16m_slots_for_host(Some(15), Some(4), true, true, true, false), 1);
        assert_eq!(shared_pool_max_16m_slots_for_host(Some(14), None, true, true, true, false), 1);
        assert_eq!(shared_pool_max_16m_slots_for_host(Some(15), Some(3), true, true, true, false), 0);
        assert_eq!(shared_pool_max_16m_slots_for_host(Some(15), Some(12), true, true, true, true), 0);
        assert_eq!(shared_pool_max_16m_slots_for_host(Some(15), Some(12), true, true, false, false), 0);
        assert_eq!(shared_pool_max_16m_slots_for_host(Some(15), Some(12), true, false, true, false), 0);
        assert_eq!(shared_pool_max_16m_slots_for_host(Some(13), Some(12), true, true, true, false), 0);
        assert_eq!(shared_pool_max_16m_slots_for_host(None, Some(12), true, true, true, false), 0);
        assert_eq!(shared_pool_max_16m_slots_for_host(Some(15), Some(12), false, true, true, false), usize::MAX);

        // Isolated pool enforces strictly 1 x 16 MiB slot while keeping 8 MiB headroom.
        let pool = SharedAlignedPool::new(SHARED_POOL_MAX_BYTES_MID, MID_UNBUFFERED_SCRATCH_CAP);
        pool.configure_with_16m_cap(SHARED_POOL_MAX_BYTES_MID, MID_UNBUFFERED_SCRATCH_CAP, 1);
        let first_16m = AlignedBuf::new_with_mode(16 << 20, 4096, true).unwrap();
        let second_16m = AlignedBuf::new_with_mode(16 << 20, 4096, true).unwrap();
        let one_8m = AlignedBuf::new_with_mode(8 << 20, 4096, true).unwrap();
        assert!(pool.give_with_max_cap(first_16m, LARGE_UNBUFFERED_SCRATCH_CAP));
        assert!(!pool.give_with_max_cap(second_16m, LARGE_UNBUFFERED_SCRATCH_CAP));
        assert!(pool.give_with_max_cap(one_8m, LARGE_UNBUFFERED_SCRATCH_CAP));
        assert_eq!(pool.total_bytes(), 24 << 20);
        assert_eq!(pool.configure_with_16m_cap(0, UNBUFFERED_SCRATCH_CAP, 0), 24 << 20);
        assert_eq!(pool.total_bytes(), 0);

        // Global reuse for 12.75 MiB (`0xcc0000`) chunks on calm mid-RAM config:
        // `BatchScratch` never retains 16 MiB locally, instead sharing the 1 global slot.
        let _cap_guard = LARGE_UNBUF_CAP_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let prev_cap = LARGE_UNBUF_CAP.swap(MID_UNBUFFERED_SCRATCH_CAP, Ordering::Relaxed);
        let prev_pool = shared_aligned_pool().config();
        let prev_max_16m = shared_aligned_pool().max_16m_slots.load(Ordering::Acquire);
        shared_aligned_pool().drain();
        shared_aligned_pool().configure_with_16m_cap(
            SHARED_POOL_MAX_BYTES_MID,
            MID_UNBUFFERED_SCRATCH_CAP,
            1,
        );
        let large0 = OS_ALIGNED_ALLOCS_LARGE.load(Ordering::Relaxed);
        let p1 = with_unbuf_aligned(0xcc0000, 4096, |buf| {
            assert_eq!(buf.cap(), 16 << 20);
            buf.as_ptr() as usize
        })
        .unwrap();
        let mut bs = BatchScratch::new();
        let reused = bs.take_aligned(0xcc0000, 4096).unwrap();
        assert_eq!(reused.cap(), 16 << 20);
        assert_eq!(reused.as_ptr() as usize, p1);
        assert_eq!(OS_ALIGNED_ALLOCS_LARGE.load(Ordering::Relaxed) - large0, 1);
        bs.give_aligned(reused, 0xcc0000);
        assert!(!bs.holding(), "mid-RAM BatchScratch must hand 16 MiB back to the shared slot");
        assert_eq!(shared_aligned_pool().total_bytes(), 16 << 20);

        LARGE_UNBUF_CAP.store(prev_cap, Ordering::Relaxed);
        shared_aligned_pool().drain();
        shared_aligned_pool().configure_with_16m_cap(prev_pool.0, prev_pool.1, prev_max_16m);
    }

    #[test]
    fn win10_small_buffered_reads_use_sync_reader_pool_and_keep_large_direct() {
        // Pure selector covers Win11 IoRing, Win10 <64 KiB sync reader pool,
        // and Win10 >=64 KiB overlapped/reader-pool fallback.
        assert_eq!(buffered_read_path(true, true, true, 0x3000), BufferedReadPath::IoRing);
        assert_eq!(buffered_read_path(true, false, false, 0x20000), BufferedReadPath::IoRing);
        assert_eq!(
            buffered_read_path(false, true, true, 0x3000),
            BufferedReadPath::Win32SyncReaderPool
        );
        assert_eq!(
            buffered_read_path(false, true, true, UNBUFFERED_MIN_BYTES - 1),
            BufferedReadPath::Win32SyncReaderPool
        );
        assert_eq!(
            buffered_read_path(false, true, true, UNBUFFERED_MIN_BYTES),
            BufferedReadPath::Win32Overlapped
        );
        assert_eq!(
            buffered_read_path(false, false, true, UNBUFFERED_MIN_BYTES),
            BufferedReadPath::Win32SyncReaderPool
        );
        assert_eq!(
            buffered_read_path(false, true, false, UNBUFFERED_MIN_BYTES),
            BufferedReadPath::Win32SyncReaderPool
        );

        // End-to-end Win10 (`!use_ioring`) <64 KiB read hits `Win32SyncReaderPool`
        // with a NORMAL-priority reopened handle returned to `entry.readers`
        // (not `readers_low`), returns exact bytes, and bumps
        // `NON_IORING_SMALL_SYNC_READS` once; >=64 KiB unbuffered reads bypass it,
        // and large ZLIB stays direct-eligible.
        let path = std::env::temp_dir().join(format!(
            "larp-dstorage-win10-small-sync-{}.bin",
            std::process::id()
        ));
        let payload: Vec<u8> = (0..(128 << 10)).map(|i| (i * 31 + 7) as u8).collect();
        std::fs::write(&path, &payload).unwrap();
        let file = std::fs::File::open(&path).unwrap();
        let entry = File::new_with_mode(
            path.to_string_lossy().into_owned(),
            file,
            Some(false),
            None,
            UnbufferedMode::Off,
        );
        let before = NON_IORING_SMALL_SYNC_READS.load(Ordering::Relaxed);
        let mut small = vec![0u8; 0x3000];
        assert_eq!(read_entry_into(&entry, 0x1234, &mut small, false), Ok(()));
        assert_eq!(small, payload[0x1234..0x1234 + 0x3000]);
        assert_eq!(NON_IORING_SMALL_SYNC_READS.load(Ordering::Relaxed), before + 1);
        assert_eq!(entry.readers.lock().unwrap().len(), 1);
        assert_eq!(entry.readers_low.lock().unwrap().len(), 0);

        let mut large = vec![0u8; UNBUFFERED_MIN_BYTES];
        assert_eq!(read_entry_into(&entry, 0, &mut large, false), Ok(()));
        assert_eq!(large, payload[..UNBUFFERED_MIN_BYTES]);
        assert_eq!(NON_IORING_SMALL_SYNC_READS.load(Ordering::Relaxed), before + 1);

        assert!(par_large_direct_eligible(true, 1, ZLIB, 1 << 20, 4 << 20, true));
        drop(entry);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn parallel_bcpack_batch_nested_and_saturated_execute_inline_without_deadlock() {
        static TEST_ACTIVE: AtomicUsize = AtomicUsize::new(0);
        let before_nested = BCPACK_NESTED_INLINE.load(Ordering::Relaxed);
        let before_saturated = BCPACK_SATURATED_INLINE.load(Ordering::Relaxed);

        // 1. Nested call inside a helper executes inline without calling submit_bg.
        let handles = Arc::new(Mutex::new(Vec::new()));
        let handles_ref = Arc::clone(&handles);
        let nested_out = run_parallel_bcpack_batch_with_budget(
            vec![1usize, 2, 3],
            2,
            &TEST_ACTIVE,
            move |f| {
                handles_ref.lock().unwrap().push(std::thread::spawn(f));
                true
            },
            |v| {
                let inner = run_parallel_bcpack_batch_with_budget(
                    vec![v, v + 10],
                    2,
                    &TEST_ACTIVE,
                    |_| panic!("nested BG batch must run inline, never resubmit"),
                    |x| x * 3,
                );
                inner.into_iter().flatten().sum::<usize>()
            },
        );
        for h in handles.lock().unwrap().drain(..) {
            h.join().unwrap();
        }
        assert_eq!(nested_out, vec![Some(36), Some(42), Some(48)]);
        assert_eq!(TEST_ACTIVE.load(Ordering::Relaxed), 0, "helper slots must release");
        assert!(BCPACK_NESTED_INLINE.load(Ordering::Relaxed) >= before_nested);

        // 2. Directly inside a BG pool worker guard, always inline.
        let direct_before = BCPACK_NESTED_INLINE.load(Ordering::Relaxed);
        {
            let _bg = BgPoolWorkerGuard::enter();
            let out = run_parallel_bcpack_batch_with_budget(
                vec![5usize, 6],
                2,
                &TEST_ACTIVE,
                |_| panic!("BG worker must not resubmit onto same pool"),
                |x| x + 1,
            );
            assert_eq!(out, vec![Some(6), Some(7)]);
        }
        assert!(BCPACK_NESTED_INLINE.load(Ordering::Relaxed) > direct_before);

        // 3. When helper slots are already saturated, executes inline without blocking.
        static SAT_ACTIVE: AtomicUsize = AtomicUsize::new(2);
        let sat_out = run_parallel_bcpack_batch_with_budget(
            vec![10usize, 20, 30],
            2,
            &SAT_ACTIVE,
            |_| panic!("saturated pool must not submit additional helpers"),
            |x| x + 2,
        );
        assert_eq!(sat_out, vec![Some(12), Some(22), Some(32)]);
        assert!(BCPACK_SATURATED_INLINE.load(Ordering::Relaxed) > before_saturated);
        assert_eq!(SAT_ACTIVE.load(Ordering::Relaxed), 2);
    }

    #[test]
    fn short_inflate_warning_rate_limits_to_first_eight() {
        let before = SHORT_INFLATE_WARNS.load(Ordering::Relaxed);
        assert!(!note_short_inflate(64, 64));
        assert!(!note_short_inflate(128, 64));
        assert_eq!(SHORT_INFLATE_WARNS.load(Ordering::Relaxed), before);
        let mut warned = 0usize;
        for _ in 0..12 {
            if note_short_inflate(32, 64) {
                warned += 1;
            }
        }
        assert!(warned <= SHORT_INFLATE_WARN_LIMIT as usize);
        assert_eq!(SHORT_INFLATE_WARNS.load(Ordering::Relaxed), before + 12);
    }

    #[test]
    fn tls_unbuf_read_buf_reuses_uninit_4mib_without_zeroing() {
        let _cap_guard = LARGE_UNBUF_CAP_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let prev_pool = shared_aligned_pool().config();
        let prev_max_16m = shared_aligned_pool().max_16m_slots.load(Ordering::Acquire);
        shared_aligned_pool().configure(SHARED_POOL_MAX_BYTES_MID, MID_UNBUFFERED_SCRATCH_CAP);
        let _ = release_unbuf_scratch();
        let hits_before = TLS_READ_BUF_HITS.load(Ordering::Relaxed);
        let (first_ptr, first_cap) = with_tls_read_buf(64 << 10, UNBUFFERED_MIN_SECTOR, |b| {
            assert_eq!(b.init_len(), 0, "new TLS aligned buffer must skip zero-faulting");
            assert!(b.cap() >= (64 << 10));
            assert!(b.cap() <= TLS_READ_BUF_CAP);
            (b.as_ptr() as usize, b.cap())
        })
        .unwrap();
        let second_ptr = with_tls_read_buf(64 << 10, UNBUFFERED_MIN_SECTOR, |b| {
            // Nested call while outer holds TLS slot must not alias or panic.
            let inner_ptr = with_tls_read_buf(64 << 10, UNBUFFERED_MIN_SECTOR, |inner| {
                inner.as_ptr() as usize
            })
            .unwrap();
            assert_ne!(inner_ptr, b.as_ptr() as usize);
            b.as_ptr() as usize
        })
        .unwrap();
        assert_eq!(first_ptr, second_ptr, "TLS read buffer must reuse same allocation");
        assert!(TLS_READ_BUF_HITS.load(Ordering::Relaxed) >= hits_before + 1);

        // Size upgrade returns the smaller TLS buffer to `shared_aligned_pool()` instead of dropping it.
        let _ = shared_aligned_pool().drain();
        let upgrade_len = first_cap + UNBUFFERED_MIN_SECTOR;
        assert!(upgrade_len <= TLS_READ_BUF_CAP);
        let _ = with_tls_read_buf(upgrade_len, UNBUFFERED_MIN_SECTOR, |b| {
            assert!(b.cap() >= upgrade_len);
        })
        .unwrap();
        assert!(shared_aligned_pool().is_non_empty(), "undersized TLS buffer must return to shared pool");

        let released = release_unbuf_scratch();
        assert!(released >= upgrade_len);
        shared_aligned_pool().configure_with_16m_cap(prev_pool.0, prev_pool.1, prev_max_16m);
    }

    #[test]
    fn zlib_ram_cache_direct_admit_calm_whale_and_store_hit_keeps_small_two_hit() {
        let before_direct = ZLIB_RAM_DIRECT_ADMIT.load(Ordering::Relaxed);
        let calm_24 = ZlibRamCache::new_for_host(512 << 20, Some(24), true);
        let k_whale = ZlibKey::File(store::Key::from_seed(0xa1));
        assert!(matches!(
            calm_24.lookup_or_admit_mode(&k_whale, 16 << 20, false, false),
            ZlibLookup::Admit
        ));
        assert!(ZLIB_RAM_DIRECT_ADMIT.load(Ordering::Relaxed) >= before_direct + 1);

        // <16 MiB entries on calm >=24 GiB still require 2-hit admission.
        let calm_32 = ZlibRamCache::new_for_host(512 << 20, Some(32), true);
        let k_small = ZlibKey::File(store::Key::from_seed(0xa2));
        assert!(matches!(
            calm_32.lookup_or_admit_mode(&k_small, 12 << 20, false, false),
            ZlibLookup::Skip
        ));
        assert!(matches!(
            calm_32.lookup_or_admit_mode(&k_small, 12 << 20, false, false),
            ZlibLookup::Admit
        ));

        // 16 GiB-class hosts keep 2-hit admission on non-store streams (even >=16 MiB)...
        let mid_16 = ZlibRamCache::new_for_host(192 << 20, Some(16), true);
        let k_mid_stream = ZlibKey::File(store::Key::from_seed(0xa3));
        assert!(matches!(
            mid_16.lookup_or_admit_mode(&k_mid_stream, 16 << 20, false, false),
            ZlibLookup::Skip
        ));
        assert!(matches!(
            mid_16.lookup_or_admit_mode(&k_mid_stream, 16 << 20, false, false),
            ZlibLookup::Admit
        ));

        // ...and warm disk-store hits stay strictly 2-hit (preventing HighwayGlide RAM thrash).
        let k_mid_store = ZlibKey::File(store::Key::from_seed(0xa4));
        assert!(matches!(
            calm_32.lookup_or_admit_mode(&k_mid_store, 16 << 20, false, true),
            ZlibLookup::Skip
        ));
        assert!(matches!(
            calm_32.lookup_or_admit_mode(&k_mid_store, 16 << 20, false, true),
            ZlibLookup::Admit
        ));

        // Low-RAM pressure blocks 1-hit admission even for calm >=24 GiB mega-whales.
        let k_low = ZlibKey::File(store::Key::from_seed(0xa5));
        assert!(matches!(
            calm_32.lookup_or_admit_mode(&k_low, 16 << 20, true, false),
            ZlibLookup::Skip
        ));
    }

    #[test]
    fn record_large_zlib_latency_splits_decoded_from_stored() {
        const STORED_SENTINEL: u64 = 9_876_543_210;
        const DECODED_SAMPLE: u64 = 42_000;
        let dec_before = LARGE_ZLIB_DECODE_US_TOTAL.load(Ordering::Relaxed);
        let stored_reqs_before = LARGE_ZLIB_STORED_REQS.load(Ordering::Relaxed);
        let stored_us_before = LARGE_ZLIB_STORED_US_TOTAL.load(Ordering::Relaxed);
        let read_before = LARGE_ZLIB_READ_US_TOTAL.load(Ordering::Relaxed);

        let (d_us, s_us) = record_large_zlib_latency(&Ok(Served::Stored), STORED_SENTINEL, 500, true);
        assert_eq!((d_us, s_us), (0, STORED_SENTINEL));
        assert_eq!(LARGE_ZLIB_DECODE_US_TOTAL.load(Ordering::Relaxed), dec_before);
        assert!(LARGE_ZLIB_DIRECT_DECODE_MAX_US.load(Ordering::Relaxed) < STORED_SENTINEL);
        assert_eq!(LARGE_ZLIB_STORED_REQS.load(Ordering::Relaxed), stored_reqs_before + 1);
        assert_eq!(
            LARGE_ZLIB_STORED_US_TOTAL.load(Ordering::Relaxed),
            stored_us_before + STORED_SENTINEL
        );
        assert!(LARGE_ZLIB_STORED_MAX_US.load(Ordering::Relaxed) >= STORED_SENTINEL);

        let (d_us2, s_us2) = record_large_zlib_latency(&Ok(Served::Decoded), DECODED_SAMPLE, 700, true);
        assert_eq!((d_us2, s_us2), (DECODED_SAMPLE, 0));
        assert_eq!(
            LARGE_ZLIB_DECODE_US_TOTAL.load(Ordering::Relaxed),
            dec_before + DECODED_SAMPLE
        );
        assert!(LARGE_ZLIB_DIRECT_DECODE_MAX_US.load(Ordering::Relaxed) >= DECODED_SAMPLE);
        assert!(LARGE_ZLIB_DIRECT_DECODE_MAX_US.load(Ordering::Relaxed) < STORED_SENTINEL);
        assert_eq!(LARGE_ZLIB_READ_US_TOTAL.load(Ordering::Relaxed), read_before + 1_200);

        let (d_us3, s_us3) = record_large_zlib_latency(&Err(INVALID_DATA), 999, 100, false);
        assert_eq!((d_us3, s_us3), (0, 0));
        assert_eq!(
            LARGE_ZLIB_DECODE_US_TOTAL.load(Ordering::Relaxed),
            dec_before + DECODED_SAMPLE
        );
        assert_eq!(
            LARGE_ZLIB_STORED_US_TOTAL.load(Ordering::Relaxed),
            stored_us_before + STORED_SENTINEL
        );
    }

    #[test]
    fn batch_scratch_release_idle_and_trim_return_aligned_to_shared_pool() {
        let _cap_guard = LARGE_UNBUF_CAP_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let prev_cap = LARGE_UNBUF_CAP.swap(MID_UNBUFFERED_SCRATCH_CAP, Ordering::Relaxed);
        let prev_pool = shared_aligned_pool().config();
        let prev_max_16m = shared_aligned_pool().max_16m_slots.load(Ordering::Acquire);
        shared_aligned_pool().drain();
        shared_aligned_pool().configure(SHARED_POOL_MAX_BYTES_MID, MID_UNBUFFERED_SCRATCH_CAP);

        let mut bs = BatchScratch::new();
        let b = bs.take_aligned(6 << 20, 4096).unwrap();
        let b_ptr = b.as_ptr();
        bs.give_aligned(b, 6 << 20);
        assert_eq!(bs.aligned_bufs.len(), 1);
        assert_eq!(shared_aligned_pool().total_bytes(), 0);

        // `release_idle()` moves reusable `aligned_bufs` into `shared_aligned_pool()`,
        // and the next `take_aligned()` reclaims the exact same allocation from the pool.
        assert_eq!(bs.release_idle(), 8 << 20);
        assert!(!bs.holding());
        assert_eq!(shared_aligned_pool().total_bytes(), 8 << 20);
        let reused = bs.take_aligned(6 << 20, 4096).unwrap();
        assert_eq!(reused.as_ptr(), b_ptr);
        assert_eq!(shared_aligned_pool().total_bytes(), 0);

        // `trim_at()` also returns trimmed reusable aligned buffers to `shared_aligned_pool()`.
        bs.give_aligned(reused, 6 << 20);
        let t0 = std::time::Instant::now();
        let mut trimmed = 0usize;
        for w in 0..4u32 {
            trimmed += bs.trim_at(t0 + scratch::WINDOW * (w + 1));
        }
        assert_eq!(trimmed, 8 << 20);
        assert!(bs.aligned_bufs.is_empty());
        assert_eq!(shared_aligned_pool().total_bytes(), 8 << 20);

        // Idle drain on `shared_aligned_pool()` still releases the pooled buffer cleanly.
        let idle_base = std::time::Instant::now();
        let drained = shared_aligned_pool().release_if_idle(
            idle_base + scratch::IDLE + std::time::Duration::from_millis(1),
            scratch::IDLE,
        );
        assert_eq!(drained, 8 << 20);
        assert_eq!(shared_aligned_pool().total_bytes(), 0);

        LARGE_UNBUF_CAP.store(prev_cap, Ordering::Relaxed);
        shared_aligned_pool().drain();
        shared_aligned_pool().configure_with_16m_cap(prev_pool.0, prev_pool.1, prev_max_16m);
    }

    #[test]
    fn wake_worker_count_wakes_only_needed_idle_workers() {
        use std::cell::Cell;
        let run = |added, idle, workers, starved| {
            let (ones, alls) = (Cell::new(0usize), Cell::new(0usize));
            let woken = wake_worker_count(
                added,
                idle,
                workers,
                starved,
                || ones.set(ones.get() + 1),
                || alls.set(alls.get() + 1),
            );
            (woken, ones.get(), alls.get())
        };
        assert_eq!(run(0, 8, 8, false), (0, 0, 0));
        assert_eq!(run(1, 0, 8, false), (0, 0, 0));
        assert_eq!(run(1, 8, 0, false), (0, 0, 0));
        assert_eq!(run(1, 8, 8, false), (1, 1, 0));
        assert_eq!(run(3, 8, 8, false), (3, 3, 0));
        assert_eq!(run(10, 2, 8, false), (2, 2, 0));
        assert_eq!(run(8, 8, 8, false), (8, 0, 1));
        assert_eq!(run(1, 8, 8, true), (8, 0, 1));

        // Verify `submit_into_counted` classifies fast vs bulk reads separately.
        let mut lanes = test_lanes(128 << 20);
        let lane = lanes.lanes.get_mut(&0).unwrap();
        let fast = mem_req(0x100_0000, 64 << 10, 0x8000_0000, 32 << 10, MEMORY_SOURCE | ZLIB, 1);
        let bulk = mem_req(0x200_0000, 1 << 20, 0x8100_0000, 512 << 10, MEMORY_SOURCE | ZLIB, 2);
        lane.unsubmitted.push(Command::Read(QueuedRequest::new(fast), None));
        lane.unsubmitted.push(Command::Read(QueuedRequest::new(bulk), None));
        let mut wakes = Vec::new();
        let added = lanes.submit_into_counted(0, &mut wakes);
        assert_eq!(added, SubmitWake { fast_added: 1, bulk_added: 1 });
    }

    #[test]
    fn coalesce_runs_from_pieces_merges_adjacent_and_respects_caps_and_flags() {
        let p = |batch_idx, file, options, at, len: u64| CoalescePiece {
            batch_idx,
            file,
            options,
            at,
            end: at + len,
        };
        // Unsorted input (`costliest_first` order): merges contiguous + <=4 KiB gap,
        // splits on >4 KiB gap, different file, different options, and >256 KiB span.
        let pieces = [
            p(3, 1, ZLIB, 0x2_0000 + 4096, 64 << 10),
            p(0, 1, ZLIB, 0x0_0000, 64 << 10),
            p(2, 1, ZLIB, 0x1_0000, 64 << 10),
            p(1, 2, ZLIB, 0x0_0000, 64 << 10),           // different file
            p(4, 1, 0, 0x1_0000, 64 << 10),              // different options
            p(5, 1, ZLIB, 0x5_0000, 64 << 10),           // gap > 4 KiB
            p(6, 1, ZLIB, 0x6_0000, 64 << 10),           // contiguous pair 2
            p(7, 1, ZLIB, 0x6_0000 + (64 << 10), 160 << 10), // pushes span > 256 KiB
        ];
        let runs = coalesce_runs_from_pieces(&pieces);
        assert_eq!(runs.len(), 2);
        assert_eq!(runs[0].offset, 0x0_0000);
        assert_eq!(runs[0].span, 0x3_1000);
        assert_eq!(runs[0].members.len(), 3);
        assert_eq!(runs[0].members[0], CoalescedMember { batch_idx: 0, off: 0, len: 64 << 10 });
        assert_eq!(runs[0].members[1], CoalescedMember { batch_idx: 2, off: 64 << 10, len: 64 << 10 });
        assert_eq!(
            runs[0].members[2],
            CoalescedMember { batch_idx: 3, off: 0x2_1000, len: 64 << 10 }
        );
        assert_eq!(runs[1].offset, 0x5_0000);
        assert_eq!(runs[1].span, 0x2_0000);
        assert_eq!(runs[1].members.len(), 2);
        // Piece 7 (would exceed 256 KiB span) stays solo (uncoalesced).
        assert!(runs.iter().all(|r| r.members.iter().all(|m| m.batch_idx != 7)));
    }

    #[test]
    fn drive_wait_guard_raises_from_normal_and_restores_on_drop() {
        std::thread::spawn(|| {
            use windows_sys::Win32::System::Threading::{
                GetCurrentThread, GetThreadPriority, THREAD_PRIORITY_ABOVE_NORMAL,
                THREAD_PRIORITY_BELOW_NORMAL, THREAD_PRIORITY_HIGHEST, THREAD_PRIORITY_NORMAL,
            };
            assert!(set_worker_priority(THREAD_PRIORITY_NORMAL, false));
            {
                let g = DriveWaitGuard::raise_unchecked().expect("raises from NORMAL");
                // SAFETY: pseudo-handle denotes this isolated test thread.
                assert_eq!(
                    unsafe { GetThreadPriority(GetCurrentThread()) },
                    THREAD_PRIORITY_ABOVE_NORMAL
                );
                drop(g);
            }
            assert_eq!(unsafe { GetThreadPriority(GetCurrentThread()) }, THREAD_PRIORITY_NORMAL);

            // Must not alter BELOW_NORMAL or HIGHEST (shielded) threads.
            assert!(set_worker_priority(THREAD_PRIORITY_BELOW_NORMAL, false));
            assert!(DriveWaitGuard::raise_unchecked().is_none());
            assert_eq!(
                unsafe { GetThreadPriority(GetCurrentThread()) },
                THREAD_PRIORITY_BELOW_NORMAL
            );
            assert!(set_worker_priority(THREAD_PRIORITY_HIGHEST, false));
            assert!(DriveWaitGuard::raise_unchecked().is_none());
            assert_eq!(unsafe { GetThreadPriority(GetCurrentThread()) }, THREAD_PRIORITY_HIGHEST);
            assert!(set_worker_priority(THREAD_PRIORITY_NORMAL, false));
        })
        .join()
        .unwrap();
    }

    #[test]
    fn urgent_polled_realtime_overtakes_background_without_starvation() {
        let mut lanes = test_lanes(64 << 20);
        lanes.oldest = true;
        lanes.barrier_prio = true;
        lanes.lanes.insert(0, Lane::new(-1, 16)); // class 0 (Low background)
        lanes.lanes.insert(1, Lane::new(2, 16));  // class 3 (Realtime polled)
        lanes.lanes.get_mut(&0).unwrap().clock = 123;
        lanes.lane_now[3] = 777;
        lanes.clock[3] = 50_000;

        let arr: Array = Instance::create(
            Object::new("dstorage status array", &STATUS_VTABLE),
            StatusArray::new(1, true),
        )
        .cast();
        // SAFETY: `arr` is a freshly created `StatusArray` kept alive until `release(arr)`.
        let _ = unsafe { &*arr }.state.begin(0);
        // SAFETY: `arr` is live.
        assert_eq!(unsafe { &*arr }.state.result(0, || 99), E_PENDING);

        for i in 0..4usize {
            let r0 = mem_req(
                0x100_0000 + i * 0x10_0000,
                512 << 10,
                0x800_0000,
                512 << 10,
                MEMORY_SOURCE,
                10 + i as u64,
            );
            lanes
                .lanes
                .get_mut(&0)
                .unwrap()
                .unsubmitted
                .push(Command::Read(QueuedRequest::new(r0), None));
        }
        lanes.submit(0);
        for i in 0..4usize {
            let r1 = mem_req(
                0x200_0000 + i * 0x10_0000,
                512 << 10,
                0x900_0000,
                512 << 10,
                MEMORY_SOURCE,
                20 + i as u64,
            );
            lanes
                .lanes
                .get_mut(&1)
                .unwrap()
                .unsubmitted
                .push(Command::Read(QueuedRequest::new(r1), None));
        }
        add_ref_instance(arr);
        lanes.lanes.get_mut(&1).unwrap().unsubmitted.push(Command::Status(Status {
            array: arr,
            index: 0,
            submitted: Stamp::now(),
            notice_gen: 0,
        }));
        lanes.submit(1);
        lanes.lanes.get_mut(&1).unwrap().clock = 1000;

        let overtook_before = URGENT_READS_OVERTOOK.load(Ordering::Relaxed);
        let mut tags = Vec::new();
        for _ in 0..3 {
            let job = lanes.start(false).expect("polled realtime overtakes background");
            tags.push(job.request.tag);
            assert_eq!(
                lanes.lane_now[3], 777,
                "lower-class winner clock must not pollute class-3 arrival floor"
            );
            lanes.finish(&job, Ok(()));
        }
        assert_eq!(tags, vec![20, 21, 22]);
        assert_eq!(lanes.barrier_overrides, MAX_BARRIER_OVERRIDES);
        assert!(URGENT_READS_OVERTOOK.load(Ordering::Relaxed) >= overtook_before + 3);

        // 4th start yields to the background lane so lower lanes never starve.
        let bg = lanes.start(false).expect("background turn after override cap");
        assert_eq!((bg.lane, bg.request.tag), (0, 10));
        assert_eq!(lanes.barrier_overrides, 0);
        lanes.finish(&bg, Ok(()));
        release(arr);

        // In-lane Express read behind a bulk read overtakes FIFO and increments the counter.
        let mut in_lane = test_lanes(64 << 20);
        in_lane.oldest = false;
        let bulk = mem_req(0x300_0000, 512 << 10, 0xA00_0000, 512 << 10, MEMORY_SOURCE, 30);
        let express = mem_req(0x310_0000, 32 << 10, 0xA10_0000, 32 << 10, MEMORY_SOURCE, 31);
        let lane = in_lane.lanes.get_mut(&0).unwrap();
        lane.unsubmitted.push(Command::Read(QueuedRequest::new(bulk), None));
        lane.unsubmitted.push(Command::Read(QueuedRequest::new(express), None));
        in_lane.submit(0);
        let expr_before = URGENT_READS_OVERTOOK.load(Ordering::Relaxed);
        let first = in_lane.start(false).expect("express overtakes bulk");
        assert_eq!(first.request.tag, 31);
        assert!(URGENT_READS_OVERTOOK.load(Ordering::Relaxed) >= expr_before + 1);
        in_lane.finish(&first, Ok(()));
        let second = in_lane.start(false).expect("bulk read is preserved");
        assert_eq!(second.request.tag, 30);
        in_lane.finish(&second, Ok(()));
    }

    #[test]
    fn zlib_ram_cache_try_lock_sheds_contention_without_dropping_demand_reads() {
        let cache = ZlibRamCache::new(64 << 20);
        let exe = std::env::current_exe().expect("current_exe");
        let file = std::fs::File::open(&exe).expect("open current_exe");
        let fid = store::FileId::of(exe.to_str().expect("utf8 path"), &file).expect("FileId");
        let req = Request {
            options: ZLIB,
            destination: std::ptr::null_mut(),
            _page_offset: 0,
            destination_size: 4096,
            source: std::ptr::null(),
            offset: 0,
            source_size: 1024,
            intermediate_size: 0,
            tag: 0,
            name: std::ptr::null(),
        };
        let key = ZlibKey::File(store::Key::of(&fid, &req));
        let shard_idx = cache.shard_of(&key);
        let shed_before = PREFETCH_SHED_CONTENDED.load(Ordering::Relaxed);

        let guard = cache.shards[shard_idx].lock().unwrap_or_else(|e| e.into_inner());
        assert!(!cache.contains(&key));
        assert!(matches!(cache.lookup_or_admit(&key, 4096), ZlibLookup::Skip));
        cache.insert(key, Arc::from(vec![7u8; 4096]));
        assert_eq!(cache.cached_bytes.load(Ordering::Relaxed), 0);
        assert!(
            !should_skip_zlib_cache_io(&cache, &req, Some(&fid)),
            "contended speculative cache must never skip or drop a required demand read"
        );
        assert!(PREFETCH_SHED_CONTENDED.load(Ordering::Relaxed) >= shed_before + 4);
        drop(guard);

        cache.insert(key, Arc::from(vec![7u8; 4096]));
        assert!(cache.contains(&key));
        assert!(matches!(cache.lookup_or_admit(&key, 4096), ZlibLookup::Hit(_)));
    }

    #[test]
    fn dynamic_disk_extent_seek_penalty_combines_conservatively() {
        assert_eq!(combine_extent_seek_penalties(0, []), None);
        assert_eq!(combine_extent_seek_penalties(1, [Some(false)]), Some(false));
        assert_eq!(combine_extent_seek_penalties(1, [Some(true)]), Some(true));
        assert_eq!(combine_extent_seek_penalties(2, [Some(false), Some(false)]), Some(false));
        assert_eq!(combine_extent_seek_penalties(2, [Some(false), Some(true)]), Some(true));
        assert_eq!(combine_extent_seek_penalties(2, [Some(true), None]), Some(true));
        assert_eq!(combine_extent_seek_penalties(2, [Some(false), None]), None);
        // Truncated past MAX_EXTENTS must not misclassify an uninspected HDD as SSD.
        assert_eq!(combine_extent_seek_penalties(33, std::iter::repeat_n(Some(false), 32)), None);
    }

    /// ViceRPF detours `files::CreateFileW` to redirect `.rpf` opens; `open_file`
    /// must enter through its function address rather than an inlined copy.
    /// Runs in a child process because it patches executable code in-memory.
    #[test]
    fn mod_loader_create_file_w_detour_reaches_directstorage() {
        use std::os::windows::ffi::OsStrExt;
        use windows_sys::Win32::System::Memory::{PAGE_EXECUTE_READWRITE, VirtualProtect};
        const NAME: &str = "modules::dstorage::queue_tests::mod_loader_create_file_w_detour_reaches_directstorage";
        const ALONE: &str = "LARP_TEST_OPEN_HOOK";
        if std::env::var_os(ALONE).is_none() {
            let run = std::process::Command::new(std::env::current_exe().unwrap())
                .args([NAME, "--exact"])
                .env(ALONE, "1")
                .output()
                .unwrap();
            let said = String::from_utf8_lossy(&run.stdout);
            assert!(run.status.success() && said.contains("1 passed"), "{said}");
            return;
        }
        static REBUILT: OnceLock<std::path::PathBuf> = OnceLock::new();
        extern "system" fn hooked(
            _: *const u16,
            _: u32,
            _: u32,
            _: *const c_void,
            _: u32,
            _: u32,
            _: *mut c_void,
        ) -> *mut c_void {
            use std::os::windows::io::IntoRawHandle;
            std::fs::File::open(REBUILT.get().unwrap()).unwrap().into_raw_handle()
        }
        let path = std::env::temp_dir().join(format!("larp-dstorage-orig-{}", std::process::id()));
        let rebuilt = path.with_extension("rebuilt");
        std::fs::write(&path, [1u8; 32]).unwrap();
        std::fs::write(&rebuilt, [2u8; 64]).unwrap();
        REBUILT.set(rebuilt.clone()).unwrap();

        let mut jump = [0x48, 0xB8, 0, 0, 0, 0, 0, 0, 0, 0, 0xFF, 0xE0];
        jump[2..10].copy_from_slice(&(hooked as *const () as usize).to_le_bytes());
        let at = super::super::files::CreateFileW as *const () as *mut u8;
        let mut old = 0;
        // SAFETY: isolated child test process; `CreateFileW` is non-inlined and longer than 12 bytes.
        unsafe {
            assert_ne!(VirtualProtect(at.cast(), jump.len(), PAGE_EXECUTE_READWRITE, &mut old), 0);
            std::ptr::copy_nonoverlapping(jump.as_ptr(), at, jump.len());
        }

        let wide: Vec<u16> = path.as_os_str().encode_wide().chain([0]).collect();
        let mut raw = std::ptr::null_mut();
        assert_eq!(open_file(std::ptr::null(), wide.as_ptr(), std::ptr::null(), &mut raw), 0);
        // SAFETY: exclusively owned newly created instance.
        let state = &unsafe { &*raw.cast::<Instance<File>>() }.state;
        assert_eq!(state.file.metadata().unwrap().len(), 64);
        let mut out = [0u8; 8];
        let n = std::os::windows::fs::FileExt::seek_read(&state.file, &mut out, 40).unwrap();
        assert_eq!(n, 8);
        assert_eq!(out, [2; 8]);
        release::<File>(raw.cast());
        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_file(&rebuilt);
    }
}
