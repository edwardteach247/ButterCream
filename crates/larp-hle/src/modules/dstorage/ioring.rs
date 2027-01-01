//! Windows 11 native `IoRing` v3+ DirectStorage I/O backend (`LARP_DSTORAGE_IORING`).
//!
//! Dynamically binds `kernelbase.dll` (`QueryIoRingCapabilities`, `CreateIoRing`,
//! `BuildIoRingReadFile`, `SubmitIoRing`, `PopIoRingCompletion`, `CloseIoRing`)
//! with automatic fail-closed fallback to Win32 `File::seek_read` on Windows 10,
//! older builds, or user-mode IoRing emulation (`IORING_FEATURE_UM_EMULATION`).
//!
//! Each worker thread lazily opens its own `HIORING` at `IORING_VERSION_3` (300)
//! so concurrent DirectStorage reads execute with zero cross-thread lock contention
//! and batch multi-chunk reads into a single `SubmitIoRing` kernel transition.

use std::cell::RefCell;
use std::ffi::{c_char, c_void};
use std::fs::File;
use std::io;
use std::os::windows::fs::FileExt;
use std::os::windows::io::AsRawHandle;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering, fence};

const IORING_VERSION_3: u32 = 300;
const IORING_FEATURE_UM_EMULATION: u32 = 0x0000_0001;
const IORING_REF_RAW: u32 = 0;
const IORING_REF_REGISTERED: u32 = 1;
const IOSQE_FLAGS_NONE: u32 = 0;
const MAX_REGISTERED_FILES: usize = 128;
const INFINITE: u32 = 0xFFFF_FFFF;
const S_OK: i32 = 0;
/// `HRESULT_FROM_WIN32(ERROR_HANDLE_EOF)` (`0x80070026`).
const HRESULT_EOF: i32 = 0x8007_0026_u32 as i32;
/// NTSTATUS `STATUS_END_OF_FILE` (`0xC0000011`).
const NTSTATUS_EOF: i32 = 0xC000_0011_u32 as i32;
/// `S_FALSE` (`1`) — returned by `PopIoRingCompletion` when the CQ is empty.
const S_FALSE: i32 = 1;

/// Wave B.4 / `FN2-IO.2`: True multi-op batched QD=128 ring (`128` SQ/CQ entries,
/// up to `64` concurrent SQEs per `SubmitIoRing` syscall) + 4 MiB per-worker
/// **`4 KiB`-sector-aligned** kernel-registered slab ring (`8 × 512 KiB` slabs via
/// `BuildIoRingRegisterBuffers`) supporting unbuffered sub-sector head/tail slicing
/// without per-SQE MDL lock/unlock or OS page-cache copies.
const PIPELINE_CHUNK: usize = 512 * 1024;
/// Direct zero-copy (`IORING_REF_RAW`) SQE transfer size (`4 MiB`): avoids
/// artificially chopping contiguous multi-MiB archive/store reads into `512 KiB`
/// IRPs while keeping `PIPELINE_CHUNK` (`512 KiB`) for `reg_bounce` registered slabs.
const DIRECT_IO_CHUNK: usize = 4 * 1024 * 1024;
const MAX_BATCH_SQES: usize = 64;
/// Global concurrent IoRing SQE pacing target across all dstorage worker threads
/// (BNT-218): keeps 6–8 worker streaming bursts near NVMe QD64 instead of flooding
/// Intel VMD (`iaStorVD`) with `8 * 64 = 512` simultaneous read SQEs. Always grants
/// at least 1 SQE per round so forward progress cannot stall or deadlock.
const MAX_GLOBAL_SQES: usize = 64;
static GLOBAL_SQES_INFLIGHT: AtomicUsize = AtomicUsize::new(0);

struct SqeBudgetGuard {
    n: usize,
}

impl SqeBudgetGuard {
    #[inline]
    fn acquire(want: usize) -> Self {
        let cap = want.clamp(1, MAX_BATCH_SQES);
        loop {
            let cur = GLOBAL_SQES_INFLIGHT.load(Ordering::Acquire);
            let avail = MAX_GLOBAL_SQES.saturating_sub(cur);
            let grant = avail.max(1).min(cap);
            if GLOBAL_SQES_INFLIGHT
                .compare_exchange_weak(cur, cur + grant, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
            {
                return Self { n: grant };
            }
        }
    }

    #[inline]
    fn slots(&self) -> usize {
        self.n
    }

    #[inline]
    fn shrink_to(&mut self, used: usize) {
        if used < self.n {
            let release = self.n - used;
            self.n = used;
            GLOBAL_SQES_INFLIGHT.fetch_sub(release, Ordering::Release);
        }
    }
}

impl Drop for SqeBudgetGuard {
    #[inline]
    fn drop(&mut self) {
        if self.n > 0 {
            GLOBAL_SQES_INFLIGHT.fetch_sub(self.n, Ordering::Release);
        }
    }
}
const RING_ENTRIES: u32 = 128;
const UNBUF_SLAB_ALIGN: usize = 4096;
const UNBUF_SLAB_COUNT: usize = 8;
const REG_BOUNCE_BYTES: usize = UNBUF_SLAB_COUNT * PIPELINE_CHUNK;
const CLOSED_RING_LEN: usize = 64;

const _: () = assert!(REG_BOUNCE_BYTES == 4 * 1024 * 1024);
const _: () = assert!(PIPELINE_CHUNK.is_multiple_of(UNBUF_SLAB_ALIGN));
const _: () = assert!(DIRECT_IO_CHUNK.is_multiple_of(UNBUF_SLAB_ALIGN));

type HIoRing = *mut c_void;

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct IoRingCreateFlags {
    required: u32,
    advisory: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct IoRingCapabilities {
    max_version: u32,
    max_sq_size: u32,
    max_cq_size: u32,
    feature_flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct IoRingHandleRef {
    kind: u32,
    _pad: u32,
    handle: *mut c_void,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct IoRingBufferRef {
    kind: u32,
    _pad: u32,
    address: *mut c_void,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct IoRingBufferInfo {
    address: *mut c_void,
    length: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct IoRingCqe {
    user_data: usize,
    result_code: i32,
    information: usize,
}

type QueryCapsFn = unsafe extern "system" fn(*mut IoRingCapabilities) -> i32;
type CreateFn = unsafe extern "system" fn(u32, IoRingCreateFlags, u32, u32, *mut HIoRing) -> i32;
type BuildReadFn =
    unsafe extern "system" fn(HIoRing, IoRingHandleRef, IoRingBufferRef, u32, u64, usize, u32) -> i32;
type BuildRegisterFilesFn =
    unsafe extern "system" fn(HIoRing, u32, *const *mut c_void, usize) -> i32;
type BuildRegisterBuffersFn =
    unsafe extern "system" fn(HIoRing, u32, *const IoRingBufferInfo, usize) -> i32;
type SubmitFn = unsafe extern "system" fn(HIoRing, u32, u32, *mut u32) -> i32;
type PopFn = unsafe extern "system" fn(HIoRing, *mut IoRingCqe) -> i32;
type CloseFn = unsafe extern "system" fn(HIoRing) -> i32;

#[link(name = "kernel32")]
unsafe extern "system" {
    fn GetModuleHandleW(name: *const u16) -> *mut c_void;
    fn LoadLibraryW(name: *const u16) -> *mut c_void;
    fn GetProcAddress(module: *mut c_void, name: *const c_char) -> *const c_void;
}

struct Api {
    create: CreateFn,
    build_read: BuildReadFn,
    build_register_files: Option<BuildRegisterFilesFn>,
    build_register_buffers: Option<BuildRegisterBuffersFn>,
    submit: SubmitFn,
    pop: PopFn,
    close: CloseFn,
    max_version: u32,
}

static READS_OK: AtomicU64 = AtomicU64::new(0);
static BATCH_SUBMITS_OK: AtomicU64 = AtomicU64::new(0);
static REG_READS_OK: AtomicU64 = AtomicU64::new(0);
static REG_BUF_READS_OK: AtomicU64 = AtomicU64::new(0);
static BYTES_OK: AtomicU64 = AtomicU64::new(0);
static FALLBACKS: AtomicU64 = AtomicU64::new(0);
static IORING_REGISTERED_BYTES: AtomicU64 = AtomicU64::new(0);
static IORING_UNBUF_READS: AtomicU64 = AtomicU64::new(0);
static IORING_FALLBACK_READS: AtomicU64 = AtomicU64::new(0);
static IORING_LAST_LOG: AtomicU64 = AtomicU64::new(0);
/// Set once after `mods::load_all` inspects `NtReadFile` (`FN2-IO.4`, `09-darner` `file_reads.rs`).
/// When `true`, all `IoRing` submissions fall back to synchronous Win32 `ReadFile` handles so
/// file-replacement `.asi` mods intercept every read cleanly (`0.0` overhead when `false`).
static NTREADFILE_HOOKED: AtomicBool = AtomicBool::new(false);

/// Records whether an `.asi`/`.dll` mod hooked `NtReadFile`.
pub fn set_ntreadfile_hooked(hooked: bool) {
    NTREADFILE_HOOKED.store(hooked, Ordering::Release);
}

/// Returns `true` when an `.asi`/`.dll` mod was detected hooking `NtReadFile`.
#[inline(always)]
pub fn ntreadfile_hooked() -> bool {
    NTREADFILE_HOOKED.load(Ordering::Acquire)
}

#[inline(always)]
fn effective_use_ioring(enabled: bool, hooked: bool) -> bool {
    enabled && !hooked
}

/// Stage 0 snapshot of `IoRing v3` registered unbuffered slab telemetry.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct IoRingStats {
    pub(super) ioring_registered_bytes: u64,
    pub(super) ioring_unbuf_reads: u64,
    pub(super) ioring_fallback_reads: u64,
    pub(super) reads_ok: u64,
    pub(super) batch_submits_ok: u64,
}

#[inline]
pub(super) fn stats() -> IoRingStats {
    IoRingStats {
        ioring_registered_bytes: IORING_REGISTERED_BYTES.load(Ordering::Relaxed),
        ioring_unbuf_reads: IORING_UNBUF_READS.load(Ordering::Relaxed),
        ioring_fallback_reads: IORING_FALLBACK_READS.load(Ordering::Relaxed),
        reads_ok: READS_OK.load(Ordering::Relaxed),
        batch_submits_ok: BATCH_SUBMITS_OK.load(Ordering::Relaxed),
    }
}

fn note_fallback_read() {
    FALLBACKS.fetch_add(1, Ordering::Relaxed);
    IORING_FALLBACK_READS.fetch_add(1, Ordering::Relaxed);
}

fn maybe_log_stage0() {
    let unbuf = IORING_UNBUF_READS.load(Ordering::Relaxed);
    let last = IORING_LAST_LOG.load(Ordering::Relaxed);
    if (unbuf == 1 || unbuf.saturating_sub(last) >= 512)
        && IORING_LAST_LOG
            .compare_exchange(last, unbuf, Ordering::Relaxed, Ordering::Relaxed)
            .is_ok()
    {
        tracing::info!(
            ioring_registered_bytes = IORING_REGISTERED_BYTES.load(Ordering::Relaxed),
            ioring_unbuf_reads = unbuf,
            ioring_fallback_reads = IORING_FALLBACK_READS.load(Ordering::Relaxed),
            "dstorage_io: IoRing v3 registered unbuffered slab progress"
        );
    }
}

/// Kill-switch for the `4 KiB`-aligned registered unbuffered slab ring
/// (`LARP_DSTORAGE_UNBUF_SLAB=0` disables; default ON).
pub(super) fn unbuf_slab_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = !matches!(
            std::env::var("LARP_DSTORAGE_UNBUF_SLAB").ok().as_deref().map(str::trim),
            Some("0" | "false" | "off" | "no")
        );
        tracing::info!(
            on,
            slab_align = UNBUF_SLAB_ALIGN,
            slab_bytes = REG_BOUNCE_BYTES,
            "dstorage_io: IoRing v3 unbuffered registered slab ring (LARP_DSTORAGE_UNBUF_SLAB=0 disables)"
        );
        on
    })
}

/// Sector-aligned range for `FILE_FLAG_NO_BUFFERING` reads inside a `4 KiB`-aligned slab,
/// with sub-sector `head_skip` and caller copy length `copy_len`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct UnbufSlice {
    pub(super) aligned_offset: u64,
    pub(super) aligned_len: usize,
    pub(super) head_skip: usize,
    pub(super) copy_len: usize,
}

/// Plans one sector-aligned chunk starting at logical `offset` for up to `max_slab_bytes`
/// bytes inside a `4 KiB`-aligned registered slab. Rejects non-power-of-two sectors or
/// sectors exceeding [`UNBUF_SLAB_ALIGN`].
pub(super) fn plan_unbuf_sector_slice(
    offset: u64,
    remaining: usize,
    sector: usize,
    max_slab_bytes: usize,
) -> Option<UnbufSlice> {
    if remaining == 0
        || sector < 512
        || sector > UNBUF_SLAB_ALIGN
        || !sector.is_power_of_two()
        || max_slab_bytes < sector
    {
        return None;
    }
    let mask = (sector as u64) - 1;
    let aligned_offset = offset & !mask;
    let head_skip = (offset - aligned_offset) as usize;
    let usable_slab = max_slab_bytes & !(sector - 1);
    let max_payload = usable_slab.checked_sub(head_skip)?;
    if max_payload == 0 {
        return None;
    }
    let copy_len = remaining.min(max_payload);
    let span = head_skip.checked_add(copy_len)?;
    let aligned_len = span.checked_next_multiple_of(sector)?;
    if aligned_len > usable_slab {
        return None;
    }
    aligned_offset.checked_add(aligned_len as u64)?;
    Some(UnbufSlice { aligned_offset, aligned_len, head_skip, copy_len })
}

/// Immovable `4 KiB`-aligned `4 MiB` slab buffer registered with `BuildIoRingRegisterBuffers`.
struct RegisteredSlabRing {
    ptr: std::ptr::NonNull<u8>,
    layout: std::alloc::Layout,
    registered: bool,
}

// SAFETY: Exclusively owned by a single worker `ThreadRing`; pointer stays immovable until `Drop`.
unsafe impl Send for RegisteredSlabRing {}

impl RegisteredSlabRing {
    fn alloc_zeroed() -> Option<Self> {
        let layout = std::alloc::Layout::from_size_align(REG_BOUNCE_BYTES, UNBUF_SLAB_ALIGN).ok()?;
        // SAFETY: `REG_BOUNCE_BYTES > 0` and `UNBUF_SLAB_ALIGN` is a valid power of two.
        let raw = unsafe { std::alloc::alloc_zeroed(layout) };
        let ptr = std::ptr::NonNull::new(raw)?;
        debug_assert_eq!((ptr.as_ptr() as usize) & (UNBUF_SLAB_ALIGN - 1), 0);
        Some(Self { ptr, layout, registered: false })
    }

    #[inline]
    fn as_slice(&self) -> &[u8] {
        // SAFETY: allocated with `alloc_zeroed` of `REG_BOUNCE_BYTES` and never aliased mutably while read.
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), REG_BOUNCE_BYTES) }
    }

    #[inline]
    fn as_mut_ptr(&self) -> *mut u8 {
        self.ptr.as_ptr()
    }
}

impl Drop for RegisteredSlabRing {
    fn drop(&mut self) {
        if self.registered {
            IORING_REGISTERED_BYTES.fetch_sub(REG_BOUNCE_BYTES as u64, Ordering::Relaxed);
        }
        // SAFETY: allocated with the exact same `self.layout`.
        unsafe { std::alloc::dealloc(self.ptr.as_ptr(), self.layout) };
    }
}
struct ClosedSlot {
    /// Stores `seq + 1` once `handle` is published for epoch `seq` (`0` while
    /// empty or mid-write). Verified before and after reading `handle` so
    /// readers never observe torn/in-flight slots or wrap-around overwrites.
    generation: AtomicU64,
    handle: AtomicUsize,
}

impl ClosedSlot {
    const fn new() -> Self {
        Self {
            generation: AtomicU64::new(0),
            handle: AtomicUsize::new(0),
        }
    }
}

/// Lock-free bounded ring of recently closed raw Win32 file handles (`0` = wildcard
/// full clear) so worker rings only re-register when one of THEIR registered handles
/// closed instead of wiping all registered handles on every unrelated file close.
struct ClosedHandleRing {
    epoch: AtomicU64,
    slots: [ClosedSlot; CLOSED_RING_LEN],
}

impl ClosedHandleRing {
    const fn new() -> Self {
        Self {
            epoch: AtomicU64::new(0),
            slots: [const { ClosedSlot::new() }; CLOSED_RING_LEN],
        }
    }

    #[inline(always)]
    fn epoch(&self) -> u64 {
        self.epoch.load(Ordering::Acquire)
    }

    fn record(&self, raw_handle: usize) {
        let seq = self.epoch.fetch_add(1, Ordering::AcqRel);
        let slot = &self.slots[seq as usize & (CLOSED_RING_LEN - 1)];
        slot.generation.store(0, Ordering::Relaxed);
        fence(Ordering::Release);
        slot.handle.store(raw_handle, Ordering::Relaxed);
        slot.generation.store(seq.wrapping_add(1), Ordering::Release);
    }

    /// Returns `true` if any close in `[since, now)` matches `registered`, was a
    /// wildcard (`0`), overflowed the ring, or is still mid-write / overwritten.
    fn needs_clear(&self, since: u64, now: u64, registered: &[*mut c_void]) -> bool {
        if registered.is_empty() || since == now {
            return false;
        }
        let delta = now.wrapping_sub(since);
        if delta as usize > CLOSED_RING_LEN {
            return true;
        }
        for step in 0..delta {
            let e = since.wrapping_add(step);
            let want_gen = e.wrapping_add(1);
            let slot = &self.slots[e as usize & (CLOSED_RING_LEN - 1)];
            let g1 = slot.generation.load(Ordering::Acquire);
            let h = slot.handle.load(Ordering::Relaxed);
            fence(Ordering::Acquire);
            let g2 = slot.generation.load(Ordering::Relaxed);
            if want_gen == 0
                || g1 != want_gen
                || g2 != want_gen
                || h == 0
                || registered.contains(&(h as *mut c_void))
            {
                return true;
            }
        }
        false
    }
}

static CLOSED_RING: ClosedHandleRing = ClosedHandleRing::new();

/// Whether the Win11 kernel `IoRing` v3 backend is enabled
/// (`LARP_DSTORAGE_IORING`, default ON unless `0`/`false`/`off`, or
/// `LARP_DSTORAGE_IO=win32`). Fail-closed to `File::seek_read` on Win10 /
/// user-mode emulation.
pub(super) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        if matches!(
            std::env::var("LARP_DSTORAGE_IORING").ok().as_deref(),
            Some("0" | "false" | "off")
        ) {
            return false;
        }
        if std::env::var("LARP_DSTORAGE_IO")
            .ok()
            .is_some_and(|v| v.trim().eq_ignore_ascii_case("win32"))
        {
            return false;
        }
        true
    })
}

/// Records a specific closing handle (called BEFORE closing the OS handle) so
/// only worker rings holding that handle drop their registration table.
pub(super) fn on_file_closed_handle(raw_handle: *mut c_void) {
    CLOSED_RING.record(raw_handle as usize);
}

/// Wildcard invalidation forcing worker rings to clear cached registrations.
#[allow(dead_code)]
pub(super) fn on_file_closed() {
    on_file_closed_handle(std::ptr::null_mut());
}

/// `LARP_DSTORAGE_IORING_REG`: pre-register frequently read archive file handles
/// per worker `HIORING` via `BuildIoRingRegisterFileHandles` (`IORING_REF_REGISTERED`),
/// avoiding per-SQE kernel handle table lookups. Enabled by default (`=0`/`off` disables),
/// fail-closed to `IORING_REF_RAW`.
fn register_handles_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("LARP_DSTORAGE_IORING_REG").ok().as_deref().map(str::trim),
            Some("0" | "false" | "off")
        )
    })
}

fn register_buffers_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("LARP_DSTORAGE_IORING_REG_BUFS").ok().as_deref().map(str::trim),
            Some("0" | "false" | "off")
        )
    })
}

fn api() -> Option<&'static Api> {
    static API: OnceLock<Option<Api>> = OnceLock::new();
    API.get_or_init(|| {
        const KERNELBASE: &[u16] = &[
            b'k' as u16, b'e' as u16, b'r' as u16, b'n' as u16, b'e' as u16, b'l' as u16,
            b'b' as u16, b'a' as u16, b's' as u16, b'e' as u16, b'.' as u16, b'd' as u16,
            b'l' as u16, b'l' as u16, 0,
        ];
        // SAFETY: null-terminated UTF-16 system DLL name.
        let lib = unsafe {
            let h = GetModuleHandleW(KERNELBASE.as_ptr());
            if h.is_null() { LoadLibraryW(KERNELBASE.as_ptr()) } else { h }
        };
        if lib.is_null() {
            return None;
        }
        // SAFETY: resolving documented Win11 kernelbase.dll IoRing exports.
        let query_caps = unsafe { GetProcAddress(lib, c"QueryIoRingCapabilities".as_ptr()) };
        let create = unsafe { GetProcAddress(lib, c"CreateIoRing".as_ptr()) };
        let build_read = unsafe { GetProcAddress(lib, c"BuildIoRingReadFile".as_ptr()) };
        let build_reg_files = unsafe { GetProcAddress(lib, c"BuildIoRingRegisterFileHandles".as_ptr()) };
        let build_reg_bufs = unsafe { GetProcAddress(lib, c"BuildIoRingRegisterBuffers".as_ptr()) };
        let submit = unsafe { GetProcAddress(lib, c"SubmitIoRing".as_ptr()) };
        let pop = unsafe { GetProcAddress(lib, c"PopIoRingCompletion".as_ptr()) };
        let close = unsafe { GetProcAddress(lib, c"CloseIoRing".as_ptr()) };
        if [query_caps, create, build_read, submit, pop, close].iter().any(|p| p.is_null()) {
            tracing::warn!("dstorage: kernelbase.dll lacks IoRing v3 exports; falling back to Win32 handles");
            return None;
        }
        // SAFETY: signatures verified against Windows SDK 10.0.26100 ioringapi.h.
        let query_caps: QueryCapsFn = unsafe { std::mem::transmute(query_caps) };
        let mut caps = IoRingCapabilities::default();
        let hr = unsafe { query_caps(&mut caps) };
        if hr < 0 || caps.max_version < IORING_VERSION_3 || (caps.feature_flags & IORING_FEATURE_UM_EMULATION) != 0 {
            tracing::warn!(
                hr = format_args!("{hr:#010x}"),
                max_version = caps.max_version,
                feature_flags = format_args!("{:#x}", caps.feature_flags),
                "dstorage: native kernel IoRing v3 unavailable; falling back to Win32 handles"
            );
            return None;
        }
        let build_register_files = (!build_reg_files.is_null()).then(|| {
            // SAFETY: non-null export matching ioringapi.h `BuildIoRingRegisterFileHandles`.
            unsafe { std::mem::transmute::<*const c_void, BuildRegisterFilesFn>(build_reg_files) }
        });
        let build_register_buffers = (!build_reg_bufs.is_null()).then(|| {
            // SAFETY: non-null export matching ioringapi.h `BuildIoRingRegisterBuffers`.
            unsafe { std::mem::transmute::<*const c_void, BuildRegisterBuffersFn>(build_reg_bufs) }
        });
        tracing::info!(
            max_version = caps.max_version,
            max_sq = caps.max_sq_size,
            max_cq = caps.max_cq_size,
            qd = RING_ENTRIES,
            feature_flags = format_args!("{:#x}", caps.feature_flags),
            register_files = build_register_files.is_some() && register_handles_on(),
            register_buffers = build_register_buffers.is_some() && register_buffers_on(),
            "dstorage: Win11 kernel IoRing v3 initialized (LARP_DSTORAGE_IORING)"
        );
        Some(Api {
            // SAFETY: non-null exports matching ioringapi.h.
            create: unsafe { std::mem::transmute(create) },
            build_read: unsafe { std::mem::transmute(build_read) },
            build_register_files,
            build_register_buffers,
            submit: unsafe { std::mem::transmute(submit) },
            pop: unsafe { std::mem::transmute(pop) },
            close: unsafe { std::mem::transmute(close) },
            max_version: caps.max_version,
        })
    })
    .as_ref()
}

/// Whether native kernel IoRing v3 is available on this OS.
#[cfg(test)]
pub(super) fn available() -> bool {
    api().is_some()
}

struct ThreadRing {
    handle: HIoRing,
    api: &'static Api,
    registered_files: Vec<*mut c_void>,
    reg_epoch: u64,
    reg_disabled: bool,
    /// Pre-registered `4 KiB`-sector-aligned kernel slab ring (`BufferIndex = 0`, 4 MiB = 8 × 512 KiB)
    /// avoiding per-SQE kernel MDL lock/unlock for both unbuffered and small buffered reads.
    reg_bounce: Option<RegisteredSlabRing>,
}

impl ThreadRing {
    fn try_register_bounce(&mut self) {
        if !register_buffers_on() {
            return;
        }
        let Some(reg_bufs) = self.api.build_register_buffers else {
            return;
        };
        let Some(mut slab) = RegisteredSlabRing::alloc_zeroed() else {
            return;
        };
        let info = IoRingBufferInfo {
            address: slab.as_mut_ptr().cast::<c_void>(),
            length: REG_BOUNCE_BYTES as u32,
            _pad: 0,
        };
        // SAFETY: `slab` stays allocated and immovable (4 KiB aligned) for the entire ring lifetime.
        let hr = unsafe { reg_bufs(self.handle, 1, &info, 0xFFFF_0003) };
        if hr < 0 {
            return;
        }
        let mut submitted = 0u32;
        if unsafe { (self.api.submit)(self.handle, 1, INFINITE, &mut submitted) } < 0 {
            return;
        }
        let mut cqe = IoRingCqe::default();
        loop {
            let phr = unsafe { (self.api.pop)(self.handle, &mut cqe) };
            if phr == S_FALSE {
                let mut dummy = 0u32;
                if unsafe { (self.api.submit)(self.handle, 1, INFINITE, &mut dummy) } < 0 {
                    return;
                }
                continue;
            }
            if phr >= 0 && cqe.result_code == S_OK {
                slab.registered = true;
                IORING_REGISTERED_BYTES.fetch_add(REG_BOUNCE_BYTES as u64, Ordering::Relaxed);
                self.reg_bounce = Some(slab);
            }
            return;
        }
    }
    /// Submits a single synchronous handle-registration update (unregistering prior
    /// table first if non-empty) and drains its CQE.
    fn sync_register(&mut self, reg_fn: BuildRegisterFilesFn, had_prev: bool) -> bool {
        let mut expected = 0u32;
        if had_prev {
            // SAFETY: count=0 + null unregisters prior table per Win11 ioringapi.h.
            let hr = unsafe { reg_fn(self.handle, 0, std::ptr::null(), 0xFFFF_0001) };
            if hr < 0 {
                return false;
            }
            expected += 1;
        }
        if !self.registered_files.is_empty() {
            // SAFETY: slice pointer stays valid until SubmitIoRing + CQE drain finish.
            let hr = unsafe {
                reg_fn(
                    self.handle,
                    self.registered_files.len() as u32,
                    self.registered_files.as_ptr(),
                    0xFFFF_0002,
                )
            };
            if hr < 0 {
                return false;
            }
            expected += 1;
        }
        if expected == 0 {
            return true;
        }
        let mut submitted = 0u32;
        // SAFETY: wait for all registration SQEs to complete before returning.
        let shr = unsafe { (self.api.submit)(self.handle, expected, INFINITE, &mut submitted) };
        if shr < 0 {
            return false;
        }
        let mut ok = true;
        for _ in 0..expected {
            let mut cqe = IoRingCqe::default();
            loop {
                let phr = unsafe { (self.api.pop)(self.handle, &mut cqe) };
                if phr == S_FALSE {
                    let mut dummy = 0u32;
                    if unsafe { (self.api.submit)(self.handle, 1, INFINITE, &mut dummy) } < 0 {
                        return false;
                    }
                    continue;
                }
                if phr < 0 || cqe.result_code != S_OK {
                    ok = false;
                }
                break;
            }
        }
        ok
    }

    fn clear_registered(&mut self) {
        if let Some(reg_fn) = self.api.build_register_files
            && !self.registered_files.is_empty()
        {
            self.registered_files.clear();
            let _ = self.sync_register(reg_fn, true);
        } else {
            self.registered_files.clear();
        }
    }

    fn handle_ref(&mut self, raw_handle: *mut c_void, use_reg: bool) -> (IoRingHandleRef, bool) {
        let raw = IoRingHandleRef {
            kind: IORING_REF_RAW,
            _pad: 0,
            handle: raw_handle,
        };
        if !use_reg || self.reg_disabled {
            return (raw, false);
        }
        let Some(reg_fn) = self.api.build_register_files else {
            return (raw, false);
        };
        let epoch = CLOSED_RING.epoch();
        if self.reg_epoch != epoch {
            if CLOSED_RING.needs_clear(self.reg_epoch, epoch, &self.registered_files) {
                self.clear_registered();
            }
            self.reg_epoch = epoch;
        }
        if let Some(idx) = self.registered_files.iter().position(|&h| h == raw_handle) {
            return (
                IoRingHandleRef {
                    kind: IORING_REF_REGISTERED,
                    _pad: 0,
                    handle: idx as *mut c_void,
                },
                true,
            );
        }
        if self.registered_files.len() >= MAX_REGISTERED_FILES {
            return (raw, false);
        }
        let had_prev = !self.registered_files.is_empty();
        let idx = self.registered_files.len();
        self.registered_files.push(raw_handle);
        if self.sync_register(reg_fn, had_prev) {
            (
                IoRingHandleRef {
                    kind: IORING_REF_REGISTERED,
                    _pad: 0,
                    handle: idx as *mut c_void,
                },
                true,
            )
        } else {
            self.registered_files.pop();
            self.reg_disabled = true;
            (raw, false)
        }
    }
}

impl Drop for ThreadRing {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            // SAFETY: handle created by `CreateIoRing` and owned solely by this thread.
            unsafe { (self.api.close)(self.handle) };
        }
    }
}

thread_local! {
    static RING: RefCell<Option<Option<ThreadRing>>> = const { RefCell::new(None) };
}

fn with_ring<R>(f: impl FnOnce(&mut ThreadRing) -> R) -> Option<R> {
    RING.with(|cell| {
        let mut slot = cell.borrow_mut();
        if slot.is_none() {
            let created = api().and_then(|api| {
                let mut handle: HIoRing = std::ptr::null_mut();
                // SAFETY: valid version >= IORING_VERSION_3, zero flags, 64 SQ/CQ entries.
                let hr = unsafe {
                    (api.create)(
                        IORING_VERSION_3,
                        IoRingCreateFlags::default(),
                        RING_ENTRIES,
                        RING_ENTRIES,
                        &mut handle,
                    )
                };
                if hr >= 0 && !handle.is_null() {
                    let mut tr = ThreadRing {
                        handle,
                        api,
                        registered_files: Vec::new(),
                        reg_epoch: CLOSED_RING.epoch(),
                        reg_disabled: false,
                        reg_bounce: None,
                    };
                    tr.try_register_bounce();
                    Some(tr)
                } else {
                    static WARNED: AtomicBool = AtomicBool::new(false);
                    if !WARNED.swap(true, Ordering::Relaxed) {
                        tracing::warn!(
                            hr = format_args!("{hr:#010x}"),
                            max_version = api.max_version,
                            "dstorage: CreateIoRing(v3) failed; falling back to Win32"
                        );
                    }
                    None
                }
            });
            *slot = Some(created);
        }
        slot.as_mut().and_then(|opt| opt.as_mut()).map(f)
    })
}

/// Reads `out` starting at `offset` via Win11 kernel `IoRing` v3, falling back
/// transparently to `File::seek_read` if IoRing is unavailable.
#[allow(dead_code)]
pub(super) fn read(file: &File, out: &mut [u8], offset: u64) -> io::Result<usize> {
    read_with_reg(file, file, out, offset, register_handles_on())
}

/// Reads `out` starting at `offset` via Win11 kernel `IoRing` v3 using `ioring_file`
/// (which may be opened with `FILE_FLAG_OVERLAPPED` so concurrent workers do not
/// serialize on Windows kernel `FILE_OBJECT->Lock`), falling back to `fallback_file.seek_read`
/// (a synchronous handle) if IoRing is unavailable or returns an error.
pub(super) fn read_with_fallback(
    ioring_file: &File,
    fallback_file: &File,
    out: &mut [u8],
    offset: u64,
) -> io::Result<usize> {
    read_with_reg(ioring_file, fallback_file, out, offset, register_handles_on())
}

/// Reads `out` starting at logical `offset` from a `FILE_FLAG_NO_BUFFERING` handle through
/// the worker's `4 KiB`-aligned registered slab ring with sub-sector head/tail slicing,
/// bypassing OS page-cache copies. Falls back transparently to buffered `fallback_file.seek_read`.
pub(super) fn read_unbuf_slab(
    unbuf_file: &File,
    fallback_file: &File,
    out: &mut [u8],
    offset: u64,
    sector: usize,
) -> io::Result<usize> {
    read_unbuf_slab_inner(unbuf_file, fallback_file, out, offset, sector, ntreadfile_hooked())
}

fn read_unbuf_slab_inner(
    unbuf_file: &File,
    fallback_file: &File,
    out: &mut [u8],
    offset: u64,
    sector: usize,
    hooked: bool,
) -> io::Result<usize> {
    if out.is_empty() {
        return Ok(0);
    }
    if hooked
        || !unbuf_slab_on()
        || sector < 512
        || sector > UNBUF_SLAB_ALIGN
        || !sector.is_power_of_two()
    {
        note_fallback_read();
        return fallback_file.seek_read(out, offset);
    }
    let use_reg = register_handles_on();
    let Some(res) = with_ring(|ring| read_unbuf_slab_on_ring(ring, unbuf_file, out, offset, sector, use_reg))
    else {
        note_fallback_read();
        return fallback_file.seek_read(out, offset);
    };
    match res {
        Ok((n, used_reg)) => {
            READS_OK.fetch_add(1, Ordering::Relaxed);
            IORING_UNBUF_READS.fetch_add(1, Ordering::Relaxed);
            REG_BUF_READS_OK.fetch_add(1, Ordering::Relaxed);
            if used_reg {
                REG_READS_OK.fetch_add(1, Ordering::Relaxed);
            }
            BYTES_OK.fetch_add(n as u64, Ordering::Relaxed);
            maybe_log_stage0();
            Ok(n)
        }
        Err(_) => {
            note_fallback_read();
            fallback_file.seek_read(out, offset)
        }
    }
}

fn read_unbuf_slab_on_ring(
    ring: &mut ThreadRing,
    unbuf_file: &File,
    out: &mut [u8],
    offset: u64,
    sector: usize,
    use_reg: bool,
) -> io::Result<(usize, bool)> {
    if ring.reg_bounce.is_none() {
        return Err(io::Error::from_raw_os_error(50)); // ERROR_NOT_SUPPORTED -> fallback
    }
    let raw_handle = unbuf_file.as_raw_handle().cast::<c_void>();
    let (file_ref, used_reg) = ring.handle_ref(raw_handle, use_reg);

    let mut done = 0usize;
    while done < out.len() {
        let mut slices = [UnbufSlice { aligned_offset: 0, aligned_len: 0, head_skip: 0, copy_len: 0 }; UNBUF_SLAB_COUNT];
        let mut out_offs = [0usize; UNBUF_SLAB_COUNT];
        let mut count = 0usize;
        let mut cursor = done;
        while cursor < out.len() && count < UNBUF_SLAB_COUNT {
            let Some(sl) = plan_unbuf_sector_slice(offset + cursor as u64, out.len() - cursor, sector, PIPELINE_CHUNK)
            else {
                if count == 0 {
                    return Err(io::Error::from_raw_os_error(87));
                }
                break;
            };
            let slab_off = count * PIPELINE_CHUNK;
            let buf_ref = IoRingBufferRef {
                kind: IORING_REF_REGISTERED,
                _pad: 0,
                address: (slab_off << 32) as *mut c_void,
            };
            let hr = unsafe {
                (ring.api.build_read)(
                    ring.handle,
                    file_ref,
                    buf_ref,
                    sl.aligned_len as u32,
                    sl.aligned_offset,
                    count + 1,
                    IOSQE_FLAGS_NONE,
                )
            };
            if hr < 0 {
                if count == 0 {
                    if used_reg {
                        ring.clear_registered();
                    }
                    return Err(io::Error::from_raw_os_error(hr));
                }
                break;
            }
            slices[count] = sl;
            out_offs[count] = cursor;
            cursor += sl.copy_len;
            count += 1;
        }

        let _io_guard = super::shield::DiskIoGuard::enter();
        let mut submitted = 0u32;
        let hr = unsafe { (ring.api.submit)(ring.handle, count as u32, INFINITE, &mut submitted) };
        if hr < 0 {
            if used_reg {
                ring.clear_registered();
            }
            return Err(io::Error::from_raw_os_error(hr));
        }

        let mut got = [0usize; UNBUF_SLAB_COUNT];
        let mut first_err: Option<i32> = None;
        let mut popped = 0usize;
        while popped < count {
            let mut cqe = IoRingCqe::default();
            let phr = unsafe { (ring.api.pop)(ring.handle, &mut cqe) };
            if phr == S_FALSE {
                let mut dummy = 0u32;
                let whr = unsafe {
                    (ring.api.submit)(ring.handle, (count - popped) as u32, INFINITE, &mut dummy)
                };
                if whr < 0 {
                    if used_reg {
                        ring.clear_registered();
                    }
                    return Err(io::Error::from_raw_os_error(whr));
                }
                continue;
            }
            if phr < 0 {
                if used_reg {
                    ring.clear_registered();
                }
                return Err(io::Error::from_raw_os_error(phr));
            }
            popped += 1;
            let idx = cqe.user_data.saturating_sub(1);
            if idx < count {
                if cqe.result_code == S_OK {
                    got[idx] = cqe.information;
                } else if cqe.result_code == HRESULT_EOF || cqe.result_code == NTSTATUS_EOF {
                    got[idx] = 0;
                } else if first_err.is_none() {
                    first_err = Some(cqe.result_code);
                }
            }
        }
        if let Some(err) = first_err {
            if used_reg {
                ring.clear_registered();
            }
            return Err(io::Error::from_raw_os_error(err));
        }

        let slab_bytes = ring.reg_bounce.as_ref().unwrap().as_slice();
        let mut eof = false;
        for i in 0..count {
            let sl = slices[i];
            let slab_off = i * PIPELINE_CHUNK;
            let avail = got[i].saturating_sub(sl.head_skip).min(sl.copy_len);
            if avail > 0 {
                let src_start = slab_off + sl.head_skip;
                out[out_offs[i]..out_offs[i] + avail]
                    .copy_from_slice(&slab_bytes[src_start..src_start + avail]);
            }
            done += avail;
            if avail < sl.copy_len {
                eof = true;
                break;
            }
        }
        if eof {
            break;
        }
    }
    Ok((done, used_reg))
}

fn read_with_reg(
    ioring_file: &File,
    fallback_file: &File,
    out: &mut [u8],
    offset: u64,
    use_reg: bool,
) -> io::Result<usize> {
    read_with_reg_inner(ioring_file, fallback_file, out, offset, use_reg, ntreadfile_hooked())
}

fn read_with_reg_inner(
    ioring_file: &File,
    fallback_file: &File,
    out: &mut [u8],
    offset: u64,
    use_reg: bool,
    hooked: bool,
) -> io::Result<usize> {
    if out.is_empty() {
        return Ok(0);
    }
    if hooked {
        note_fallback_read();
        return fallback_file.seek_read(out, offset);
    }
    let Some(res) = with_ring(|ring| read_on_ring(ring, ioring_file, out, offset, use_reg)) else {
        note_fallback_read();
        return fallback_file.seek_read(out, offset);
    };
    match res {
        Ok((n, used_reg)) => {
            READS_OK.fetch_add(1, Ordering::Relaxed);
            if used_reg {
                REG_READS_OK.fetch_add(1, Ordering::Relaxed);
            }
            BYTES_OK.fetch_add(n as u64, Ordering::Relaxed);
            Ok(n)
        }
        Err(_) => {
            note_fallback_read();
            fallback_file.seek_read(out, offset)
        }
    }
}

fn read_on_ring(
    ring: &mut ThreadRing,
    file: &File,
    out: &mut [u8],
    offset: u64,
    use_reg: bool,
) -> io::Result<(usize, bool)> {
    let raw_handle = file.as_raw_handle().cast::<c_void>();
    let (file_ref, used_reg) = ring.handle_ref(raw_handle, use_reg);

    // V3-2.9: Only bounce small reads (`<= 64 KiB`) through `reg_bounce` where skipping
    // kernel MDL lock/unlock wins over a memcpy; larger reads DMA directly into `out` via
    // `IORING_REF_RAW` with zero intermediate copy!
    const REG_BOUNCE_SMALL_MAX: usize = 64 * 1024;
    let use_reg_buf = ring.reg_bounce.is_some() && out.len() <= REG_BOUNCE_SMALL_MAX;

    // Submit up to MAX_BATCH_SQES pipelined chunks per SubmitIoRing syscall.
    // Direct `IORING_REF_RAW` reads issue contiguous 4 MiB SQEs (8x fewer NVMe IRPs
    // than 512 KiB splits); registered-bounce reads remain capped to `PIPELINE_CHUNK`.
    let max_chunk = if use_reg_buf { PIPELINE_CHUNK } else { DIRECT_IO_CHUNK };
    let mut done = 0usize;
    while done < out.len() {
        let mut sqe_guard = SqeBudgetGuard::acquire(MAX_BATCH_SQES);
        let round_cap = sqe_guard.slots();
        let mut batch_chunks: [(usize, usize); MAX_BATCH_SQES] = [(0, 0); MAX_BATCH_SQES];
        let mut count = 0usize;
        let mut cursor = done;
        while cursor < out.len() && count < round_cap {
            let chunk_len = (out.len() - cursor).min(max_chunk);
            let buf_ref = if use_reg_buf {
                // `IORING_REGISTERED_BUFFER { BufferIndex: 0, Offset: cursor as u32 }`
                // packed in little-endian x64 union slot (low u32 = BufferIndex, high u32 = Offset).
                IoRingBufferRef {
                    kind: IORING_REF_REGISTERED,
                    _pad: 0,
                    address: ((cursor as usize) << 32) as *mut c_void,
                }
            } else {
                IoRingBufferRef {
                    kind: IORING_REF_RAW,
                    _pad: 0,
                    // SAFETY: `cursor < out.len()`, disjoint slice inside `out` kept alive until all CQEs pop.
                    address: unsafe { out.as_mut_ptr().add(cursor) }.cast::<c_void>(),
                }
            };
            let hr = unsafe {
                (ring.api.build_read)(
                    ring.handle,
                    file_ref,
                    buf_ref,
                    chunk_len as u32,
                    offset + cursor as u64,
                    count + 1,
                    IOSQE_FLAGS_NONE,
                )
            };
            if hr < 0 {
                if count == 0 {
                    if used_reg {
                        ring.clear_registered();
                    }
                    return Err(io::Error::from_raw_os_error(hr));
                }
                break;
            }
            batch_chunks[count] = (cursor, chunk_len);
            cursor += chunk_len;
            count += 1;
        }

        sqe_guard.shrink_to(count);
        let _io_guard = super::shield::DiskIoGuard::enter();
        let mut submitted = 0u32;
        // SAFETY: wait for all `count` queued operations before returning so `out` stays valid.
        let hr = unsafe { (ring.api.submit)(ring.handle, count as u32, INFINITE, &mut submitted) };
        if hr < 0 {
            if used_reg {
                ring.clear_registered();
            }
            return Err(io::Error::from_raw_os_error(hr));
        }

        // Drain all `count` CQEs in order of their `user_data` slot.
        let mut got = [0usize; MAX_BATCH_SQES];
        let mut first_err: Option<i32> = None;
        let mut popped = 0usize;
        while popped < count {
            let mut cqe = IoRingCqe::default();
            // SAFETY: valid ring handle and output CQE struct.
            let phr = unsafe { (ring.api.pop)(ring.handle, &mut cqe) };
            if phr == S_FALSE {
                let mut dummy = 0u32;
                let whr = unsafe {
                    (ring.api.submit)(ring.handle, (count - popped) as u32, INFINITE, &mut dummy)
                };
                if whr < 0 {
                    if used_reg {
                        ring.clear_registered();
                    }
                    return Err(io::Error::from_raw_os_error(whr));
                }
                continue;
            }
            if phr < 0 {
                if used_reg {
                    ring.clear_registered();
                }
                return Err(io::Error::from_raw_os_error(phr));
            }
            popped += 1;
            let idx = cqe.user_data.saturating_sub(1);
            if idx < count {
                if cqe.result_code == S_OK {
                    got[idx] = cqe.information;
                } else if cqe.result_code == HRESULT_EOF || cqe.result_code == NTSTATUS_EOF {
                    got[idx] = 0;
                } else if first_err.is_none() {
                    first_err = Some(cqe.result_code);
                }
            }
        }
        if let Some(err) = first_err {
            if used_reg {
                ring.clear_registered();
            }
            return Err(io::Error::from_raw_os_error(err));
        }

        // Advance sequentially; stop at first short/EOF chunk.
        let mut eof = false;
        for i in 0..count {
            let (chunk_off, expected) = batch_chunks[i];
            let n = got[i];
            if use_reg_buf && n > 0 {
                if let Some(bounce) = ring.reg_bounce.as_ref() {
                    let bslice = bounce.as_slice();
                    out[chunk_off..chunk_off + n].copy_from_slice(&bslice[chunk_off..chunk_off + n]);
                }
            }
            done += n;
            if n < expected {
                eof = true;
                break;
            }
        }
        if eof {
            break;
        }
    }
    if use_reg_buf {
        REG_BUF_READS_OK.fetch_add(1, Ordering::Relaxed);
    }
    Ok((done, used_reg))
}

/// One file read inside a true multi-op concurrent [`read_batch`] submission.
pub(super) struct BatchReadOp<'a> {
    pub(super) ioring_file: &'a File,
    pub(super) fallback_file: &'a File,
    pub(super) offset: u64,
    pub(super) out: &'a mut [u8],
    /// When `true`, bypass `reg_bounce` and DMA straight into `out` via `IORING_REF_RAW`
    /// (`V3-2.9` zero-copy transient mip buffers & large reads).
    pub(super) zero_copy: bool,
    /// When `Some(sector)`, route through the `4 KiB`-aligned registered slab ring
    /// with sub-sector head/tail slicing for `FILE_FLAG_NO_BUFFERING` handles.
    pub(super) unbuf_sector: Option<usize>,
    pub(super) done: usize,
    pub(super) err: Option<io::Error>,
}

/// Submits up to `MAX_BATCH_SQES` (64) concurrent file read SQEs across
/// multiple distinct DirectStorage requests in a SINGLE `SubmitIoRing` syscall
/// per round (true NVMe QD=16–32 per worker, QD=64–128 process-wide!).
pub(super) fn read_batch(ops: &mut [BatchReadOp<'_>]) {
    read_batch_inner(ops, ntreadfile_hooked());
}

fn read_batch_inner(ops: &mut [BatchReadOp<'_>], hooked: bool) {
    if ops.is_empty() {
        return;
    }
    if hooked {
        for op in ops.iter_mut() {
            note_fallback_read();
            fallback_read_op(op);
        }
        return;
    }
    if ops.len() == 1 {
        let op = &mut ops[0];
        if op.out.is_empty() {
            return;
        }
        let mut done = 0usize;
        while done < op.out.len() {
            match read_with_fallback(op.ioring_file, op.fallback_file, &mut op.out[done..], op.offset + done as u64) {
                Ok(0) => break,
                Ok(n) => done += n,
                Err(e) => {
                    op.err = Some(e);
                    break;
                }
            }
        }
        op.done = done;
        return;
    }
    let use_reg = register_handles_on();
    if with_ring(|ring| read_batch_on_ring(ring, ops, use_reg)).is_none() {
        for op in ops.iter_mut() {
            note_fallback_read();
            fallback_read_op(op);
        }
    }
}

fn fallback_read_op(op: &mut BatchReadOp<'_>) {
    while op.done < op.out.len() {
        match op.fallback_file.seek_read(&mut op.out[op.done..], op.offset + op.done as u64) {
            Ok(0) => break,
            Ok(n) => op.done += n,
            Err(e) => {
                op.err = Some(e);
                break;
            }
        }
    }
}

#[derive(Clone, Copy, Default)]
struct BatchSqe {
    op_idx: usize,
    op_off: usize,
    chunk_len: usize,
    /// `Some(offset)` inside `ring.reg_bounce` when `IORING_REF_REGISTERED` was used.
    bounce_off: Option<usize>,
    /// Sub-sector head skip when `unbuf_sector` slab slicing was used.
    head_skip: usize,
    /// Logical caller byte count to copy from the slab after CQE returns.
    copy_len: usize,
    /// Whether this SQE used an unbuffered registered slab slice.
    is_unbuf_slab: bool,
}

fn read_batch_on_ring(ring: &mut ThreadRing, ops: &mut [BatchReadOp<'_>], use_reg: bool) {
    let n_ops = ops.len();
    let mut eof = vec![false; n_ops];
    let mut need_fallback = vec![false; n_ops];
    let mut file_refs: Vec<(IoRingHandleRef, bool)> = Vec::with_capacity(n_ops);

    loop {
        // Resolve all registered file handles BEFORE building any read SQEs so
        // `sync_register` never interleaves with queued read SQEs.
        file_refs.clear();
        let mut any_pending = false;
        let mut any_used_reg = false;
        for (i, op) in ops.iter().enumerate() {
            if !eof[i] && !need_fallback[i] && op.err.is_none() && op.done < op.out.len() {
                let raw = op.ioring_file.as_raw_handle().cast::<c_void>();
                let (fref, ureg) = ring.handle_ref(raw, use_reg);
                any_used_reg |= ureg;
                file_refs.push((fref, ureg));
                any_pending = true;
            } else {
                file_refs.push((
                    IoRingHandleRef {
                        kind: IORING_REF_RAW,
                        _pad: 0,
                        handle: std::ptr::null_mut(),
                    },
                    false,
                ));
            }
        }
        if !any_pending {
            break;
        }

        let has_reg_bounce = ring.reg_bounce.is_some();
        let slab_on = unbuf_slab_on();
        let mut reg_cursor = 0usize;
        let mut sqes = [BatchSqe::default(); MAX_BATCH_SQES];
        let mut sqe_count = 0usize;
        let mut used_reg_buf_round = false;
        let mut used_unbuf_slab_round = false;

        // Pack up to the global-budgeted SQE cap (bounded near QD64 across all workers; BNT-218).
        let mut sqe_guard = SqeBudgetGuard::acquire(MAX_BATCH_SQES);
        let round_cap = sqe_guard.slots();
        'pack: for (op_idx, op) in ops.iter_mut().enumerate() {
            if eof[op_idx] || need_fallback[op_idx] || op.err.is_some() || op.done >= op.out.len() {
                continue;
            }
            let (file_ref, _) = file_refs[op_idx];
            let mut cursor = op.done;
            while cursor < op.out.len() {
                if sqe_count >= round_cap {
                    break 'pack;
                }
                let remaining = op.out.len() - cursor;
                let mut chunk_len = remaining.min(DIRECT_IO_CHUNK);
                let mut file_off = op.offset + cursor as u64;
                let mut head_skip = 0usize;
                let mut copy_len = chunk_len;
                let mut is_unbuf_slab = false;
                let mut bounce_off = None;

                if let Some(sector) = op.unbuf_sector {
                    let slab_aligned = reg_cursor.next_multiple_of(UNBUF_SLAB_ALIGN);
                    let slab_avail = REG_BOUNCE_BYTES.saturating_sub(slab_aligned).min(PIPELINE_CHUNK);
                    if slab_on
                        && has_reg_bounce
                        && slab_avail >= sector
                        && let Some(sl) =
                            plan_unbuf_sector_slice(file_off, remaining, sector, slab_avail)
                    {
                        bounce_off = Some(slab_aligned);
                        reg_cursor = slab_aligned + sl.aligned_len.next_multiple_of(UNBUF_SLAB_ALIGN);
                        file_off = sl.aligned_offset;
                        chunk_len = sl.aligned_len;
                        head_skip = sl.head_skip;
                        copy_len = sl.copy_len;
                        is_unbuf_slab = true;
                        used_reg_buf_round = true;
                        used_unbuf_slab_round = true;
                    }
                } else {
                    const REG_BOUNCE_SMALL_MAX: usize = 64 * 1024;
                    if !op.zero_copy
                        && has_reg_bounce
                        && remaining <= REG_BOUNCE_SMALL_MAX
                        && reg_cursor + remaining <= REG_BOUNCE_BYTES
                    {
                        chunk_len = remaining;
                        copy_len = remaining;
                        bounce_off = Some(reg_cursor);
                        reg_cursor += remaining;
                        used_reg_buf_round = true;
                    }
                }
                let buf_ref = match bounce_off {
                    Some(off) => IoRingBufferRef {
                        kind: IORING_REF_REGISTERED,
                        _pad: 0,
                        address: ((off) << 32) as *mut c_void,
                    },
                    None => IoRingBufferRef {
                        kind: IORING_REF_RAW,
                        _pad: 0,
                        // SAFETY: disjoint slice inside `op.out`, kept valid until all CQEs drain.
                        address: unsafe { op.out.as_mut_ptr().add(cursor) }.cast::<c_void>(),
                    },
                };
                let hr = unsafe {
                    (ring.api.build_read)(
                        ring.handle,
                        file_ref,
                        buf_ref,
                        chunk_len as u32,
                        file_off,
                        sqe_count + 1,
                        IOSQE_FLAGS_NONE,
                    )
                };
                if hr < 0 {
                    if sqe_count == 0 {
                        if any_used_reg {
                            ring.clear_registered();
                        }
                        need_fallback[op_idx] = true;
                        break;
                    }
                    break 'pack;
                }
                sqes[sqe_count] = BatchSqe {
                    op_idx,
                    op_off: cursor,
                    chunk_len,
                    bounce_off,
                    head_skip,
                    copy_len,
                    is_unbuf_slab,
                };
                sqe_count += 1;
                cursor += copy_len;
            }
        }

        if sqe_count == 0 {
            continue;
        }

        sqe_guard.shrink_to(sqe_count);
        let _io_guard = super::shield::DiskIoGuard::enter();
        let mut submitted = 0u32;
        // SAFETY: submit ALL `sqe_count` reads concurrently in ONE kernel transition and wait for all CQEs.
        let shr = unsafe { (ring.api.submit)(ring.handle, sqe_count as u32, INFINITE, &mut submitted) };
        if shr < 0 {
            if any_used_reg {
                ring.clear_registered();
            }
            for s in &sqes[..sqe_count] {
                need_fallback[s.op_idx] = true;
            }
            continue;
        }
        BATCH_SUBMITS_OK.fetch_add(1, Ordering::Relaxed);

        let mut cqe_res = [(0i32, 0usize); MAX_BATCH_SQES];
        let mut popped = 0usize;
        let mut pop_failed = false;
        while popped < sqe_count {
            let mut cqe = IoRingCqe::default();
            let phr = unsafe { (ring.api.pop)(ring.handle, &mut cqe) };
            if phr == S_FALSE {
                let mut dummy = 0u32;
                let whr = unsafe {
                    (ring.api.submit)(ring.handle, (sqe_count - popped) as u32, INFINITE, &mut dummy)
                };
                if whr < 0 {
                    pop_failed = true;
                    break;
                }
                continue;
            }
            if phr < 0 {
                pop_failed = true;
                break;
            }
            popped += 1;
            let idx = cqe.user_data.saturating_sub(1);
            if idx < sqe_count {
                cqe_res[idx] = (cqe.result_code, cqe.information);
            }
        }
        if pop_failed {
            if any_used_reg {
                ring.clear_registered();
            }
            for s in &sqes[..sqe_count] {
                need_fallback[s.op_idx] = true;
            }
            continue;
        }

        let mut saw_error = false;
        let mut bytes_round = 0u64;
        for i in 0..sqe_count {
            let s = sqes[i];
            if eof[s.op_idx] || need_fallback[s.op_idx] {
                continue;
            }
            let (code, info) = cqe_res[i];
            if code == S_OK {
                if info > 0 {
                    if let Some(boff) = s.bounce_off {
                        if let Some(bounce) = ring.reg_bounce.as_ref() {
                            let bslice = bounce.as_slice();
                            let avail = info.saturating_sub(s.head_skip).min(s.copy_len);
                            if avail > 0 {
                                let src_start = boff + s.head_skip;
                                ops[s.op_idx].out[s.op_off..s.op_off + avail]
                                    .copy_from_slice(&bslice[src_start..src_start + avail]);
                            }
                            ops[s.op_idx].done = s.op_off + avail;
                            bytes_round += avail as u64;
                            if avail < s.copy_len {
                                eof[s.op_idx] = true;
                            }
                        }
                    } else {
                        ops[s.op_idx].done = s.op_off + info;
                        bytes_round += info as u64;
                        if info < s.chunk_len {
                            eof[s.op_idx] = true;
                        }
                    }
                } else {
                    eof[s.op_idx] = true;
                }
                let _ = s.is_unbuf_slab;
            } else if code == HRESULT_EOF || code == NTSTATUS_EOF {
                eof[s.op_idx] = true;
            } else {
                need_fallback[s.op_idx] = true;
                saw_error = true;
            }
        }
        if saw_error && any_used_reg {
            ring.clear_registered();
        }
        if bytes_round > 0 {
            BYTES_OK.fetch_add(bytes_round, Ordering::Relaxed);
        }
        if used_reg_buf_round {
            REG_BUF_READS_OK.fetch_add(1, Ordering::Relaxed);
        }
        if used_unbuf_slab_round {
            IORING_UNBUF_READS.fetch_add(1, Ordering::Relaxed);
            maybe_log_stage0();
        }
    }

    let mut ok_ops = 0u64;
    let mut reg_ops = 0u64;
    for (i, op) in ops.iter_mut().enumerate() {
        if need_fallback[i] {
            note_fallback_read();
            fallback_read_op(op);
        } else if op.err.is_none() {
            ok_ops += 1;
            if file_refs.get(i).is_some_and(|(_, u)| *u) {
                reg_ops += 1;
            }
        }
    }
    if ok_ops > 0 {
        READS_OK.fetch_add(ok_ops, Ordering::Relaxed);
    }
    if reg_ops > 0 {
        REG_READS_OK.fetch_add(reg_ops, Ordering::Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use std::sync::Arc;

    #[test]
    fn ioring_v3_byte_parity_large_batch_eof_and_multithread() {
        let path = std::env::temp_dir().join(format!("larp-ioring-test-{}.bin", std::process::id()));
        // 2.5 MiB file exercises multi-chunk pipelined SubmitIoRing batches + partial tail + EOF.
        let src: Vec<u8> = (0..2_621_440u32).map(|x| ((x.wrapping_mul(31) ^ (x >> 7)) & 255) as u8).collect();
        {
            let mut f = File::create(&path).unwrap();
            f.write_all(&src).unwrap();
            f.sync_all().unwrap();
        }
        assert!(available(), "Windows 11 host should expose native kernel IoRing v3");

        let file = Arc::new(File::open(&path).unwrap());
        let src = Arc::new(src);

        // 1. Full 2.5 MiB single call (5 pipelined 512 KiB SQEs in one SubmitIoRing).
        let mut full = vec![0u8; src.len()];
        let n = read(&file, &mut full, 0).unwrap();
        assert_eq!(n, src.len());
        assert_eq!(full, *src);

        // 2. Partial read straddling EOF.
        let mut tail = vec![0xAAu8; 4096];
        let tail_off = (src.len() - 1234) as u64;
        let n = read(&file, &mut tail, tail_off).unwrap();
        assert_eq!(n, 1234);
        assert_eq!(&tail[..1234], &src[src.len() - 1234..]);

        // 3. Read past EOF returns Ok(0).
        let mut past = vec![0u8; 64];
        assert_eq!(read(&file, &mut past, (src.len() + 4096) as u64).unwrap(), 0);

        // 4. Multi-threaded concurrent worker reads (independent per-thread HIORINGs).
        let mut threads = Vec::new();
        for t in 0..4usize {
            let file = file.clone();
            let src = src.clone();
            threads.push(std::thread::spawn(move || {
                for i in 0..32usize {
                    let off = (t * 250_000 + i * 7919) % (src.len() - 16384);
                    let len = 4097 + (i * 513) % 12000;
                    let mut buf = vec![0u8; len];
                    let got = read(&file, &mut buf, off as u64).unwrap();
                    assert_eq!(got, len);
                    assert_eq!(buf, src[off..off + len]);
                }
            }));
        }
        for th in threads {
            th.join().unwrap();
        }
        assert!(READS_OK.load(Ordering::Relaxed) >= 130);
        drop(file);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn ioring_v3_registered_handle_parity() {
        let p1 = std::env::temp_dir().join(format!("larp-ioring-reg1-{}.bin", std::process::id()));
        let p2 = std::env::temp_dir().join(format!("larp-ioring-reg2-{}.bin", std::process::id()));
        let s1: Vec<u8> = (0..131_072u32).map(|x| (x.wrapping_mul(17) & 255) as u8).collect();
        let s2: Vec<u8> = (0..131_072u32).map(|x| (x.wrapping_mul(29) ^ 0x5A) as u8).collect();
        std::fs::write(&p1, &s1).unwrap();
        std::fs::write(&p2, &s2).unwrap();
        assert!(available());

        let f1 = File::open(&p1).unwrap();
        let f2 = File::open(&p2).unwrap();
        let before_reg = REG_READS_OK.load(Ordering::Relaxed);
        let mut b1 = vec![0u8; s1.len()];
        let mut b2 = vec![0u8; s2.len()];
        // Register f1, read f1, then dynamically re-register [f1, f2] and read both.
        assert_eq!(read_with_reg(&f1, &f1, &mut b1, 0, true).unwrap(), s1.len());
        assert_eq!(b1, s1);
        assert_eq!(read_with_reg(&f2, &f2, &mut b2, 0, true).unwrap(), s2.len());
        assert_eq!(b2, s2);
        let mut slice = vec![0u8; 8192];
        assert_eq!(read_with_reg(&f1, &f1, &mut slice, 4096, true).unwrap(), 8192);
        assert_eq!(slice, s1[4096..12288]);
        assert!(
            REG_READS_OK.load(Ordering::Relaxed) >= before_reg + 3,
            "expected all 3 reads to use IORING_REF_REGISTERED"
        );
        // Verify close-epoch invalidation clears registration cleanly without error.
        on_file_closed();
        assert_eq!(read_with_reg(&f1, &f1, &mut slice, 0, true).unwrap(), 8192);
        assert_eq!(slice, s1[..8192]);
        drop(f1);
        drop(f2);
        let _ = std::fs::remove_file(&p1);
        let _ = std::fs::remove_file(&p2);
    }

    #[test]
    fn ioring_v3_read_batch_multi_file_concurrent_parity() {
        let p1 = std::env::temp_dir().join(format!("larp-ioring-batch1-{}.bin", std::process::id()));
        let p2 = std::env::temp_dir().join(format!("larp-ioring-batch2-{}.bin", std::process::id()));
        let s1: Vec<u8> = (0..1_200_000u32).map(|x| (x.wrapping_mul(37) ^ (x >> 5)) as u8).collect();
        let s2: Vec<u8> = (0..1_200_000u32).map(|x| (x.wrapping_mul(53) ^ 0xA5) as u8).collect();
        std::fs::write(&p1, &s1).unwrap();
        std::fs::write(&p2, &s2).unwrap();
        assert!(available());

        let f1 = File::open(&p1).unwrap();
        let f2 = File::open(&p2).unwrap();
        let specs: Vec<(bool, usize, usize)> = (0..18usize)
            .map(|i| {
                let off = (i * 57_344) % (s1.len() - 4096);
                // Mix small, medium, multi-chunk (>512 KiB), and EOF-straddling reads.
                let len = match i {
                    0 => 700_000,
                    17 => 8192, // straddles EOF if near end
                    _ => 8192 + (i * 4093) % 65_536,
                };
                let off = if i == 17 { s1.len() - 1234 } else if i == 0 { 16_384 } else { off };
                (i % 2 == 0, off, len)
            })
            .collect();
        let mut bufs: Vec<Vec<u8>> = specs.iter().map(|&(_, _, len)| vec![0u8; len]).collect();
        let before = BATCH_SUBMITS_OK.load(Ordering::Relaxed);
        {
            let mut ops: Vec<BatchReadOp<'_>> = specs
                .iter()
                .zip(bufs.iter_mut())
                .map(|(&(use_f1, off, _), buf)| BatchReadOp {
                    ioring_file: if use_f1 { &f1 } else { &f2 },
                    fallback_file: if use_f1 { &f1 } else { &f2 },
                    offset: off as u64,
                    zero_copy: buf.len() > 64 * 1024,
                    unbuf_sector: None,
                    out: buf.as_mut_slice(),
                    done: 0,
                    err: None,
                })
                .collect();
            read_batch(&mut ops);
            for (i, (&(use_f1, off, len), op)) in specs.iter().zip(ops.iter()).enumerate() {
                assert!(op.err.is_none(), "op {i} failed: {:?}", op.err);
                let src = if use_f1 { &s1 } else { &s2 };
                let expected_len = len.min(src.len().saturating_sub(off));
                assert_eq!(op.done, expected_len, "op {i} short/over read");
                assert_eq!(&op.out[..expected_len], &src[off..off + expected_len], "op {i} mismatch");
            }
        }
        assert!(BATCH_SUBMITS_OK.load(Ordering::Relaxed) > before);
        drop(f1);
        drop(f2);
        let _ = std::fs::remove_file(&p1);
        let _ = std::fs::remove_file(&p2);
    }

    #[test]
    fn closed_handle_ring_is_concurrent_slot_safe_and_fails_closed() {
        use std::sync::Barrier;

        let ring = Arc::new(ClosedHandleRing::new());
        let threads = 8usize;
        let per_thread = CLOSED_RING_LEN / threads; // exactly 64 unique handles
        let start = Arc::new(Barrier::new(threads));
        let mut joins = Vec::new();
        for t in 0..threads {
            let r = Arc::clone(&ring);
            let b = Arc::clone(&start);
            joins.push(std::thread::spawn(move || {
                b.wait();
                for i in 0..per_thread {
                    r.record(0x1000 + t * 0x100 + i * 4);
                }
            }));
        }
        for j in joins {
            j.join().unwrap();
        }
        let epoch = ring.epoch();
        assert_eq!(epoch, CLOSED_RING_LEN as u64);
        // Every single closed handle must trigger invalidation (zero overwritten slots).
        for t in 0..threads {
            for i in 0..per_thread {
                let h = (0x1000 + t * 0x100 + i * 4) as *mut c_void;
                assert!(ring.needs_clear(0, epoch, &[h]), "missed closed handle {h:p}");
            }
        }
        // Unrelated handle must not trigger invalidation.
        let unrelated = 0x9999_0000usize as *mut c_void;
        assert!(!ring.needs_clear(0, epoch, &[unrelated]));
        // Overflow (> CLOSED_RING_LEN) must fail closed.
        ring.record(0x5555);
        assert!(ring.needs_clear(0, ring.epoch(), &[unrelated]));
        // In-flight uncommitted slot (epoch incremented before generation published) must fail closed.
        let since = ring.epoch();
        let inflight_seq = ring.epoch.fetch_add(1, Ordering::AcqRel);
        ring.slots[inflight_seq as usize & (CLOSED_RING_LEN - 1)]
            .generation
            .store(0, Ordering::Release);
        assert!(ring.needs_clear(since, ring.epoch(), &[unrelated]));
    }

    #[test]
    fn unbuf_slab_sector_slicing_and_fallback_parity() {
        // Exact sector-aligned read.
        assert_eq!(
            plan_unbuf_sector_slice(8192, 4096, 4096, PIPELINE_CHUNK),
            Some(UnbufSlice { aligned_offset: 8192, aligned_len: 4096, head_skip: 0, copy_len: 4096 })
        );
        // Sub-sector head + tail slicing (offset 4096+333, len 5000, sector 4096).
        assert_eq!(
            plan_unbuf_sector_slice(4429, 5000, 4096, PIPELINE_CHUNK),
            Some(UnbufSlice { aligned_offset: 4096, aligned_len: 8192, head_skip: 333, copy_len: 5000 })
        );
        // Sub-sector head + clamping across 512 KiB slab boundary.
        let sl = plan_unbuf_sector_slice(512 + 123, 1024 * 1024, 512, PIPELINE_CHUNK).unwrap();
        assert_eq!(sl.aligned_offset, 512);
        assert_eq!(sl.head_skip, 123);
        assert_eq!(sl.aligned_len, PIPELINE_CHUNK);
        assert_eq!(sl.copy_len, PIPELINE_CHUNK - 123);
        // Reject invalid / oversized sectors and empty reads.
        assert_eq!(plan_unbuf_sector_slice(0, 0, 4096, PIPELINE_CHUNK), None);
        assert_eq!(plan_unbuf_sector_slice(0, 4096, 8192, PIPELINE_CHUNK), None);
        assert_eq!(plan_unbuf_sector_slice(0, 4096, 3000, PIPELINE_CHUNK), None);
        assert_eq!(plan_unbuf_sector_slice(0, 4096, 256, PIPELINE_CHUNK), None);

        // Live registered 4 KiB-aligned slab read + EOF tail + invalid-sector fallback check.
        let p = std::env::temp_dir().join(format!("larp-ioring-slab-{}.bin", std::process::id()));
        let data: Vec<u8> = (0..600_000u32).map(|x| (x.wrapping_mul(41) ^ (x >> 4)) as u8).collect();
        std::fs::write(&p, &data).unwrap();
        let f = File::open(&p).unwrap();

        let before_unbuf = IORING_UNBUF_READS.load(Ordering::Relaxed);
        let mut got = vec![0u8; 7000];
        let n = read_unbuf_slab(&f, &f, &mut got, 1234, 4096).unwrap();
        assert_eq!(n, 7000);
        assert_eq!(got, data[1234..8234]);

        // Multi-slab (> 512 KiB) sub-sector read.
        let mut big = vec![0u8; 550_000];
        let n = read_unbuf_slab(&f, &f, &mut big, 777, 4096).unwrap();
        assert_eq!(n, 550_000);
        assert_eq!(big, data[777..550_777]);

        // EOF-straddling sub-sector read.
        let mut eof_buf = vec![0xCCu8; 8192];
        let eof_off = data.len() - 1500;
        let n = read_unbuf_slab(&f, &f, &mut eof_buf, eof_off as u64, 4096).unwrap();
        assert_eq!(n, 1500);
        assert_eq!(&eof_buf[..1500], &data[eof_off..]);
        assert!(IORING_UNBUF_READS.load(Ordering::Relaxed) >= before_unbuf + 3);
        assert!(stats().ioring_registered_bytes >= REG_BOUNCE_BYTES as u64);

        // Oversized sector (> 4096) fails closed cleanly to buffered fallback.
        let before_fb = IORING_FALLBACK_READS.load(Ordering::Relaxed);
        let mut fb = vec![0u8; 1024];
        assert_eq!(read_unbuf_slab(&f, &f, &mut fb, 10, 8192).unwrap(), 1024);
        assert_eq!(fb, data[10..1034]);
        assert!(IORING_FALLBACK_READS.load(Ordering::Relaxed) >= before_fb + 1);

        drop(f);
        let _ = std::fs::remove_file(&p);
    }

    #[test]
    fn ntreadfile_hook_forces_win32_fallback_on_all_ioring_paths() {
        assert!(effective_use_ioring(true, false));
        assert!(!effective_use_ioring(true, true));
        assert!(!effective_use_ioring(false, false));
        assert!(!effective_use_ioring(false, true));

        let p = std::env::temp_dir().join(format!("larp-ioring-hooked-{}.bin", std::process::id()));
        let data: Vec<u8> = (0..16_384u32).map(|x| (x.wrapping_mul(13) ^ 0x55) as u8).collect();
        std::fs::write(&p, &data).unwrap();
        let f = File::open(&p).unwrap();

        let fb_before = IORING_FALLBACK_READS.load(Ordering::Relaxed);
        let mut buf = vec![0u8; 4096];
        assert_eq!(read_with_reg_inner(&f, &f, &mut buf, 128, true, true).unwrap(), 4096);
        assert_eq!(buf, data[128..4224]);

        let mut slab_buf = vec![0u8; 3000];
        assert_eq!(read_unbuf_slab_inner(&f, &f, &mut slab_buf, 77, 4096, true).unwrap(), 3000);
        assert_eq!(slab_buf, data[77..3077]);

        let mut b1 = vec![0u8; 2048];
        let mut b2 = vec![0u8; 2048];
        let mut ops = [
            BatchReadOp {
                ioring_file: &f,
                fallback_file: &f,
                offset: 0,
                out: &mut b1,
                zero_copy: false,
                unbuf_sector: None,
                done: 0,
                err: None,
            },
            BatchReadOp {
                ioring_file: &f,
                fallback_file: &f,
                offset: 4096,
                out: &mut b2,
                zero_copy: true,
                unbuf_sector: Some(4096),
                done: 0,
                err: None,
            },
        ];
        read_batch_inner(&mut ops, true);
        assert_eq!(ops[0].done, 2048);
        assert!(ops[0].err.is_none());
        assert_eq!(&ops[0].out[..], &data[..2048]);
        assert_eq!(ops[1].done, 2048);
        assert!(ops[1].err.is_none());
        assert_eq!(&ops[1].out[..], &data[4096..6144]);
        assert!(IORING_FALLBACK_READS.load(Ordering::Relaxed) >= fb_before + 4);

        drop(f);
        let _ = std::fs::remove_file(&p);
    }

    #[test]
    fn sqe_budget_caps_concurrent_bursts_and_always_makes_progress() {
        let before = GLOBAL_SQES_INFLIGHT.load(Ordering::Acquire);
        {
            let mut g1 = SqeBudgetGuard::acquire(MAX_BATCH_SQES);
            assert!(g1.slots() <= MAX_GLOBAL_SQES);
            assert!(g1.slots() >= 1);
            // Shrink releases unused slots immediately.
            let old = g1.slots();
            g1.shrink_to(old.min(4));
            assert_eq!(g1.slots(), old.min(4));
            // Acquire remaining budget, then verify saturation still grants >= 1.
            let mut g2 = SqeBudgetGuard::acquire(MAX_BATCH_SQES);
            assert!(g2.slots() >= 1);
            let mut g3 = SqeBudgetGuard::acquire(MAX_BATCH_SQES);
            assert_eq!(g3.slots(), 1, "saturated budget must still grant 1 SQE for forward progress");
            g3.shrink_to(0);
            assert_eq!(g3.slots(), 0);
            drop(g2);
        }
        assert_eq!(GLOBAL_SQES_INFLIGHT.load(Ordering::Acquire), before);
    }
}
