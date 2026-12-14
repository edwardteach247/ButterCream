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
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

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

/// Stage 3.5: QD=128 ring (`128` SQ/CQ entries, up to `32` concurrent 512 KiB
/// SQEs per `SubmitIoRing` syscall) + optional 2 MiB per-worker kernel-registered
/// bounce buffer (`BuildIoRingRegisterBuffers`) avoiding per-SQE MDL lock/unlock.
const PIPELINE_CHUNK: usize = 512 * 1024;
const MAX_BATCH_SQES: usize = 32;
const RING_ENTRIES: u32 = 128;
const REG_BOUNCE_BYTES: usize = 2 * 1024 * 1024;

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
static REG_READS_OK: AtomicU64 = AtomicU64::new(0);
static REG_BUF_READS_OK: AtomicU64 = AtomicU64::new(0);
static BYTES_OK: AtomicU64 = AtomicU64::new(0);
static FALLBACKS: AtomicU64 = AtomicU64::new(0);
static FILE_CLOSE_EPOCH: AtomicU64 = AtomicU64::new(0);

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

/// Bumps the file-close epoch so worker rings using `IORING_REF_REGISTERED`
/// discard cached raw handles before the OS can recycle the handle value.
pub(super) fn on_file_closed() {
    FILE_CLOSE_EPOCH.fetch_add(1, Ordering::Release);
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
    /// Pre-registered kernel bounce buffer (`BufferIndex = 0`, 2 MiB) avoiding
    /// per-SQE kernel MDL lock/unlock on reads `<= REG_BOUNCE_BYTES`.
    reg_bounce: Option<Box<[u8]>>,
}

impl ThreadRing {
    fn try_register_bounce(&mut self) {
        if !register_buffers_on() {
            return;
        }
        let Some(reg_bufs) = self.api.build_register_buffers else {
            return;
        };
        let mut buf = vec![0u8; REG_BOUNCE_BYTES].into_boxed_slice();
        let info = IoRingBufferInfo {
            address: buf.as_mut_ptr().cast::<c_void>(),
            length: REG_BOUNCE_BYTES as u32,
            _pad: 0,
        };
        // SAFETY: `buf` stays allocated and immovable (boxed slice) for the entire ring lifetime.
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
                self.reg_bounce = Some(buf);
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
        let epoch = FILE_CLOSE_EPOCH.load(Ordering::Acquire);
        if self.reg_epoch != epoch {
            self.clear_registered();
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
                        reg_epoch: FILE_CLOSE_EPOCH.load(Ordering::Acquire),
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

fn read_with_reg(
    ioring_file: &File,
    fallback_file: &File,
    out: &mut [u8],
    offset: u64,
    use_reg: bool,
) -> io::Result<usize> {
    if out.is_empty() {
        return Ok(0);
    }
    let Some(res) = with_ring(|ring| read_on_ring(ring, ioring_file, out, offset, use_reg)) else {
        FALLBACKS.fetch_add(1, Ordering::Relaxed);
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
            FALLBACKS.fetch_add(1, Ordering::Relaxed);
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

    // Stage 3.5: Use pre-registered 2 MiB kernel bounce buffer (`IORING_REF_REGISTERED`,
    // BufferIndex=0) when the read fits (95%+ of archive reads) to eliminate per-SQE
    // kernel `MmProbeAndLockPages` / MDL allocation & teardown!
    let use_reg_buf = ring.reg_bounce.is_some() && out.len() <= REG_BOUNCE_BYTES;

    // Submit up to MAX_BATCH_SQES pipelined chunks per SubmitIoRing syscall.
    let mut done = 0usize;
    while done < out.len() {
        let mut batch_chunks: [(usize, usize); MAX_BATCH_SQES] = [(0, 0); MAX_BATCH_SQES];
        let mut count = 0usize;
        let mut cursor = done;
        while cursor < out.len() && count < MAX_BATCH_SQES {
            let chunk_len = (out.len() - cursor).min(PIPELINE_CHUNK);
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
                if let Some(bounce) = ring.reg_bounce.as_deref() {
                    out[chunk_off..chunk_off + n].copy_from_slice(&bounce[chunk_off..chunk_off + n]);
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
}
