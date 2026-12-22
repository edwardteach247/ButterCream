//! The OS and CRT, called through the game's own import slots.
//!
//! Nothing here links against a system library: each call loads the function pointer from the
//! game's IAT slot recorded in the link block. The symbols a freestanding image must define
//! (`memcpy` and friends, the allocator, `__chkstk`) are emitted into the mod by
//! `viper::register!`, which forwards to the functions here.

use alloc::vec::Vec;
use core::alloc::{GlobalAlloc, Layout};
use core::cell::UnsafeCell;
use core::ffi::c_void;
use core::ops::{Deref, DerefMut};

use viper_layout::Imp;

use crate::link::import;

macro_rules! imp {
    ($i:ident : fn($($a:ty),*) $(-> $r:ty)?) => {{
        let f = import(Imp::$i);
        // SAFETY: the patcher resolved this slot to the named import of the game.
        #[allow(unused_unsafe)]
        let f = unsafe { core::mem::transmute::<usize, unsafe extern "system" fn($($a),*) $(-> $r)?>(f) };
        f
    }};
}

// --- CRT -------------------------------------------------------------------------------------------

/// Ends the process through the CRT's `abort`.
pub fn abort() -> ! {
    unsafe { imp!(ABORT: fn())() };
    loop {
        core::hint::spin_loop();
    }
}

/// # Safety
/// As C `memcpy`.
pub unsafe fn memcpy(d: *mut c_void, s: *const c_void, n: usize) -> *mut c_void {
    imp!(MEMCPY: fn(*mut c_void, *const c_void, usize) -> *mut c_void)(d, s, n)
}
/// # Safety
/// As C `memmove`.
pub unsafe fn memmove(d: *mut c_void, s: *const c_void, n: usize) -> *mut c_void {
    imp!(MEMMOVE: fn(*mut c_void, *const c_void, usize) -> *mut c_void)(d, s, n)
}
/// # Safety
/// As C `memset`.
pub unsafe fn memset(d: *mut c_void, c: i32, n: usize) -> *mut c_void {
    imp!(MEMSET: fn(*mut c_void, i32, usize) -> *mut c_void)(d, c, n)
}
/// # Safety
/// As C `memcmp`.
pub unsafe fn memcmp(a: *const c_void, b: *const c_void, n: usize) -> i32 {
    imp!(MEMCMP: fn(*const c_void, *const c_void, usize) -> i32)(a, b, n)
}
/// # Safety
/// As MSVC's `__CxxFrameHandler3`.
pub unsafe fn cxx_frame_handler3(rec: *mut c_void, frame: *mut c_void, ctx: *mut c_void, dctx: *mut c_void) -> i32 {
    imp!(CXX_FRAME_HANDLER3: fn(*mut c_void, *mut c_void, *mut c_void, *mut c_void) -> i32)(rec, frame, ctx, dctx)
}

/// The game's CRT heap as a Rust allocator. `malloc` is 16-byte aligned on x64; larger alignments
/// over-allocate and keep the original pointer just below the returned block.
pub struct GameHeap;

unsafe impl GlobalAlloc for GameHeap {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        if l.align() <= 16 {
            return imp!(MALLOC: fn(usize) -> *mut u8)(l.size().max(1));
        }
        let raw = imp!(MALLOC: fn(usize) -> *mut u8)(l.size() + l.align() + 8);
        if raw.is_null() {
            return raw;
        }
        let p = ((raw as usize + 8 + l.align() - 1) & !(l.align() - 1)) as *mut u8;
        (p as *mut *mut u8).sub(1).write(raw);
        p
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        let raw = if l.align() <= 16 { p } else { (p as *mut *mut u8).sub(1).read() };
        imp!(FREE: fn(*mut u8))(raw)
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, new: usize) -> *mut u8 {
        if l.align() <= 16 {
            return imp!(REALLOC: fn(*mut u8, usize) -> *mut u8)(p, new.max(1));
        }
        let n = self.alloc(Layout::from_size_align_unchecked(new, l.align()));
        if !n.is_null() {
            memcpy(n as *mut c_void, p as *const c_void, l.size().min(new));
            self.dealloc(p, l);
        }
        n
    }
}

// --- Threads, locks, time ----------------------------------------------------------------------------

/// Starts an OS thread running `f(arg)`. Returns whether it started.
///
/// Mods run their actions inside the hook; a thread is only for work that must not block it
/// (writing a large file, for example). It must not touch game state.
///
/// # Safety
/// `f` must be sound to run on another thread with `arg`, which must stay valid for as long as `f`
/// uses it.
pub unsafe fn spawn_thread(f: unsafe extern "system" fn(*mut c_void) -> u32, arg: *mut c_void) -> bool {
    let h = unsafe {
        imp!(CREATE_THREAD: fn(*mut c_void, usize, unsafe extern "system" fn(*mut c_void) -> u32, *mut c_void, u32, *mut u32) -> *mut c_void)(
            core::ptr::null_mut(),
            0,
            f,
            arg,
            0,
            core::ptr::null_mut(),
        )
    };
    if !h.is_null() {
        unsafe { imp!(CLOSE_HANDLE: fn(*mut c_void) -> i32)(h) };
    }
    !h.is_null()
}

pub fn sleep_ms(ms: u32) {
    unsafe { imp!(SLEEP: fn(u32))(ms) }
}

pub fn thread_id() -> u32 {
    unsafe { imp!(GET_CURRENT_THREAD_ID: fn() -> u32)() }
}

/// Milliseconds on a monotonic clock (arbitrary origin).
pub fn now_ms() -> u64 {
    now_us() / 1000
}

/// Microseconds on the same monotonic clock as [`now_ms`].
pub fn now_us() -> u64 {
    let (mut c, mut f) = (0i64, 0i64);
    unsafe {
        imp!(QPC: fn(*mut i64) -> i32)(&mut c);
        imp!(QPF: fn(*mut i64) -> i32)(&mut f);
    }
    if f <= 0 {
        return 0;
    }
    ((c as i128 * 1_000_000) / f as i128) as u64
}

/// A mutex on the game's slim reader/writer lock imports (`SRWLOCK_INIT` is all zeroes, so it can
/// be a `static`).
pub struct Mutex<T> {
    lock: UnsafeCell<usize>,
    value: UnsafeCell<T>,
}

unsafe impl<T: Send> Sync for Mutex<T> {}
unsafe impl<T: Send> Send for Mutex<T> {}

impl<T> Mutex<T> {
    pub const fn new(v: T) -> Self {
        Self {
            lock: UnsafeCell::new(0),
            value: UnsafeCell::new(v),
        }
    }
    pub fn lock(&self) -> MutexGuard<'_, T> {
        unsafe { imp!(ACQUIRE_SRW_EXCLUSIVE: fn(*mut usize))(self.lock.get()) };
        MutexGuard { m: self }
    }
}

/// Takes a slim reader/writer lock (exclusive) that lives anywhere, e.g. in memory mods share.
///
/// # Safety
/// `lock` must point at an SRWLOCK (a zero-initialised pointer-sized word) that stays valid.
pub unsafe fn srw_acquire(lock: *mut usize) {
    #[cfg(not(test))]
    imp!(ACQUIRE_SRW_EXCLUSIVE: fn(*mut usize))(lock);
    #[cfg(test)]
    let _ = lock;
}

/// Releases a lock taken with [`srw_acquire`].
///
/// # Safety
/// The calling thread must hold `lock`.
pub unsafe fn srw_release(lock: *mut usize) {
    #[cfg(not(test))]
    imp!(RELEASE_SRW_EXCLUSIVE: fn(*mut usize))(lock);
    #[cfg(test)]
    let _ = lock;
}

pub struct MutexGuard<'a, T> {
    m: &'a Mutex<T>,
}

impl<T> Deref for MutexGuard<'_, T> {
    type Target = T;
    fn deref(&self) -> &T {
        unsafe { &*self.m.value.get() }
    }
}
impl<T> DerefMut for MutexGuard<'_, T> {
    fn deref_mut(&mut self) -> &mut T {
        unsafe { &mut *self.m.value.get() }
    }
}
impl<T> Drop for MutexGuard<'_, T> {
    fn drop(&mut self) {
        unsafe { imp!(RELEASE_SRW_EXCLUSIVE: fn(*mut usize))(self.m.lock.get()) };
    }
}

// --- Debug output and files ----------------------------------------------------------------------------

/// Sends a NUL-terminated string to the debugger channel.
pub fn debug_string(s: &[u8]) {
    debug_assert_eq!(s.last(), Some(&0));
    unsafe { imp!(OUTPUT_DEBUG_STRING_A: fn(*const u8))(s.as_ptr()) }
}

type Handle = *mut c_void;
const INVALID_HANDLE: isize = -1;
const GENERIC_READ: u32 = 0x8000_0000;
const GENERIC_WRITE: u32 = 0x4000_0000;
/// Others may read, write, rename and delete the files VIper opens: a log can be followed,
/// rotated or removed while the game runs, and a mod loaded again by a tool can reopen its log.
const FILE_SHARE_ALL: u32 = 1 | 2 | 4;
const CREATE_ALWAYS: u32 = 2;
const OPEN_ALWAYS: u32 = 4;
const FILE_APPEND_DATA: u32 = 0x0004;
const OPEN_EXISTING: u32 = 3;
const FILE_ATTRIBUTE_NORMAL: u32 = 0x80;

/// A NUL-terminated UTF-16 path.
#[derive(Clone)]
pub struct WidePath(Vec<u16>);

impl WidePath {
    /// The path plus `suffix` (e.g. `".tmp"`).
    pub fn with_suffix(&self, suffix: &str) -> Self {
        let mut v = self.0.clone();
        v.pop();
        v.extend(suffix.encode_utf16());
        v.push(0);
        Self(v)
    }

    /// The path without its terminating NUL.
    pub fn units(&self) -> &[u16] {
        &self.0[..self.0.len() - 1]
    }

    /// Joins UTF-16 parts and a UTF-8 tail.
    pub fn join(parts: &[&[u16]], tail: &str) -> Self {
        let mut v: Vec<u16> = parts.iter().flat_map(|p| p.iter().copied()).collect();
        v.extend(tail.encode_utf16());
        v.push(0);
        Self(v)
    }
}

/// An open file.
pub struct File(Handle);

unsafe impl Send for File {}

impl File {
    fn open(path: &WidePath, access: u32, disposition: u32) -> Option<Self> {
        let h = unsafe {
            imp!(CREATE_FILE_W: fn(*const u16, u32, u32, *mut c_void, u32, u32, Handle) -> Handle)(
                path.0.as_ptr(),
                access,
                FILE_SHARE_ALL,
                core::ptr::null_mut(),
                disposition,
                FILE_ATTRIBUTE_NORMAL,
                core::ptr::null_mut(),
            )
        };
        (h as isize != INVALID_HANDLE && !h.is_null()).then_some(Self(h))
    }

    /// Creates (or truncates) a file for writing.
    pub fn create(path: &WidePath) -> Option<Self> {
        Self::open(path, GENERIC_WRITE, CREATE_ALWAYS)
    }

    /// Opens a file for appending, creating it if needed: every write goes to the end, also when
    /// another handle (or process) appends to the same file.
    pub fn append(path: &WidePath) -> Option<Self> {
        Self::open(path, FILE_APPEND_DATA, OPEN_ALWAYS)
    }

    /// Writes all of `data`. Returns whether it worked.
    pub fn write(&mut self, data: &[u8]) -> bool {
        let mut written = 0u32;
        let ok = unsafe {
            imp!(WRITE_FILE: fn(Handle, *const u8, u32, *mut u32, *mut c_void) -> i32)(
                self.0,
                data.as_ptr(),
                data.len() as u32,
                &mut written,
                core::ptr::null_mut(),
            )
        };
        ok != 0 && written as usize == data.len()
    }

    pub fn flush(&mut self) {
        unsafe { imp!(FLUSH_FILE_BUFFERS: fn(Handle) -> i32)(self.0) };
    }
}

impl Drop for File {
    fn drop(&mut self) {
        unsafe { imp!(CLOSE_HANDLE: fn(Handle) -> i32)(self.0) };
    }
}

/// Reads a whole small file (at most `max` bytes). `None` if it can't be opened.
pub fn read_file(path: &WidePath, max: usize) -> Option<Vec<u8>> {
    let f = File::open(path, GENERIC_READ, OPEN_EXISTING)?;
    let mut out = Vec::new();
    let mut buf = [0u8; 1024];
    loop {
        let mut n = 0u32;
        let ok = unsafe {
            imp!(READ_FILE: fn(Handle, *mut u8, u32, *mut u32, *mut c_void) -> i32)(
                f.0,
                buf.as_mut_ptr(),
                buf.len() as u32,
                &mut n,
                core::ptr::null_mut(),
            )
        };
        if ok == 0 || n == 0 || out.len() >= max {
            break;
        }
        out.extend_from_slice(&buf[..n as usize]);
    }
    out.truncate(max);
    Some(out)
}

/// The VIper folder, where mods keep `viper.toml`, their logs, settings and storage
/// (`%LOCALAPPDATA%\VIper\`, given by the loader), UTF-16 with a trailing separator; the game
/// folder ([`exe_dir`]) when the loader gave none (an older loader or a patched game).
pub fn viper_dir() -> Vec<u16> {
    crate::link::home_dir().unwrap_or_else(exe_dir)
}

/// The game executable's folder, UTF-16 with a trailing separator (empty if unknown).
pub fn exe_dir() -> Vec<u16> {
    let mut buf = [0u16; 520];
    let n = unsafe {
        imp!(GET_MODULE_FILE_NAME_W: fn(*mut c_void, *mut u16, u32) -> u32)(core::ptr::null_mut(), buf.as_mut_ptr(), buf.len() as u32)
    } as usize;
    if n == 0 || n >= buf.len() {
        return Vec::new();
    }
    let cut = buf[..n]
        .iter()
        .rposition(|&c| c == b'\\' as u16 || c == b'/' as u16)
        .map_or(0, |i| i + 1);
    buf[..cut].to_vec()
}

// --- Optional imports ------------------------------------------------------------------------------

/// A game import that is not in the link block, looked up by name once (see
/// [`crate::link::optional_import`]) and cached. `None` when the game doesn't import it.
macro_rules! opt_imp {
    ($name:literal : fn($($a:ty),*) $(-> $r:ty)?) => {{
        use core::sync::atomic::{AtomicUsize, Ordering};
        static CACHE: AtomicUsize = AtomicUsize::new(0);
        let mut f = CACHE.load(Ordering::Relaxed);
        if f == 0 && crate::link::is_linked() {
            f = crate::link::optional_import($name).unwrap_or(1);
            CACHE.store(f, Ordering::Relaxed);
        }
        if f <= 1 {
            None
        } else {
            // SAFETY: the game's import slot for this name; the signature is the documented one.
            Some(unsafe { core::mem::transmute::<usize, unsafe extern "system" fn($($a),*) $(-> $r)?>(f) })
        }
    }};
}

const INVALID_ATTRIBUTES: u32 = u32::MAX;
const ATTRIBUTE_DIRECTORY: u32 = 0x10;

/// The file's attributes, `None` if it doesn't exist (or the game imports no `GetFileAttributesW`).
pub fn file_attributes(path: &WidePath) -> Option<u32> {
    let f = opt_imp!("GetFileAttributesW": fn(*const u16) -> u32)?;
    let a = unsafe { f(path.0.as_ptr()) };
    (a != INVALID_ATTRIBUTES).then_some(a)
}

/// Whether `path` exists and is a folder.
pub fn is_dir(path: &WidePath) -> bool {
    file_attributes(path).is_some_and(|a| a & ATTRIBUTE_DIRECTORY != 0)
}

/// Creates a folder (its parent must exist). True if it exists afterwards.
pub fn create_dir(path: &WidePath) -> bool {
    if is_dir(path) {
        return true;
    }
    let Some(f) = opt_imp!("CreateDirectoryW": fn(*const u16, *mut c_void) -> i32) else {
        return false;
    };
    unsafe { f(path.0.as_ptr(), core::ptr::null_mut()) };
    is_dir(path)
}

/// Deletes a file. True if it is gone afterwards.
pub fn delete_file(path: &WidePath) -> bool {
    if let Some(f) = opt_imp!("DeleteFileW": fn(*const u16) -> i32) {
        unsafe { f(path.0.as_ptr()) };
    }
    file_attributes(path).is_none()
}

/// Renames `from` to `to`, replacing `to` if it exists. Returns whether it worked.
pub fn rename_replace(from: &WidePath, to: &WidePath) -> bool {
    const REPLACE_EXISTING: u32 = 1;
    const WRITE_THROUGH: u32 = 8;
    let Some(f) = opt_imp!("MoveFileExW": fn(*const u16, *const u16, u32) -> i32) else {
        return false;
    };
    unsafe { f(from.0.as_ptr(), to.0.as_ptr(), REPLACE_EXISTING | WRITE_THROUGH) != 0 }
}

/// Writes a whole file so that a reader (or a crash) sees either the old or the new contents: the
/// data goes to `<path>.tmp`, which then replaces `path`. Without `MoveFileExW` in the game, the
/// file is written in place. Returns whether it worked.
pub fn write_file_atomic(path: &WidePath, data: &[u8]) -> bool {
    let tmp = path.with_suffix(".tmp");
    let written = File::create(&tmp).is_some_and(|mut f| {
        let ok = f.write(data);
        f.flush();
        ok
    });
    if written && rename_replace(&tmp, path) {
        return true;
    }
    delete_file(&tmp);
    File::create(path).is_some_and(|mut f| {
        let ok = f.write(data);
        f.flush();
        ok
    })
}

/// One entry of a folder listing.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DirEntry {
    pub name: alloc::string::String,
    pub is_dir: bool,
    pub size: u64,
    /// Last-write time (a Windows `FILETIME`: 100 ns units).
    pub modified: u64,
}

/// The entries of the folder `dir` (`.` and `..` left out). `None` if it can't be listed.
pub fn list_dir(dir: &WidePath) -> Option<Vec<DirEntry>> {
    let first = opt_imp!("FindFirstFileW": fn(*const u16, *mut u8) -> Handle)?;
    let next = opt_imp!("FindNextFileW": fn(Handle, *mut u8) -> i32)?;
    let close = opt_imp!("FindClose": fn(Handle) -> i32)?;
    let mut pattern: Vec<u16> = dir.units().to_vec();
    if !matches!(pattern.last(), Some(&c) if c == b'\\' as u16 || c == b'/' as u16) {
        pattern.push(b'\\' as u16);
    }
    pattern.extend("*".encode_utf16());
    pattern.push(0);
    // WIN32_FIND_DATAW: attributes (0), last write low (20) and high (24), size high (28) and low
    // (32), name (44, 260 units); 592 bytes.
    let mut data = [0u8; 640];
    let h = unsafe { first(pattern.as_ptr(), data.as_mut_ptr()) };
    if h as isize == INVALID_HANDLE || h.is_null() {
        return None;
    }
    let mut out = Vec::new();
    loop {
        let rd = |o: usize| u32::from_le_bytes([data[o], data[o + 1], data[o + 2], data[o + 3]]);
        let units: Vec<u16> = (0..260)
            .map(|i| u16::from_le_bytes([data[44 + 2 * i], data[45 + 2 * i]]))
            .take_while(|&c| c != 0)
            .collect();
        let name = alloc::string::String::from_utf16_lossy(&units);
        if name != "." && name != ".." {
            out.push(DirEntry {
                name,
                is_dir: rd(0) & ATTRIBUTE_DIRECTORY != 0,
                size: ((rd(28) as u64) << 32) | rd(32) as u64,
                modified: ((rd(24) as u64) << 32) | rd(20) as u64,
            });
        }
        if unsafe { next(h, data.as_mut_ptr()) } == 0 || out.len() >= 4096 {
            break;
        }
    }
    unsafe { close(h) };
    Some(out)
}

/// `(size, last-write time)` of the file at `path` (no wildcards), `None` if it doesn't exist.
pub fn file_stamp(path: &WidePath) -> Option<(u64, u64)> {
    let first = opt_imp!("FindFirstFileW": fn(*const u16, *mut u8) -> Handle)?;
    let close = opt_imp!("FindClose": fn(Handle) -> i32)?;
    let mut data = [0u8; 640];
    let h = unsafe { first(path.0.as_ptr(), data.as_mut_ptr()) };
    if h as isize == INVALID_HANDLE || h.is_null() {
        return None;
    }
    unsafe { close(h) };
    let rd = |o: usize| u32::from_le_bytes([data[o], data[o + 1], data[o + 2], data[o + 3]]) as u64;
    Some(((rd(28) << 32) | rd(32), (rd(24) << 32) | rd(20)))
}

// --- Loading DLLs ----------------------------------------------------------------------------------

/// Which loader mapped a DLL in [`load_library_ex`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LibraryLoader {
    /// The game's own `LoadLibraryExW` import.
    GameW,
    /// The game's own `LoadLibraryExA` import.
    GameA,
    /// The host's real `LoadLibraryExW` resolved from `kernelbase.dll` (else `kernel32.dll`)
    /// via `PEB.Ldr`, used when a runtime's HLE `LoadLibraryEx*` refuses full paths (e.g. Darner).
    HostW,
}

impl LibraryLoader {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::GameW => "game LoadLibraryExW",
            Self::GameA => "game LoadLibraryExA",
            Self::HostW => "host LoadLibraryExW",
        }
    }
}

/// Details from a failed [`load_library_ex`] attempt.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LoadLibraryError {
    /// Win32 `GetLastError()` immediately after the host `LoadLibraryExW` fallback returned 0,
    /// or `None` if the host fallback could not be resolved.
    pub host_last_error: Option<u32>,
}

fn host_load_library_ex_w() -> Option<unsafe extern "system" fn(*const u16, usize, u32) -> usize> {
    use core::sync::atomic::{AtomicUsize, Ordering};
    static CACHE: AtomicUsize = AtomicUsize::new(0);
    let mut f = CACHE.load(Ordering::Relaxed);
    if f == 0 {
        // SAFETY: walks PEB.Ldr on Windows x64; safe no-op stub on other targets.
        let ptr = unsafe {
            crate::win32::resolve_proc("kernelbase.dll", "LoadLibraryExW")
                .or_else(|| crate::win32::resolve_proc("kernel32.dll", "LoadLibraryExW"))
        };
        f = ptr.map_or(1, |p| p as usize);
        CACHE.store(f, Ordering::Relaxed);
    }
    if f <= 1 {
        None
    } else {
        // SAFETY: resolved `LoadLibraryExW` export from `kernelbase.dll` or `kernel32.dll`.
        Some(unsafe { core::mem::transmute::<usize, unsafe extern "system" fn(*const u16, usize, u32) -> usize>(f) })
    }
}

fn host_get_last_error() -> Option<u32> {
    use core::sync::atomic::{AtomicUsize, Ordering};
    static CACHE: AtomicUsize = AtomicUsize::new(0);
    let mut f = CACHE.load(Ordering::Relaxed);
    if f == 0 {
        // SAFETY: pure memory reads over PEB.Ldr/PE headers; does not clobber TEB LastErrorValue.
        let ptr = unsafe {
            crate::win32::resolve_proc("kernelbase.dll", "GetLastError")
                .or_else(|| crate::win32::resolve_proc("kernel32.dll", "GetLastError"))
        };
        f = ptr.map_or(1, |p| p as usize);
        CACHE.store(f, Ordering::Relaxed);
    }
    if f <= 1 {
        None
    } else {
        // SAFETY: resolved `GetLastError` export from `kernelbase.dll` or `kernel32.dll`.
        let get_err = unsafe { core::mem::transmute::<usize, unsafe extern "system" fn() -> u32>(f) };
        Some(unsafe { get_err() })
    }
}

/// Loads the DLL at `path`, returning `(base, loader)` on success.
///
/// Tries the game's own `LoadLibraryExW` and `LoadLibraryExA` imports first (keeping VIctory
/// behaviour unchanged). Only if both return 0 (for example under Darner, whose HLE
/// `LoadLibraryEx*` only loads allow-listed DLLs from System32 and refuses full paths in
/// `hotreload\`), falls back to the host's real `LoadLibraryExW` resolved from `kernelbase.dll`
/// (else `kernel32.dll`) via [`crate::win32::resolve_proc`] with `flags = 0`.
pub fn load_library_ex(path: &WidePath, ansi: Option<&[u8]>) -> Result<(usize, LibraryLoader), LoadLibraryError> {
    if let Some(f) = opt_imp!("LoadLibraryExW": fn(*const u16, usize, u32) -> usize) {
        let m = unsafe { f(path.0.as_ptr(), 0, 0) };
        if m != 0 {
            return Ok((m, LibraryLoader::GameW));
        }
    }
    if let (Some(a), Some(f)) = (ansi, opt_imp!("LoadLibraryExA": fn(*const u8, usize, u32) -> usize)) {
        let mut z = a.to_vec();
        z.push(0);
        let m = unsafe { f(z.as_ptr(), 0, 0) };
        if m != 0 {
            return Ok((m, LibraryLoader::GameA));
        }
    }
    if let Some(f) = host_load_library_ex_w() {
        let m = unsafe { f(path.0.as_ptr(), 0, 0) };
        if m != 0 {
            return Ok((m, LibraryLoader::HostW));
        }
        return Err(LoadLibraryError {
            host_last_error: host_get_last_error(),
        });
    }
    Err(LoadLibraryError { host_last_error: None })
}

/// Loads the DLL at `path` via [`load_library_ex`] and returns its base address. The system loader
/// maps it, applies its relocations and registers its unwind data; a VIper mod image has no imports
/// and no entry point, so nothing of it runs. `None` if it couldn't be loaded. Used by hot reload
/// (`viper::hot`); there is no way to unload a DLL again.
pub fn load_library(path: &WidePath, ansi: Option<&[u8]>) -> Option<usize> {
    load_library_ex(path, ansi).ok().map(|(m, _)| m)
}

// --- Process-wide memory ---------------------------------------------------------------------------

const MEM_COMMIT: u32 = 0x1000;
const MEM_RESERVE: u32 = 0x2000;
const PAGE_READWRITE: u32 = 0x04;

/// Commits `size` bytes of zeroed read-write memory at exactly `addr`. `false` if that range is
/// taken (by anything) or the game imports no `VirtualAlloc`.
pub fn alloc_at(addr: usize, size: usize) -> bool {
    let Some(f) = opt_imp!("VirtualAlloc": fn(usize, usize, u32, u32) -> usize) else {
        return false;
    };
    unsafe { f(addr, size, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE) == addr }
}

/// What the OS says about the page at `addr`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Region {
    pub base: usize,
    pub size: usize,
    pub committed: bool,
    /// Page protection (`PAGE_*`).
    pub protect: u32,
}

impl Region {
    pub fn readable(&self) -> bool {
        self.committed && self.protect & 0x100 == 0 && self.protect & 0xEE != 0
    }
    pub fn writable(&self) -> bool {
        self.committed && self.protect & 0x100 == 0 && self.protect & 0xCC != 0
    }
    pub fn executable(&self) -> bool {
        self.committed && self.protect & 0x100 == 0 && self.protect & 0xF0 != 0
    }
}

/// The region `addr` lies in (`VirtualQueryEx` on this process).
pub fn query(addr: usize) -> Option<Region> {
    let q = opt_imp!("VirtualQueryEx": fn(Handle, usize, *mut u8, usize) -> usize)?;
    let me = opt_imp!("GetCurrentProcess": fn() -> Handle)?;
    // MEMORY_BASIC_INFORMATION: base (0), region size (24), state (32), protect (36); 48 bytes.
    let mut m = [0u8; 48];
    if unsafe { q(me(), addr, m.as_mut_ptr(), m.len()) } < 40 {
        return None;
    }
    let u64_at = |o: usize| u64::from_le_bytes(m[o..o + 8].try_into().unwrap_or([0; 8]));
    let u32_at = |o: usize| u32::from_le_bytes(m[o..o + 4].try_into().unwrap_or([0; 4]));
    Some(Region {
        base: u64_at(0) as usize,
        size: u64_at(24) as usize,
        committed: u32_at(32) == MEM_COMMIT,
        protect: u32_at(36),
    })
}

// --- Safe VEH memory reader ------------------------------------------------------------------------

/// Windows `EXCEPTION_ACCESS_VIOLATION` (`STATUS_ACCESS_VIOLATION`).
pub const EXCEPTION_ACCESS_VIOLATION: u32 = 0xC000_0005;
/// Byte offset of `Rip` in Windows x86_64 `CONTEXT` (`winnt.h`):
/// `P1Home..P6Home` (48) + `ContextFlags` (4) + `MxCsr` (4) + `SegCs..SegSs` (12)
/// + `EFlags` (4) + `Dr0..Dr7` (48) + `Rax..R15` (128) = 248 (`0xF8`).
pub const CONTEXT_RIP_OFFSET: usize = 0xF8;

const EXCEPTION_CONTINUE_EXECUTION: i32 = -1;
const EXCEPTION_CONTINUE_SEARCH: i32 = 0;

static READ_VEH_HANDLE: core::sync::atomic::AtomicUsize = core::sync::atomic::AtomicUsize::new(0);
static TRY_READ_FAULTS: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(0);

#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
fn resolve_add_veh() -> Option<unsafe extern "system" fn(u32, usize) -> usize> {
    use core::sync::atomic::{AtomicUsize, Ordering};
    if let Some(f) = opt_imp!("AddVectoredExceptionHandler": fn(u32, usize) -> usize) {
        return Some(f);
    }
    static CACHE: AtomicUsize = AtomicUsize::new(0);
    let mut f = CACHE.load(Ordering::Relaxed);
    if f == 0 {
        // SAFETY: walks PEB.Ldr on Windows x64; zero IAT imports, zero TLS.
        let ptr = unsafe {
            crate::win32::resolve_proc("kernelbase.dll", "AddVectoredExceptionHandler")
                .or_else(|| crate::win32::resolve_proc("kernel32.dll", "AddVectoredExceptionHandler"))
                .or_else(|| crate::win32::resolve_proc("ntdll.dll", "RtlAddVectoredExceptionHandler"))
        };
        f = ptr.map_or(1, |p| p as usize);
        CACHE.store(f, Ordering::Relaxed);
    }
    if f <= 1 {
        None
    } else {
        // SAFETY: resolved `AddVectoredExceptionHandler` / `RtlAddVectoredExceptionHandler`.
        Some(unsafe { core::mem::transmute::<usize, unsafe extern "system" fn(u32, usize) -> usize>(f) })
    }
}

#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
fn resolve_remove_veh() -> Option<unsafe extern "system" fn(usize) -> u32> {
    use core::sync::atomic::{AtomicUsize, Ordering};
    if let Some(f) = opt_imp!("RemoveVectoredExceptionHandler": fn(usize) -> u32) {
        return Some(f);
    }
    static CACHE: AtomicUsize = AtomicUsize::new(0);
    let mut f = CACHE.load(Ordering::Relaxed);
    if f == 0 {
        // SAFETY: walks PEB.Ldr on Windows x64; zero IAT imports, zero TLS.
        let ptr = unsafe {
            crate::win32::resolve_proc("kernelbase.dll", "RemoveVectoredExceptionHandler")
                .or_else(|| crate::win32::resolve_proc("kernel32.dll", "RemoveVectoredExceptionHandler"))
                .or_else(|| crate::win32::resolve_proc("ntdll.dll", "RtlRemoveVectoredExceptionHandler"))
        };
        f = ptr.map_or(1, |p| p as usize);
        CACHE.store(f, Ordering::Relaxed);
    }
    if f <= 1 {
        None
    } else {
        // SAFETY: resolved `RemoveVectoredExceptionHandler` / `RtlRemoveVectoredExceptionHandler`.
        Some(unsafe { core::mem::transmute::<usize, unsafe extern "system" fn(usize) -> u32>(f) })
    }
}

/// Pure predicate for the VEH read guard: matches only `EXCEPTION_ACCESS_VIOLATION` whose faulting
/// `rip` lies strictly inside `[start, end)`.
#[inline]
fn veh_should_recover(exception_code: u32, rip: usize, start: usize, end: usize) -> bool {
    exception_code == EXCEPTION_ACCESS_VIOLATION && rip >= start && rip < end
}

/// Core VEH dispatch logic (lock-free, allocation-free, zero-TLS).
///
/// # Safety
/// `info` must be null or point to a valid Windows x64 `EXCEPTION_POINTERS` struct whose
/// `ExceptionRecord` and `ContextRecord` pointers (if non-null) point to readable/writable
/// `EXCEPTION_RECORD` and `CONTEXT` structs.
#[cfg_attr(not(any(test, all(target_os = "windows", target_arch = "x86_64"))), allow(dead_code))]
unsafe fn veh_dispatch(info: *mut c_void, start: usize, end: usize, fault: usize) -> i32 {
    use core::sync::atomic::Ordering;
    if info.is_null() {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    // EXCEPTION_POINTERS { PEXCEPTION_RECORD ExceptionRecord (+0x00); PCONTEXT ContextRecord (+0x08); }
    let exc_record = *(info as *const *const u8);
    let ctx_record = *((info as *const *mut u8).add(1));
    if exc_record.is_null() || ctx_record.is_null() {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    // EXCEPTION_RECORD.ExceptionCode at +0x00 (u32).
    let code = core::ptr::read_unaligned(exc_record as *const u32);
    if code != EXCEPTION_ACCESS_VIOLATION {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    // CONTEXT.Rip at +0xF8 (u64).
    let rip_ptr = ctx_record.add(CONTEXT_RIP_OFFSET) as *mut u64;
    let rip = core::ptr::read_unaligned(rip_ptr) as usize;
    if !veh_should_recover(code, rip, start, end) {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    TRY_READ_FAULTS.fetch_add(1, Ordering::Relaxed);
    core::ptr::write_unaligned(rip_ptr, fault as u64);
    EXCEPTION_CONTINUE_EXECUTION
}

// Leaf x64 reader: copies `r8` bytes from `[rdx]` to `[rcx]` using only volatile registers
// (`rcx`, `rdx`, `r8`, `r9`, `rax`) and no stack frame, so a VEH redirect to
// `viper_try_read_fault` restores control cleanly with `eax = 0` and zero stack unwinding.
#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
core::arch::global_asm!(
    ".globl viper_try_read_bytes",
    ".globl viper_try_read_start",
    ".globl viper_try_read_end",
    ".globl viper_try_read_fault",
    ".p2align 4",
    "viper_try_read_bytes:",
    "viper_try_read_start:",
    "cmp r8, 8",
    "jb 2f",
    "1:",
    "mov r9, qword ptr [rdx]",
    "mov qword ptr [rcx], r9",
    "add rdx, 8",
    "add rcx, 8",
    "sub r8, 8",
    "cmp r8, 8",
    "jae 1b",
    "2:",
    "cmp r8, 4",
    "jb 3f",
    "mov r9d, dword ptr [rdx]",
    "mov dword ptr [rcx], r9d",
    "add rdx, 4",
    "add rcx, 4",
    "sub r8, 4",
    "3:",
    "cmp r8, 2",
    "jb 4f",
    "mov r9w, word ptr [rdx]",
    "mov word ptr [rcx], r9w",
    "add rdx, 2",
    "add rcx, 2",
    "sub r8, 2",
    "4:",
    "test r8, r8",
    "jz 5f",
    "mov r9b, byte ptr [rdx]",
    "mov byte ptr [rcx], r9b",
    "5:",
    "viper_try_read_end:",
    "mov eax, 1",
    "ret",
    "viper_try_read_fault:",
    "xor eax, eax",
    "ret",
);

#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
extern "C" {
    fn viper_try_read_bytes(dst: *mut u8, src: usize, len: usize) -> u8;
    static viper_try_read_start: u8;
    static viper_try_read_end: u8;
    static viper_try_read_fault: u8;
}

#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
unsafe extern "system" fn read_veh_handler(info: *mut c_void) -> i32 {
    let start = core::ptr::addr_of!(viper_try_read_start) as usize;
    let end = core::ptr::addr_of!(viper_try_read_end) as usize;
    let fault = core::ptr::addr_of!(viper_try_read_fault) as usize;
    veh_dispatch(info, start, end, fault)
}

/// Installs the zero-TLS, zero-lock x64 VEH read guard (first in the VEH chain).
///
/// Idempotent: returns `true` if already installed or newly installed, `false` if unavailable
/// (non-Windows host or `AddVectoredExceptionHandler` could not be resolved).
pub fn install_read_veh() -> bool {
    #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
    {
        use core::sync::atomic::Ordering;
        if READ_VEH_HANDLE.load(Ordering::Acquire) != 0 {
            return true;
        }
        let Some(add_veh) = resolve_add_veh() else {
            return false;
        };
        let handler = read_veh_handler as unsafe extern "system" fn(*mut c_void) -> i32 as usize;
        // SAFETY: `read_veh_handler` has the documented `PVECTORED_EXCEPTION_HANDLER` ABI;
        // `First = 1` puts it ahead of crash-reporting VEH handlers.
        let handle = unsafe { add_veh(1, handler) };
        if handle == 0 {
            return false;
        }
        if READ_VEH_HANDLE
            .compare_exchange(0, handle, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            if let Some(remove_veh) = resolve_remove_veh() {
                // SAFETY: `handle` is our duplicate registration that lost the race.
                unsafe { remove_veh(handle) };
            }
        }
        true
    }
    #[cfg(not(all(target_os = "windows", target_arch = "x86_64")))]
    {
        false
    }
}

/// Removes the x64 VEH read guard if installed.
///
/// Idempotent and mandatory on mod hot-reload / shutdown so no dangling VEH callback remains
/// pointing into an unloaded DLL.
pub fn uninstall_read_veh() {
    use core::sync::atomic::Ordering;
    let handle = READ_VEH_HANDLE.swap(0, Ordering::AcqRel);
    #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
    if handle != 0 {
        if let Some(remove_veh) = resolve_remove_veh() {
            // SAFETY: `handle` was returned by `AddVectoredExceptionHandler` and swapped out once.
            unsafe { remove_veh(handle) };
        }
    }
    #[cfg(not(all(target_os = "windows", target_arch = "x86_64")))]
    let _ = handle;
}

/// Whether the x64 VEH read guard is currently active.
#[inline]
pub fn is_read_veh_installed() -> bool {
    use core::sync::atomic::Ordering;
    READ_VEH_HANDLE.load(Ordering::Acquire) != 0
}

/// Total number of unreadable memory reads caught by the x64 VEH read guard.
#[inline]
pub fn try_read_faults() -> u64 {
    use core::sync::atomic::Ordering;
    TRY_READ_FAULTS.load(Ordering::Relaxed)
}

#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
fn query_readable_span(addr: usize, len: usize) -> bool {
    const PAGE_SIZE: usize = 4096;
    const PAGE_MASK: usize = PAGE_SIZE - 1;
    let Some(end) = addr.checked_add(len) else {
        return false;
    };
    let mut page = addr & !PAGE_MASK;
    while page < end {
        let Some(r) = query(page) else {
            return false;
        };
        if !r.readable() {
            return false;
        }
        let Some(r_end) = r.base.checked_add(r.size) else {
            return false;
        };
        let Some(next_page) = page.checked_add(PAGE_SIZE) else {
            return false;
        };
        if page < r.base || r_end < next_page {
            return false;
        }
        page = (r_end & !PAGE_MASK).max(next_page);
    }
    true
}

/// Attempts to copy `dst.len()` bytes from `addr` into `dst`.
///
/// Returns `false` if `addr < 0x10000`, `addr + dst.len()` overflows, or the read fails:
/// - On Windows x64 when [`install_read_veh`] is active: executes the leaf asm reader directly
///   (zero `VirtualQueryEx` syscall overhead on the happy path) and catches `ACCESS_VIOLATION`.
/// - On Windows x64 when VEH is inactive: validates every spanned 4 KiB page via [`query`] before
///   copying.
/// - On non-Windows host targets (unit tests): copies after checking `addr >= 0x10000` and no
///   overflow.
///
/// # Safety
/// `dst` must not overlap `[addr, addr + dst.len())`. When VEH is not active (non-Windows hosts
/// or before [`install_read_veh`]), `addr` must remain readable across the copy.
#[inline]
pub unsafe fn try_read_bytes(addr: usize, dst: &mut [u8]) -> bool {
    if addr < 0x10000 || addr.checked_add(dst.len()).is_none() {
        return false;
    }
    if dst.is_empty() {
        return true;
    }
    #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
    {
        if is_read_veh_installed() {
            return viper_try_read_bytes(dst.as_mut_ptr(), addr, dst.len()) != 0;
        }
        if !query_readable_span(addr, dst.len()) {
            return false;
        }
        core::ptr::copy_nonoverlapping(addr as *const u8, dst.as_mut_ptr(), dst.len());
        true
    }
    #[cfg(not(all(target_os = "windows", target_arch = "x86_64")))]
    {
        core::ptr::copy_nonoverlapping(addr as *const u8, dst.as_mut_ptr(), dst.len());
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn library_loader_labels_are_distinct() {
        assert_eq!(LibraryLoader::GameW.as_str(), "game LoadLibraryExW");
        assert_eq!(LibraryLoader::GameA.as_str(), "game LoadLibraryExA");
        assert_eq!(LibraryLoader::HostW.as_str(), "host LoadLibraryExW");
    }

    #[test]
    fn context_rip_offset_matches_win64_sdk() {
        let computed = 6 * 8 + 4 + 4 + 6 * 2 + 4 + 6 * 8 + 16 * 8;
        assert_eq!(computed, 0xF8);
        assert_eq!(CONTEXT_RIP_OFFSET, 0xF8);
    }

    #[test]
    fn veh_rip_range_matching_is_half_open_and_av_only() {
        let (start, end) = (0x7ff7_1000_0000usize, 0x7ff7_1000_0040usize);
        assert!(veh_should_recover(EXCEPTION_ACCESS_VIOLATION, start, start, end));
        assert!(veh_should_recover(EXCEPTION_ACCESS_VIOLATION, start + 0x10, start, end));
        assert!(veh_should_recover(EXCEPTION_ACCESS_VIOLATION, end - 1, start, end));
        assert!(!veh_should_recover(EXCEPTION_ACCESS_VIOLATION, end, start, end));
        assert!(!veh_should_recover(EXCEPTION_ACCESS_VIOLATION, start - 1, start, end));
        assert!(!veh_should_recover(0x8000_0003, start + 4, start, end));
        assert!(!veh_should_recover(0xC000_0094, start + 4, start, end));
    }

    #[test]
    fn veh_dispatch_rewrites_context_rip_and_counts_faults() {
        let (start, end, fault) = (0x1400_0100usize, 0x1400_0140usize, 0x1400_0148usize);
        let mut exc_rec = [0u8; 64];
        let mut ctx = [0u8; 0x200];

        assert_eq!(unsafe { veh_dispatch(core::ptr::null_mut(), start, end, fault) }, EXCEPTION_CONTINUE_SEARCH);
        let mut null_fields: [*mut u8; 2] = [core::ptr::null_mut(), ctx.as_mut_ptr()];
        assert_eq!(
            unsafe { veh_dispatch(null_fields.as_mut_ptr() as *mut c_void, start, end, fault) },
            EXCEPTION_CONTINUE_SEARCH
        );
        let mut null_ctx: [*mut u8; 2] = [exc_rec.as_mut_ptr(), core::ptr::null_mut()];
        assert_eq!(
            unsafe { veh_dispatch(null_ctx.as_mut_ptr() as *mut c_void, start, end, fault) },
            EXCEPTION_CONTINUE_SEARCH
        );

        let mut ptrs: [*mut u8; 2] = [exc_rec.as_mut_ptr(), ctx.as_mut_ptr()];
        let before = try_read_faults();

        exc_rec[0..4].copy_from_slice(&EXCEPTION_ACCESS_VIOLATION.to_le_bytes());
        ctx[CONTEXT_RIP_OFFSET..CONTEXT_RIP_OFFSET + 8].copy_from_slice(&((start + 8) as u64).to_le_bytes());
        let res = unsafe { veh_dispatch(ptrs.as_mut_ptr() as *mut c_void, start, end, fault) };
        assert_eq!(res, EXCEPTION_CONTINUE_EXECUTION);
        let new_rip = u64::from_le_bytes(ctx[CONTEXT_RIP_OFFSET..CONTEXT_RIP_OFFSET + 8].try_into().unwrap()) as usize;
        assert_eq!(new_rip, fault);
        assert_eq!(try_read_faults(), before + 1);

        let outside_rip = (end + 0x20) as u64;
        ctx[CONTEXT_RIP_OFFSET..CONTEXT_RIP_OFFSET + 8].copy_from_slice(&outside_rip.to_le_bytes());
        let res_out = unsafe { veh_dispatch(ptrs.as_mut_ptr() as *mut c_void, start, end, fault) };
        assert_eq!(res_out, EXCEPTION_CONTINUE_SEARCH);
        assert_eq!(
            u64::from_le_bytes(ctx[CONTEXT_RIP_OFFSET..CONTEXT_RIP_OFFSET + 8].try_into().unwrap()),
            outside_rip
        );
        assert_eq!(try_read_faults(), before + 1);

        exc_rec[0..4].copy_from_slice(&0x8000_0003u32.to_le_bytes());
        let inside_rip = (start + 4) as u64;
        ctx[CONTEXT_RIP_OFFSET..CONTEXT_RIP_OFFSET + 8].copy_from_slice(&inside_rip.to_le_bytes());
        let res_bp = unsafe { veh_dispatch(ptrs.as_mut_ptr() as *mut c_void, start, end, fault) };
        assert_eq!(res_bp, EXCEPTION_CONTINUE_SEARCH);
        assert_eq!(
            u64::from_le_bytes(ctx[CONTEXT_RIP_OFFSET..CONTEXT_RIP_OFFSET + 8].try_into().unwrap()),
            inside_rip
        );
        assert_eq!(try_read_faults(), before + 1);
    }

    #[test]
    fn try_read_bytes_copies_valid_stack_and_rejects_low_or_overflow() {
        let src: [u8; 15] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];
        let mut dst = [0u8; 15];
        assert!(unsafe { try_read_bytes(src.as_ptr() as usize, &mut dst) });
        assert_eq!(dst, src);

        let mut buf = [0u8; 8];
        assert!(!unsafe { try_read_bytes(0, &mut buf) });
        assert!(!unsafe { try_read_bytes(0x9C, &mut buf) });
        assert!(!unsafe { try_read_bytes(0xFFFF, &mut buf) });
        assert!(!unsafe { try_read_bytes(usize::MAX - 3, &mut buf) });
        assert!(unsafe { try_read_bytes(src.as_ptr() as usize, &mut []) });
        assert!(!unsafe { try_read_bytes(0, &mut []) });
    }

    #[cfg(not(all(target_os = "windows", target_arch = "x86_64")))]
    #[test]
    fn load_library_ex_returns_unavailable_on_non_windows_host() {
        let path = WidePath::join(&[], "nonexistent.dll");
        assert_eq!(
            load_library_ex(&path, Some(b"nonexistent.dll")),
            Err(LoadLibraryError { host_last_error: None })
        );
        assert_eq!(load_library(&path, None), None);
    }
}
