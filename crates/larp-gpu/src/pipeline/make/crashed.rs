//! Tracks pipelines whose driver compilation crashed cleanly via a mapped
//! `compiling.slots` file and skips them on restart (`crashed.txt`).
//!
//! Covers unrecoverable faults (access violations outside SEH-filtered reads,
//! illegal instructions, privileged instructions, integer divide-by-zero, and
//! stack overflows) across NVIDIA, AMD, and Intel driver compilers so repeated
//! startups do not crash on the same pipeline.
//!
//! Adapted from GPL-3.0-or-later implementations in `68-hyperport` (`a679f41`),
//! `05-larp-dilih`, and `47-clancy-larp`.

use std::cell::Cell;
use std::collections::HashSet;
use std::path::Path;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};

const SLOTS: usize = 64;
const SLOT: usize = 128;
const FREE: u8 = 0;
const COMPILING: u8 = 1;
const CRASHED: u8 = 2;
const CRASHED_FILE: &str = "crashed.txt";
const SLOTS_FILE: &str = "compiling.slots";

struct Guard {
    slots: usize,
    listed: HashSet<String>,
}

static GUARD: OnceLock<Option<Guard>> = OnceLock::new();
static NEXT_SLOT: AtomicUsize = AtomicUsize::new(0);
static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

thread_local! {
    static MINE: Cell<usize> = const { Cell::new(0) };
    static IN_USE: Cell<bool> = const { Cell::new(false) };
}

fn guard() -> Option<&'static Guard> {
    GUARD.get_or_init(set_up).as_ref()
}

fn build_hex() -> String {
    crate::shader_cache::build_digest()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

fn recover_crashed_slots(dir: &Path, build: &str, bytes: &mut [u8]) -> (HashSet<String>, usize) {
    let list_file = dir.join(CRASHED_FILE);
    let stamp = format!("# build {build}");
    let mut kept = std::fs::read_to_string(&list_file).unwrap_or_default();
    if !kept.is_empty() && !kept.lines().any(|l| l.trim() == stamp) {
        tracing::info!(
            file = %list_file.display(),
            "pipelines: resetting prior crashed-pipeline list for new translator build"
        );
        let _ = std::fs::remove_file(&list_file);
        kept.clear();
    }
    let mut listed: HashSet<String> = kept
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
        .map(str::to_owned)
        .collect();
    let mut new = Vec::new();
    for slot in bytes.chunks_exact(SLOT) {
        let len = usize::from(slot[1]).min(SLOT - 2);
        if slot[0] == CRASHED
            && let Ok(key) = std::str::from_utf8(&slot[2..2 + len])
            && !key.is_empty()
            && listed.insert(key.to_owned())
        {
            new.push(key.to_owned());
        }
    }
    bytes.fill(FREE);
    let added = new.len();
    if !new.is_empty() {
        let mut text = if kept.is_empty() {
            format!(
                "# Pipelines the graphics driver's compiler crashed on (skipped on restart).\n\
                 # Delete this file to retry after a driver update.\n{stamp}\n"
            )
        } else {
            if !kept.ends_with('\n') {
                kept.push('\n');
            }
            kept
        };
        for key in &new {
            text.push_str(key);
            text.push('\n');
        }
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp = dir.join(format!("{CRASHED_FILE}.{}.{seq}.tmp", std::process::id()));
        let persisted = std::fs::write(&tmp, &text)
            .and_then(|()| std::fs::rename(&tmp, &list_file))
            .or_else(|_| {
                let _ = std::fs::remove_file(&tmp);
                std::fs::write(&list_file, &text)
            });
        if let Err(e) = persisted {
            tracing::warn!(file = %list_file.display(), error = %e, "pipelines: failed to persist crashed.txt");
        }
        tracing::warn!(
            pipelines = added,
            file = %list_file.display(),
            "pipelines: skipped pipelines that faulted driver compiler on previous run"
        );
    } else if !listed.is_empty() {
        tracing::info!(
            pipelines = listed.len(),
            file = %list_file.display(),
            "pipelines: skipping pipelines recorded in crashed.txt"
        );
    }
    (listed, added)
}

fn set_up() -> Option<Guard> {
    let dir = super::super::blobs::dir()?;
    let slots = map(&dir.join(SLOTS_FILE))?;
    // SAFETY: exclusive process-lifetime mapped region of SLOTS * SLOT bytes before any slot is used.
    let bytes = unsafe { std::slice::from_raw_parts_mut(slots as *mut u8, SLOTS * SLOT) };
    let build = build_hex();
    let (listed, _) = recover_crashed_slots(dir, &build, bytes);
    #[cfg(windows)]
    add_handler();
    Some(Guard { slots, listed })
}

#[cfg(windows)]
fn map(file: &Path) -> Option<usize> {
    use std::os::windows::io::AsRawHandle;
    use windows_sys::Win32::Foundation::CloseHandle;
    use windows_sys::Win32::System::Memory::{
        CreateFileMappingW, FILE_MAP_WRITE, MapViewOfFile, PAGE_READWRITE,
    };
    let f = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(file)
        .ok()?;
    if f.metadata().ok()?.len() != (SLOTS * SLOT) as u64 {
        f.set_len((SLOTS * SLOT) as u64).ok()?;
    }
    // SAFETY: process-lifetime mapped view of `file`; closing `mapping` and `f`
    // after `MapViewOfFile` keeps the view valid until process exit.
    unsafe {
        let mapping = CreateFileMappingW(
            f.as_raw_handle(),
            std::ptr::null(),
            PAGE_READWRITE,
            0,
            (SLOTS * SLOT) as u32,
            std::ptr::null(),
        );
        if mapping.is_null() {
            return None;
        }
        let view = MapViewOfFile(mapping, FILE_MAP_WRITE, 0, 0, SLOTS * SLOT);
        let _ = CloseHandle(mapping);
        (!view.Value.is_null()).then_some(view.Value as usize)
    }
}

#[cfg(not(windows))]
fn map(_file: &Path) -> Option<usize> {
    None
}

/// Returns whether `key` was recorded in `crashed.txt` from a previous fatal
/// driver-compiler crash on this translator build.
pub(super) fn is_listed(key: &str) -> bool {
    if super::warm_bad_disabled() {
        return false;
    }
    guard().is_some_and(|g| g.listed.contains(key))
}

struct SlotGuard {
    slot: *mut u8,
}

impl SlotGuard {
    /// Marks `slot` as `COMPILING` with `key` and sets `IN_USE` for the thread.
    ///
    /// # Safety
    /// `slot` must point to a thread-exclusive `SLOT`-byte slice.
    unsafe fn enter(slot: *mut u8, key: &str) -> Self {
        let bytes = key.as_bytes();
        let len = bytes.len().min(SLOT - 2);
        // SAFETY: caller guarantees `slot` has `SLOT` bytes exclusively for this thread.
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), slot.add(2), len);
            slot.add(1).write_volatile(len as u8);
            slot.write_volatile(COMPILING);
        }
        IN_USE.with(|u| u.set(true));
        Self { slot }
    }
}

impl Drop for SlotGuard {
    fn drop(&mut self) {
        let _ = IN_USE.try_with(|u| u.set(false));
        // SAFETY: same thread-exclusive slot from `SlotGuard::enter`.
        unsafe {
            self.slot.write_volatile(FREE);
        }
    }
}

pub(super) fn guard_making<T>(
    key: &str,
    shaders: &dyn std::fmt::Debug,
    make: impl FnOnce() -> Option<T>,
) -> Option<T> {
    if super::warm_bad_disabled() {
        return make();
    }
    let Some(g) = guard() else {
        return make();
    };
    if g.listed.contains(key) {
        static SAID: Mutex<Option<HashSet<String>>> = Mutex::new(None);
        let first = SAID
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get_or_insert_with(HashSet::new)
            .insert(key.to_owned());
        if first {
            super::SKIPPED_BAD.fetch_add(1, Ordering::Relaxed);
            tracing::warn!(key, ?shaders, "host pipeline: skipped (driver compiler crashed previously)");
        }
        return None;
    }
    let slot = MINE.with(|m| {
        if m.get() == 0 {
            let n = NEXT_SLOT.fetch_add(1, Ordering::Relaxed);
            if n < SLOTS {
                m.set(g.slots + n * SLOT);
            }
        }
        m.get()
    });
    if slot == 0 || IN_USE.with(Cell::get) {
        return make();
    }
    // SAFETY: `slot` is this thread's exclusive `SLOT`-byte slice in the
    // process-lifetime mapped region.
    let _active = unsafe { SlotGuard::enter(slot as *mut u8, key) };
    make()
}

#[cfg(windows)]
fn add_handler() {
    use windows_sys::Win32::Foundation::EXCEPTION_ACCESS_VIOLATION;
    use windows_sys::Win32::System::Diagnostics::Debug::{
        AddVectoredExceptionHandler, EXCEPTION_CONTINUE_SEARCH, EXCEPTION_POINTERS,
    };
    unsafe extern "system" fn on_fault(info: *mut EXCEPTION_POINTERS) -> i32 {
        const ENDING: [i32; 5] = [
            EXCEPTION_ACCESS_VIOLATION,
            0xC000_001D_u32 as i32,
            0xC000_0096_u32 as i32,
            0xC000_0094_u32 as i32,
            0xC000_00FD_u32 as i32,
        ];
        // SAFETY: OS exception record is valid for the duration of the handler.
        let code = unsafe {
            info.as_ref()
                .and_then(|i| i.ExceptionRecord.as_ref())
                .map_or(0, |r| r.ExceptionCode)
        };
        if ENDING.contains(&code) && IN_USE.try_with(Cell::get).unwrap_or(false) {
            let slot = MINE.try_with(Cell::get).unwrap_or(0);
            if slot != 0 {
                // SAFETY: exclusive thread slot in mapped region.
                unsafe { (slot as *mut u8).write_volatile(CRASHED) };
            }
        }
        EXCEPTION_CONTINUE_SEARCH
    }
    // SAFETY: read-only inspection + volatile slot mark, always continues search.
    unsafe { AddVectoredExceptionHandler(1, Some(on_fault)) };
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(tag: &str) -> std::path::PathBuf {
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "larp-crashed-test-{tag}-{}-{seq}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn write_slot(buf: &mut [u8], idx: usize, state: u8, key: &str) {
        let slot = &mut buf[idx * SLOT..(idx + 1) * SLOT];
        let b = key.as_bytes();
        let len = b.len().min(SLOT - 2);
        slot[0] = state;
        slot[1] = len as u8;
        slot[2..2 + len].copy_from_slice(&b[..len]);
    }

    #[test]
    fn recover_crashed_slots_persists_crashed_keys_and_resets_on_build_change() {
        let dir = temp_dir("recover");
        let mut slots = vec![FREE; SLOTS * SLOT];
        write_slot(&mut slots, 0, CRASHED, "pipe-crashed-a");
        write_slot(&mut slots, 1, COMPILING, "pipe-still-compiling");
        write_slot(&mut slots, 2, CRASHED, "pipe-crashed-b");

        let (listed, added) = recover_crashed_slots(&dir, "build1111", &mut slots);
        assert_eq!(added, 2);
        assert!(listed.contains("pipe-crashed-a"));
        assert!(listed.contains("pipe-crashed-b"));
        assert!(!listed.contains("pipe-still-compiling"));
        assert!(slots.iter().all(|&b| b == FREE), "slots must be cleared after recovery");

        // Same build reloads existing entries and appends new ones without duplicates.
        write_slot(&mut slots, 3, CRASHED, "pipe-crashed-a");
        write_slot(&mut slots, 4, CRASHED, "pipe-crashed-c");
        let (listed2, added2) = recover_crashed_slots(&dir, "build1111", &mut slots);
        assert_eq!(added2, 1);
        assert_eq!(listed2.len(), 3);
        assert!(listed2.contains("pipe-crashed-c"));

        // Different translator build resets the old crashed list cleanly.
        let (listed3, added3) = recover_crashed_slots(&dir, "build2222", &mut slots);
        assert_eq!(added3, 0);
        assert!(listed3.is_empty());
        assert!(!dir.join(CRASHED_FILE).exists());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn slot_guard_marks_compiling_and_clears_on_return_and_unwind() {
        let mut slot = [FREE; SLOT];
        {
            // SAFETY: exclusive local array of `SLOT` bytes.
            let _g = unsafe { SlotGuard::enter(slot.as_mut_ptr(), "key-normal") };
            assert_eq!(slot[0], COMPILING);
            assert_eq!(slot[1], 10);
            assert_eq!(&slot[2..12], b"key-normal");
            assert!(IN_USE.with(Cell::get));
        }
        assert_eq!(slot[0], FREE);
        assert!(!IN_USE.with(Cell::get));

        let ptr = slot.as_mut_ptr() as usize;
        let panicked = std::panic::catch_unwind(|| {
            // SAFETY: exclusive local array of `SLOT` bytes.
            let _g = unsafe { SlotGuard::enter(ptr as *mut u8, "key-panic") };
            panic!("simulated panic while compiling");
        });
        assert!(panicked.is_err());
        assert_eq!(slot[0], FREE);
        assert!(!IN_USE.with(Cell::get));
    }
}
