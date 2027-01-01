//! Virtual drives over host folders: on the console, title storage is a
//! drive of its own, and titles build paths on that assumption.
//!
//! Every title import that takes a path is bound here. A path on a virtual
//! drive (`X:\..`, `X:/..`, `X:`, `\\?\X:\..`) is rewritten to the host
//! folder behind it and handed to the host's own function; any other path
//! goes to the host unchanged. A rewritten narrow path goes to the host's
//! wide twin, so host folders outside the ANSI code page work; never to our
//! wide wrapper, which would rewrite the host path a second time when its
//! drive letter is mounted too. Letters are chosen among those the host
//! does not use, so no host drive is hidden.
#![allow(non_snake_case)]
#![allow(clippy::not_unsafe_ptr_arg_deref)]
#![allow(clippy::too_many_arguments)]

use std::ffi::{CStr, c_char, c_void};
use std::os::windows::ffi::OsStrExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU32, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

use windows_sys::Win32::Globalization::{CP_ACP, MultiByteToWideChar};
use windows_sys::Win32::Storage::FileSystem::GetLogicalDrives;

use crate::{HleExport, HleModule, hle_export};

mod read_again;

/// The host's own function: what the import would have been bound to.
macro_rules! host {
    ($dll:literal, $name:literal: $ty:ty) => {{
        static ADDRESS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        let address = *ADDRESS.get_or_init(|| {
            crate::host::function($dll, $name)
                .unwrap_or_else(|| panic!("the host lacks {}!{}", $dll, $name))
        });
        // SAFETY: the host exports this function with this signature.
        unsafe { std::mem::transmute::<usize, $ty>(address) }
    }};
}
pub(crate) use host;

/// Immutable mounted drive root kept alive for the process lifetime so
/// lock-free `Acquire` readers never contend or hit use-after-free.
struct DriveEntry {
    root: Box<[u16]>,
}

const EMPTY_DRIVE: AtomicPtr<DriveEntry> = AtomicPtr::new(std::ptr::null_mut());
/// Lock-free O(1) virtual drive table indexed by `(letter.to_ascii_uppercase() - b'A')`.
static DRIVES: [AtomicPtr<DriveEntry>; 26] = [EMPTY_DRIVE; 26];
/// Bitmask of mounted drive slots whose host root is a non-root directory (length > 3),
/// allowing lock-free zero-alloc `Drive::holds` prefix checks (`121-cointosser` `files.rs:36-77`).
static NON_ROOT_MOUNT_MASK: AtomicU32 = AtomicU32::new(0);
/// Write-only lock serializing rare startup `mount`/`mount_at` mutations.
static MOUNT_LOCK: Mutex<()> = Mutex::new(());
/// Replaced `DriveEntry` allocations retained for process lifetime (zero UAF risk).
static RETIRED_DRIVES: Mutex<Vec<Box<DriveEntry>>> = Mutex::new(Vec::new());

/// Read-only `G:\` copy-on-write overlay root (explicit overrides derived beside `T:\`).
static GAME_OVERLAY_EXPLICIT: AtomicPtr<DriveEntry> = AtomicPtr::new(std::ptr::null_mut());
static GAME_OVERLAY_DERIVED: AtomicPtr<DriveEntry> = AtomicPtr::new(std::ptr::null_mut());
static OVERLAY_HAS_FILES: AtomicBool = AtomicBool::new(false);
static OVERLAY_HAS_TOMBSTONES: AtomicBool = AtomicBool::new(false);
/// Stage 0 VFS telemetry counters (`FN2-IO.3`).
static VFS_FAST_HITS: AtomicU64 = AtomicU64::new(0);
static VFS_OVERLAY_READS: AtomicU64 = AtomicU64::new(0);
static VFS_OVERLAY_WRITES: AtomicU64 = AtomicU64::new(0);

const OVERLAY_TOMBSTONE_DIR: &str = ".__deleted";
const SMALL_PATH_CAP: usize = 260;

#[cfg(test)]
static OVERLAY_ENV_OVERRIDE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

fn drive_index(letter: u16) -> Option<usize> {
    let b = u8::try_from(letter).ok()?.to_ascii_uppercase();
    b.is_ascii_uppercase().then(|| usize::from(b - b'A'))
}

fn lookup_drive(letter: u16) -> Option<&'static [u16]> {
    let idx = drive_index(letter)?;
    let ptr = DRIVES[idx].load(Ordering::Acquire);
    if ptr.is_null() {
        None
    } else {
        // SAFETY: entries stored in `DRIVES` are immutable and retained in
        // `RETIRED_DRIVES` when replaced, so they stay valid for process lifetime.
        Some(unsafe { &(*ptr).root })
    }
}

fn strip_verbatim_prefix(path: &[u16]) -> &[u16] {
    const DOS_DEV: [u16; 4] = [b'\\' as u16, b'?' as u16, b'?' as u16, b'\\' as u16];
    const SHORT_DEV: [u16; 3] = [b'\\' as u16, b'?' as u16, b'\\' as u16];
    if let Some(rest) = path.strip_prefix(&VERBATIM[..]) {
        rest
    } else if let Some(rest) = path.strip_prefix(&DOS_DEV[..]) {
        rest
    } else if let Some(rest) = path.strip_prefix(&SHORT_DEV[..]) {
        rest
    } else {
        path
    }
}

/// Whether `root` is a non-root host directory (`len > 3`, e.g. `G:\GTAVI`, not `G:\`).
fn is_non_root_dir(root: &[u16]) -> bool {
    let mut core = strip_verbatim_prefix(root);
    while core.last().is_some_and(|c| SEPARATORS.contains(c)) {
        core = &core[..core.len() - 1];
    }
    core.len() > 3
}

/// Lock-free, allocation-free check for whether `path` already starts with
/// the non-root mounted host directory `root` (`Drive::holds`).
fn root_holds(root: &[u16], path: &[u16]) -> bool {
    let mut root_core = strip_verbatim_prefix(root);
    while root_core.last().is_some_and(|c| SEPARATORS.contains(c)) {
        root_core = &root_core[..root_core.len() - 1];
    }
    if root_core.len() <= 3 {
        return false;
    }
    let path_core = strip_verbatim_prefix(path);
    let fold = |u: u16| -> u16 {
        if u == u16::from(b'/') {
            u16::from(b'\\')
        } else if u < 128 {
            u16::from((u as u8).to_ascii_lowercase())
        } else {
            u
        }
    };
    let fast_match = path_core.len() >= root_core.len()
        && root_core
            .iter()
            .zip(path_core.iter())
            .all(|(&r, &p)| fold(r) == fold(p));
    let (matched, rest) = if fast_match {
        (true, &path_core[root_core.len()..])
    } else if root_core.iter().any(|&u| u >= 128) || path_core.iter().any(|&u| u >= 128) {
        // Unicode lowercase fallback without heap allocation.
        let norm = |u: char| if u == '/' { '\\' } else { u };
        let mut r_chars = char::decode_utf16(root_core.iter().copied())
            .flat_map(|c| norm(c.unwrap_or(char::REPLACEMENT_CHARACTER)).to_lowercase());
        let mut p_chars = char::decode_utf16(path_core.iter().copied())
            .flat_map(|c| norm(c.unwrap_or(char::REPLACEMENT_CHARACTER)).to_lowercase());
        if !r_chars.all(|rc| p_chars.next() == Some(rc)) {
            return false;
        }
        return matches!(p_chars.next(), None | Some('\\'));
    } else {
        (false, &[][..])
    };
    matched && rest.first().is_none_or(|c| SEPARATORS.contains(c))
}

/// Returns `true` when `path` already points inside any mounted non-root host
/// directory (fixes installs living on a real `G:\` or `T:\` drive).
fn any_drive_holds(path: &[u16]) -> bool {
    let mut mask = NON_ROOT_MOUNT_MASK.load(Ordering::Acquire);
    while mask != 0 {
        let idx = mask.trailing_zeros() as usize;
        mask &= mask - 1;
        let ptr = DRIVES[idx].load(Ordering::Acquire);
        if !ptr.is_null() {
            // SAFETY: entries stored in `DRIVES` live for process lifetime (`RETIRED_DRIVES`).
            let root = unsafe { &(*ptr).root };
            if root_holds(root, path) {
                return true;
            }
        }
    }
    false
}

fn store_drive_slot(slot: &AtomicPtr<DriveEntry>, root: Vec<u16>) {
    let new_ptr = Box::into_raw(Box::new(DriveEntry {
        root: root.into_boxed_slice(),
    }));
    let old = slot.swap(new_ptr, Ordering::AcqRel);
    if !old.is_null() {
        // SAFETY: `old` came from `Box::into_raw` above and is retained for any
        // concurrent reader still holding a reference loaded before `swap`.
        RETIRED_DRIVES
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(unsafe { Box::from_raw(old) });
    }
}

fn set_non_root_mask(idx: usize, non_root: bool) {
    let bit = 1u32 << idx;
    if non_root {
        NON_ROOT_MOUNT_MASK.fetch_or(bit, Ordering::Release);
    } else {
        NON_ROOT_MOUNT_MASK.fetch_and(!bit, Ordering::Release);
    }
}

fn overlay_asked(value: Option<&str>) -> bool {
    !value.is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"))
}

fn overlay_enabled() -> bool {
    #[cfg(test)]
    match OVERLAY_ENV_OVERRIDE.load(Ordering::Relaxed) {
        1 => return false,
        2 => return true,
        _ => {}
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = overlay_asked(std::env::var("LARP_RO_GAME_OVERLAY").ok().as_deref());
        tracing::info!(
            on,
            "files: read-only G:\\ copy-on-write overlay (LARP_RO_GAME_OVERLAY=0: disable)"
        );
        on
    })
}

fn active_overlay_root() -> Option<&'static [u16]> {
    if !overlay_enabled() {
        return None;
    }
    let explicit = GAME_OVERLAY_EXPLICIT.load(Ordering::Acquire);
    let ptr = if !explicit.is_null() {
        explicit
    } else {
        GAME_OVERLAY_DERIVED.load(Ordering::Acquire)
    };
    if ptr.is_null() {
        None
    } else {
        // SAFETY: same lifetime invariant as `lookup_drive`.
        Some(unsafe { &(*ptr).root })
    }
}

fn dir_non_empty(path: &Path) -> bool {
    std::fs::read_dir(path)
        .ok()
        .and_then(|mut it| it.next())
        .is_some()
}

fn refresh_overlay_flags(root_wide_slice: &[u16]) {
    let root = PathBuf::from(String::from_utf16_lossy(root_wide_slice));
    let has_files = dir_non_empty(&root);
    let has_tombs = has_files && dir_non_empty(&root.join(OVERLAY_TOMBSTONE_DIR));
    OVERLAY_HAS_FILES.store(has_files, Ordering::Release);
    OVERLAY_HAS_TOMBSTONES.store(has_tombs, Ordering::Release);
}

/// Configures the local copy-on-write overlay root for read-only `G:\`.
/// When unset, `mount_at('T', temp)` derives `<temp>/../overlay/G`.
pub fn set_game_overlay(root: &Path) {
    let _guard = MOUNT_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let wide = root_wide(root);
    refresh_overlay_flags(&wide);
    tracing::info!(root = %root.display(), "files: G:\\ read-only overlay root configured");
    store_drive_slot(&GAME_OVERLAY_EXPLICIT, wide);
}

/// Returns `(vfs_fast_hits, vfs_overlay_reads, vfs_overlay_writes)`.
pub fn vfs_stats() -> (u64, u64, u64) {
    (
        VFS_FAST_HITS.load(Ordering::Relaxed),
        VFS_OVERLAY_READS.load(Ordering::Relaxed),
        VFS_OVERLAY_WRITES.load(Ordering::Relaxed),
    )
}

#[inline]
fn record_fast_hit() {
    let n = VFS_FAST_HITS.fetch_add(1, Ordering::Relaxed) + 1;
    if n == 1 || n == 1024 || n & 0xFFFF == 0 {
        tracing::info!(vfs_fast_hits = n, "files: lock-free VFS fast path active");
    }
}

#[inline]
fn record_overlay_read() {
    let n = VFS_OVERLAY_READS.fetch_add(1, Ordering::Relaxed) + 1;
    if n.is_power_of_two() {
        tracing::info!(vfs_overlay_reads = n, "files: read-only G:\\ overlay read hit");
    }
}

#[inline]
fn record_overlay_write() {
    let n = VFS_OVERLAY_WRITES.fetch_add(1, Ordering::Relaxed) + 1;
    if n.is_power_of_two() {
        tracing::info!(vfs_overlay_writes = n, "files: read-only G:\\ overlay write redirected");
    }
}

/// Gives the host folder `root` a drive letter (the same one if it already
/// has one): the highest letter neither the host nor another mount uses.
pub fn mount(root: &Path) -> Option<char> {
    let wide = root_wide(root);
    let _guard = MOUNT_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    for (idx, slot) in DRIVES.iter().enumerate() {
        let ptr = slot.load(Ordering::Relaxed);
        if !ptr.is_null() {
            // SAFETY: holding `MOUNT_LOCK` ensures `ptr` stays valid.
            if unsafe { &(&(*ptr).root)[..] } == wide.as_slice() {
                return char::from_u32(u32::from(b'A') + idx as u32);
            }
        }
    }
    // SAFETY: no arguments.
    let host = unsafe { GetLogicalDrives() };
    let letter = (b'D'..=b'Z').rev().find(|&l| {
        let idx = usize::from(l - b'A');
        host >> idx & 1 == 0 && DRIVES[idx].load(Ordering::Relaxed).is_null()
    })?;
    tracing::debug!(drive = %char::from(letter), root = %root.display(), "virtual drive: mounted");
    let idx = usize::from(letter - b'A');
    let non_root = is_non_root_dir(&wide);
    store_drive_slot(&DRIVES[idx], wide);
    set_non_root_mask(idx, non_root);
    Some(letter.into())
}

/// Gives the host folder `root` a drive letter the console fixes (titles
/// open their package as `G:\..` and temporary files as `T:\..`). A host
/// drive of that letter is hidden from the title.
pub fn mount_at(letter: char, root: &Path) {
    let letter = letter.to_ascii_uppercase();
    let Some(index) = u32::from(letter)
        .checked_sub(u32::from('A'))
        .filter(|i| *i < 26)
    else {
        return;
    };
    // SAFETY: no arguments.
    let hides_host_drive = unsafe { GetLogicalDrives() } >> index & 1 != 0;
    tracing::debug!(drive = %letter, root = %root.display(), hides_host_drive, "virtual drive: mounted");
    let _guard = MOUNT_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let wide = root_wide(root);
    let non_root = is_non_root_dir(&wide);
    store_drive_slot(&DRIVES[index as usize], wide);
    set_non_root_mask(index as usize, non_root);
    if letter == 'T' {
        let abs = std::path::absolute(root).unwrap_or_else(|_| root.to_owned());
        if let Some(parent) = abs.parent() {
            let derived = parent.join("overlay").join("G");
            let wide = root_wide(&derived);
            if GAME_OVERLAY_EXPLICIT.load(Ordering::Acquire).is_null() {
                refresh_overlay_flags(&wide);
                tracing::info!(
                    root = %derived.display(),
                    "files: G:\\ read-only overlay derived beside T:\\"
                );
            }
            store_drive_slot(&GAME_OVERLAY_DERIVED, wide);
        }
    }
}

/// `root` as UTF-16, absolute, without trailing separators (a drive root
/// keeps its own).
fn root_wide(root: &Path) -> Vec<u16> {
    let root = std::path::absolute(root).unwrap_or_else(|_| root.to_owned());
    let mut wide: Vec<u16> = root.as_os_str().encode_wide().collect();
    let minimum = if wide.starts_with(&VERBATIM) { VERBATIM.len() + 3 } else { 3 };
    while wide.len() > minimum && wide.last().is_some_and(|c| SEPARATORS.contains(c)) {
        wide.pop();
    }
    wide
}

const SEPARATORS: [u16; 2] = [b'\\' as u16, b'/' as u16];
const VERBATIM: [u16; 4] = [b'\\' as u16, b'\\' as u16, b'?' as u16, b'\\' as u16];

/// Host paths from this length on take the `\\?\` form, which lifts the
/// host's MAX_PATH limit (248 characters for a directory, 260 for a file).
const LONG: usize = 248;

/// Maximum NUL scan, in code units for wide paths or bytes for ANSI (`#4044`).
const PATH_CAP: usize = 32_768;

/// Stack-buffered UTF-16 path (`[u16; 260]` fast path) falling back seamlessly
/// to `Vec<u16>` for `>260`-code-unit `\\?\` paths (`FN2-IO.3`).
pub(crate) enum SmallWidePath {
    Inline {
        buf: [u16; SMALL_PATH_CAP],
        len: usize,
    },
    Heap(Vec<u16>),
}

impl SmallWidePath {
    fn new() -> Self {
        Self::Inline {
            buf: [0; SMALL_PATH_CAP],
            len: 0,
        }
    }

    pub(crate) fn as_slice(&self) -> &[u16] {
        match self {
            Self::Inline { buf, len } => &buf[..*len],
            Self::Heap(v) => v.as_slice(),
        }
    }

    fn as_ptr(&self) -> *const u16 {
        self.as_slice().as_ptr()
    }

    fn len(&self) -> usize {
        self.as_slice().len()
    }

    fn last(&self) -> Option<u16> {
        self.as_slice().last().copied()
    }

    #[cfg(test)]
    fn is_heap(&self) -> bool {
        matches!(self, Self::Heap(_))
    }

    fn truncate(&mut self, new_len: usize) {
        match self {
            Self::Inline { len, .. } => {
                if new_len < *len {
                    *len = new_len;
                }
            }
            Self::Heap(v) => v.truncate(new_len),
        }
    }

    fn promote_for(&mut self, additional: usize) {
        if let Self::Inline { buf, len } = self {
            let mut v = Vec::with_capacity((*len + additional).max(SMALL_PATH_CAP * 2));
            v.extend_from_slice(&buf[..*len]);
            *self = Self::Heap(v);
        }
    }

    fn push(&mut self, unit: u16) {
        match self {
            Self::Inline { buf, len } if *len < SMALL_PATH_CAP => {
                buf[*len] = unit;
                *len += 1;
            }
            Self::Heap(v) => v.push(unit),
            Self::Inline { .. } => {
                self.promote_for(1);
                if let Self::Heap(v) = self {
                    v.push(unit);
                }
            }
        }
    }

    fn extend_from_slice(&mut self, slice: &[u16]) {
        match self {
            Self::Inline { buf, len } if *len + slice.len() <= SMALL_PATH_CAP => {
                buf[*len..*len + slice.len()].copy_from_slice(slice);
                *len += slice.len();
            }
            Self::Heap(v) => v.extend_from_slice(slice),
            Self::Inline { .. } => {
                self.promote_for(slice.len());
                if let Self::Heap(v) = self {
                    v.extend_from_slice(slice);
                }
            }
        }
    }

    fn to_vec(&self) -> Vec<u16> {
        self.as_slice().to_vec()
    }
}

/// Normalize only the virtual tail, never popping part of the mount root.
/// Use the output itself as the component stack, including for short paths.
/// Adapted from Selene0623, VODKA #4044 (GPL-3.0-or-later).
fn push_tail(out: &mut SmallWidePath, tail: &[u16]) {
    let backslash = u16::from(b'\\');
    let dot = u16::from(b'.');
    let root = out.len();
    for part in tail.split(|c| SEPARATORS.contains(c)) {
        match part {
            [] => {}
            [d] if *d == dot => {}
            [d, e] if [*d, *e] == [dot; 2] => {
                let keep = out.as_slice()[root..]
                    .iter()
                    .rposition(|&c| c == backslash)
                    .unwrap_or(0);
                out.truncate(root + keep);
            }
            _ => {
                if out.last() != Some(backslash) {
                    out.push(backslash);
                }
                out.extend_from_slice(part);
            }
        }
    }
    // Preserve directory syntax, including the existing bare drive mapping.
    if (tail.is_empty() || tail.last().is_some_and(|c| SEPARATORS.contains(c)))
        && out.last() != Some(backslash)
    {
        out.push(backslash);
    }
}

fn split_virtual(path: &[u16]) -> Option<(&[u16], u16, &[u16])> {
    let (prefix, rest) = match path.strip_prefix(&VERBATIM[..]) {
        Some(rest) => (&VERBATIM[..], rest),
        None => (&[][..], path),
    };
    let &[letter, colon, ..] = rest else {
        return None;
    };
    if colon != u16::from(b':') {
        return None;
    }
    let letter = u8::try_from(letter).ok().filter(u8::is_ascii_alphabetic)?;
    Some((prefix, u16::from(letter.to_ascii_uppercase()), &rest[2..]))
}

/// Lock-free check for whether the virtual drive backing `path` is mounted and
/// its host root directory currently exists on disk.
pub(crate) fn mounted_root_exists(path: &[u16]) -> bool {
    let Some((_, letter, _)) = split_virtual(path) else {
        return false;
    };
    let Some(root) = lookup_drive(letter) else {
        return false;
    };
    PathBuf::from(String::from_utf16_lossy(root)).is_dir()
}

/// Lock-free stack-buffered virtual path rewrite (`0` locks, `0` allocs <= 260 units).
pub(crate) fn translate_small(path: &[u16]) -> Option<SmallWidePath> {
    let (prefix, letter, tail) = split_virtual(path)?;
    let root = lookup_drive(letter)?;
    if any_drive_holds(path) {
        return None;
    }
    record_fast_hit();
    Some(mounted_path_small(prefix, root, tail))
}

/// The host path, NUL-terminated, for `path` (without its NUL) if it is on
/// a virtual drive.
pub(crate) fn translate(path: &[u16]) -> Option<Vec<u16>> {
    translate_small(path).map(|p| p.to_vec())
}

fn mounted_path_small(prefix: &[u16], root: &[u16], tail: &[u16]) -> SmallWidePath {
    let join = !root.last().is_some_and(|c| SEPARATORS.contains(c))
        && !tail.first().is_some_and(|c| SEPARATORS.contains(c));
    let verbatim = !prefix.is_empty() || root.len() + usize::from(join) + tail.len() >= LONG;
    let mut out = SmallWidePath::new();
    if !verbatim || root.starts_with(&VERBATIM) {
        out.extend_from_slice(root);
    } else {
        out.extend_from_slice(&VERBATIM);
        if let Some(unc) = root.strip_prefix(&[u16::from(b'\\'); 2][..]) {
            out.extend_from_slice(&[b'U' as u16, b'N' as u16, b'C' as u16, b'\\' as u16]);
            out.extend_from_slice(unc);
        } else {
            out.extend_from_slice(root);
        }
    }
    push_tail(&mut out, tail);
    out.push(0);
    out
}

#[cfg(test)]
fn mounted_path(prefix: &[u16], root: &[u16], tail: &[u16]) -> Vec<u16> {
    mounted_path_small(prefix, root, tail).to_vec()
}

/// Normalized relative tail (no leading/trailing separator, no `..` escape).
fn normalize_rel_tail(tail: &[u16]) -> SmallWidePath {
    let mut rel = SmallWidePath::new();
    push_tail(&mut rel, tail);
    let trimmed_end = rel
        .as_slice()
        .iter()
        .rposition(|&c| !SEPARATORS.contains(&c))
        .map_or(0, |i| i + 1);
    rel.truncate(trimmed_end);
    rel
}

struct GameOverlay {
    real: SmallWidePath,
    overlay: SmallWidePath,
    tomb: SmallWidePath,
    is_root: bool,
}

fn build_game_overlay(prefix: &[u16], game_root: &[u16], overlay_root: &[u16], tail: &[u16]) -> GameOverlay {
    let real = mounted_path_small(prefix, game_root, tail);
    let rel = normalize_rel_tail(tail);
    let rel_slice = rel.as_slice();
    let rel_trimmed = rel_slice
        .iter()
        .position(|&c| !SEPARATORS.contains(&c))
        .map_or(&[][..], |start| &rel_slice[start..]);
    let is_root = rel_trimmed.is_empty();
    let overlay = mounted_path_small(prefix, overlay_root, tail);
    let mut tomb_tail = SmallWidePath::new();
    for b in OVERLAY_TOMBSTONE_DIR.bytes() {
        tomb_tail.push(u16::from(b));
    }
    if !is_root {
        tomb_tail.push(u16::from(b'\\'));
        tomb_tail.extend_from_slice(rel_trimmed);
    }
    let tomb = mounted_path_small(prefix, overlay_root, tomb_tail.as_slice());
    GameOverlay {
        real,
        overlay,
        tomb,
        is_root,
    }
}

fn game_overlay_for_slice(path: &[u16]) -> Option<GameOverlay> {
    let (prefix, letter, tail) = split_virtual(path)?;
    if letter != u16::from(b'G') {
        return None;
    }
    if any_drive_holds(path) {
        return None;
    }
    let overlay_root = active_overlay_root()?;
    let game_root = lookup_drive(letter)?;
    Some(build_game_overlay(prefix, game_root, overlay_root, tail))
}

fn read_wide_slice<'a>(path: *const u16) -> Option<&'a [u16]> {
    if path.is_null() {
        return None;
    }
    // SAFETY: the title passes a NUL-terminated path.
    unsafe {
        let len = (0..PATH_CAP).take_while(|&i| *path.add(i) != 0).count();
        (len < PATH_CAP).then(|| std::slice::from_raw_parts(path, len))
    }
}

/// A title's wide path: the host path when it is on a virtual drive, else
/// the title's own pointer.
struct Wide(*const u16, Option<SmallWidePath>);

impl Wide {
    fn ptr(&self) -> *const u16 {
        self.1.as_ref().map_or(self.0, SmallWidePath::as_ptr)
    }
}

fn wide(path: *const u16) -> Wide {
    let Some(path_slice) = read_wide_slice(path) else {
        return Wide(path, None);
    };
    let host = translate_small(path_slice);
    trace(path_slice, host.as_ref().map(SmallWidePath::as_slice));
    Wide(path, host)
}

/// Every title path at trace level, with the host path if rewritten.
fn trace(path: &[u16], host: Option<&[u16]>) {
    if tracing::enabled!(tracing::Level::TRACE) {
        tracing::trace!(
            path = %String::from_utf16_lossy(path),
            host = host.map(|h| String::from_utf16_lossy(&h[..h.len().saturating_sub(1)])),
            "title path: passed to the host"
        );
    }
}

/// Decodes an ANSI virtual-drive path into UTF-16 without heap allocation for <= 260 units.
fn decode_narrow_candidate(path: *const c_char) -> Option<SmallWidePath> {
    if path.is_null() {
        return None;
    }
    // SAFETY: the title passes a NUL-terminated path.
    let bytes = unsafe {
        let len = (0..PATH_CAP).take_while(|&i| *path.add(i) != 0).count();
        if len == PATH_CAP {
            return None;
        }
        std::slice::from_raw_parts(path.cast::<u8>(), len)
    };
    // The drive part is ASCII in every code page; decode only candidates.
    match bytes.strip_prefix(br"\\?\").unwrap_or(bytes) {
        [letter, b':', ..] if letter.is_ascii_alphabetic() => {}
        _ => {
            if tracing::enabled!(tracing::Level::TRACE) {
                tracing::trace!(path = %String::from_utf8_lossy(bytes), "title path: passed to the host");
            }
            return None;
        }
    }
    let len = i32::try_from(bytes.len()).ok()?;
    let mut stack = [0u16; SMALL_PATH_CAP];
    // SAFETY: attempt fast inline decode into stack buffer first.
    let n = unsafe {
        MultiByteToWideChar(
            CP_ACP,
            0,
            bytes.as_ptr(),
            len,
            stack.as_mut_ptr(),
            SMALL_PATH_CAP as i32,
        )
    };
    if n > 0 {
        let mut out = SmallWidePath::new();
        out.extend_from_slice(&stack[..n as usize]);
        return Some(out);
    }
    // Fallback for >260 code units.
    // SAFETY: sizing call, then a call with room for `n` units.
    let wide = unsafe {
        let needed = MultiByteToWideChar(CP_ACP, 0, bytes.as_ptr(), len, std::ptr::null_mut(), 0);
        let mut wide = vec![0u16; usize::try_from(needed).ok()?];
        MultiByteToWideChar(CP_ACP, 0, bytes.as_ptr(), len, wide.as_mut_ptr(), needed);
        wide
    };
    Some(SmallWidePath::Heap(wide))
}

/// A narrow path (ANSI code page, as the host decodes it) on a virtual
/// drive, as a wide host path (stack-buffered for standard paths).
#[cfg(test)]
fn narrow(path: *const c_char) -> Option<SmallWidePath> {
    let wide = decode_narrow_candidate(path)?;
    let host = translate_small(wide.as_slice());
    trace(wide.as_slice(), host.as_ref().map(SmallWidePath::as_slice));
    host
}

// Low-level host file-system helpers for the read-only `G:\` copy-on-write overlay.
// Calling `host!(...)` bypasses our wrappers directly (zero recursion).
const INVALID_FILE_ATTRIBUTES: u32 = u32::MAX;
const FILE_ATTRIBUTE_READONLY: u32 = 0x1;
const FILE_ATTRIBUTE_DIRECTORY: u32 = 0x10;
const FILE_ATTRIBUTE_NORMAL: u32 = 0x80;
const ERROR_FILE_NOT_FOUND: u32 = 2;
const ERROR_FILE_EXISTS: u32 = 80;
const ERROR_ALREADY_EXISTS: u32 = 183;
const INVALID_HANDLE_VALUE: Handle = -1isize as Handle;
const GENERIC_WRITE: u32 = 0x4000_0000;
const GENERIC_ALL: u32 = 0x1000_0000;
const FILE_WRITE_DATA: u32 = 0x2;
const FILE_APPEND_DATA: u32 = 0x4;
const FILE_WRITE_EA: u32 = 0x10;
const FILE_WRITE_ATTRIBUTES: u32 = 0x100;
const DELETE_ACCESS: u32 = 0x0001_0000;
const FILE_FLAG_DELETE_ON_CLOSE: u32 = 0x0400_0000;
const CREATE_NEW: u32 = 1;
const CREATE_ALWAYS: u32 = 2;
const OPEN_EXISTING: u32 = 3;
const OPEN_ALWAYS: u32 = 4;
const TRUNCATE_EXISTING: u32 = 5;
const MOVEFILE_REPLACE_EXISTING: u32 = 0x1;
const ENOENT: i32 = 2;

#[inline]
fn host_get_attrs(path: *const u16) -> u32 {
    host!("kernel32.dll", "GetFileAttributesW": extern "system" fn(*const u16) -> u32)(path)
}

#[inline]
fn host_set_attrs(path: *const u16, attrs: u32) -> i32 {
    host!("kernel32.dll", "SetFileAttributesW": extern "system" fn(*const u16, u32) -> i32)(path, attrs)
}

#[inline]
fn host_delete_file(path: *const u16) -> i32 {
    host!("kernel32.dll", "DeleteFileW": extern "system" fn(*const u16) -> i32)(path)
}

#[inline]
fn host_remove_dir(path: *const u16) -> i32 {
    host!("kernel32.dll", "RemoveDirectoryW": extern "system" fn(*const u16) -> i32)(path)
}

#[inline]
fn host_copy_file(from: *const u16, to: *const u16, fail_if_exists: i32) -> i32 {
    host!("kernel32.dll", "CopyFileW": extern "system" fn(*const u16, *const u16, i32) -> i32)(
        from,
        to,
        fail_if_exists,
    )
}

#[inline]
fn host_move_file_ex(from: *const u16, to: *const u16, flags: u32) -> i32 {
    host!("kernel32.dll", "MoveFileExW": extern "system" fn(*const u16, *const u16, u32) -> i32)(
        from,
        to,
        flags,
    )
}

#[inline]
fn host_create_dir(path: *const u16, security: *const c_void) -> i32 {
    host!("kernel32.dll", "CreateDirectoryW": extern "system" fn(*const u16, *const c_void) -> i32)(
        path,
        security,
    )
}

#[inline]
fn host_create_file_w(
    path: *const u16,
    access: u32,
    share: u32,
    security: *const c_void,
    disposition: u32,
    flags: u32,
    template: Handle,
) -> Handle {
    host!("kernel32.dll", "CreateFileW": extern "system" fn(*const u16, u32, u32, *const c_void, u32, u32, Handle) -> Handle)(
        path,
        access,
        share,
        security,
        disposition,
        flags,
        template,
    )
}

#[inline]
fn host_close_handle(handle: Handle) -> i32 {
    host!("kernel32.dll", "CloseHandle": extern "system" fn(Handle) -> i32)(handle)
}

#[inline]
fn set_last_error(code: u32) {
    // SAFETY: plain Win32 call.
    unsafe { windows_sys::Win32::Foundation::SetLastError(code) };
}

#[inline]
fn set_errno(code: i32) {
    let p = host!("ucrtbase.dll", "_errno": extern "C" fn() -> *mut i32)();
    if !p.is_null() {
        // SAFETY: `_errno()` returns this thread's valid CRT errno slot.
        unsafe { *p = code };
    }
}

fn ensure_parent_dirs(path_nul: &[u16]) {
    let s = path_nul.strip_suffix(&[0]).unwrap_or(path_nul);
    let Some(pos) = s.iter().rposition(|&c| SEPARATORS.contains(&c)) else {
        return;
    };
    let parent = &s[..pos];
    if parent.is_empty() {
        return;
    }
    let mut parent_nul = SmallWidePath::new();
    parent_nul.extend_from_slice(parent);
    parent_nul.push(0);
    if host_get_attrs(parent_nul.as_ptr()) != INVALID_FILE_ATTRIBUTES {
        return;
    }
    let _ = std::fs::create_dir_all(String::from_utf16_lossy(parent));
}

fn is_tombstoned(ov: &GameOverlay) -> bool {
    !ov.is_root
        && OVERLAY_HAS_TOMBSTONES.load(Ordering::Acquire)
        && host_get_attrs(ov.tomb.as_ptr()) != INVALID_FILE_ATTRIBUTES
}

fn remove_tombstone(ov: &GameOverlay) {
    if !ov.is_root && OVERLAY_HAS_TOMBSTONES.load(Ordering::Acquire) {
        let _ = host_delete_file(ov.tomb.as_ptr());
    }
}

fn write_tombstone(ov: &GameOverlay) -> bool {
    if ov.is_root {
        return false;
    }
    ensure_parent_dirs(ov.tomb.as_slice());
    let h = host_create_file_w(
        ov.tomb.as_ptr(),
        GENERIC_WRITE,
        0x7, // FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE
        std::ptr::null(),
        CREATE_ALWAYS,
        FILE_ATTRIBUTE_NORMAL,
        std::ptr::null_mut(),
    );
    if h == INVALID_HANDLE_VALUE {
        return false;
    }
    let _ = host_close_handle(h);
    OVERLAY_HAS_FILES.store(true, Ordering::Release);
    OVERLAY_HAS_TOMBSTONES.store(true, Ordering::Release);
    true
}

fn clear_readonly(path: *const u16) {
    let attrs = host_get_attrs(path);
    if attrs != INVALID_FILE_ATTRIBUTES && attrs & FILE_ATTRIBUTE_READONLY != 0 {
        let cleared = attrs & !FILE_ATTRIBUTE_READONLY;
        let _ = host_set_attrs(path, if cleared == 0 { FILE_ATTRIBUTE_NORMAL } else { cleared });
    }
}

fn cow_copy_if_real(ov: &GameOverlay) -> bool {
    if host_get_attrs(ov.overlay.as_ptr()) != INVALID_FILE_ATTRIBUTES {
        return true;
    }
    if is_tombstoned(ov) {
        return false;
    }
    let real_attrs = host_get_attrs(ov.real.as_ptr());
    if real_attrs == INVALID_FILE_ATTRIBUTES {
        return false;
    }
    if real_attrs & FILE_ATTRIBUTE_DIRECTORY != 0 {
        ensure_parent_dirs(ov.overlay.as_slice());
        let _ = std::fs::create_dir_all(String::from_utf16_lossy(
            ov.overlay.as_slice().strip_suffix(&[0]).unwrap_or(ov.overlay.as_slice()),
        ));
        OVERLAY_HAS_FILES.store(true, Ordering::Release);
        return true;
    }
    ensure_parent_dirs(ov.overlay.as_slice());
    if host_copy_file(ov.real.as_ptr(), ov.overlay.as_ptr(), 0) == 0 {
        return false;
    }
    clear_readonly(ov.overlay.as_ptr());
    OVERLAY_HAS_FILES.store(true, Ordering::Release);
    true
}

/// Resolves the host path for a read/stat on `G:\` when the overlay has entries.
/// Returns `Ok(Some(path))` if handled by overlay, `Ok(None)` to fall through to
/// real read-only `G:\`, or `Err(())` if tombstoned (`ERROR_FILE_NOT_FOUND`).
fn overlay_read_path(path_slice: &[u16]) -> Result<Option<SmallWidePath>, ()> {
    if !OVERLAY_HAS_FILES.load(Ordering::Acquire) {
        return Ok(None);
    }
    let Some(ov) = game_overlay_for_slice(path_slice) else {
        return Ok(None);
    };
    if is_tombstoned(&ov) {
        record_overlay_read();
        return Err(());
    }
    if host_get_attrs(ov.overlay.as_ptr()) != INVALID_FILE_ATTRIBUTES {
        record_overlay_read();
        return Ok(Some(ov.overlay));
    }
    Ok(None)
}

fn has_wildcard(path: &[u16]) -> bool {
    path.iter().any(|&c| c == u16::from(b'*') || c == u16::from(b'?'))
}

fn is_write_access(access: u32, flags: u32) -> bool {
    access
        & (GENERIC_WRITE
            | GENERIC_ALL
            | FILE_WRITE_DATA
            | FILE_APPEND_DATA
            | FILE_WRITE_EA
            | FILE_WRITE_ATTRIBUTES
            | DELETE_ACCESS)
        != 0
        || flags & FILE_FLAG_DELETE_ON_CLOSE != 0
}

fn create_file_via_overlay(
    ov: GameOverlay,
    access: u32,
    share: u32,
    security: *const c_void,
    disposition: u32,
    flags: u32,
    template: Handle,
) -> Handle {
    let write = is_write_access(access, flags);
    if !write {
        match disposition {
            OPEN_EXISTING | TRUNCATE_EXISTING => {
                if is_tombstoned(&ov) {
                    record_overlay_read();
                    set_last_error(ERROR_FILE_NOT_FOUND);
                    return INVALID_HANDLE_VALUE;
                }
                if OVERLAY_HAS_FILES.load(Ordering::Acquire)
                    && host_get_attrs(ov.overlay.as_ptr()) != INVALID_FILE_ATTRIBUTES
                {
                    record_overlay_read();
                    return host_create_file_w(ov.overlay.as_ptr(), access, share, security, disposition, flags, template);
                }
                return host_create_file_w(ov.real.as_ptr(), access, share, security, disposition, flags, template);
            }
            OPEN_ALWAYS => {
                if !is_tombstoned(&ov) {
                    if OVERLAY_HAS_FILES.load(Ordering::Acquire)
                        && host_get_attrs(ov.overlay.as_ptr()) != INVALID_FILE_ATTRIBUTES
                    {
                        record_overlay_read();
                        return host_create_file_w(ov.overlay.as_ptr(), access, share, security, disposition, flags, template);
                    }
                    if host_get_attrs(ov.real.as_ptr()) != INVALID_FILE_ATTRIBUTES {
                        return host_create_file_w(ov.real.as_ptr(), access, share, security, disposition, flags, template);
                    }
                }
                // Does not exist on read-only G:\: create in overlay without touching G:\.
                ensure_parent_dirs(ov.overlay.as_slice());
                remove_tombstone(&ov);
                OVERLAY_HAS_FILES.store(true, Ordering::Release);
                record_overlay_write();
                return host_create_file_w(ov.overlay.as_ptr(), access, share, security, disposition, flags, template);
            }
            CREATE_NEW => {
                let exists = (OVERLAY_HAS_FILES.load(Ordering::Acquire)
                    && host_get_attrs(ov.overlay.as_ptr()) != INVALID_FILE_ATTRIBUTES)
                    || (!is_tombstoned(&ov)
                        && host_get_attrs(ov.real.as_ptr()) != INVALID_FILE_ATTRIBUTES);
                if exists {
                    set_last_error(ERROR_FILE_EXISTS);
                    return INVALID_HANDLE_VALUE;
                }
                ensure_parent_dirs(ov.overlay.as_slice());
                remove_tombstone(&ov);
                OVERLAY_HAS_FILES.store(true, Ordering::Release);
                record_overlay_write();
                return host_create_file_w(ov.overlay.as_ptr(), access, share, security, disposition, flags, template);
            }
            CREATE_ALWAYS => {
                ensure_parent_dirs(ov.overlay.as_slice());
                remove_tombstone(&ov);
                OVERLAY_HAS_FILES.store(true, Ordering::Release);
                record_overlay_write();
                return host_create_file_w(ov.overlay.as_ptr(), access, share, security, disposition, flags, template);
            }
            _ => {
                return host_create_file_w(ov.real.as_ptr(), access, share, security, disposition, flags, template);
            }
        }
    }

    // Mutating open targeting G:\: ALWAYS redirect to overlay root.
    match disposition {
        CREATE_NEW => {
            let exists = (OVERLAY_HAS_FILES.load(Ordering::Acquire)
                && host_get_attrs(ov.overlay.as_ptr()) != INVALID_FILE_ATTRIBUTES)
                || (!is_tombstoned(&ov)
                    && host_get_attrs(ov.real.as_ptr()) != INVALID_FILE_ATTRIBUTES);
            if exists {
                set_last_error(ERROR_FILE_EXISTS);
                return INVALID_HANDLE_VALUE;
            }
            ensure_parent_dirs(ov.overlay.as_slice());
            remove_tombstone(&ov);
            OVERLAY_HAS_FILES.store(true, Ordering::Release);
            record_overlay_write();
            host_create_file_w(ov.overlay.as_ptr(), access, share, security, CREATE_NEW, flags, template)
        }
        CREATE_ALWAYS => {
            ensure_parent_dirs(ov.overlay.as_slice());
            remove_tombstone(&ov);
            OVERLAY_HAS_FILES.store(true, Ordering::Release);
            record_overlay_write();
            host_create_file_w(ov.overlay.as_ptr(), access, share, security, CREATE_ALWAYS, flags, template)
        }
        TRUNCATE_EXISTING => {
            let exists = (OVERLAY_HAS_FILES.load(Ordering::Acquire)
                && host_get_attrs(ov.overlay.as_ptr()) != INVALID_FILE_ATTRIBUTES)
                || (!is_tombstoned(&ov)
                    && host_get_attrs(ov.real.as_ptr()) != INVALID_FILE_ATTRIBUTES);
            if !exists {
                set_last_error(ERROR_FILE_NOT_FOUND);
                return INVALID_HANDLE_VALUE;
            }
            ensure_parent_dirs(ov.overlay.as_slice());
            remove_tombstone(&ov);
            OVERLAY_HAS_FILES.store(true, Ordering::Release);
            record_overlay_write();
            host_create_file_w(ov.overlay.as_ptr(), access, share, security, CREATE_ALWAYS, flags, template)
        }
        OPEN_EXISTING => {
            if !cow_copy_if_real(&ov) {
                set_last_error(ERROR_FILE_NOT_FOUND);
                return INVALID_HANDLE_VALUE;
            }
            record_overlay_write();
            host_create_file_w(ov.overlay.as_ptr(), access, share, security, OPEN_EXISTING, flags, template)
        }
        OPEN_ALWAYS => {
            if !is_tombstoned(&ov) {
                let _ = cow_copy_if_real(&ov);
            }
            ensure_parent_dirs(ov.overlay.as_slice());
            remove_tombstone(&ov);
            OVERLAY_HAS_FILES.store(true, Ordering::Release);
            record_overlay_write();
            host_create_file_w(ov.overlay.as_ptr(), access, share, security, OPEN_ALWAYS, flags, template)
        }
        _ => {
            let _ = cow_copy_if_real(&ov);
            ensure_parent_dirs(ov.overlay.as_slice());
            OVERLAY_HAS_FILES.store(true, Ordering::Release);
            record_overlay_write();
            host_create_file_w(ov.overlay.as_ptr(), access, share, security, disposition, flags, template)
        }
    }
}

fn delete_via_overlay(ov: GameOverlay, is_dir: bool) -> i32 {
    if ov.is_root {
        set_last_error(ERROR_FILE_NOT_FOUND);
        return 0;
    }
    let tombstoned = is_tombstoned(&ov);
    let in_overlay = OVERLAY_HAS_FILES.load(Ordering::Acquire)
        && host_get_attrs(ov.overlay.as_ptr()) != INVALID_FILE_ATTRIBUTES;
    let in_real = !tombstoned && host_get_attrs(ov.real.as_ptr()) != INVALID_FILE_ATTRIBUTES;
    if !in_overlay && !in_real {
        set_last_error(ERROR_FILE_NOT_FOUND);
        return 0;
    }
    if in_overlay {
        if is_dir {
            if host_remove_dir(ov.overlay.as_ptr()) == 0 {
                return 0;
            }
        } else {
            clear_readonly(ov.overlay.as_ptr());
            if host_delete_file(ov.overlay.as_ptr()) == 0 {
                return 0;
            }
        }
    }
    if in_real && !write_tombstone(&ov) {
        return 0;
    }
    record_overlay_write();
    1
}

fn mode_is_mutating_ascii(mode: *const c_char) -> (bool, bool) {
    if mode.is_null() {
        return (false, false);
    }
    // SAFETY: NUL-terminated CRT mode string.
    let bytes = unsafe { CStr::from_ptr(mode) }.to_bytes();
    let write = bytes.iter().any(|&b| matches!(b, b'w' | b'a' | b'+'));
    let cow = bytes.iter().any(|&b| matches!(b, b'a' | b'+')) && !bytes.contains(&b'w');
    (write, cow)
}

fn mode_is_mutating_wide(mode: *const u16) -> (bool, bool) {
    let Some(units) = read_wide_slice(mode) else {
        return (false, false);
    };
    let write = units.iter().any(|&c| matches!(c, 0x77 | 0x61 | 0x2B)); // w, a, +
    let cow = units.iter().any(|&c| matches!(c, 0x61 | 0x2B)) && !units.contains(&0x77);
    (write, cow)
}

fn crt_overlay_target(path_slice: &[u16], write: bool, cow: bool) -> Result<Option<SmallWidePath>, ()> {
    if !write {
        return overlay_read_path(path_slice);
    }
    let Some(ov) = game_overlay_for_slice(path_slice) else {
        return Ok(None);
    };
    if cow && !is_tombstoned(&ov) {
        let _ = cow_copy_if_real(&ov);
    }
    ensure_parent_dirs(ov.overlay.as_slice());
    remove_tombstone(&ov);
    OVERLAY_HAS_FILES.store(true, Ordering::Release);
    record_overlay_write();
    Ok(Some(ov.overlay))
}

fn create_file_w_impl(
    path: *const u16,
    access: u32,
    share: u32,
    security: *const c_void,
    disposition: u32,
    flags: u32,
    template: Handle,
) -> Handle {
    let flags = if AS_GIVEN.get() { flags } else { flags_for(access, flags, buffered()) };
    if let Some(slice) = read_wide_slice(path) {
        let mutates = is_write_access(access, flags) || disposition != OPEN_EXISTING;
        if (mutates || OVERLAY_HAS_FILES.load(Ordering::Acquire))
            && let Some(ov) = game_overlay_for_slice(slice)
        {
            trace(slice, Some(ov.overlay.as_slice()));
            return create_file_via_overlay(ov, access, share, security, disposition, flags, template);
        }
        let host = translate_small(slice);
        trace(slice, host.as_ref().map(SmallWidePath::as_slice));
        let ptr = host.as_ref().map_or(path, SmallWidePath::as_ptr);
        return host_create_file_w(ptr, access, share, security, disposition, flags, template);
    }
    host_create_file_w(path, access, share, security, disposition, flags, template)
}

fn get_attrs_w_slice(slice: &[u16]) -> u32 {
    match overlay_read_path(slice) {
        Err(()) => {
            set_last_error(ERROR_FILE_NOT_FOUND);
            INVALID_FILE_ATTRIBUTES
        }
        Ok(Some(p)) => host_get_attrs(p.as_ptr()),
        Ok(None) => {
            let host = translate_small(slice);
            trace(slice, host.as_ref().map(SmallWidePath::as_slice));
            let ptr = host.as_ref().map_or(slice.as_ptr(), SmallWidePath::as_ptr);
            host_get_attrs(ptr)
        }
    }
}

/// An ASCII mode string (`"rb"`, `"w, ccs=UTF-8"`) for a wide CRT call.
fn widen(mode: *const c_char) -> Vec<u16> {
    if mode.is_null() {
        return vec![0];
    }
    // SAFETY: a NUL-terminated mode string.
    let bytes = unsafe { CStr::from_ptr(mode) }.to_bytes();
    bytes.iter().map(|&b| u16::from(b)).chain([0]).collect()
}

type Handle = *mut c_void;
type File = *mut c_void;

// The title's opens for reading go through the host's file cache (`LARP_FILES_BUFFERED=0`: off).
const NO_BUFFERING: u32 = 0x2000_0000;
const RANDOM_ACCESS: u32 = 0x1000_0000;
const SEQUENTIAL_SCAN: u32 = 0x0800_0000;

fn buffered() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = buffered_asked(std::env::var("LARP_FILES_BUFFERED").ok().as_deref());
        tracing::info!(
            on,
            "files: the title's opens for reading go through the file cache (LARP_FILES_BUFFERED=0: not)"
        );
        on
    })
}

fn buffered_asked(value: Option<&str>) -> bool {
    !value.is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"))
}

fn for_reading(access: u32) -> bool {
    const GENERIC_READ: u32 = 0x8000_0000;
    const GENERIC_WRITE: u32 = 0x4000_0000;
    const GENERIC_ALL: u32 = 0x1000_0000;
    const MAXIMUM_ALLOWED: u32 = 0x0200_0000;
    const FILE_READ_DATA: u32 = 0x1;
    const FILE_WRITE_DATA: u32 = 0x2;
    const FILE_APPEND_DATA: u32 = 0x4;
    let reads = access & (GENERIC_READ | FILE_READ_DATA) != 0;
    let writes = access & (GENERIC_WRITE | GENERIC_ALL | MAXIMUM_ALLOWED | FILE_WRITE_DATA | FILE_APPEND_DATA) != 0;
    reads && !writes
}

fn flags_for(access: u32, flags: u32, buffered: bool) -> u32 {
    if !buffered || !for_reading(access) {
        return flags;
    }
    let flags = flags & !NO_BUFFERING;
    if flags & RANDOM_ACCESS != 0 { flags } else { flags | SEQUENTIAL_SCAN }
}

// kernel32 and its file API sets.

thread_local! {
    /// Set while [`open_for_storage`] calls [`CreateFileW`] so flags remain untouched.
    static AS_GIVEN: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

struct ResetAsGiven(bool);

impl Drop for ResetAsGiven {
    fn drop(&mut self) {
        AS_GIVEN.set(self.0);
    }
}

/// DirectStorage's read open. Enters through the real [`CreateFileW`] entry
/// point (preventing ThinLTO inlining) so mod loaders such as ViceRPF that
/// detour `CreateFileW` redirect DirectStorage to rebuilt `.rpf` archives,
/// while preserving flags as given via [`AS_GIVEN`] (`03-gimzzy @ d475067b`).
pub(crate) fn open_for_storage(path: *const u16) -> Handle {
    const GENERIC_READ: u32 = 0x8000_0000;
    const FILE_SHARE_READ: u32 = 1;
    const OPEN_EXISTING: u32 = 3;
    type Open = extern "system" fn(*const u16, u32, u32, *const c_void, u32, u32, Handle) -> Handle;
    let open: Open = std::hint::black_box(CreateFileW as Open);
    let _reset = ResetAsGiven(AS_GIVEN.replace(true));
    open(path, GENERIC_READ, FILE_SHARE_READ, std::ptr::null(), OPEN_EXISTING, 0, std::ptr::null_mut())
}

#[inline(never)]
pub extern "system" fn CreateFileW(
    path: *const u16,
    access: u32,
    share: u32,
    security: *const c_void,
    disposition: u32,
    flags: u32,
    template: Handle,
) -> Handle {
    create_file_w_impl(path, access, share, security, disposition, flags, template)
}

pub extern "system" fn CreateFileA(
    path: *const c_char,
    access: u32,
    share: u32,
    security: *const c_void,
    disposition: u32,
    flags: u32,
    template: Handle,
) -> Handle {
    let flags = flags_for(access, flags, buffered());
    match decode_narrow_candidate(path) {
        Some(wide_path) => {
            let slice = wide_path.as_slice();
            let mutates = is_write_access(access, flags) || disposition != OPEN_EXISTING;
            if (mutates || OVERLAY_HAS_FILES.load(Ordering::Acquire))
                && let Some(ov) = game_overlay_for_slice(slice)
            {
                trace(slice, Some(ov.overlay.as_slice()));
                return create_file_via_overlay(ov, access, share, security, disposition, flags, template);
            }
            if let Some(p) = translate_small(slice) {
                trace(slice, Some(p.as_slice()));
                return host_create_file_w(p.as_ptr(), access, share, security, disposition, flags, template);
            }
            trace(slice, None);
            host!("kernel32.dll", "CreateFileA": extern "system" fn(*const c_char, u32, u32, *const c_void, u32, u32, Handle) -> Handle)(
                path,
                access,
                share,
                security,
                disposition,
                flags,
                template,
            )
        }
        None => {
            host!("kernel32.dll", "CreateFileA": extern "system" fn(*const c_char, u32, u32, *const c_void, u32, u32, Handle) -> Handle)(
                path,
                access,
                share,
                security,
                disposition,
                flags,
                template,
            )
        }
    }
}

/// Used by Bink.
pub extern "system" fn CreateFile2(
    path: *const u16,
    access: u32,
    share: u32,
    disposition: u32,
    params: *const c_void,
) -> Handle {
    use windows_sys::Win32::Storage::FileSystem::CREATEFILE2_EXTENDED_PARAMETERS;
    let mut own = None;
    let mut raw_flags = 0u32;
    if !params.is_null() {
        // SAFETY: the title's params, a struct of this layout.
        let mut copy = unsafe { params.cast::<CREATEFILE2_EXTENDED_PARAMETERS>().read_unaligned() };
        raw_flags = copy.dwFileFlags;
        let given = flags_for(access, copy.dwFileFlags, buffered());
        if given != copy.dwFileFlags {
            copy.dwFileFlags = given;
            raw_flags = given;
            own = Some(copy);
        }
    }
    let params = own.as_ref().map_or(params, |c| std::ptr::from_ref(c).cast());
    if let Some(slice) = read_wide_slice(path) {
        let mutates = is_write_access(access, raw_flags) || disposition != OPEN_EXISTING;
        if (mutates || OVERLAY_HAS_FILES.load(Ordering::Acquire))
            && let Some(ov) = game_overlay_for_slice(slice)
        {
            let target = if mutates {
                if !matches!(disposition, CREATE_NEW | CREATE_ALWAYS) && !is_tombstoned(&ov) {
                    let _ = cow_copy_if_real(&ov);
                }
                ensure_parent_dirs(ov.overlay.as_slice());
                remove_tombstone(&ov);
                OVERLAY_HAS_FILES.store(true, Ordering::Release);
                record_overlay_write();
                ov.overlay
            } else if is_tombstoned(&ov) {
                record_overlay_read();
                set_last_error(ERROR_FILE_NOT_FOUND);
                return INVALID_HANDLE_VALUE;
            } else if host_get_attrs(ov.overlay.as_ptr()) != INVALID_FILE_ATTRIBUTES {
                record_overlay_read();
                ov.overlay
            } else {
                ov.real
            };
            return host!("kernel32.dll", "CreateFile2": extern "system" fn(*const u16, u32, u32, u32, *const c_void) -> Handle)(
                target.as_ptr(),
                access,
                share,
                disposition,
                params,
            );
        }
    }
    let p = wide(path);
    host!("kernel32.dll", "CreateFile2": extern "system" fn(*const u16, u32, u32, u32, *const c_void) -> Handle)(
        p.ptr(),
        access,
        share,
        disposition,
        params,
    )
}

pub extern "system" fn DeleteFileA(path: *const c_char) -> i32 {
    if let Some(wide_path) = decode_narrow_candidate(path) {
        let slice = wide_path.as_slice();
        if let Some(ov) = game_overlay_for_slice(slice) {
            return delete_via_overlay(ov, false);
        }
        if let Some(p) = translate_small(slice) {
            return host_delete_file(p.as_ptr());
        }
    }
    host!("kernel32.dll", "DeleteFileA": extern "system" fn(*const c_char) -> i32)(path)
}

pub extern "system" fn DeleteFileW(path: *const u16) -> i32 {
    if let Some(slice) = read_wide_slice(path)
        && let Some(ov) = game_overlay_for_slice(slice)
    {
        return delete_via_overlay(ov, false);
    }
    let p = wide(path);
    host_delete_file(p.ptr())
}

pub extern "system" fn RemoveDirectoryW(path: *const u16) -> i32 {
    if let Some(slice) = read_wide_slice(path)
        && let Some(ov) = game_overlay_for_slice(slice)
    {
        return delete_via_overlay(ov, true);
    }
    let p = wide(path);
    host_remove_dir(p.ptr())
}

pub extern "system" fn SetFileAttributesW(path: *const u16, attributes: u32) -> i32 {
    if let Some(slice) = read_wide_slice(path)
        && let Some(ov) = game_overlay_for_slice(slice)
    {
        if !cow_copy_if_real(&ov) {
            set_last_error(ERROR_FILE_NOT_FOUND);
            return 0;
        }
        record_overlay_write();
        return host_set_attrs(ov.overlay.as_ptr(), attributes);
    }
    let p = wide(path);
    host_set_attrs(p.ptr(), attributes)
}

pub extern "system" fn GetFileAttributesA(path: *const c_char) -> u32 {
    if let Some(wide_path) = decode_narrow_candidate(path) {
        let slice = wide_path.as_slice();
        match overlay_read_path(slice) {
            Err(()) => {
                set_last_error(ERROR_FILE_NOT_FOUND);
                return INVALID_FILE_ATTRIBUTES;
            }
            Ok(Some(p)) => return host_get_attrs(p.as_ptr()),
            Ok(None) => {
                if let Some(p) = translate_small(slice) {
                    trace(slice, Some(p.as_slice()));
                    return host_get_attrs(p.as_ptr());
                }
            }
        }
    }
    host!("kernel32.dll", "GetFileAttributesA": extern "system" fn(*const c_char) -> u32)(path)
}

pub extern "system" fn CreateDirectoryW(path: *const u16, security: *const c_void) -> i32 {
    if let Some(slice) = read_wide_slice(path)
        && let Some(ov) = game_overlay_for_slice(slice)
    {
        if ov.is_root
            || (OVERLAY_HAS_FILES.load(Ordering::Acquire)
                && host_get_attrs(ov.overlay.as_ptr()) != INVALID_FILE_ATTRIBUTES)
            || (!is_tombstoned(&ov)
                && host_get_attrs(ov.real.as_ptr()) != INVALID_FILE_ATTRIBUTES)
        {
            set_last_error(ERROR_ALREADY_EXISTS);
            return 0;
        }
        ensure_parent_dirs(ov.overlay.as_slice());
        remove_tombstone(&ov);
        OVERLAY_HAS_FILES.store(true, Ordering::Release);
        record_overlay_write();
        return host_create_dir(ov.overlay.as_ptr(), security);
    }
    let p = wide(path);
    host_create_dir(p.ptr(), security)
}

pub extern "system" fn GetFileAttributesExW(
    path: *const u16,
    level: i32,
    info: *mut c_void,
) -> i32 {
    if let Some(slice) = read_wide_slice(path) {
        match overlay_read_path(slice) {
            Err(()) => {
                set_last_error(ERROR_FILE_NOT_FOUND);
                return 0;
            }
            Ok(Some(p)) => {
                return host!("kernel32.dll", "GetFileAttributesExW": extern "system" fn(*const u16, i32, *mut c_void) -> i32)(
                    p.as_ptr(),
                    level,
                    info,
                );
            }
            Ok(None) => {}
        }
    }
    let p = wide(path);
    host!("kernel32.dll", "GetFileAttributesExW": extern "system" fn(*const u16, i32, *mut c_void) -> i32)(
        p.ptr(),
        level,
        info,
    )
}

pub extern "system" fn GetFileAttributesW(path: *const u16) -> u32 {
    if let Some(slice) = read_wide_slice(path) {
        return get_attrs_w_slice(slice);
    }
    host_get_attrs(path)
}

pub extern "system" fn GetDiskFreeSpaceExW(
    path: *const u16,
    available: *mut u64,
    total: *mut u64,
    free: *mut u64,
) -> i32 {
    let p = wide(path);
    host!("kernel32.dll", "GetDiskFreeSpaceExW": extern "system" fn(*const u16, *mut u64, *mut u64, *mut u64) -> i32)(
        p.ptr(),
        available,
        total,
        free,
    )
}

/// Wants a volume root: a virtual drive answers for the host volume its
/// folder is on.
pub extern "system" fn GetDiskFreeSpaceW(
    root: *const u16,
    sectors_per_cluster: *mut u32,
    bytes_per_sector: *mut u32,
    free_clusters: *mut u32,
    clusters: *mut u32,
) -> i32 {
    let mut p = wide(root);
    if let Some(host) = &mut p.1
        && let [letter, colon, sep, ..] = host.as_slice()
        && *colon == u16::from(b':')
        && SEPARATORS.contains(sep)
    {
        let mut root = SmallWidePath::new();
        root.extend_from_slice(&[*letter, *colon, *sep, 0]);
        *host = root;
    }
    host!("kernel32.dll", "GetDiskFreeSpaceW": extern "system" fn(*const u16, *mut u32, *mut u32, *mut u32, *mut u32) -> i32)(
        p.ptr(),
        sectors_per_cluster,
        bytes_per_sector,
        free_clusters,
        clusters,
    )
}

pub extern "system" fn FindFirstFileW(path: *const u16, data: *mut c_void) -> Handle {
    let find = host!("kernel32.dll", "FindFirstFileW": extern "system" fn(*const u16, *mut c_void) -> Handle);
    if OVERLAY_HAS_FILES.load(Ordering::Acquire)
        && let Some(slice) = read_wide_slice(path)
        && let Some(ov) = game_overlay_for_slice(slice)
    {
        if !has_wildcard(slice) && is_tombstoned(&ov) {
            record_overlay_read();
            set_last_error(ERROR_FILE_NOT_FOUND);
            return INVALID_HANDLE_VALUE;
        }
        let h = find(ov.overlay.as_ptr(), data);
        if h != INVALID_HANDLE_VALUE {
            record_overlay_read();
            return h;
        }
        return find(ov.real.as_ptr(), data);
    }
    let p = wide(path);
    find(p.ptr(), data)
}

pub extern "system" fn FindFirstFileExW(
    path: *const u16,
    level: i32,
    data: *mut c_void,
    search: i32,
    filter: *mut c_void,
    flags: u32,
) -> Handle {
    let find = host!("kernel32.dll", "FindFirstFileExW": extern "system" fn(*const u16, i32, *mut c_void, i32, *mut c_void, u32) -> Handle);
    if OVERLAY_HAS_FILES.load(Ordering::Acquire)
        && let Some(slice) = read_wide_slice(path)
        && let Some(ov) = game_overlay_for_slice(slice)
    {
        if !has_wildcard(slice) && is_tombstoned(&ov) {
            record_overlay_read();
            set_last_error(ERROR_FILE_NOT_FOUND);
            return INVALID_HANDLE_VALUE;
        }
        let h = find(ov.overlay.as_ptr(), level, data, search, filter, flags);
        if h != INVALID_HANDLE_VALUE {
            record_overlay_read();
            return h;
        }
        return find(ov.real.as_ptr(), level, data, search, filter, flags);
    }
    let p = wide(path);
    find(p.ptr(), level, data, search, filter, flags)
}

pub extern "system" fn MoveFileExW(from: *const u16, to: *const u16, flags: u32) -> i32 {
    let from_ov = read_wide_slice(from).and_then(game_overlay_for_slice);
    let to_ov = read_wide_slice(to).and_then(game_overlay_for_slice);
    match (from_ov, to_ov) {
        (Some(f), Some(t)) => {
            if f.is_root || t.is_root {
                set_last_error(ERROR_FILE_NOT_FOUND);
                return 0;
            }
            let f_tomb = is_tombstoned(&f);
            let f_in_ov = OVERLAY_HAS_FILES.load(Ordering::Acquire)
                && host_get_attrs(f.overlay.as_ptr()) != INVALID_FILE_ATTRIBUTES;
            let f_in_real = !f_tomb && host_get_attrs(f.real.as_ptr()) != INVALID_FILE_ATTRIBUTES;
            if !f_in_ov && !f_in_real {
                set_last_error(ERROR_FILE_NOT_FOUND);
                return 0;
            }
            ensure_parent_dirs(t.overlay.as_slice());
            let ok = if f_in_ov {
                host_move_file_ex(f.overlay.as_ptr(), t.overlay.as_ptr(), flags)
            } else {
                let fail_if_exists = i32::from(flags & MOVEFILE_REPLACE_EXISTING == 0);
                host_copy_file(f.real.as_ptr(), t.overlay.as_ptr(), fail_if_exists)
            };
            if ok == 0 {
                return 0;
            }
            clear_readonly(t.overlay.as_ptr());
            remove_tombstone(&t);
            if f_in_real && !write_tombstone(&f) {
                return 0;
            }
            OVERLAY_HAS_FILES.store(true, Ordering::Release);
            record_overlay_write();
            1
        }
        (Some(f), None) => {
            let f_tomb = is_tombstoned(&f);
            let f_in_ov = OVERLAY_HAS_FILES.load(Ordering::Acquire)
                && host_get_attrs(f.overlay.as_ptr()) != INVALID_FILE_ATTRIBUTES;
            let f_in_real = !f_tomb && host_get_attrs(f.real.as_ptr()) != INVALID_FILE_ATTRIBUTES;
            if !f_in_ov && !f_in_real {
                set_last_error(ERROR_FILE_NOT_FOUND);
                return 0;
            }
            let dst = wide(to);
            let ok = if f_in_ov {
                host_move_file_ex(f.overlay.as_ptr(), dst.ptr(), flags)
            } else {
                let fail_if_exists = i32::from(flags & MOVEFILE_REPLACE_EXISTING == 0);
                host_copy_file(f.real.as_ptr(), dst.ptr(), fail_if_exists)
            };
            if ok == 0 {
                return 0;
            }
            if f_in_real && !write_tombstone(&f) {
                return 0;
            }
            record_overlay_write();
            1
        }
        (None, Some(t)) => {
            let src = wide(from);
            ensure_parent_dirs(t.overlay.as_slice());
            let ok = host_move_file_ex(src.ptr(), t.overlay.as_ptr(), flags);
            if ok != 0 {
                remove_tombstone(&t);
                OVERLAY_HAS_FILES.store(true, Ordering::Release);
                record_overlay_write();
            }
            ok
        }
        (None, None) => {
            let (from, to) = (wide(from), wide(to));
            host_move_file_ex(from.ptr(), to.ptr(), flags)
        }
    }
}

pub extern "system" fn SetCurrentDirectoryA(path: *const c_char) -> i32 {
    if let Some(wide_path) = decode_narrow_candidate(path) {
        let slice = wide_path.as_slice();
        match overlay_read_path(slice) {
            Err(()) => {
                set_last_error(ERROR_FILE_NOT_FOUND);
                return 0;
            }
            Ok(Some(p)) => {
                return host!("kernel32.dll", "SetCurrentDirectoryW": extern "system" fn(*const u16) -> i32)(
                    p.as_ptr(),
                );
            }
            Ok(None) => {
                if let Some(p) = translate_small(slice) {
                    return host!("kernel32.dll", "SetCurrentDirectoryW": extern "system" fn(*const u16) -> i32)(
                        p.as_ptr(),
                    );
                }
            }
        }
    }
    host!("kernel32.dll", "SetCurrentDirectoryA": extern "system" fn(*const c_char) -> i32)(path)
}

// The C runtime (ucrtbase, which the title's CRT imports bind to).

pub extern "C" fn _wfopen(path: *const u16, mode: *const u16) -> File {
    if let Some(slice) = read_wide_slice(path) {
        let (write, cow) = mode_is_mutating_wide(mode);
        match crt_overlay_target(slice, write, cow) {
            Err(()) => {
                set_errno(ENOENT);
                return std::ptr::null_mut();
            }
            Ok(Some(p)) => {
                return host!("ucrtbase.dll", "_wfopen": extern "C" fn(*const u16, *const u16) -> File)(
                    p.as_ptr(),
                    mode,
                );
            }
            Ok(None) => {}
        }
    }
    let p = wide(path);
    host!("ucrtbase.dll", "_wfopen": extern "C" fn(*const u16, *const u16) -> File)(p.ptr(), mode)
}

pub extern "C" fn _wfopen_s(out: *mut File, path: *const u16, mode: *const u16) -> i32 {
    if let Some(slice) = read_wide_slice(path) {
        let (write, cow) = mode_is_mutating_wide(mode);
        match crt_overlay_target(slice, write, cow) {
            Err(()) => {
                if !out.is_null() {
                    // SAFETY: caller-provided output slot for `_wfopen_s`.
                    unsafe { *out = std::ptr::null_mut() };
                }
                set_errno(ENOENT);
                return ENOENT;
            }
            Ok(Some(p)) => {
                return host!("ucrtbase.dll", "_wfopen_s": extern "C" fn(*mut File, *const u16, *const u16) -> i32)(
                    out,
                    p.as_ptr(),
                    mode,
                );
            }
            Ok(None) => {}
        }
    }
    let p = wide(path);
    host!("ucrtbase.dll", "_wfopen_s": extern "C" fn(*mut File, *const u16, *const u16) -> i32)(
        out,
        p.ptr(),
        mode,
    )
}

pub extern "C" fn _wfsopen(path: *const u16, mode: *const u16, share: i32) -> File {
    if let Some(slice) = read_wide_slice(path) {
        let (write, cow) = mode_is_mutating_wide(mode);
        match crt_overlay_target(slice, write, cow) {
            Err(()) => {
                set_errno(ENOENT);
                return std::ptr::null_mut();
            }
            Ok(Some(p)) => {
                return host!("ucrtbase.dll", "_wfsopen": extern "C" fn(*const u16, *const u16, i32) -> File)(
                    p.as_ptr(),
                    mode,
                    share,
                );
            }
            Ok(None) => {}
        }
    }
    let p = wide(path);
    host!("ucrtbase.dll", "_wfsopen": extern "C" fn(*const u16, *const u16, i32) -> File)(
        p.ptr(),
        mode,
        share,
    )
}

// Kernel reads into title memory. The GPU side leaves blocks of title GPU
// buffers read-only to see the title's next write, and the kernel's writes
// fail there instead of faulting into its handler; the title's
// synchronous reads (title+0x313fc0) read straight into 4 KiB-aligned
// destinations and retry a failed `ReadFile` forever. So the destination
// is opened first. A block guarded again before the kernel writes it (the
// guard over all the views of a page protects other views from other
// threads) fails that `ReadFile`, and the title's retry opens it again;
// `fread` has no such retry and reads beside instead (see there).

type HostRead = extern "system" fn(*mut c_void, *mut u8, u32, *mut u32, *mut c_void) -> i32;

pub extern "system" fn ReadFile(
    file: *mut c_void,
    buffer: *mut u8,
    len: u32,
    read: *mut u32,
    overlapped: *mut c_void,
) -> i32 {
    read_file_by(
        host!("kernel32.dll", "ReadFile": HostRead),
        file,
        buffer,
        len,
        read,
        overlapped,
    )
}

/// [`ReadFile`] parameterized over the host implementation for unit testing.
fn read_file_by(
    host_read: HostRead,
    file: *mut c_void,
    buffer: *mut u8,
    len: u32,
    read: *mut u32,
    overlapped: *mut c_void,
) -> i32 {
    use windows_sys::Win32::Foundation::{ERROR_IO_PENDING, GetLastError, SetLastError};
    // Opened before the read; the consumers of the bytes are told once they
    // are in, whether the read succeeded or failed (part may be written).
    larp_gpu::kernel_write_begins(buffer as usize, len as usize);
    let (done, error) = {
        // The kernel's write into a page that is not mapped fails the read
        // with no fault a handler could wait out: no change of the runtime's
        // takes a view under these bytes away meanwhile (a view is taken
        // away whole and mapped again to change one page of it, `xmem.rs`).
        // A read that completes later (overlapped) is not held.
        let _held = larp_gpu::title_memory_reading(buffer as usize, len as usize);
        let done = host_read(file, buffer, len, read, overlapped);
        // SAFETY: plain call.
        (done, unsafe { GetLastError() })
    };
    // An overlapped read still under way gets its bytes later, and nothing
    // here sees it end: its consumers are told now, before the bytes are in.
    // The title's callers read synchronously, so any such read says that
    // premise is wrong (said with their count, at each power of two).
    if done == 0 && error == ERROR_IO_PENDING {
        static PENDING: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let n = PENDING.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
        if n.is_power_of_two() {
            tracing::warn!(
                n,
                len,
                buffer = format_args!("{:#x}", buffer as usize),
                "ReadFile: an overlapped read into title memory completes later; its consumers are told before its bytes are in"
            );
        }
    }
    larp_gpu::kernel_wrote(buffer as usize, len as usize);
    // Recover mid-file short/ERROR_HANDLE_EOF/ERROR_INVALID_PARAMETER reads via a buffered handle (NS3-10 B-01).
    let (done, error) = read_again::answer(
        &read_again::Read {
            file,
            buffer,
            len,
            read,
            overlapped,
        },
        done,
        error,
    );
    // The title reads the read's own error, not one of the telling's.
    // SAFETY: plain call.
    unsafe { SetLastError(error) };
    done
}

/// The host CRT reads large requests straight into the caller's buffer
/// through the kernel, whose write fails on a guarded block instead of
/// faulting into the guard. So the bytes are read beside, a chunk at a time
/// (a caller may ask for far more than the file holds), and copied in from
/// user mode, where a guarded block faults into the guard like the title's
/// own writes. Returns the items read, as the CRT does; the bytes of a
/// partial last item are copied too, as the CRT leaves them.
pub extern "C" fn fread(buffer: *mut u8, size: usize, count: usize, stream: File) -> usize {
    let read = host!("ucrtbase.dll", "fread": extern "C" fn(*mut u8, usize, usize, File) -> usize);
    let total = size.saturating_mul(count);
    if buffer.is_null() || total == 0 {
        // The CRT's own checks and answer (EINVAL, or nothing to read).
        return read(buffer, size, count, stream);
    }
    const CHUNK: usize = 1 << 20;
    // Reusable thread-local scratch buffer avoids per-`fread` 1 MiB heap alloc + zero-fill!
    thread_local! {
        static FREAD_SCRATCH: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
    }
    let need = total.min(CHUNK);
    FREAD_SCRATCH.with(|cell| {
        let mut beside = cell.borrow_mut();
        if beside.len() < need {
            beside.resize(need, 0);
        }
        let mut done = 0;
        while done < total {
            let want = (total - done).min(CHUNK);
            let n = read(beside.as_mut_ptr(), 1, want, stream);
            if n > 0 {
                // Opened before the copy; the consumers are told once the bytes
                // are in.
                larp_gpu::kernel_write_begins(buffer as usize + done, n);
                // SAFETY: the caller's buffer holds `size * count` bytes, and
                // `done + n` is at most that.
                unsafe { std::ptr::copy_nonoverlapping(beside.as_ptr(), buffer.add(done), n) };
                larp_gpu::kernel_wrote(buffer as usize + done, n);
                done += n;
            }
            if n < want {
                break;
            }
        }
        done / size
    })
}

pub extern "C" fn fopen(path: *const c_char, mode: *const c_char) -> File {
    if let Some(wide_path) = decode_narrow_candidate(path) {
        let slice = wide_path.as_slice();
        let (write, cow) = mode_is_mutating_ascii(mode);
        match crt_overlay_target(slice, write, cow) {
            Err(()) => {
                set_errno(ENOENT);
                return std::ptr::null_mut();
            }
            Ok(Some(p)) => {
                return host!("ucrtbase.dll", "_wfopen": extern "C" fn(*const u16, *const u16) -> File)(
                    p.as_ptr(),
                    widen(mode).as_ptr(),
                );
            }
            Ok(None) => {
                if let Some(p) = translate_small(slice) {
                    return host!("ucrtbase.dll", "_wfopen": extern "C" fn(*const u16, *const u16) -> File)(
                        p.as_ptr(),
                        widen(mode).as_ptr(),
                    );
                }
            }
        }
    }
    host!("ucrtbase.dll", "fopen": extern "C" fn(*const c_char, *const c_char) -> File)(path, mode)
}

pub extern "C" fn fopen_s(out: *mut File, path: *const c_char, mode: *const c_char) -> i32 {
    if let Some(wide_path) = decode_narrow_candidate(path) {
        let slice = wide_path.as_slice();
        let (write, cow) = mode_is_mutating_ascii(mode);
        match crt_overlay_target(slice, write, cow) {
            Err(()) => {
                if !out.is_null() {
                    // SAFETY: caller-provided output slot for `fopen_s`.
                    unsafe { *out = std::ptr::null_mut() };
                }
                set_errno(ENOENT);
                return ENOENT;
            }
            Ok(Some(p)) => {
                return host!("ucrtbase.dll", "_wfopen_s": extern "C" fn(*mut File, *const u16, *const u16) -> i32)(
                    out,
                    p.as_ptr(),
                    widen(mode).as_ptr(),
                );
            }
            Ok(None) => {
                if let Some(p) = translate_small(slice) {
                    return host!("ucrtbase.dll", "_wfopen_s": extern "C" fn(*mut File, *const u16, *const u16) -> i32)(
                        out,
                        p.as_ptr(),
                        widen(mode).as_ptr(),
                    );
                }
            }
        }
    }
    host!("ucrtbase.dll", "fopen_s": extern "C" fn(*mut File, *const c_char, *const c_char) -> i32)(
        out, path, mode,
    )
}

/// `_open(path, flags[, mode])` is variadic; on x64 the optional integer
/// travels in the same register either way, so it is passed on as is.
pub extern "C" fn _open(path: *const c_char, flags: i32, mode: i32) -> i32 {
    const O_WRONLY: i32 = 0x1;
    const O_RDWR: i32 = 0x2;
    const O_APPEND: i32 = 0x8;
    const O_CREAT: i32 = 0x100;
    const O_TRUNC: i32 = 0x200;
    let write = flags & (O_WRONLY | O_RDWR | O_APPEND | O_CREAT | O_TRUNC) != 0;
    let cow = write && flags & O_TRUNC == 0;
    if let Some(wide_path) = decode_narrow_candidate(path) {
        let slice = wide_path.as_slice();
        match crt_overlay_target(slice, write, cow) {
            Err(()) => {
                set_errno(ENOENT);
                return -1;
            }
            Ok(Some(p)) => {
                return host!("ucrtbase.dll", "_wopen": extern "C" fn(*const u16, i32, i32) -> i32)(
                    p.as_ptr(),
                    flags,
                    mode,
                );
            }
            Ok(None) => {
                if let Some(p) = translate_small(slice) {
                    return host!("ucrtbase.dll", "_wopen": extern "C" fn(*const u16, i32, i32) -> i32)(
                        p.as_ptr(),
                        flags,
                        mode,
                    );
                }
            }
        }
    }
    host!("ucrtbase.dll", "_open": extern "C" fn(*const c_char, i32, i32) -> i32)(path, flags, mode)
}

/// See [`_open`]; used by libHttpClient.
pub extern "C" fn _wopen(path: *const u16, flags: i32, mode: i32) -> i32 {
    const O_WRONLY: i32 = 0x1;
    const O_RDWR: i32 = 0x2;
    const O_APPEND: i32 = 0x8;
    const O_CREAT: i32 = 0x100;
    const O_TRUNC: i32 = 0x200;
    let write = flags & (O_WRONLY | O_RDWR | O_APPEND | O_CREAT | O_TRUNC) != 0;
    let cow = write && flags & O_TRUNC == 0;
    if let Some(slice) = read_wide_slice(path) {
        match crt_overlay_target(slice, write, cow) {
            Err(()) => {
                set_errno(ENOENT);
                return -1;
            }
            Ok(Some(p)) => {
                return host!("ucrtbase.dll", "_wopen": extern "C" fn(*const u16, i32, i32) -> i32)(
                    p.as_ptr(),
                    flags,
                    mode,
                );
            }
            Ok(None) => {}
        }
    }
    let p = wide(path);
    host!("ucrtbase.dll", "_wopen": extern "C" fn(*const u16, i32, i32) -> i32)(
        p.ptr(),
        flags,
        mode,
    )
}

pub extern "C" fn _wstat64(path: *const u16, stat: *mut c_void) -> i32 {
    if let Some(slice) = read_wide_slice(path) {
        match overlay_read_path(slice) {
            Err(()) => {
                set_errno(ENOENT);
                return -1;
            }
            Ok(Some(p)) => {
                return host!("ucrtbase.dll", "_wstat64": extern "C" fn(*const u16, *mut c_void) -> i32)(
                    p.as_ptr(),
                    stat,
                );
            }
            Ok(None) => {}
        }
    }
    let p = wide(path);
    host!("ucrtbase.dll", "_wstat64": extern "C" fn(*const u16, *mut c_void) -> i32)(p.ptr(), stat)
}

pub extern "C" fn _stat64i32(path: *const c_char, stat: *mut c_void) -> i32 {
    if let Some(wide_path) = decode_narrow_candidate(path) {
        let slice = wide_path.as_slice();
        match overlay_read_path(slice) {
            Err(()) => {
                set_errno(ENOENT);
                return -1;
            }
            Ok(Some(p)) => {
                return host!("ucrtbase.dll", "_wstat64i32": extern "C" fn(*const u16, *mut c_void) -> i32)(
                    p.as_ptr(),
                    stat,
                );
            }
            Ok(None) => {
                if let Some(p) = translate_small(slice) {
                    return host!("ucrtbase.dll", "_wstat64i32": extern "C" fn(*const u16, *mut c_void) -> i32)(
                        p.as_ptr(),
                        stat,
                    );
                }
            }
        }
    }
    host!("ucrtbase.dll", "_stat64i32": extern "C" fn(*const c_char, *mut c_void) -> i32)(path, stat)
}

pub extern "C" fn remove(path: *const c_char) -> i32 {
    if let Some(wide_path) = decode_narrow_candidate(path) {
        let slice = wide_path.as_slice();
        if let Some(ov) = game_overlay_for_slice(slice) {
            if delete_via_overlay(ov, false) != 0 {
                return 0;
            }
            set_errno(ENOENT);
            return -1;
        }
        if let Some(p) = translate_small(slice) {
            return host!("ucrtbase.dll", "_wremove": extern "C" fn(*const u16) -> i32)(p.as_ptr());
        }
    }
    host!("ucrtbase.dll", "remove": extern "C" fn(*const c_char) -> i32)(path)
}

pub extern "C" fn _wchmod(path: *const u16, mode: i32) -> i32 {
    if let Some(slice) = read_wide_slice(path)
        && let Some(ov) = game_overlay_for_slice(slice)
    {
        if !cow_copy_if_real(&ov) {
            set_errno(ENOENT);
            return -1;
        }
        record_overlay_write();
        return host!("ucrtbase.dll", "_wchmod": extern "C" fn(*const u16, i32) -> i32)(
            ov.overlay.as_ptr(),
            mode,
        );
    }
    let p = wide(path);
    host!("ucrtbase.dll", "_wchmod": extern "C" fn(*const u16, i32) -> i32)(p.ptr(), mode)
}

pub extern "C" fn _wutime64(path: *const u16, times: *mut c_void) -> i32 {
    if let Some(slice) = read_wide_slice(path)
        && let Some(ov) = game_overlay_for_slice(slice)
    {
        if !cow_copy_if_real(&ov) {
            set_errno(ENOENT);
            return -1;
        }
        record_overlay_write();
        return host!("ucrtbase.dll", "_wutime64": extern "C" fn(*const u16, *mut c_void) -> i32)(
            ov.overlay.as_ptr(),
            times,
        );
    }
    let p = wide(path);
    host!("ucrtbase.dll", "_wutime64": extern "C" fn(*const u16, *mut c_void) -> i32)(
        p.ptr(),
        times,
    )
}

// The C++ library: `std::basic_filebuf::open` goes through `_Fiopen`.

const FIOPEN: &str = "?_Fiopen@std@@YAPEAU_iobuf@@PEBDHH@Z";
const FIOPEN_WIDE: &str = "?_Fiopen@std@@YAPEAU_iobuf@@PEB_WHH@Z";

/// `_Fiopen(const wchar_t* path, ios_base::openmode, int protection)`.
extern "C" fn fiopen_wide(path: *const u16, mode: i32, protection: i32) -> File {
    const IOS_OUT: i32 = 0x02;
    const IOS_APP: i32 = 0x08;
    const IOS_TRUNC: i32 = 0x10;
    let write = mode & (IOS_OUT | IOS_APP | IOS_TRUNC) != 0;
    let cow = write && mode & IOS_TRUNC == 0;
    if let Some(slice) = read_wide_slice(path) {
        match crt_overlay_target(slice, write, cow) {
            Err(()) => {
                set_errno(ENOENT);
                return std::ptr::null_mut();
            }
            Ok(Some(p)) => {
                return host!("msvcp140.dll", "?_Fiopen@std@@YAPEAU_iobuf@@PEB_WHH@Z": extern "C" fn(*const u16, i32, i32) -> File)(
                    p.as_ptr(),
                    mode,
                    protection,
                );
            }
            Ok(None) => {}
        }
    }
    let p = wide(path);
    host!("msvcp140.dll", "?_Fiopen@std@@YAPEAU_iobuf@@PEB_WHH@Z": extern "C" fn(*const u16, i32, i32) -> File)(
        p.ptr(),
        mode,
        protection,
    )
}

/// `_Fiopen(const char* path, ios_base::openmode, int protection)`.
extern "C" fn fiopen(path: *const c_char, mode: i32, protection: i32) -> File {
    const IOS_OUT: i32 = 0x02;
    const IOS_APP: i32 = 0x08;
    const IOS_TRUNC: i32 = 0x10;
    let write = mode & (IOS_OUT | IOS_APP | IOS_TRUNC) != 0;
    let cow = write && mode & IOS_TRUNC == 0;
    if let Some(wide_path) = decode_narrow_candidate(path) {
        let slice = wide_path.as_slice();
        match crt_overlay_target(slice, write, cow) {
            Err(()) => {
                set_errno(ENOENT);
                return std::ptr::null_mut();
            }
            Ok(Some(p)) => {
                return host!("msvcp140.dll", "?_Fiopen@std@@YAPEAU_iobuf@@PEB_WHH@Z": extern "C" fn(*const u16, i32, i32) -> File)(
                    p.as_ptr(),
                    mode,
                    protection,
                );
            }
            Ok(None) => {
                if let Some(p) = translate_small(slice) {
                    return host!("msvcp140.dll", "?_Fiopen@std@@YAPEAU_iobuf@@PEB_WHH@Z": extern "C" fn(*const u16, i32, i32) -> File)(
                        p.as_ptr(),
                        mode,
                        protection,
                    );
                }
            }
        }
    }
    host!("msvcp140.dll", "?_Fiopen@std@@YAPEAU_iobuf@@PEBDHH@Z": extern "C" fn(*const c_char, i32, i32) -> File)(
        path, mode, protection,
    )
}

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "files",
        dlls: &[
            "kernel32.dll",
            "kernelbase.dll",
            "api-ms-win-core-file-*",
            "api-ms-win-core-processenvironment-*",
            "ucrtbase.dll",
            "api-ms-win-crt-stdio-*",
            "api-ms-win-crt-filesystem-*",
            "api-ms-win-crt-time-*",
            "msvcp140.dll",
        ],
        exports: vec![
            hle_export!(ReadFile),
            hle_export!(fread),
            hle_export!(CreateFileW),
            hle_export!(CreateFileA),
            hle_export!(CreateFile2),
            hle_export!(DeleteFileA),
            hle_export!(DeleteFileW),
            hle_export!(RemoveDirectoryW),
            hle_export!(SetFileAttributesW),
            hle_export!(GetFileAttributesA),
            hle_export!(CreateDirectoryW),
            hle_export!(GetFileAttributesW),
            hle_export!(GetFileAttributesExW),
            hle_export!(GetDiskFreeSpaceExW),
            hle_export!(GetDiskFreeSpaceW),
            hle_export!(FindFirstFileW),
            hle_export!(FindFirstFileExW),
            hle_export!(MoveFileExW),
            hle_export!(SetCurrentDirectoryA),
            hle_export!(_wfopen),
            hle_export!(_wfopen_s),
            hle_export!(_wfsopen),
            hle_export!(fopen),
            hle_export!(fopen_s),
            hle_export!(_open),
            hle_export!(_wopen),
            hle_export!(_wstat64),
            hle_export!(_stat64i32),
            hle_export!(remove),
            hle_export!(_wchmod),
            hle_export!(_wutime64),
            HleExport {
                name: FIOPEN,
                address: fiopen as *const () as usize,
            },
            HleExport {
                name: FIOPEN_WIDE,
                address: fiopen_wide as *const () as usize,
            },
        ],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn check_path(root: &str, prefix: &[u16], tail: &str, expected: &str) {
        let root = root_wide(Path::new(root));
        let tail: Vec<_> = tail.encode_utf16().collect();
        let actual = mounted_path(prefix, &root, &tail);
        assert_eq!(String::from_utf16(&actual).unwrap(), format!("{expected}\0"));
    }

    #[test]
    fn drive_root_supplies_its_own_separator() {
        for tail in [r"\dir/name", "/dir/name", "dir/name"] {
            check_path(r"D:\", &VERBATIM, tail, r"\\?\D:\dir\name");
            check_path(r"D:\", &[], tail, r"D:\dir\name");
        }
        check_path(r"D:\", &VERBATIM, "", r"\\?\D:\");
        check_path(r"D:\", &[], "", r"D:\");
        for tail in [r"\name", "name"] {
            check_path(r"D:\game", &VERBATIM, tail, r"\\?\D:\game\name");
            check_path(r"D:\game", &[], tail, r"D:\game\name");
        }
        check_path(r"D:\game", &[], "", r"D:\game\");
    }

    #[test]
    fn a_tail_never_climbs_above_the_mount_root() {
        for tail in [r"\a\..\..\..\b", r"..\..\b", r"/a/./..//b"] {
            check_path(r"D:\game", &[], tail, r"D:\game\b");
            check_path(r"D:\game", &VERBATIM, tail, r"\\?\D:\game\b");
            check_path(r"D:\", &[], tail, r"D:\b");
        }
        check_path(r"D:\game", &[], r"\..\..", r"D:\game");
        check_path(r"D:\game", &[], r"\a\..\", r"D:\game\");
        check_path(r"D:\game", &[], "/a/./b/", r"D:\game\a\b\");
        check_path(r"\\?\D:\", &VERBATIM, "/../", r"\\?\D:\");
    }

    #[test]
    fn unc_and_long_paths_normalize_the_same_tail_once() {
        let root = r"\\server\share\game";
        check_path(root, &[], r"..\a/./b/", r"\\server\share\game\a\b\");
        check_path(root, &VERBATIM, r"..\a/./b/", r"\\?\UNC\server\share\game\a\b\");
        let long = format!("{}../../last/", "a/../".repeat(60));
        check_path(root, &[], &long, r"\\?\UNC\server\share\game\last\");
        check_path(r"\\?\UNC\server\share\game", &VERBATIM, &long, r"\\?\UNC\server\share\game\last\");
        check_path(r"D:\", &[], &long, r"\\?\D:\last\");
    }

    #[test]
    fn overlong_paths_are_passed_through() {
        let mut wide_path = vec![u16::from(b'x'); PATH_CAP];
        wide_path.push(0);
        assert_eq!(wide(wide_path.as_ptr()).ptr(), wide_path.as_ptr());
        let mut ansi = vec![b'x'; PATH_CAP];
        ansi.push(0);
        assert!(narrow(ansi.as_ptr().cast()).is_none());
    }

    #[test]
    fn drive_root_names_the_same_file_across_the_long_path_threshold() {
        let relative = "a".repeat(LONG - r"D:\game\".len());
        check_path(r"D:\game", &[], &relative, &format!(r"\\?\D:\game\{relative}"));
        let name = "a".repeat(LONG - 1 - r"D:\dir/".len());
        check_path(r"D:\", &[], &format!("dir/{name}"), &format!(r"D:\dir\{name}"));
        check_path(r"D:\", &[], &format!(r"\dir/{name}"), &format!(r"\\?\D:\dir\{name}"));
    }

    static TEST_LOCK: Mutex<()> = Mutex::new(());

    fn wnul(s: &str) -> Vec<u16> {
        s.encode_utf16().chain([0]).collect()
    }

    fn clear_global_mounts_for_test() {
        let _guard = MOUNT_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        for slot in &DRIVES {
            let old = slot.swap(std::ptr::null_mut(), Ordering::AcqRel);
            if !old.is_null() {
                RETIRED_DRIVES
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .push(unsafe { Box::from_raw(old) });
            }
        }
        for slot in [&GAME_OVERLAY_EXPLICIT, &GAME_OVERLAY_DERIVED] {
            let old = slot.swap(std::ptr::null_mut(), Ordering::AcqRel);
            if !old.is_null() {
                RETIRED_DRIVES
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .push(unsafe { Box::from_raw(old) });
            }
        }
        OVERLAY_HAS_FILES.store(false, Ordering::Release);
        OVERLAY_HAS_TOMBSTONES.store(false, Ordering::Release);
        OVERLAY_ENV_OVERRIDE.store(0, Ordering::Relaxed);
        NON_ROOT_MOUNT_MASK.store(0, Ordering::Release);
    }

    #[test]
    fn lock_free_26_drive_table_and_concurrent_reads() {
        let _serial = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        clear_global_mounts_for_test();
        let base = std::env::temp_dir().join(format!("larp-vfs-26-{}", std::process::id()));
        for b in b'A'..=b'Z' {
            let letter = b as char;
            mount_at(letter, &base.join(letter.to_string()));
        }
        let readers: Vec<_> = (0..4)
            .map(|_| {
                let base = base.clone();
                std::thread::spawn(move || {
                    for _ in 0..50 {
                        for b in b'A'..=b'Z' {
                            let letter = b as char;
                            let input: Vec<u16> = format!("{letter}:\\dir\\file.bin").encode_utf16().collect();
                            let got = translate_small(&input).expect("mounted drive resolves");
                            let expected = format!("{}\\dir\\file.bin\0", base.join(letter.to_string()).display());
                            assert_eq!(String::from_utf16(got.as_slice()).unwrap(), expected);
                        }
                    }
                })
            })
            .collect();
        for t in readers {
            t.join().unwrap();
        }
        clear_global_mounts_for_test();
    }

    #[test]
    fn small_wide_path_uses_stack_inline_and_heap_for_long_paths() {
        let root = root_wide(Path::new(r"D:\game"));
        let short_tail: Vec<u16> = r"\common\data\test.xml".encode_utf16().collect();
        let short = mounted_path_small(&[], &root, &short_tail);
        assert!(!short.is_heap(), "short path stays inline on stack");
        assert_eq!(
            String::from_utf16(short.as_slice()).unwrap(),
            "D:\\game\\common\\data\\test.xml\0"
        );

        let long_tail: Vec<u16> = format!(r"\sub\{}\end.xml", "x".repeat(300)).encode_utf16().collect();
        let long = mounted_path_small(&VERBATIM, &root, &long_tail);
        assert!(long.is_heap(), ">260 path promotes cleanly to heap");
        let s = String::from_utf16(long.as_slice()).unwrap();
        assert!(s.starts_with(r"\\?\D:\game\sub\") && s.ends_with("\\end.xml\0"));
    }

    #[test]
    fn ro_game_overlay_redirects_writes_tombstones_deletes_and_respects_killswitch() {
        let _serial = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        clear_global_mounts_for_test();
        let unique = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root = std::env::temp_dir().join(format!("larp-vfs-ov-{}-{unique}", std::process::id()));
        let game = root.join("game");
        let temp = root.join("data").join("7952987A").join("temp");
        let derived_ov = root.join("data").join("7952987A").join("overlay").join("G");
        std::fs::create_dir_all(&game).unwrap();
        std::fs::create_dir_all(&temp).unwrap();
        std::fs::write(game.join("config.txt"), b"retail-original").unwrap();
        std::fs::write(game.join("keep.txt"), b"retail-keep").unwrap();

        mount_at('G', &game);
        mount_at('T', &temp);
        assert!(active_overlay_root().is_some());
        OVERLAY_ENV_OVERRIDE.store(2, Ordering::Relaxed);

        let (fast0, ovr0, ovw0) = vfs_stats();

        // Read falls through to retail G:\.
        let cfg = wnul(r"G:\config.txt");
        assert_ne!(GetFileAttributesW(cfg.as_ptr()), INVALID_FILE_ATTRIBUTES);

        // Write redirects to derived overlay beside T:\ without mutating retail G:\.
        let h = CreateFileW(
            cfg.as_ptr(),
            GENERIC_WRITE,
            0x7,
            std::ptr::null(),
            CREATE_ALWAYS,
            FILE_ATTRIBUTE_NORMAL,
            std::ptr::null_mut(),
        );
        assert_ne!(h, INVALID_HANDLE_VALUE);
        assert_ne!(host_close_handle(h), 0);
        std::fs::write(derived_ov.join("config.txt"), b"overlay-updated").unwrap();
        assert_eq!(std::fs::read(game.join("config.txt")).unwrap(), b"retail-original");

        // Create nested file via overlay automatically creates parent dirs.
        let nested = wnul(r"G:\mods\sub\added.bin");
        let h_nested = CreateFileW(
            nested.as_ptr(),
            GENERIC_WRITE,
            0x7,
            std::ptr::null(),
            CREATE_NEW,
            FILE_ATTRIBUTE_NORMAL,
            std::ptr::null_mut(),
        );
        assert_ne!(h_nested, INVALID_HANDLE_VALUE);
        assert_ne!(host_close_handle(h_nested), 0);
        assert!(!game.join("mods").exists());
        assert!(derived_ov.join("mods").join("sub").join("added.bin").is_file());

        // Read/stat sees overlay first.
        assert_ne!(GetFileAttributesW(nested.as_ptr()), INVALID_FILE_ATTRIBUTES);
        assert_ne!(GetFileAttributesW(cfg.as_ptr()), INVALID_FILE_ATTRIBUTES);

        // Delete tombstones without deleting retail G:\ file.
        let keep = wnul(r"G:\keep.txt");
        assert_ne!(DeleteFileW(keep.as_ptr()), 0);
        assert!(game.join("keep.txt").is_file(), "retail G:\\ file stays untouched");
        assert_eq!(GetFileAttributesW(keep.as_ptr()), INVALID_FILE_ATTRIBUTES);

        // MoveFileExW inside G:\ copies/tombstones without deleting retail source.
        let moved = wnul(r"G:\config_moved.txt");
        assert_ne!(MoveFileExW(cfg.as_ptr(), moved.as_ptr(), MOVEFILE_REPLACE_EXISTING), 0);
        assert!(game.join("config.txt").is_file(), "retail G:\\ source stays intact");
        assert_eq!(GetFileAttributesW(cfg.as_ptr()), INVALID_FILE_ATTRIBUTES);
        assert_ne!(GetFileAttributesW(moved.as_ptr()), INVALID_FILE_ATTRIBUTES);

        // Kill-switch (`LARP_RO_GAME_OVERLAY=0`) bypasses overlay and sees retail G:\ again.
        assert!(!overlay_asked(Some("0")));
        assert!(overlay_asked(None));
        OVERLAY_ENV_OVERRIDE.store(1, Ordering::Relaxed);
        assert_ne!(GetFileAttributesW(keep.as_ptr()), INVALID_FILE_ATTRIBUTES);
        assert_eq!(GetFileAttributesW(nested.as_ptr()), INVALID_FILE_ATTRIBUTES);

        let (fast1, ovr1, ovw1) = vfs_stats();
        assert!(fast1 > fast0 || ovr1 > ovr0);
        assert!(ovr1 > ovr0, "overlay read counter incremented");
        assert!(ovw1 > ovw0, "overlay write counter incremented");

        clear_global_mounts_for_test();
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn drive_holds_prevents_double_prefix_for_real_g_and_t_installs() {
        let _serial = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        clear_global_mounts_for_test();
        mount_at('G', Path::new(r"G:\GTAVI"));
        mount_at('T', Path::new(r"G:\GTAVI_Temp"));

        // Already-expanded host paths on G:\ or T:\ pass through untouched.
        for already in [
            r"G:\GTAVI",
            r"G:\GTAVI\data\pack.rpf",
            r"g:/gtavi/data/pack.rpf",
            r"\\?\G:\GTAVI\data\pack.rpf",
            r"G:\GTAVI_Temp\scratch.tmp",
        ] {
            let w: Vec<u16> = already.encode_utf16().collect();
            assert!(translate_small(&w).is_none(), "must not double-prefix {already}");
            assert!(game_overlay_for_slice(&w).is_none(), "overlay must skip {already}");
        }

        // Virtual G:\ paths outside the mounted prefix still expand normally.
        let virt: Vec<u16> = r"G:\data\pack.rpf".encode_utf16().collect();
        assert_eq!(
            String::from_utf16(translate_small(&virt).unwrap().as_slice()).unwrap(),
            "G:\\GTAVI\\data\\pack.rpf\0"
        );
        // Sibling directory sharing a string prefix must still expand.
        let sib: Vec<u16> = r"G:\GTAVI_backup\a.bin".encode_utf16().collect();
        assert_eq!(
            String::from_utf16(translate_small(&sib).unwrap().as_slice()).unwrap(),
            "G:\\GTAVI\\GTAVI_backup\\a.bin\0"
        );
        // Drive root alone must never claim to hold every path on its drive.
        assert!(!root_holds(&root_wide(Path::new(r"G:\")), &virt));
        assert!(root_holds(
            &root_wide(Path::new(r"G:\GTAVI")),
            &r"G:\GTAVI\x.rpf".encode_utf16().collect::<Vec<_>>()
        ));
        assert!(root_holds(
            &root_wide(Path::new(r"G:\JÖE\GTAVI")),
            &r"g:/jöe/gtavi/x.rpf".encode_utf16().collect::<Vec<_>>()
        ));
        assert!(!root_holds(
            &root_wide(Path::new(r"G:\JÖE\GTAVI")),
            &r"g:/jöe/gtavi_2/x.rpf".encode_utf16().collect::<Vec<_>>()
        ));

        clear_global_mounts_for_test();
    }
}
