//! Adds a native pause menu entry (`<Settings> PC`) which opens F10 LARP
//! settings (`larpcity/larp` #2530, GPL-3.0-or-later).

mod resources;

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};

use larp_loader::{
    LoadedImage,
    callhook::{self, Regs},
    detour,
};
use larp_titledb::rvadb::hle::pause as pause_rva;

const OPEN_LARP_SETTINGS: u32 = 0xb7feaa4a;
const LABEL_KEY: u32 = 0x53860577;
const SETTINGS_LABEL_KEY: u32 = 0x2226fb22;
static LABELS: Mutex<Vec<std::ffi::CString>> = Mutex::new(Vec::new());
type DestroyReader = unsafe extern "system" fn(*mut u8);
static ORIGINAL_DESTROY: AtomicUsize = AtomicUsize::new(0);
type LookupText = unsafe extern "system" fn(*mut u8, u32, u32) -> *const std::ffi::c_char;
static ORIGINAL_LOOKUP: AtomicUsize = AtomicUsize::new(0);
type ReadStream = unsafe extern "system" fn(*mut u64, *mut u8, u32) -> u32;
static READ_STREAM: OnceLock<ReadStream> = OnceLock::new();
static STREAMS: Mutex<Vec<(Box<[u64; 6]>, Vec<u8>)>> = Mutex::new(Vec::new());
static ACTIVE: AtomicBool = AtomicBool::new(false);

/// Installs the native pause-menu `<Settings> PC` entry before the title executes.
///
/// # Safety
/// The image must be the mapped, relocated Series 1.0.2.1 build. No title
/// thread may use the resources or the script event slot until this returns.
pub unsafe fn install(image: &LoadedImage) -> Result<(), &'static str> {
    let read = image
        .code_address(pause_rva::READ_STREAM)
        .map_err(|_| "invalid RBF stream reader")?;
    // SAFETY: verified stream read function on build 1.0.2.1.
    let read = unsafe { std::mem::transmute::<usize, ReadStream>(read) };
    READ_STREAM
        .set(read)
        .map_err(|_| "pause resource reader already configured")?;
    let destructor = image
        .code_address(pause_rva::DESTROY_RBF_READER)
        .map_err(|_| "invalid RBF reader destructor")?;
    // SAFETY: title is stopped and entry instructions are checked.
    unsafe {
        detour(
            destructor,
            &[0x56, 0x57, 0x48, 0x83, 0xec, 0x28],
            &[],
            destroy_rbf_reader as *const () as usize,
            &ORIGINAL_DESTROY,
        )
    }
    .map_err(|_| "failed to hook RBF reader destructor")?;
    let text = image
        .code_address(pause_rva::LOOKUP_TEXT)
        .map_err(|_| "invalid UI text resolver")?;
    // SAFETY: title is stopped and entry instructions/ABI are checked.
    unsafe {
        detour(
            text,
            &[0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x40],
            &[],
            lookup_text as *const () as usize,
            &ORIGINAL_LOOKUP,
        )
    }
    .map_err(|_| "failed to install pause label resolver")?;
    // SAFETY: both verified calls construct the RBF reader before reading its stream.
    for rva in pause_rva::RBF_CTOR_CALLS {
        let site = image
            .code_address(rva)
            .map_err(|_| "invalid RBF constructor call")?;
        let constructor = image
            .code_address(pause_rva::RBF_CTOR)
            .map_err(|_| "invalid RBF constructor")?;
        unsafe { callhook::redirect_call(site, constructor, observe_rbf_stream) }
            .map_err(|_| "failed to trace RBF input stream")?;
    }
    ACTIVE.store(true, Ordering::Release);
    crate::scriptevents::register(takes_event);
    Ok(())
}

unsafe extern "C" fn observe_rbf_stream(regs: *mut Regs) {
    if !ACTIVE.load(Ordering::Acquire) {
        return;
    }
    // SAFETY: verified calls pass a live stream as argument two.
    let stream = unsafe { (*regs).rdx as *const [u64; 6] };
    if stream.is_null() {
        return;
    }
    // SAFETY: stream header holds pointer, offset, cursor/filled, capacity.
    let fields = unsafe { stream.read_unaligned() };
    let buffer = fields[2] as *const u8;
    let position = fields[4] as u32;
    let size = (fields[4] >> 32) as usize;
    let capacity = fields[5] as u32 as usize;
    if buffer.is_null()
        || fields[3] != 0
        || position != 4
        || size < resources::PREFIX_LEN
        || !(size..=65_536).contains(&capacity)
    {
        return;
    }
    // SAFETY: title buffer reports `size` initialized bytes.
    let first = unsafe { std::slice::from_raw_parts(buffer, size) };
    if !first.starts_with(b"RBF0") {
        return;
    }
    let prefix = blake3::hash(&first[..resources::PREFIX_LEN]);
    let Some(resource) = resources::RESOURCES.iter().find(|r| r.matches(prefix)) else {
        return;
    };
    let (shadow, buffer) = if let Some(patched) = resource.patched.get() {
        let buf = patched.to_vec();
        let filled = buf.len();
        make_shadow_stream(fields, position, filled, buf)
    } else {
        let Some(read) = READ_STREAM.get() else {
            return;
        };
        let mut staging = vec![0u8; capacity];
        staging[..size].copy_from_slice(first);
        // `READ_STREAM` (`rvadb::hle::pause::READ_STREAM`) calls `fiDevice::Read([vtable+0x50])`
        // with NO explicit offset argument, so reading through a shallow copy
        // of `fiStream` still advances the shared `fiHandle` cursor. Once
        // `read` has been invoked, NEVER return without installing a shadow
        // stream holding the already-read bytes (keeping `fields[0]`/`fields[1]`
        // so longer modded files refill from the exact offset `fiHandle` sits at).
        let mut reader = fields;
        reader[2] = staging.as_mut_ptr() as u64;
        let expected = resource.size - position as usize;
        let mut original = vec![0u8; resource.size];
        // SAFETY: copied stream reads from backing reader into `original`.
        let read_count = unsafe {
            read(
                reader.as_mut_ptr(),
                original.as_mut_ptr().add(position as usize),
                expected as u32,
            )
        };
        if read_count as usize != expected {
            tracing::warn!(
                read_count = read_count as i32,
                expected,
                "pause menu: incomplete RBF resource read; installing fallback shadow stream"
            );
            fallback_shadow_stream(fields, position, first, original, read_count, &[])
        } else {
            original[..position as usize].copy_from_slice(&first[..position as usize]);
            if let Some(patched) = resource.patch(&original) {
                tracing::info!(
                    bytes = patched.len(),
                    "pause menu: patched native RBF resource"
                );
                let cached = resource.patched.get_or_init(|| patched);
                let buf = cached.to_vec();
                let filled = buf.len();
                make_shadow_stream(fields, position, filled, buf)
            } else {
                tracing::warn!(
                    "pause menu: RBF resource failed its content check; installing fallback shadow stream"
                );
                let tail = staging_unread_tail(&reader, &staging, resource.size);
                fallback_shadow_stream(fields, position, first, original, read_count, tail)
            }
        }
    };
    // SAFETY: constructor stores rdx as its input stream; `shadow` and `buffer`
    // stay heap-pinned inside `STREAMS` until `destroy_rbf_reader` releases them.
    unsafe { (*regs).rdx = shadow.as_ptr() as u64 };
    STREAMS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push((shadow, buffer));
}

/// Builds a heap-pinned `fiStream` shadow copy backed by `buf` while keeping
/// `fields[0]` (`fiDevice*`) and `fields[1]` (`fiHandle`) intact.
fn make_shadow_stream(
    fields: [u64; 6],
    position: u32,
    filled: usize,
    mut buf: Vec<u8>,
) -> (Box<[u64; 6]>, Vec<u8>) {
    let mut shadow = Box::new(fields);
    shadow[2] = buf.as_mut_ptr() as u64;
    shadow[3] = 0;
    shadow[4] = ((filled as u64) << 32) | u64::from(position);
    shadow[5] = buf.len() as u64;
    (shadow, buf)
}

/// Returns any unread bytes that `READ_STREAM` buffered ahead into `staging`
/// beyond `read_end` (possible if a modded file is longer than `resource.size`
/// and the final read refilled `staging`), when the reader's file offset and
/// cursor line up exactly with `read_end`.
fn staging_unread_tail<'a>(reader: &[u64; 6], staging: &'a [u8], read_end: usize) -> &'a [u8] {
    let r_pos = reader[4] as u32 as usize;
    let r_size = (reader[4] >> 32) as usize;
    if r_pos < r_size
        && r_size <= staging.len()
        && reader[3].checked_add(r_pos as u64) == Some(read_end as u64)
    {
        &staging[r_pos..r_size]
    } else {
        &[]
    }
}

/// Constructs the fallback shadow `fiStream` after `READ_STREAM` has run and
/// either returned a short/error count or failed full-content validation.
fn fallback_shadow_stream(
    fields: [u64; 6],
    position: u32,
    first: &[u8],
    mut original: Vec<u8>,
    read_count: u32,
    tail: &[u8],
) -> (Box<[u64; 6]>, Vec<u8>) {
    let pos = position as usize;
    let expected = original.len().saturating_sub(pos);
    let (filled, buf) = if (read_count as i32) < 0 {
        // Error return (e.g. `-1`): keep `filled = first.len()` from the
        // untouched pre-buffered `first` slice only (`valid_read = 0`).
        let buf = first.to_vec();
        (buf.len(), buf)
    } else {
        let valid_read = (read_count as usize).min(expected);
        let filled = pos + valid_read;
        original[..pos].copy_from_slice(&first[..pos]);
        original.truncate(filled);
        if valid_read == expected && !tail.is_empty() {
            original.extend_from_slice(tail);
        }
        (original.len(), original)
    };
    make_shadow_stream(fields, position, filled, buf)
}

unsafe extern "system" fn destroy_rbf_reader(reader: *mut u8) {
    // SAFETY: destructor receives live reader whose stream pointer is at +8.
    let stream = if reader.is_null() {
        0
    } else {
        unsafe { reader.cast::<u64>().add(1).read_unaligned() }
    };
    let original = ORIGINAL_DESTROY.load(Ordering::Acquire);
    // SAFETY: original displaced destructor.
    unsafe { std::mem::transmute::<usize, DestroyReader>(original)(reader) };
    release_shadow_stream(stream);
}

fn release_shadow_stream(stream: u64) {
    let mut streams = STREAMS.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(index) = streams
        .iter()
        .position(|(shadow, _)| shadow.as_ptr() as u64 == stream)
    {
        streams.swap_remove(index);
    }
}

unsafe extern "system" fn lookup_text(
    cache: *mut u8,
    key: u32,
    policy: u32,
) -> *const std::ffi::c_char {
    // SAFETY: verified text lookup trampoline.
    let original = unsafe {
        std::mem::transmute::<usize, LookupText>(ORIGINAL_LOOKUP.load(Ordering::Acquire))
    };
    // SAFETY: forwards original arguments; stock settings key is valid.
    let stock = unsafe {
        original(
            cache,
            if key == LABEL_KEY { SETTINGS_LABEL_KEY } else { key },
            policy,
        )
    };
    if key != LABEL_KEY {
        return stock;
    }
    if stock.is_null() {
        return c"Settings PC".as_ptr();
    }
    // SAFETY: title lookup returns a NUL-terminated string.
    let stock = unsafe { std::ffi::CStr::from_ptr(stock) }.to_bytes();
    localized_label(stock)
}

fn localized_label(stock: &[u8]) -> *const std::ffi::c_char {
    if stock.is_empty() {
        return c"Settings PC".as_ptr();
    }
    let suffix = b" PC";
    let mut labels = LABELS.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(label) = labels
        .iter()
        .find(|label| label.as_bytes().strip_suffix(suffix) == Some(stock))
    {
        return label.as_ptr();
    }
    let mut label = stock.to_vec();
    label.extend_from_slice(suffix);
    let Ok(label) = std::ffi::CString::new(label) else {
        return c"Settings PC".as_ptr();
    };
    let ptr = label.as_ptr();
    labels.push(label);
    ptr
}

fn takes_event(event: u32) -> bool {
    if ACTIVE.load(Ordering::Acquire) && event == OPEN_LARP_SETTINGS {
        tracing::info!("pause menu: opening LARP settings");
        super::menu::request_open();
        return true;
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::CStr;

    #[test]
    fn pause_label_follows_the_titles_translation() {
        for (stock, expected) in [
            (c"Settings", c"Settings PC"),
            (c"Ajustes", c"Ajustes PC"),
            (c"Paramètres", c"Paramètres PC"),
            (c"設定", c"設定 PC"),
            (c"", c"Settings PC"),
        ] {
            let label = localized_label(stock.to_bytes());
            assert_eq!(unsafe { CStr::from_ptr(label) }, expected);
            assert_eq!(localized_label(stock.to_bytes()), label);
        }
    }

    #[test]
    fn the_shadow_stream_outlives_the_original_destructor() {
        let shadow = Box::new([0u64; 6]);
        let stream = shadow.as_ptr() as u64;
        let buffer = vec![0u8; 16];
        STREAMS.lock().unwrap().push((shadow, buffer));
        release_shadow_stream(stream);
        assert!(
            !STREAMS
                .lock()
                .unwrap()
                .iter()
                .any(|(s, _)| s.as_ptr() as u64 == stream)
        );
        release_shadow_stream(stream);
        assert!(STREAMS.lock().unwrap().is_empty());
    }

    #[test]
    fn fallback_shadow_stream_handles_mismatch_short_read_and_error() {
        let fields = [
            0x1111_0000_0000_0000u64, // fiDevice*
            0x2222_0000_0000_0001u64, // fiHandle
            0x3333_0000_0000_0002u64, // original buffer
            0,                        // file offset
            (16u64 << 32) | 4,        // filled=16, position=4
            64u64,                    // capacity=64
        ];
        let mut first = vec![0xabu8; 16];
        first[..4].copy_from_slice(b"RBF0");

        // (a) Hash mismatch after full read (plus optional buffered staging tail).
        let mut original = vec![0x00u8; 32];
        original[4..].copy_from_slice(&[0xcdu8; 28]);
        let (shadow, buf) = fallback_shadow_stream(fields, 4, &first, original, 28, &[0xef, 0x01]);
        assert_eq!(shadow[0], fields[0]);
        assert_eq!(shadow[1], fields[1]);
        assert_eq!(shadow[2], buf.as_ptr() as u64);
        assert_eq!(shadow[3], 0);
        assert_eq!(buf.len(), 34);
        assert_eq!(shadow[4], (34u64 << 32) | 4);
        assert_eq!(shadow[5], 34);
        assert_eq!(&buf[..4], b"RBF0");
        assert_eq!(&buf[4..32], &[0xcdu8; 28]);
        assert_eq!(&buf[32..34], &[0xef, 0x01]);

        // (b) Short read (EOF at 12 bytes total -> read_count = 8).
        let mut original = vec![0x99u8; 32];
        original[4..12].copy_from_slice(&[0x42u8; 8]);
        let (shadow, buf) = fallback_shadow_stream(fields, 4, &first, original, 8, &[0xff]);
        assert_eq!(shadow[2], buf.as_ptr() as u64);
        assert_eq!(shadow[3], 0);
        assert_eq!(buf.len(), 12);
        assert_eq!(shadow[4], (12u64 << 32) | 4);
        assert_eq!(shadow[5], 12);
        assert_eq!(&buf[..4], b"RBF0");
        assert_eq!(&buf[4..12], &[0x42u8; 8]);

        // (c) Negative `-1` read error keeps `filled = first.len()` from untouched `first` only.
        let original = vec![0x77u8; 32];
        let (shadow, buf) = fallback_shadow_stream(fields, 4, &first, original, (-1i32) as u32, &[]);
        assert_eq!(shadow[2], buf.as_ptr() as u64);
        assert_eq!(shadow[3], 0);
        assert_eq!(buf, first);
        assert_eq!(shadow[4], (16u64 << 32) | 4);
        assert_eq!(shadow[5], 16);

        // `staging_unread_tail` returns unread bytes only when offsets align.
        let staging = [0x10u8, 0x20, 0x30, 0x40];
        let mut reader = fields;
        reader[3] = 30;
        reader[4] = (4u64 << 32) | 2;
        assert_eq!(staging_unread_tail(&reader, &staging, 32), &[0x30, 0x40]);
        assert_eq!(staging_unread_tail(&reader, &staging, 31), &[]);
        reader[4] = (4u64 << 32) | 4;
        assert_eq!(staging_unread_tail(&reader, &staging, 34), &[]);
    }
}
