//! Multi frame generation on RTX 40 cards (`LARP_DLSSG_UNLOCK`), as the MFG
//! Unlocker does it (github.com/dashdogy/MFG-Unlocker, MIT; its
//! `ngx_mfg_gate.h`): NVIDIA's frame generation model (`nvngx_dlssg.dll`,
//! 310.7 and later) generates more than one frame to each of the title's
//! only on RTX 50 cards, behind one branch of its count check. That branch
//! is changed in our process's copy, in memory; the file is not touched.
//!
//! The branch is found by its bytes, `test dl,dl; jz +0x103; mov esi,5`,
//! in the module's code sections only. Exactly one match, with `cmp r8d,1`
//! at the branch's target, is patched (the near `jz` becomes a short `jmp`
//! over its old displacement); anything else (another version, no match,
//! two) is left alone, and frame generation stays at one generated frame.
//! Without the branch changed, more than one asked for froze the model in
//! the Unlocker's reports, so [`allowed`] asks for one until it is.

use std::sync::Mutex;
use std::sync::atomic::{AtomicU8, Ordering::Relaxed};

use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
use windows_sys::Win32::System::LibraryLoader::GetModuleHandleW;
use windows_sys::Win32::System::Memory::{PAGE_EXECUTE_READWRITE, PAGE_PROTECTION_FLAGS, VirtualProtect};
use windows_sys::Win32::System::Threading::GetCurrentProcess;

const PATTERN: [u8; 13] = [0x84, 0xd2, 0x0f, 0x84, 0x03, 0x01, 0x00, 0x00, 0xbe, 0x05, 0x00, 0x00, 0x00];
/// Where in [`PATTERN`] the near `jz` starts, and what it becomes.
const BRANCH_AT: usize = 2;
const REPLACEMENT: [u8; 2] = [0xeb, 0x04];
/// The near `jz`'s first two bytes, put back by [`restore`].
const ORIGINAL: [u8; 2] = [0x0f, 0x84];
/// `cmp r8d,1`, at the near `jz`'s target.
const TARGET_BYTES: [u8; 4] = [0x41, 0x83, 0xf8, 0x01];
const EXECUTE: u32 = 0x2000_0000;

/// Whether the unlock is asked for: `LARP_DLSSG_UNLOCK` (1 or on) at the start, then F10's
/// option ([`set`]).
pub fn on() -> bool {
    match ASKED.load(Relaxed) {
        0 => {
            let on = std::env::var("LARP_DLSSG_UNLOCK").is_ok_and(|v| matches!(v.trim(), "1" | "on" | "true" | "yes"));
            let _ = ASKED.compare_exchange(0, if on { 2 } else { 1 }, Relaxed, Relaxed);
            ASKED.load(Relaxed) == 2
        }
        n => n == 2,
    }
}

/// 0 not read yet, 1 off, 2 on.
static ASKED: AtomicU8 = AtomicU8::new(0);

/// F10's option: the unlock on or off while the title runs. Off puts the
/// model's own bytes back.
pub fn set(on: bool) {
    if ASKED.swap(if on { 2 } else { 1 }, Relaxed) == if on { 2 } else { 1 } {
        return;
    }
    tracing::info!(on, "DLSS frame generation: multi frame generation unlock (up to 6x on RTX 40)");
    if !on {
        restore();
    }
}

/// A line for the menu.
pub fn status() -> String {
    if crate::mfg_unlocker::loaded() {
        return if on() { "Not used: MFG Unlocker is loaded and unlocks frame generation itself.".to_owned() } else { String::new() };
    }
    let clamp = CLAMP.load(Relaxed);
    match &*STATE.lock().unwrap_or_else(|e| e.into_inner()) {
        _ if !on() && clamp == CLAMP_LIFTED => "Off: frame generation held at 2x for the rest of this run.".to_owned(),
        _ if !on() => String::new(),
        _ if clamp == CLAMP_UNTRIED => "Takes effect at the next start (Streamline's maximum is read at its start).".to_owned(),
        _ if clamp == CLAMP_REFUSED => "Not unlocked: this sl.dlss_g.dll does not match (see play.log); 2x stays.".to_owned(),
        Some(Patch::Done { .. }) => "Unlocked: DLSS offers up to 6x.".to_owned(),
        Some(Patch::Refused(_)) => "Not unlocked: this nvngx_dlssg.dll does not match (see play.log); 2x stays.".to_owned(),
        None => "Unlocked when DLSS frame generation starts.".to_owned(),
    }
}

/// Puts the model's own bytes back, if it was patched.
fn restore() {
    let mut state = STATE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(Patch::Done { at, .. }) = *state {
        // SAFETY: the two bytes [`patch`] changed, in the still-loaded model.
        if unsafe { write(at, &ORIGINAL) } {
            tracing::info!("DLSS frame generation: the model's own 2x limit is back");
            *state = None;
        }
    }
}

/// What became of the model module: its base when patched, or why not
/// (said once).
enum Patch {
    /// The module's base, and the address of the bytes changed.
    Done { base: usize, at: usize },
    Refused(usize),
}

static STATE: Mutex<Option<Patch>> = Mutex::new(None);

/// `count` frames to generate, or 1 while the unlock is on and the model
/// is not patched yet (it is patched here once loaded).
pub(crate) fn allowed(count: u32) -> u32 {
    if count <= 1 || crate::mfg_unlocker::loaded() {
        return count;
    }
    if !on() {
        // Streamline's maximum was lifted at its start, but the model's
        // check is back: more than one would freeze it.
        return if CLAMP.load(Relaxed) == CLAMP_LIFTED { 1 } else { count };
    }
    if CLAMP.load(Relaxed) == CLAMP_LIFTED && ensure() { count } else { 1 }
}

/// Streamline's own maximum (`sl.dlss_g.dll`): its plug-in start caches
/// `min(DLSSG.MultiFrameCountMax, 5)`, and the model reports 1 on RTX 40, so
/// counts above 1 are refused (`eErrorInvalidState`, 38) whatever the model
/// allows. The `cmovb` of that `min` is made three `nop`s, as the MFG
/// Unlocker does (`patcher.cpp` `PatchUniqueWrapperMaximumPattern`): the
/// cached maximum is then the compiled one.
const CLAMP_UNTRIED: u8 = 0;
const CLAMP_LIFTED: u8 = 1;
const CLAMP_REFUSED: u8 = 2;
static CLAMP: AtomicU8 = AtomicU8::new(CLAMP_UNTRIED);

/// `mov edx, imm32` (1, 3 or 5), `cmp ecx, edx`, `cmovb edx, ecx`.
const CLAMP_PATTERN_SIZE: usize = 10;
const CLAMP_AT: usize = 7;
const CLAMP_ORIGINAL: [u8; 3] = [0x0f, 0x42, 0xd1];
const CLAMP_NOPS: [u8; 3] = [0x90, 0x90, 0x90];

fn clamp_matches(w: &[u8]) -> bool {
    w.len() >= CLAMP_PATTERN_SIZE
        && w[0] == 0xba
        && matches!(u32::from_le_bytes([w[1], w[2], w[3], w[4]]), 1 | 3 | 5)
        && w[5] == 0x3b
        && w[6] == 0xca
        && w[CLAMP_AT..CLAMP_PATTERN_SIZE] == CLAMP_ORIGINAL
}

/// Between `slInit` (which loads the plug-ins) and `slSetD3DDevice` (whose
/// plug-in start caches the maximum), with the unlock on: lifts
/// Streamline's clamp. A change in F10 later in the run has to wait for
/// the next start.
pub(crate) fn before_streamline_start() {
    if !on() || crate::mfg_unlocker::loaded() {
        return;
    }
    let name: Vec<u16> = "sl.dlss_g.dll\0".encode_utf16().collect();
    // SAFETY: a plain lookup of a loaded module.
    let base = unsafe { GetModuleHandleW(name.as_ptr()) } as usize;
    if base == 0 {
        tracing::warn!("DLSS frame generation: sl.dlss_g.dll is not loaded at Streamline's start; 2x stays");
        CLAMP.store(CLAMP_REFUSED, Relaxed);
        return;
    }
    let mut found = Vec::new();
    // SAFETY: the code sections of a loaded module, read in their bounds.
    for (start, size) in unsafe { code_sections(base) } {
        let code = unsafe { std::slice::from_raw_parts(start as *const u8, size) };
        for (at, window) in code.windows(CLAMP_PATTERN_SIZE).enumerate() {
            if clamp_matches(window) {
                found.push(start + at);
            }
        }
    }
    let [at] = found[..] else {
        tracing::warn!(
            matches = found.len(),
            "DLSS frame generation: Streamline's maximum is not lifted (another sl.dlss_g.dll version); 2x stays"
        );
        CLAMP.store(CLAMP_REFUSED, Relaxed);
        return;
    };
    // SAFETY: three bytes of the module's code, before its plug-in start runs.
    if unsafe { write(at + CLAMP_AT, &CLAMP_NOPS) } {
        tracing::info!(
            offset = format_args!("{:#x}", at + CLAMP_AT - base),
            "DLSS frame generation: Streamline's 2x maximum is lifted (in memory)"
        );
        CLAMP.store(CLAMP_LIFTED, Relaxed);
    } else {
        CLAMP.store(CLAMP_REFUSED, Relaxed);
    }
}

/// After `slSetD3DDevice`: the model too, if Streamline loaded it by then.
pub(crate) fn after_streamline_start() {
    if CLAMP.load(Relaxed) == CLAMP_LIFTED && on() {
        ensure();
    }
}

/// Patches the loaded model once; whether it is patched.
pub(crate) fn ensure() -> bool {
    // MFG Unlocker changes the model itself: one change, not two.
    if crate::mfg_unlocker::loaded() {
        return true;
    }
    let name: Vec<u16> = "nvngx_dlssg.dll\0".encode_utf16().collect();
    // SAFETY: a plain lookup of a loaded module.
    let base = unsafe { GetModuleHandleW(name.as_ptr()) } as usize;
    let mut state = STATE.lock().unwrap_or_else(|e| e.into_inner());
    match *state {
        Some(Patch::Done { base: was, .. }) if was == base => return true,
        Some(Patch::Refused(at)) if at == base => return false,
        _ => {}
    }
    if base == 0 {
        return false;
    }
    // SAFETY: the module stays loaded while frame generation runs.
    let result = unsafe { patch(base) };
    match result {
        Ok(at) => {
            tracing::info!(offset = format_args!("{:#x}", at - base), "DLSS frame generation: the model's 2x limit is lifted (in memory)");
            *state = Some(Patch::Done { base, at });
            true
        }
        Err(why) => {
            tracing::warn!("DLSS frame generation: the model is not unlocked ({why}); it stays at 2x");
            *state = Some(Patch::Refused(base));
            false
        }
    }
}

/// The module's code sections: (start, size).
unsafe fn code_sections(base: usize) -> Vec<(usize, usize)> {
    let b = base as *const u8;
    // SAFETY: the headers of a loaded module.
    unsafe {
        let nt = b.add(b.add(0x3c).cast::<u32>().read_unaligned() as usize);
        let count = nt.add(6).cast::<u16>().read_unaligned() as usize;
        let optional = nt.add(20).cast::<u16>().read_unaligned() as usize;
        let first = nt.add(24 + optional);
        (0..count)
            .filter_map(|i| {
                let s = first.add(i * 40);
                let size = s.add(8).cast::<u32>().read_unaligned() as usize;
                let rva = s.add(12).cast::<u32>().read_unaligned() as usize;
                let flags = s.add(36).cast::<u32>().read_unaligned();
                (flags & EXECUTE != 0).then_some((base + rva, size))
            })
            .collect()
    }
}

/// Finds the branch and changes it; the patched address.
unsafe fn patch(base: usize) -> Result<usize, &'static str> {
    let mut found = None;
    // SAFETY: the code sections of a loaded module, read in their bounds.
    for (start, size) in unsafe { code_sections(base) } {
        let code = unsafe { std::slice::from_raw_parts(start as *const u8, size) };
        for (at, window) in code.windows(PATTERN.len()).enumerate() {
            if window == PATTERN {
                if found.is_some() {
                    return Err("the branch is there more than once");
                }
                found = Some((start + at, &code[at..]));
            }
        }
    }
    let (at, rest) = found.ok_or("the branch is not there (another version of nvngx_dlssg.dll, or already unlocked)")?;
    let branch = at + BRANCH_AT;
    let displacement = i32::from_le_bytes([rest[BRANCH_AT + 2], rest[BRANCH_AT + 3], rest[BRANCH_AT + 4], rest[BRANCH_AT + 5]]);
    let target = (branch + 6).wrapping_add_signed(displacement as isize);
    // SAFETY: the target lies in the section just scanned (a displacement of 0x103 from it).
    let target_bytes = unsafe { (target as *const [u8; 4]).read_unaligned() };
    if target_bytes != TARGET_BYTES {
        return Err("the branch's target is not the count check");
    }
    // SAFETY: two bytes of the module's code.
    if !unsafe { write(branch, &REPLACEMENT) } {
        return Err("its code could not be made writable");
    }
    Ok(branch)
}

/// Writes `bytes` over the code at `at`, made writable for the write and
/// put back; whether it was written.
///
/// # Safety
/// `at` is code of a loaded module, `bytes.len()` bytes of it.
unsafe fn write(at: usize, bytes: &[u8]) -> bool {
    let mut old: PAGE_PROTECTION_FLAGS = 0;
    // SAFETY: per the caller.
    unsafe {
        if VirtualProtect(at as *const _, bytes.len(), PAGE_EXECUTE_READWRITE, &mut old) == 0 {
            return false;
        }
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), at as *mut u8, bytes.len());
        VirtualProtect(at as *const _, bytes.len(), old, &mut old);
        FlushInstructionCache(GetCurrentProcess(), at as *const _, bytes.len());
    }
    true
}

/// Whether DLSS can be asked for more than one frame through the unlock:
/// on, with Streamline's maximum lifted at its start.
pub(crate) fn unlocked_now() -> bool {
    on() && CLAMP.load(Relaxed) == CLAMP_LIFTED
}

#[cfg(test)]
mod tests {
    use super::clamp_matches;

    #[test]
    fn clamp_pattern_matches_streamline_2_14_16() {
        // sl.dlss_g.dll 2.14.16 at file offset 0x58a02: mov edx,5; cmp ecx,edx; cmovb edx,ecx.
        assert!(clamp_matches(&[0xba, 5, 0, 0, 0, 0x3b, 0xca, 0x0f, 0x42, 0xd1]));
        assert!(clamp_matches(&[0xba, 3, 0, 0, 0, 0x3b, 0xca, 0x0f, 0x42, 0xd1]));
        // Another maximum, the nops already there, or another compare: not it.
        assert!(!clamp_matches(&[0xba, 4, 0, 0, 0, 0x3b, 0xca, 0x0f, 0x42, 0xd1]));
        assert!(!clamp_matches(&[0xba, 5, 0, 0, 0, 0x3b, 0xca, 0x90, 0x90, 0x90]));
        assert!(!clamp_matches(&[0xba, 5, 0, 0, 0, 0x3b, 0xc8, 0x0f, 0x42, 0xd1]));
    }
}
