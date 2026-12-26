//! `LARP_DS_LOG=1` only: how the title sets each haptic sound's level, to
//! find why the Xbox build sends the pad's vehicle sounds 12-14 dB weaker
//! at full throttle when the PS5 build does not. Read only; without
//! `LARP_DS_LOG` none of it is placed.
//!
//! The title's per-sound update (`RVA 0x0147_e780`) makes the level a sound
//! sends the pad as `10^((h + combine(a, b, c)) / 20)` (its `[rbp+0x908]`,
//! which reaches the voice's +0x538 and from there the haptic send `SEND`):
//! `combine` is `COMBINE`, called at `COMBINE_CALL` with `a`, `b`, `c` in
//! xmm0-2, while xmm12 holds `h` (the sound's category's haptic offset; 0 for
//! a sound of route type 7). That call is redirected through a `.pdata`-registered
//! stub ([`emit_combine_stub`]), which also hands over the sound (r12) and the
//! update's frame (rbp). The mixer's routing (`ROUTE`) and the haptic send say
//! which levels reach the pad. Four times a second the log lists the levels
//! sent and, for each, the updates that made it with their four terms and
//! the haptic level its request slot asks for; once a second a copy of the
//! strongest one's frame and sound object.
//!
//! The 3.0 run showed `c` carries the drop (-13.9 dB at rest, -25.9 dB at
//! full throttle). `c` adds up, over the sound's parents, each sound's own
//! haptic level and, where its request's apply bit is set, the level the
//! game asks there through the setter `SETTER`. Its twelve calls are
//! watched too: per line, which call asked which slot for what.

use std::cell::Cell;
use std::fmt::Write as _;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};

use larp_titledb::rvadb::{
    self,
    hle::dualsense::watch::{
        COMBINE, COMBINE_CALL, CURRENT, POOLS, ROUTE, SEND, SETTER, SETTER_CALLS, SLOT_SIZE,
    },
};

/// The call bytes to `COMBINE` at `COMBINE_CALL`.
const COMBINE_CALL_BYTES: [u8; 5] = [0xe8, 0x31, 0x0c, 0x95, 0x03];
static COMBINE_FN: AtomicUsize = AtomicUsize::new(0);

/// First instructions of `ROUTE` and `SEND`.
const ROUTE_ENTRY: [u8; 8] = [0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54];
static ROUTE_ORIGINAL: AtomicUsize = AtomicUsize::new(0);
const SEND_ENTRY: [u8; 6] = [0x56, 0x57, 0x48, 0x83, 0xec, 0x58];
static SEND_ORIGINAL: AtomicUsize = AtomicUsize::new(0);

/// Runtime address of the title's haptic volume setter (`SETTER`: request slot,
/// level in dB, and apply flag).
static SETTER_FN: AtomicUsize = AtomicUsize::new(0);

/// The update's frame from rbp+0x900 (its terms and their parts, to
/// +0xac0) and the sound's object (its category at +0x226).
const FRAME_FROM: usize = 0x900;
const FRAME_BYTES: usize = 0x1c0;
const SOUND_BYTES: usize = 0x240;

thread_local! {
    /// The sound the routing is handling on this thread.
    static ROUTING: Cell<usize> = const { Cell::new(0) };
}

static TICKS: AtomicU32 = AtomicU32::new(0);

/// A sound's terms as its update made them last.
#[derive(Clone, Copy)]
struct Terms {
    sound: usize,
    /// `[a, b, c, h, combine(a, b, c)]`, dB.
    terms: [f32; 5],
    /// `10^((h + combine) / 20)`: the level the update gives it.
    level: f32,
    /// Its request slot, the haptic level asked there (dB) and the apply bit.
    slot: usize,
    asked: f32,
    apply: bool,
    frame: [u8; FRAME_BYTES],
    object: [u8; SOUND_BYTES],
}

const EMPTY: Terms = Terms {
    sound: 0,
    terms: [0.0; 5],
    level: 0.0,
    slot: 0,
    asked: 0.0,
    apply: false,
    frame: [0; FRAME_BYTES],
    object: [0; SOUND_BYTES],
};

/// The updates' sounds (those with a level), the newest replacing the
/// oldest.
static UPDATED: Mutex<([Terms; UPDATES], usize)> = Mutex::new(([EMPTY; UPDATES], 0));
const UPDATES: usize = 96;

/// What the haptic send got since the last line: (routing's sound, level),
/// each sound's largest.
static SENT: Mutex<Vec<(usize, f32)>> = Mutex::new(Vec::new());

/// What the setter was asked since the last line: (slot, call, lowest dB,
/// highest dB, calls).
static SET: Mutex<Vec<(usize, usize, f32, f32, u32)>> = Mutex::new(Vec::new());
static BASE: AtomicUsize = AtomicUsize::new(0);

/// Places the watchers; one that does not go in is logged and the
/// others stay.
///
/// # Safety
/// The image of `crate::mouselook::BUILD` is mapped at `base` and no title
/// code runs yet.
pub(super) unsafe fn install(base: usize) {
    BASE.store(base, Ordering::Release);
    COMBINE_FN.store(base + COMBINE, Ordering::Release);
    SETTER_FN.store(base + SETTER, Ordering::Release);
    let setters: [usize; 12] = [
        setter::<0> as *const () as usize,
        setter::<1> as *const () as usize,
        setter::<2> as *const () as usize,
        setter::<3> as *const () as usize,
        setter::<4> as *const () as usize,
        setter::<5> as *const () as usize,
        setter::<6> as *const () as usize,
        setter::<7> as *const () as usize,
        setter::<8> as *const () as usize,
        setter::<9> as *const () as usize,
        setter::<10> as *const () as usize,
        setter::<11> as *const () as usize,
    ];
    for (&rva, hook) in SETTER_CALLS.iter().zip(setters) {
        // SAFETY: the caller's; the call's bytes are compared first.
        let result = unsafe {
            let call = std::ptr::read_unaligned((base + rva) as *const [u8; 5]);
            if call[0] == 0xe8 && (base + rva + 5).wrapping_add_signed(i32::from_le_bytes([call[1], call[2], call[3], call[4]]) as isize) == base + SETTER {
                larp_loader::call_site(base + rva, &call, hook).map_err(|e| e.to_string())
            } else {
                Err("not the expected call".to_string())
            }
        };
        if let Err(e) = result {
            tracing::warn!("DualSense: watch: the setter call at title+{rva:#x} is not watched: {e}");
        }
    }
    match emit_combine_stub(terms as *const () as usize) {
        Ok(hook_addr) => {
            // SAFETY: the caller's; the call's bytes are compared first.
            if let Err(e) = unsafe {
                larp_loader::call_site(
                    rvadb::resolve_rva(base, COMBINE_CALL),
                    &COMBINE_CALL_BYTES,
                    hook_addr,
                )
            } {
                tracing::warn!("DualSense: watch: the level terms are not watched: {e}");
            }
        }
        Err(e) => {
            tracing::warn!("DualSense: watch: failed to emit .pdata combine stub: {e}");
        }
    }
    let watchers: [(&str, usize, &[u8], usize, &AtomicUsize); 2] = [
        ("routing", ROUTE, &ROUTE_ENTRY, route as *const () as usize, &ROUTE_ORIGINAL),
        ("send", SEND, &SEND_ENTRY, send as *const () as usize, &SEND_ORIGINAL),
    ];
    for (name, rva, entry, hook, original) in watchers {
        // SAFETY: the caller's; whole instructions (pushes and a sub),
        // compared first.
        if let Err(e) = unsafe { larp_loader::detour(base + rva, entry, &[], hook, original) } {
            tracing::warn!("DualSense: watch: the {name} watcher is not in: {e}");
        }
    }
}

/// Emits a `.pdata`-registered x64 call-site stub for `COMBINE_CALL`:
/// keeps `a`, `b`, `c` in `xmm0..xmm2`, moves `h` (`xmm12`) into `xmm3`,
/// spills sound (`r12`) and frame (`rbp`) to `[rsp+0x20]` / `[rsp+0x28]` on a
/// 16-byte-aligned stack (`sub rsp, 0x38`), calls `terms_fn`, and returns via
/// canonical `add rsp, 0x38; ret`.
fn emit_combine_stub(terms_fn: usize) -> Result<usize, &'static str> {
    use crate::modules::waits::pdata_stub;

    let unwind = pdata_stub::alloc_small_unwind(4, 0x38);
    let (code_addr, _) = pdata_stub::emit_shared(
        8,
        |code_addr, data_addr| {
            // SAFETY: freshly carved 8-byte-aligned slot in writable data page.
            unsafe { (data_addr as *mut u64).write(terms_fn as u64) };
            let mut c = Vec::with_capacity(29);
            c.extend_from_slice(&[0x48, 0x83, 0xEC, 0x38]); // sub rsp, 0x38
            c.extend_from_slice(&[0x41, 0x0F, 0x28, 0xDC]); // movaps xmm3, xmm12
            c.extend_from_slice(&[0x4C, 0x89, 0x64, 0x24, 0x20]); // mov [rsp+0x20], r12
            c.extend_from_slice(&[0x48, 0x89, 0x6C, 0x24, 0x28]); // mov [rsp+0x28], rbp
            let disp = i32::try_from(data_addr as i64 - (code_addr + c.len() + 6) as i64)
                .expect("slab disp32");
            c.extend_from_slice(&[0xFF, 0x15]); // call qword ptr [rip + slot_terms]
            c.extend_from_slice(&disp.to_le_bytes());
            c.extend_from_slice(&[0x48, 0x83, 0xC4, 0x38, 0xC3]); // add rsp, 0x38; ret
            debug_assert_eq!(c.len(), 29);
            debug_assert!(larp_loader::whole_instructions(&c));
            c
        },
        &[(0, 29, &unwind)],
    )?;
    Ok(code_addr)
}

/// In place of the setter at call `I`: noted, then the setter.
extern "system" fn setter<const I: usize>(slot: usize, db: f32, apply: u8) {
    if let Ok(mut set) = SET.try_lock() {
        if let Some(e) = set.iter_mut().find(|e| e.0 == slot && e.1 == I) {
            e.2 = e.2.min(db);
            e.3 = e.3.max(db);
            e.4 += 1;
        } else if set.len() < 64 {
            set.push((slot, I, db, db, 1));
        }
    }
    // SAFETY: the title's setter, with the arguments it was called with.
    let original: extern "system" fn(usize, f32, u8) = unsafe { std::mem::transmute(SETTER_FN.load(Ordering::Acquire)) };
    original(slot, db, apply);
}

/// The request slot of `sound` and what it asks for the haptics: (slot,
/// level in dB, apply bit).
///
/// # Safety
/// `sound` is a live sound of the title's.
unsafe fn request(sound: usize) -> (usize, f32, bool) {
    let base = BASE.load(Ordering::Relaxed);
    // SAFETY: the title's globals and the sound, read as the per-sound
    // update reads them.
    unsafe {
        let pools = std::ptr::read_volatile((base + POOLS) as *const usize);
        if pools == 0 {
            return (0, 0.0, false);
        }
        let pool = usize::from(std::ptr::read_volatile((sound + 0x7e) as *const u8));
        let slots = std::ptr::read_volatile((pools + pool * 0x8ad0 + 0x8ac0) as *const usize);
        let index = usize::from(std::ptr::read_volatile((sound + 0xd6) as *const u16));
        let size = std::ptr::read_volatile((base + SLOT_SIZE) as *const u32) as usize;
        if slots == 0 || index == 0xffff {
            return (0, 0.0, false);
        }
        let slot = slots + index * size;
        let current = std::ptr::read_volatile((base + CURRENT) as *const u32) as usize;
        let request = slot + current * 0xa0 + 0x340;
        let half = std::ptr::read_volatile((request + 0x78) as *const u16);
        let apply = std::ptr::read_volatile((request + 0x98) as *const u8) & 1 != 0;
        (slot, f16(half), apply)
    }
}

/// An IEEE half as f32.
fn f16(h: u16) -> f32 {
    let sign = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
    let exponent = i32::from((h >> 10) & 0x1f);
    let fraction = f32::from(h & 0x3ff);
    sign * match exponent {
        0 => fraction * 2f32.powi(-24),
        31 => f32::INFINITY,
        e => (1.0 + fraction / 1024.0) * 2f32.powi(e - 15),
    }
}

extern "system" fn terms(a: f32, b: f32, c: f32, h: f32, sound: usize, frame: usize) -> f32 {
    let combine: extern "system" fn(f32, f32, f32) -> f32 =
        // SAFETY: the title's `combine`, with the arguments it was called with.
        unsafe { std::mem::transmute(COMBINE_FN.load(Ordering::Acquire)) };
    let combined = combine(a, b, c);
    let level = 10f32.powf((h + combined) / 20.0);
    if sound != 0 && level > 1e-3 && level.is_finite() && let Ok(mut updated) = UPDATED.try_lock() {
        let (table, next) = &mut *updated;
        let slot = table.iter().position(|t| t.sound == sound).unwrap_or_else(|| {
            let slot = *next;
            *next = (slot + 1) % UPDATES;
            slot
        });
        let t = &mut table[slot];
        t.sound = sound;
        t.terms = [a, b, c, h, combined];
        t.level = level;
        // SAFETY: the sound being updated.
        (t.slot, t.asked, t.apply) = unsafe { request(sound) };
        // SAFETY: the update's own frame and the sound it is updating, both
        // live during the call.
        unsafe {
            std::ptr::copy_nonoverlapping((frame + FRAME_FROM) as *const u8, t.frame.as_mut_ptr(), FRAME_BYTES);
            std::ptr::copy_nonoverlapping(sound as *const u8, t.object.as_mut_ptr(), SOUND_BYTES);
        }
    }
    combined
}

#[allow(clippy::too_many_arguments)]
extern "system" fn route(
    a: usize,
    voice: usize,
    c: usize,
    d: usize,
    sound: usize,
    f: usize,
    g: usize,
    h: usize,
    i: usize,
    j: usize,
) -> usize {
    type Route = extern "system" fn(usize, usize, usize, usize, usize, usize, usize, usize, usize, usize) -> usize;
    // SAFETY: the routing as it was; every argument passed on.
    let original: Route = unsafe { std::mem::transmute(ROUTE_ORIGINAL.load(Ordering::Acquire)) };
    ROUTING.set(sound);
    let result = original(a, voice, c, d, sound, f, g, h, i, j);
    ROUTING.set(0);
    result
}

extern "system" fn send(engine: usize, level: f32, matrix: usize, list: usize) -> usize {
    if level > 0.0 && level.is_finite() && let Ok(mut sent) = SENT.try_lock() {
        let sound = ROUTING.get();
        if let Some((_, most)) = sent.iter_mut().find(|(s, _)| *s == sound) {
            *most = most.max(level);
        } else if sent.len() < 32 {
            sent.push((sound, level));
        }
    }
    // SAFETY: the send as it was, same arguments.
    let original: extern "system" fn(usize, f32, usize, usize) -> usize =
        unsafe { std::mem::transmute(SEND_ORIGINAL.load(Ordering::Acquire)) };
    original(engine, level, matrix, list)
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().fold(String::with_capacity(bytes.len() * 2), |mut out, b| {
        let _ = write!(out, "{b:02x}");
        out
    })
}

/// With each trace line: per level the haptic send got (strongest first,
/// up to eight), the sound updates that made that level (the same sound, or
/// the same value) with their terms `a b c h combine` (dB) and category;
/// once a second the strongest one's frame and object.
pub(super) fn trace() {
    let mut sent = std::mem::take(&mut *super::super::lock(&SENT));
    if sent.is_empty() {
        return;
    }
    sent.sort_by(|a, b| b.1.total_cmp(&a.1));
    sent.truncate(8);
    let updated = super::super::lock(&UPDATED).0;
    let mut list = String::new();
    let mut strongest = None;
    for &(sound, level) in &sent {
        let _ = write!(list, "{sound:#x}={level:.4}");
        let made = updated.iter().filter(|t| {
            t.sound != 0 && (t.sound == sound || (t.level - level).abs() <= 1e-4 * level.max(1e-3))
        });
        for t in made {
            let category = i16::from_le_bytes([t.object[0x226], t.object[0x227]]);
            let [a, b, c, h, k] = t.terms;
            let _ = write!(
                list,
                "[{:#x} cat{category} {a:.2} {b:.2} {c:.2} {h:.2} {k:.2} ={:.4} slot {:#x} asked {:.2}{}]",
                t.sound,
                t.level,
                t.slot,
                t.asked,
                if t.apply { "" } else { " (off)" }
            );
            strongest.get_or_insert(*t);
        }
        list.push(' ');
    }
    let (throttle, _) = super::notch::state();
    tracing::info!(r2 = format_args!("{throttle:.2}"), sends = %list.trim_end(), "DualSense levels");
    let set = std::mem::take(&mut *super::super::lock(&SET));
    if !set.is_empty() {
        let mut calls = String::new();
        for (slot, call, low, high, n) in set {
            let _ = write!(calls, "{slot:#x}@{:#x}:{low:.2}..{high:.2}x{n} ", SETTER_CALLS[call]);
        }
        tracing::info!(r2 = format_args!("{throttle:.2}"), calls = %calls.trim_end(), "DualSense haptic requests");
    }
    if TICKS.fetch_add(1, Ordering::Relaxed) % 4 == 3
        && let Some(t) = strongest
    {
        tracing::info!(
            r2 = format_args!("{throttle:.2}"),
            sound = format_args!("{:#x}", t.sound),
            frame = %hex(&t.frame),
            object = %hex(&t.object),
            "DualSense level parts"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pdata_combine_stub_registers_unwind_and_forwards_all_six_args() {
        use windows_sys::Win32::System::Diagnostics::Debug::RtlLookupFunctionEntry;
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc, VirtualFree,
        };

        static SEEN_SOUND: AtomicUsize = AtomicUsize::new(0);
        static SEEN_FRAME: AtomicUsize = AtomicUsize::new(0);

        extern "system" fn mock_terms(
            a: f32,
            b: f32,
            c: f32,
            h: f32,
            sound: usize,
            frame: usize,
        ) -> f32 {
            SEEN_SOUND.store(sound, Ordering::Relaxed);
            SEEN_FRAME.store(frame, Ordering::Relaxed);
            a + b * 2.0 + c * 4.0 + h * 8.0
        }

        let stub = emit_combine_stub(mock_terms as *const () as usize).expect("emit combine stub");
        let mut img = 0u64;
        let rt = unsafe { RtlLookupFunctionEntry(stub as u64, &mut img, std::ptr::null_mut()) };
        assert!(!rt.is_null(), "combine stub must register .pdata RUNTIME_FUNCTION");

        // Harness: extern "system" fn(stub: usize) -> f32
        // Sets xmm0=1.0, xmm1=2.0, xmm2=3.0, xmm12=4.0, r12=0xABCD, rbp=0x1234, calls stub.
        let page = unsafe {
            VirtualAlloc(std::ptr::null(), 0x1000, MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE)
        } as usize;
        assert_ne!(page, 0);
        let mut drv = Vec::new();
        drv.extend_from_slice(&[0x55, 0x41, 0x54]); // push rbp; push r12 (2 pushes + ret = 24 => rsp%16==8)
        drv.extend_from_slice(&[0x48, 0x83, 0xEC, 0x38]); // sub rsp, 0x38 => rsp%16==0
        drv.extend_from_slice(&[0x44, 0x0F, 0x29, 0x64, 0x24, 0x20]); // movaps [rsp+0x20], xmm12
        drv.extend_from_slice(&[0x48, 0x89, 0xC8]); // mov rax, rcx (stub)
        drv.extend_from_slice(&[0x41, 0xBC, 0xCD, 0xAB, 0x00, 0x00]); // mov r12d, 0xABCD
        drv.extend_from_slice(&[0xBD, 0x34, 0x12, 0x00, 0x00]); // mov ebp, 0x1234
        for (val, modrm, rex) in [
            (1.0f32, 0xC2u8, None),      // movd xmm0, edx
            (2.0f32, 0xCAu8, None),      // movd xmm1, edx
            (3.0f32, 0xD2u8, None),      // movd xmm2, edx
            (4.0f32, 0xE2u8, Some(0x44)), // movd xmm12, edx
        ] {
            drv.push(0xBA);
            drv.extend_from_slice(&val.to_bits().to_le_bytes());
            drv.push(0x66);
            if let Some(r) = rex {
                drv.push(r);
            }
            drv.extend_from_slice(&[0x0F, 0x6E, modrm]);
        }
        drv.extend_from_slice(&[0xFF, 0xD0]); // call rax
        drv.extend_from_slice(&[0x44, 0x0F, 0x28, 0x64, 0x24, 0x20]); // movaps xmm12, [rsp+0x20]
        drv.extend_from_slice(&[0x48, 0x83, 0xC4, 0x38]); // add rsp, 0x38
        drv.extend_from_slice(&[0x41, 0x5C, 0x5D, 0xC3]); // pop r12; pop rbp; ret

        unsafe {
            std::ptr::copy_nonoverlapping(drv.as_ptr(), page as *mut u8, drv.len());
            let run: extern "system" fn(usize) -> f32 = std::mem::transmute(page);
            let out = run(stub);
            assert_eq!(out, 1.0 + 4.0 + 12.0 + 32.0);
            assert_eq!(SEEN_SOUND.load(Ordering::Relaxed), 0xABCD);
            assert_eq!(SEEN_FRAME.load(Ordering::Relaxed), 0x1234);
            let _ = VirtualFree(page as _, 0, MEM_RELEASE);
        }
    }
}
