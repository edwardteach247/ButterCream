// Adapted from Suspect's `engine/crates/suspect-core/src/shortcuts.rs` (originally
// Coroq `coroq-base/src/shortcuts.rs` `8b28a0c2`), GPL-3.0-or-later.
//
// Copyright (C) 2026 the Coroq contributors.
// SPDX-License-Identifier: GPL-3.0-or-later

//! Foreground-only suppression of Windows accessibility shortcut popups
//! (StickyKeys, ToggleKeys, FilterKeys).
//!
//! Pressing Shift five times (sprint), holding right Shift for 8 s, or holding
//! Num Lock for 5 s opens a modal Windows prompt that steals focus over the
//! game. While the game window is in the foreground, those hotkeys are cleared
//! strictly in process-session memory (`fWinIni == 0` — **never**
//! `SPIF_UPDATEINIFILE` and **never** writes to the registry).
//!
//! Features that are already turned on by the user, shortcuts already turned
//! off, and settings changed externally while the game runs are left alone.
//! A killed prior run's leftover cleared hotkey bit is recovered on blur/exit
//! by comparing against the user's saved HKCU `Flags` value (read-only).

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard, PoisonError, TryLockError};
use std::time::Duration;

/// `SKF_STICKYKEYSON`, `TKF_TOGGLEKEYSON`, `FKF_FILTERKEYSON`.
const IN_USE: u32 = 1;
/// `SKF_HOTKEYACTIVE | SKF_CONFIRMHOTKEY`, and the same bits for Toggle/FilterKeys.
const SHORTCUT: u32 = 4 | 8;
/// Number of `u32` words in the largest struct (`FILTERKEYS`, 24 bytes).
const WORDS: usize = 6;

struct Feature {
    name: &'static str,
    /// `SPI_GET...` and `SPI_SET...`.
    read: u32,
    write: u32,
    /// Structure size in bytes (stored in word 0; flags live in word 1).
    bytes: u32,
    /// Subkey name under `HKCU\Control Panel\Accessibility` (read-only recovery check).
    key: &'static str,
}

const FEATURES: [Feature; 3] = [
    Feature { name: "Sticky Keys", read: 0x3a, write: 0x3b, bytes: 8, key: "StickyKeys" },
    Feature { name: "Toggle Keys", read: 0x34, write: 0x35, bytes: 8, key: "ToggleKeys" },
    Feature { name: "Filter Keys", read: 0x32, write: 0x33, bytes: 24, key: "Keyboard Response" },
];

/// Re-check delays after focus gain in case another exiting game restores late.
const LOOKS_AGAIN: [Duration; 3] = [Duration::from_secs(1), Duration::from_secs(4), Duration::from_secs(10)];

type Settings = [u32; WORDS];
/// Saved original settings per feature; word 0 == 0 means not currently held.
type Held = [[AtomicU32; WORDS]; FEATURES.len()];

static HELD: Held = [const { [const { AtomicU32::new(0) }; WORDS] }; FEATURES.len()];
static TURN: Mutex<()> = Mutex::new(());
static ENDED: AtomicBool = AtomicBool::new(false);
static TURNS: AtomicU64 = AtomicU64::new(0);

trait Keyboard {
    fn read(&self, feature: &Feature) -> Option<Settings>;
    /// User's saved flags from HKCU (read-only).
    fn saved(&self, feature: &Feature) -> Option<u32>;
    /// Writes in-memory session flags ONLY (`fWinIni == 0`, never registry).
    fn write(&self, feature: &Feature, settings: Settings) -> bool;
}

/// RAII guard suppressing accessibility shortcut popups while held.
///
/// Restores shortcuts on drop without setting the process-exit latch so focus
/// loss/regain cycles keep working cleanly.
pub struct FocusGuard {
    active: bool,
}

impl FocusGuard {
    /// Suppresses accessibility shortcut popups while the game window is focused.
    pub fn acquire() -> Self {
        on_focus(true);
        Self { active: true }
    }
}

impl Drop for FocusGuard {
    fn drop(&mut self) {
        if self.active {
            self.active = false;
            on_focus(false);
        }
    }
}

/// Updates foreground shortcut suppression when the window gains (`true`) or
/// loses (`false`) focus (e.g. from `WM_ACTIVATE`).
pub fn on_focus(front: bool) {
    let (names, turn) = {
        let _turn = TURN.lock().unwrap_or_else(PoisonError::into_inner);
        (turned(&system::Windows, &HELD, front, &ENDED), TURNS.fetch_add(1, Ordering::Relaxed) + 1)
    };
    if front && !ENDED.load(Ordering::SeqCst) {
        look_again(turn);
    }
    static SAID: AtomicBool = AtomicBool::new(false);
    if !names.is_empty() && !SAID.swap(true, Ordering::Relaxed) {
        tracing::info!(
            "keyboard: foreground-only suppression active for {} shortcuts (never writes registry)",
            names.join(", ")
        );
    }
}

/// Re-applies suppression at [`LOOKS_AGAIN`] intervals while this focus turn stays active.
fn look_again(turn: u64) {
    let _ = std::thread::Builder::new().name("larp-shortcuts".into()).spawn(move || {
        for wait in LOOKS_AGAIN {
            std::thread::sleep(wait);
            let _turn = TURN.lock().unwrap_or_else(PoisonError::into_inner);
            if TURNS.load(Ordering::Relaxed) != turn || ENDED.load(Ordering::SeqCst) {
                return;
            }
            turned(&system::Windows, &HELD, true, &ENDED);
        }
    });
}

/// Non-blocking restore for panic hooks (does not latch process exit).
pub fn restore_now() {
    if let Some(_turn) = free(&TURN) {
        put_back(&system::Windows, &HELD);
    }
}

/// Non-blocking permanent restore on clean exit or crash.
pub fn restore() {
    ENDED.store(true, Ordering::SeqCst);
    if let Some(_turn) = free(&TURN) {
        put_back(&system::Windows, &HELD);
    }
}

fn free(turn: &Mutex<()>) -> Option<MutexGuard<'_, ()>> {
    match turn.try_lock() {
        Ok(turn) => Some(turn),
        Err(TryLockError::Poisoned(turn)) => Some(turn.into_inner()),
        Err(TryLockError::WouldBlock) => None,
    }
}

fn turned(keyboard: &impl Keyboard, held: &Held, front: bool, ended: &AtomicBool) -> Vec<&'static str> {
    let names = if front && !ended.load(Ordering::SeqCst) { set_aside(keyboard, held) } else { Vec::new() };
    if !front || ended.load(Ordering::SeqCst) {
        put_back(keyboard, held);
    }
    names
}

#[inline]
fn quiet(mut settings: Settings) -> Settings {
    settings[1] &= !SHORTCUT;
    settings
}

fn to_put_back(keyboard: &impl Keyboard, feature: &Feature) -> Option<Settings> {
    let mut found = keyboard.read(feature)?;
    if found[1] & SHORTCUT == 0 {
        found[1] = keyboard.saved(feature).filter(|saved| saved & !SHORTCUT == found[1])?;
    }
    (found[1] & IN_USE == 0 && found[1] & SHORTCUT != 0).then_some(found)
}

fn set_aside(keyboard: &impl Keyboard, held: &Held) -> Vec<&'static str> {
    let mut names = Vec::new();
    for (feature, place) in FEATURES.iter().zip(held) {
        if place[0].load(Ordering::Acquire) != 0 {
            let kept: Settings = std::array::from_fn(|w| place[w].load(Ordering::Acquire));
            if keyboard.read(feature) == Some(kept) {
                keyboard.write(feature, quiet(kept));
            }
            continue;
        }
        let Some(found) = to_put_back(keyboard, feature) else { continue };
        // Write word 0 last so it acts as the publish flag for words 1..WORDS.
        for (word, value) in place.iter().zip(found).rev() {
            word.store(value, Ordering::Release);
        }
        if keyboard.write(feature, quiet(found)) {
            names.push(feature.name);
        } else {
            place[0].store(0, Ordering::Release);
        }
    }
    names
}

fn put_back(keyboard: &impl Keyboard, held: &Held) -> Vec<&'static str> {
    let mut names = Vec::new();
    for (feature, place) in FEATURES.iter().zip(held) {
        let found: Settings = std::array::from_fn(|w| place[w].load(Ordering::Acquire));
        if found[0] == feature.bytes
            && keyboard.read(feature) == Some(quiet(found))
            && keyboard.write(feature, found)
        {
            names.push(feature.name);
        }
        place[0].store(0, Ordering::Release);
    }
    names
}

#[cfg(windows)]
mod system {
    use super::{Feature, Keyboard, Settings};
    use std::ffi::c_void;
    use std::ptr::null_mut;
    use std::sync::OnceLock;

    type Call = unsafe extern "system" fn(u32, u32, *mut c_void, u32) -> i32;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn LoadLibraryExW(name: *const u16, file: *mut c_void, flags: u32) -> *mut c_void;
        fn GetProcAddress(module: *mut c_void, name: *const u8) -> *mut c_void;
    }

    #[link(name = "advapi32")]
    unsafe extern "system" {
        fn RegGetValueW(
            key: isize,
            path: *const u16,
            name: *const u16,
            flags: u32,
            kind: *mut u32,
            data: *mut c_void,
            bytes: *mut u32,
        ) -> i32;
    }

    pub(super) struct Windows;

    fn system_parameters() -> Option<Call> {
        const LOAD_LIBRARY_SEARCH_SYSTEM32: u32 = 0x800;
        static CALL: OnceLock<Option<Call>> = OnceLock::new();
        *CALL.get_or_init(|| {
            let name: Vec<u16> = "user32.dll\0".encode_utf16().collect();
            // SAFETY: NUL-terminated static DLL name and export name; module stays loaded for process lifetime.
            let found = unsafe {
                let module = LoadLibraryExW(name.as_ptr(), null_mut(), LOAD_LIBRARY_SEARCH_SYSTEM32);
                if module.is_null() {
                    null_mut()
                } else {
                    GetProcAddress(module, c"SystemParametersInfoW".as_ptr().cast())
                }
            };
            // SAFETY: signature matches Win32 `SystemParametersInfoW`.
            (!found.is_null()).then(|| unsafe { std::mem::transmute::<*mut c_void, Call>(found) })
        })
    }

    impl Keyboard for Windows {
        fn read(&self, feature: &Feature) -> Option<Settings> {
            let mut settings = [feature.bytes, 0, 0, 0, 0, 0];
            // SAFETY: `settings` is sized >= `feature.bytes` and live across the call; `fWinIni == 0`.
            let done = unsafe { system_parameters()?(feature.read, feature.bytes, settings.as_mut_ptr().cast(), 0) };
            (done != 0).then_some(settings)
        }

        fn saved(&self, feature: &Feature) -> Option<u32> {
            /// `HKEY_CURRENT_USER` sign-extended, and `RRF_RT_REG_SZ`.
            const HKEY_CURRENT_USER: isize = 0x8000_0001_u32 as i32 as isize;
            const RRF_RT_REG_SZ: u32 = 2;
            let path: Vec<u16> = format!("Control Panel\\Accessibility\\{}\0", feature.key).encode_utf16().collect();
            let name: Vec<u16> = "Flags\0".encode_utf16().collect();
            let mut text = [0u16; 16];
            let mut bytes = std::mem::size_of_val(&text) as u32;
            // SAFETY: read-only query into live stack buffer with NUL-terminated strings.
            let failed = unsafe {
                RegGetValueW(
                    HKEY_CURRENT_USER,
                    path.as_ptr(),
                    name.as_ptr(),
                    RRF_RT_REG_SZ,
                    null_mut(),
                    text.as_mut_ptr().cast(),
                    &mut bytes,
                )
            };
            let end = text.iter().position(|&c| c == 0)?;
            if failed != 0 {
                None
            } else {
                String::from_utf16_lossy(&text[..end]).trim().parse().ok()
            }
        }

        /// `fWinIni == 0`: foreground session memory ONLY, never `SPIF_UPDATEINIFILE` or registry.
        fn write(&self, feature: &Feature, mut settings: Settings) -> bool {
            // SAFETY: `settings` is sized >= `feature.bytes` and live across the call; `fWinIni == 0`.
            system_parameters()
                .is_some_and(|call| unsafe { call(feature.write, feature.bytes, settings.as_mut_ptr().cast(), 0) } != 0)
        }
    }
}

#[cfg(not(windows))]
mod system {
    use super::{Feature, Keyboard, Settings};

    pub(super) struct Windows;

    impl Keyboard for Windows {
        fn read(&self, _: &Feature) -> Option<Settings> {
            None
        }

        fn saved(&self, _: &Feature) -> Option<u32> {
            None
        }

        fn write(&self, _: &Feature, _: Settings) -> bool {
            false
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::{Cell, RefCell};

    struct Pc {
        settings: RefCell<[Settings; 3]>,
        saved: [u32; 3],
        writes: Cell<usize>,
        refuses: bool,
        crashes: Option<&'static AtomicBool>,
    }

    impl Keyboard for Pc {
        fn read(&self, feature: &Feature) -> Option<Settings> {
            let at = FEATURES.iter().position(|f| f.read == feature.read)?;
            Some(self.settings.borrow()[at])
        }

        fn saved(&self, feature: &Feature) -> Option<u32> {
            FEATURES.iter().position(|f| f.key == feature.key).map(|at| self.saved[at])
        }

        fn write(&self, feature: &Feature, settings: Settings) -> bool {
            if self.refuses {
                return false;
            }
            if let Some(ended) = self.crashes {
                ended.store(true, Ordering::SeqCst);
            }
            let at = FEATURES.iter().position(|f| f.write == feature.write).unwrap();
            self.settings.borrow_mut()[at] = settings;
            self.writes.set(self.writes.get() + 1);
            true
        }
    }

    fn pc(flags: [u32; 3]) -> Pc {
        let [sticky, toggle, filter] = flags;
        let settings = [[8, sticky, 0, 0, 0, 0], [8, toggle, 0, 0, 0, 0], [24, filter, 1000, 1000, 500, 0]];
        Pc { settings: RefCell::new(settings), saved: flags, writes: Cell::new(0), refuses: false, crashes: None }
    }

    fn none() -> Held {
        std::array::from_fn(|_| std::array::from_fn(|_| AtomicU32::new(0)))
    }

    fn flags(pc: &Pc) -> [u32; 3] {
        pc.settings.borrow().map(|s| s[1])
    }

    const NEW_PC: [u32; 3] = [510, 62, 126];
    const SET_ASIDE: [u32; 3] = [498, 50, 114];

    #[test]
    fn suppresses_and_restores_all_three_shortcuts() {
        let (pc, held) = (pc(NEW_PC), none());
        let before = *pc.settings.borrow();
        assert_eq!(set_aside(&pc, &held), ["Sticky Keys", "Toggle Keys", "Filter Keys"]);
        assert_eq!(flags(&pc), SET_ASIDE);
        assert_eq!(pc.settings.borrow()[2][2..], before[2][2..]);
        assert!(set_aside(&pc, &held).is_empty());
        assert_eq!(put_back(&pc, &held), ["Sticky Keys", "Toggle Keys", "Filter Keys"]);
        assert_eq!(*pc.settings.borrow(), before);
        assert!(put_back(&pc, &held).is_empty());
        assert_eq!(pc.writes.get(), 6);
    }

    #[test]
    fn leaves_enabled_or_disabled_features_untouched() {
        let (pc, held) = (pc([510 | IN_USE, 50, 126 | IN_USE]), none());
        assert!(set_aside(&pc, &held).is_empty() && put_back(&pc, &held).is_empty());
        assert_eq!((flags(&pc), pc.writes.get()), ([511, 50, 127], 0));
    }

    #[test]
    fn recovers_leftover_state_from_killed_run() {
        let (mut pc, held) = (pc(SET_ASIDE), none());
        pc.saved = NEW_PC;
        assert_eq!(set_aside(&pc, &held).len(), 3);
        assert_eq!(flags(&pc), SET_ASIDE);
        assert_eq!(put_back(&pc, &held).len(), 3);
        assert_eq!(flags(&pc), NEW_PC);

        pc.saved = [NEW_PC[0] ^ 0x100, SET_ASIDE[1], NEW_PC[2] | IN_USE];
        *pc.settings.borrow_mut() = self::pc(SET_ASIDE).settings.into_inner();
        assert!(set_aside(&pc, &held).is_empty() && put_back(&pc, &held).is_empty());
        assert_eq!(flags(&pc), SET_ASIDE);
    }

    #[test]
    fn preserves_external_user_changes_and_refusals() {
        let (pc, held) = (pc(NEW_PC), none());
        set_aside(&pc, &held);
        pc.settings.borrow_mut()[0][1] = 511;
        assert_eq!(put_back(&pc, &held), ["Toggle Keys", "Filter Keys"]);
        assert_eq!(flags(&pc), [511, 62, 126]);

        let (mut pc2, held2) = (self::pc(NEW_PC), none());
        pc2.refuses = true;
        assert!(set_aside(&pc2, &held2).is_empty());
        assert!(held2.iter().all(|place| place[0].load(Ordering::Relaxed) == 0));
    }

    #[test]
    fn focus_cycles_and_exit_latch_behave_safely() {
        let (pc, held, ended) = (pc(NEW_PC), none(), AtomicBool::new(false));
        for _ in 0..3 {
            assert_eq!(turned(&pc, &held, true, &ended).len(), 3);
            assert_eq!(flags(&pc), SET_ASIDE);
            assert!(turned(&pc, &held, false, &ended).is_empty());
            assert_eq!(flags(&pc), NEW_PC);
        }

        static CRASHED: AtomicBool = AtomicBool::new(false);
        let (mut pc2, held2) = (self::pc(NEW_PC), none());
        pc2.crashes = Some(&CRASHED);
        turned(&pc2, &held2, true, &CRASHED);
        assert_eq!(flags(&pc2), NEW_PC);
        let writes = pc2.writes.get();
        assert!(turned(&pc2, &held2, true, &CRASHED).is_empty());
        assert_eq!((flags(&pc2), pc2.writes.get()), (NEW_PC, writes));
    }

    #[test]
    fn crash_restore_never_blocks_on_held_or_poisoned_lock() {
        let turn = Mutex::new(());
        let held = turn.lock().unwrap();
        assert!(free(&turn).is_none());
        drop(held);
        assert!(free(&turn).is_some());
        let _ = std::thread::scope(|s| {
            s.spawn(|| {
                let _held = turn.lock();
                panic!("simulated panic with lock held");
            })
            .join()
        });
        assert!(free(&turn).is_some());
    }

    #[test]
    #[cfg(windows)]
    fn windows_queries_return_expected_struct_sizes_read_only() {
        for feature in &FEATURES {
            let settings = system::Windows.read(feature).expect(feature.name);
            assert_eq!(settings[0], feature.bytes, "{}", feature.name);
            if let Some(saved) = system::Windows.saved(feature) {
                assert_ne!(saved, 0, "{}", feature.name);
            }
        }
    }
}
