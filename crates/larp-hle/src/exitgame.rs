//! The pause menu's "Exit Game" (build 1.0.2.1; larpcity/larp #613 by
//! muhammed-aksoy / `05-larp-dilih`, GPL-3.0-or-later). Off by default:
//! `exit_game = on` in settings or `LARP_EXIT_GAME=1`.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

const BUILD_1021: &str = "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93";
const PREFERRED: usize = 0x1_4000_0000;
/// `StateDispatchScriptEvent`'s vtable, slot 8 (RVA).
const SLOT: usize = 0x062f_1010;
/// The function that slot holds: builds the event and dispatches it (RVA).
const ENTER: usize = 0x027d_d320;
/// `push rsi; push rdi; sub rsp,38h; lea rdi,[rsp+20h]`.
const ENTER_PROLOGUE: [u8; 11] = [0x56, 0x57, 0x48, 0x83, 0xEC, 0x38, 0x48, 0x8D, 0x7C, 0x24, 0x20];
/// Where the state keeps the event's hash.
const HASH_AT: usize = 0x20;
/// joaat("EXIT_GAME").
const EXIT_GAME: u32 = 0xF352_993A;
const EXIT_BINDING: &[u8] = b"\xfd\xff\x28\x00\x00\x00pause_menu.DataProvider.ExitGameVisible\x00\
\xff\xff\xff\xff\xff\xff\xff\xff\xff\xff\x0e\x00\x00\x00\x00\x00\x00\x00\
\xfd\xff\x16\x00\x00\x00PREFAB_List_Item_Exit";
const NAME_AT: usize = 6 + "pause_menu.DataProvider.".len();
const BOUND_TO: &[u8; 15] = b"SavingAvailable";
const LOOKED_AT: usize = 0x1_0000;

static ON: AtomicBool = AtomicBool::new(false);
static WANTED: AtomicBool = AtomicBool::new(false);
static ORIGINAL: AtomicUsize = AtomicUsize::new(0);

type Enter = unsafe extern "system" fn(*mut u8);

/// Sets whether pause-menu Exit Game is requested (read from settings at start).
pub fn set(on: bool) {
    WANTED.store(on, Ordering::Relaxed);
}

fn wanted() -> bool {
    if let Ok(text) = std::env::var("LARP_EXIT_GAME") {
        return matches!(
            text.trim().to_ascii_lowercase().as_str(),
            "1" | "on" | "true" | "yes"
        );
    }
    WANTED.load(Ordering::Relaxed)
}

unsafe extern "system" fn entered(state: *mut u8) {
    // SAFETY: the title calls slot 8 with its state object, holding the hash at +0x20.
    let hash = unsafe { state.add(HASH_AT).cast::<u32>().read_unaligned() };
    if hash == EXIT_GAME {
        tracing::info!(
            "pause menu: Exit Game chosen; ending the title as its window's close button does"
        );
        crate::modules::lifecycle::end_title("Exit Game in the pause menu", Box::new(|| {}));
        return;
    }
    // SAFETY: the original vtable slot function.
    unsafe { std::mem::transmute::<usize, Enter>(ORIGINAL.load(Ordering::Acquire))(state) }
}

/// Installs the pause menu Exit Game hook when enabled and the image is build 1.0.2.1.
///
/// # Safety
/// `base` is the mapped, relocated title image and no title thread runs yet.
pub unsafe fn install(blake3_hex: &str, base: usize) {
    if !wanted() {
        return;
    }
    if !blake3_hex.eq_ignore_ascii_case(BUILD_1021) {
        tracing::warn!("pause menu: Exit Game is for game build 1.0.2.1 only; left to the title");
        return;
    }
    let slot = (base + SLOT) as *mut usize;
    // SAFETY: caller guarantees mapped build 1.0.2.1 image.
    let (held, prologue) = unsafe {
        (
            slot.read_unaligned(),
            std::slice::from_raw_parts((base + ENTER) as *const u8, ENTER_PROLOGUE.len()),
        )
    };
    if held != base + ENTER || prologue != ENTER_PROLOGUE {
        tracing::warn!(
            held = format_args!("{:#x}", held.wrapping_sub(base) + PREFERRED),
            "pause menu: the script event state differs; Exit Game is left to the title"
        );
        return;
    }
    use windows_sys::Win32::System::Memory::{PAGE_READWRITE, VirtualProtect};
    let mut old = 0u32;
    // SAFETY: one pointer-sized slot of the image's read-only data.
    if unsafe { VirtualProtect(slot.cast(), 8, PAGE_READWRITE, &mut old) } == 0 {
        tracing::warn!(
            "pause menu: the script event state's slot could not be made writable; Exit Game is left to the title"
        );
        return;
    }
    ORIGINAL.store(held, Ordering::Release);
    // SAFETY: slot is writable and no title thread runs yet.
    unsafe {
        slot.write_unaligned(entered as Enter as usize);
        VirtualProtect(slot.cast(), 8, old, &mut old);
    }
    ON.store(true, Ordering::Release);
    tracing::info!(
        slot = format_args!("{:#x}", PREFERRED + SLOT),
        "pause menu: Exit Game ends the title (exit_game)"
    );
}

/// Makes the Exit item bind to `SavingAvailable` when `out`, an inflated
/// DirectStorage read, holds its binding exactly as the interface file does.
pub fn patch_inflated(out: &mut [u8]) {
    if !ON.load(Ordering::Relaxed) {
        return;
    }
    if bind_exit(out) {
        tracing::info!(
            "pause menu: the Game page shows its Exit item (ExitGameVisible bound to SavingAvailable)"
        );
    }
}

fn bind_exit(out: &mut [u8]) -> bool {
    if out.len() < EXIT_BINDING.len() || out.len() > LOOKED_AT {
        return false;
    }
    let Some(at) = out.windows(EXIT_BINDING.len()).position(|w| w == EXIT_BINDING) else {
        return false;
    };
    out[at + NAME_AT..][..BOUND_TO.len()].copy_from_slice(BOUND_TO);
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_exit_binding_is_rewritten_in_place_and_nothing_else() {
        let mut read = b"head".to_vec();
        read.extend_from_slice(EXIT_BINDING);
        read.extend_from_slice(b"tail");
        let before = read.clone();
        assert!(bind_exit(&mut read));
        assert_eq!(read.len(), before.len());
        let name = 4 + NAME_AT;
        assert_eq!(&read[name..name + 15], BOUND_TO);
        assert_eq!(read[..name], before[..name]);
        assert_eq!(read[name + 15..], before[name + 15..]);
        assert!(!bind_exit(&mut read));
        assert!(!bind_exit(&mut b"nothing to see".to_vec()));
    }

    #[test]
    fn the_name_it_becomes_is_as_long() {
        assert_eq!(BOUND_TO.len(), "ExitGameVisible".len());
        assert_eq!(&EXIT_BINDING[NAME_AT..NAME_AT + 15], b"ExitGameVisible");
    }
}
