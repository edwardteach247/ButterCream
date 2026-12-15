//! The pause menu's "Exit Game" (build 1.0.2.1; larpcity/larp #613 by
//! muhammed-aksoy / `DropItLikeItsHot`, GPL-3.0-or-later). Off by default:
//! `exit_game = on` in settings or `LARP_EXIT_GAME=1`.
//!
//! Registers on the shared [`crate::scriptevents`] dispatcher so it coexists
//! cleanly with the native pause-menu `<Settings> PC` entry (`settings::pause`).

use std::sync::atomic::{AtomicBool, Ordering};

const BUILD_1021: &str = "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93";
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

fn takes_event(hash: u32) -> bool {
    if ON.load(Ordering::Acquire) && hash == EXIT_GAME {
        tracing::info!(
            "pause menu: Exit Game chosen; ending the title as its window's close button does"
        );
        crate::modules::lifecycle::end_title("Exit Game in the pause menu", Box::new(|| {}));
        return true;
    }
    false
}

/// Installs the pause menu Exit Game receiver on `crate::scriptevents` when
/// enabled and the image is build 1.0.2.1.
///
/// # Safety
/// `image` is the mapped, relocated title image and no title thread runs yet.
pub unsafe fn install(blake3_hex: &str, image: &larp_loader::LoadedImage) {
    if !wanted() {
        return;
    }
    if !blake3_hex.eq_ignore_ascii_case(BUILD_1021) {
        tracing::warn!("pause menu: Exit Game is for game build 1.0.2.1 only; left to the title");
        return;
    }
    // SAFETY: caller guarantees mapped build 1.0.2.1 image before title threads start.
    if let Err(why) = unsafe { crate::scriptevents::install(image) } {
        tracing::warn!(why, "pause menu: script event dispatcher refused; Exit Game is left to the title");
        return;
    }
    ON.store(true, Ordering::Release);
    crate::scriptevents::register(takes_event);
    tracing::info!("pause menu: Exit Game ends the title (exit_game)");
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
    let needle = EXIT_BINDING;
    if out.len() < needle.len() || out.len() > LOOKED_AT {
        return false;
    }
    // Wave B.4 (Wall V2-17): fast anchor-byte scan on the rare `0xfd` lead byte
    // + 4-byte prefix check instead of O(N*M) `windows(needle.len())` equality.
    let first = needle[0];
    let second = needle[1];
    let last_idx = needle.len() - 1;
    let last = needle[last_idx];
    let limit = out.len() - needle.len();
    let mut i = 0usize;
    let mut found = None;
    while i <= limit {
        // SAFETY: `i <= limit`, so `i + needle.len() <= out.len()`.
        if out[i] == first && out[i + 1] == second && out[i + last_idx] == last {
            if &out[i..i + needle.len()] == needle {
                found = Some(i);
                break;
            }
        }
        i += 1;
    }
    let Some(at) = found else {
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
