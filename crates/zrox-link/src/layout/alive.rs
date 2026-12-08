//! A marker in a linked mod that says whether it runs, for the injector: it looks for it in the game's
//! memory to refuse a second injection while the first copy still runs.

use core::sync::atomic::{AtomicU32, Ordering};

/// In memory before the state: 12 bytes that are not in the code or data otherwise.
pub const MAGIC: [u8; 12] = *b"\x7fZROXALIVE\x01\xfe";

/// Linked, not called by the game yet.
pub const LOADED: u32 = 0;
pub const RUNNING: u32 = 1;
/// Unloaded, or switched off in its settings.
pub const OFF: u32 = 2;
/// Written by the injector (`--replace`): the running copy is asked to unload itself (as the menu's
/// "Unload Z-ROX" does) on its next hook call; it then says [`OFF`].
pub const UNLOAD_ASKED: u32 = 3;

#[repr(C)]
pub struct Marker {
    magic: [u8; 12],
    state: AtomicU32,
}

impl Marker {
    #[allow(clippy::new_without_default)]
    pub const fn new() -> Self {
        Self { magic: MAGIC, state: AtomicU32::new(LOADED) }
    }
    pub fn set(&self, state: u32) {
        self.state.store(state, Ordering::Release);
    }
    pub fn get(&self) -> u32 {
        self.state.load(Ordering::Acquire)
    }
}

/// Where the state sits in a copy of a linked section's memory (offset from its start).
pub fn state_offset_in(section: &[u8]) -> Option<usize> {
    let at = section.windows(MAGIC.len()).position(|w| w == MAGIC)?;
    (section.len() >= at + MAGIC.len() + 4).then_some(at + MAGIC.len())
}

/// The state in a copy of a linked section's memory. `None`: no marker (an older Z-ROX).
pub fn state_in(section: &[u8]) -> Option<u32> {
    let at = section.windows(MAGIC.len()).position(|w| w == MAGIC)?;
    let s = section.get(at + MAGIC.len()..at + MAGIC.len() + 4)?;
    Some(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_the_state() {
        let mut m = [7u8; 64];
        assert_eq!(state_in(&m), None);
        m[20..32].copy_from_slice(&MAGIC);
        m[32..36].copy_from_slice(&OFF.to_le_bytes());
        assert_eq!(state_in(&m), Some(OFF));
        assert_eq!(state_in(&m[..34]), None);
        assert_eq!(state_offset_in(&m), Some(32));
        assert_eq!(state_offset_in(&m[..34]), None);
        let k = Marker::new();
        assert_eq!(k.get(), LOADED);
        k.set(UNLOAD_ASKED);
        assert_eq!(k.get(), UNLOAD_ASKED);
        assert_eq!(core::mem::size_of::<Marker>(), 16);
    }
}
