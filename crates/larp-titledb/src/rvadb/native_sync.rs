//! Retail `1.0.2.1` `larp-native` sync (`S-18`: `109-jf-pc-native-controls`
//! `v1.6.0-rc.1`, `GPL-3.0-or-later`) RVAs and verified instruction bytes.
//!
//! Kept strictly under `crates/larp-titledb/` so `crates/larp-native/` stays at
//! `architecture_lint` `0/0/0` with zero raw hex VAs or `base + 0x...` literals.
//!
//! All addresses and instruction bytes below are verified against retail
//! `game_scarlett_master.exe` `1.0.2.1`
//! (BLAKE3 `b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93`):
//! - [`item_use_player`]: `109-jf c182156` (direct retail lock/player RVAs,
//!   immune to ViceHook/Kerosene detours on `PLAYER_PED_ID`)
//! - [`nitrous_siren`]: `109-jf d295364` (5-byte `.pdata`-safe `call_site`
//!   replacements inside the horn handler so the nitrous key never sounds a siren)
//! - [`lean_siren`]: `109-jf 023f540` (5-byte `.pdata`-safe `call_site`
//!   replacement inside the horn handler so the forward lean key never sounds a siren)

/// `109-jf c182156`: direct retail `1.0.2.1` helpers called inside `PLAYER_PED_ID`
/// (`0x0450_4480`) so `larp-native::item_use` never jumps through a third-party
/// script-hook detour installed on `PLAYER_PED_ID`'s `call take` site.
pub mod item_use_player {
    /// `PLAYER_PED_ID` script native handler entry RVA.
    pub const PLAYER_PED_ID_RVA: usize = 0x0450_4480;
    /// Script natives mutex global RVA referenced by `lea rdi, [rip + 0x065D_0049]`
    /// at `PLAYER_PED_ID + 0x10` (past any 14-byte entry detour).
    pub const NATIVES_LOCK_RVA: usize = 0x0AAD_44E0;

    /// `AcquireNativesLock(lock: usize)` retail entry RVA and prologue bytes.
    pub const TAKE_LOCK_RVA: usize = 0x0000_4B40;
    pub const TAKE_LOCK_ENTRY: [u8; 12] = [
        0x41, 0x57, 0x41, 0x56, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xEC, 0x28,
    ];

    /// `GetPlayerPedHandle(out: *mut [u64; 2])` retail entry RVA and prologue bytes.
    pub const PLAYER_HANDLE_RVA: usize = 0x0517_2940;
    pub const PLAYER_HANDLE_ENTRY: [u8; 12] = [
        0xC5, 0xF8, 0x57, 0xC0, 0x48, 0x89, 0xCA, 0xC5, 0xF8, 0x11, 0x01, 0x48,
    ];

    /// `ReleaseNativesLock(lock: usize)` retail entry RVA and prologue bytes.
    pub const GIVE_LOCK_RVA: usize = 0x04D9_DAB0;
    pub const GIVE_LOCK_ENTRY: [u8; 12] = [
        0x48, 0x8B, 0x01, 0xFF, 0x49, 0x10, 0x75, 0x2A, 0x49, 0xB8, 0x00, 0x00,
    ];
}

/// `109-jf d295364`: horn-handler siren tap/hold call sites (companion to
/// `rvadb::w24::nitrous_horn`). Patching only the two 5-byte `call rel32` sites
/// keeps `.pdata` intact and prevents the nitrous key from activating police sirens.
pub mod nitrous_siren {
    /// Inside player horn handler: `call TRACK_PRESS_RVA` (`0x053C_4270`).
    pub const HANDLER_TRACKS_PRESS_RVA: usize = 0x0382_22CB;
    pub const HANDLER_TRACKS_PRESS_ORIG: [u8; 5] = [0xE8, 0xA0, 0x1F, 0xBA, 0x01];

    /// `TrackSirenPress(state: *mut u8, down: u32, dt: f32)` retail entry RVA.
    pub const TRACK_PRESS_RVA: usize = 0x053C_4270;
    pub const TRACK_PRESS_ENTRY: [u8; 8] = [0x8A, 0x41, 0x0C, 0xC5, 0xFA, 0x10, 0x41, 0x08];

    /// Byte offset inside `TrackSirenPress` state holding tap/hold bits (`0b11`).
    pub const PRESS_BITS_OFF: usize = 0x0C;
    pub const TAPPED_OR_HELD_MASK: u8 = 0b11;

    /// Inside player horn handler: `call ACTION_HELD_RVA` (`0x052D_2970`).
    pub const HANDLER_ASKS_HELD_RVA: usize = 0x0382_2586;
    pub const HANDLER_ASKS_HELD_ORIG: [u8; 5] = [0xE8, 0xE5, 0x03, 0xAB, 0x01];

    /// `ActionHeld(action: *const u8, zero: u32, past: f32, flags: u32) -> u32`.
    pub const ACTION_HELD_RVA: usize = 0x052D_2970;
    pub const ACTION_HELD_ENTRY: [u8; 8] = [0x48, 0x83, 0xEC, 0x38, 0xC5, 0xF8, 0x29, 0x74];
}

/// `109-jf 023f540`: horn-handler forward-lean query call site so holding the
/// lean-forward key (`Shift`) does not manually wail a police car's siren.
pub mod lean_siren {
    /// Inside player horn handler: `call ACTION_VALUE_RVA` (`0x0501_BC80`).
    pub const HANDLER_READS_LEAN_RVA: usize = 0x0382_23A5;
    pub const HANDLER_READS_LEAN_ORIG: [u8; 5] = [0xE8, 0xD6, 0x98, 0x7F, 0x01];

    /// `ActionValue(action: *const u8, flags: u32) -> f32` retail entry RVA.
    pub const ACTION_VALUE_RVA: usize = 0x0501_BC80;
    pub const ACTION_VALUE_ENTRY: [u8; 8] = [0x48, 0x83, 0xEC, 0x28, 0x41, 0x89, 0xD0, 0x31];
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rvadb::{retail_va, w24::nitrous_horn};

    fn decode_call_target(site_rva: usize, orig: [u8; 5]) -> usize {
        assert_eq!(orig[0], 0xE8, "expected 5-byte call rel32 opcode");
        let disp = i32::from_le_bytes([orig[1], orig[2], orig[3], orig[4]]) as isize;
        site_rva.wrapping_add(5).wrapping_add_signed(disp)
    }

    #[test]
    fn native_sync_call_sites_resolve_to_verified_retail_targets() {
        assert_eq!(
            decode_call_target(
                nitrous_siren::HANDLER_TRACKS_PRESS_RVA,
                nitrous_siren::HANDLER_TRACKS_PRESS_ORIG,
            ),
            nitrous_siren::TRACK_PRESS_RVA,
        );
        assert_eq!(
            decode_call_target(
                nitrous_siren::HANDLER_ASKS_HELD_RVA,
                nitrous_siren::HANDLER_ASKS_HELD_ORIG,
            ),
            nitrous_siren::ACTION_HELD_RVA,
        );
        assert_eq!(
            decode_call_target(
                lean_siren::HANDLER_READS_LEAN_RVA,
                lean_siren::HANDLER_READS_LEAN_ORIG,
            ),
            lean_siren::ACTION_VALUE_RVA,
        );
    }

    #[test]
    fn horn_handler_call_sites_are_disjoint_and_preferred_vas_match() {
        let mut sites = [
            nitrous_siren::HANDLER_TRACKS_PRESS_RVA,
            lean_siren::HANDLER_READS_LEAN_RVA,
            nitrous_horn::HORN_HANDLER_ASKS_RVA,
            nitrous_siren::HANDLER_ASKS_HELD_RVA,
        ];
        sites.sort_unstable();
        for pair in sites.windows(2) {
            assert!(
                pair[1] - pair[0] >= 5,
                "horn handler call sites {:#x} and {:#x} must not overlap",
                pair[0],
                pair[1]
            );
        }
        assert_eq!(retail_va(item_use_player::PLAYER_PED_ID_RVA), 0x1_4450_4480);
        assert_eq!(retail_va(item_use_player::NATIVES_LOCK_RVA), 0x1_4AAD_44E0);
        assert_eq!(retail_va(item_use_player::TAKE_LOCK_RVA), 0x1_4000_4B40);
        assert_eq!(retail_va(item_use_player::PLAYER_HANDLE_RVA), 0x1_4517_2940);
        assert_eq!(retail_va(item_use_player::GIVE_LOCK_RVA), 0x1_44D9_DAB0);
    }
}
