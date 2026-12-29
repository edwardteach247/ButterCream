//! Retail `1.0.2.1` Wave 26 (`W26-E`) RVAs, verified instruction bytes, and
//! structure offsets for:
//! - [`audio_slots`] (`S-03`, `119-tempo 041ab6e`, `GPL-3.0-or-later`; finding
//!   from `larp-more-better 8f4174a`)
//! - [`subrender_room`] (`S-05`, `02-larpcity 3a4f5ef43` #1636,
//!   `GPL-3.0-or-later`; fault found by `Edynu`, idea shown by `OreoFR`)
//!
//! Kept strictly under `crates/larp-titledb/` so `apps/larp/` stays at
//! `architecture_lint` `0/0/0`.

/// BLAKE3 hex digest of retail `game_scarlett_master.exe` `1.0.2.1`.
pub const RETAIL_1_0_2_1_BLAKE3: &str =
    "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93";

/// `S-03` (`119-tempo 041ab6e`): retail `1.0.2.1` audio mixer 2-slot command
/// handoff (`~107 FPS` semaphore ceiling).
pub mod audio_slots {
    /// Frame wait for the next audio command slot: `(client: i32) -> u64`.
    /// Prologue: `sub rsp, 28h; cmp qword ptr [rip + 0x0A57_BFCC], 0`.
    pub const WAIT_RVA: usize = 0x003A_80B0;
    pub const WAIT_ENTRY: &[u8] = &[
        0x48, 0x83, 0xEC, 0x28, 0x48, 0x83, 0x3D, 0xCC, 0xBF, 0x57, 0x0A, 0x00,
    ];
    /// Byte offset within `WAIT_ENTRY` of the `rip`-relative `disp32` operand.
    pub const WAIT_RIP_RELATIVE: &[usize] = &[7];
    /// Address referenced by `WAIT_ENTRY`'s `cmp qword ptr [rip+disp32], 0`.
    pub const MIXER_WAIT_CMP_TARGET_RVA: usize = 0x0A92_4088;

    /// Mixer taking of every client's full slots, once a mix: `(mixer: usize) -> u64`.
    /// Prologue: `push r15; push r14; push rsi; push rdi; push rbx`.
    pub const TAKE_RVA: usize = 0x043A_6B40;
    pub const TAKE_ENTRY: &[u8] = &[0x41, 0x57, 0x41, 0x56, 0x56, 0x57, 0x53];
    pub const TAKE_RIP_RELATIVE: &[usize] = &[];

    /// Global pointer to the audio client table (`*mut *mut Client`).
    pub const CLIENTS_RVA: usize = 0x09AE_9950;
    /// Client count adjacent to `CLIENTS_RVA`.
    pub const CLIENT_COUNT_RVA: usize = 0x09AE_9958;

    /// Command walk step: `(walk: *mut Walk) -> usize`.
    pub const NEXT_COMMAND_RVA: usize = 0x055C_BE40;
    /// Command executor: `(mixer: usize, command: usize)`.
    pub const RUN_COMMAND_RVA: usize = 0x04EE_D290;
    /// Semaphore release: `(semaphore: usize, count: u32) -> u64`.
    pub const RELEASE_RVA: usize = 0x04DA_A220;

    /// Structure offsets on retail `1.0.2.1`.
    pub const MIXES_ENDED_OFF: usize = 0x1548;
    pub const CLIENT_FILLING_OFF: usize = 0xC8;
    pub const CLIENT_TAKEN_OFF: usize = 0xD0;
}

/// `S-05` (`02-larpcity 3a4f5ef43` #1636): retail `1.0.2.1` 128-slot subrender
/// recording-job ring count reads (`+0x43c_3b46` null sentinel push and
/// `+0x43c_3c7c` task push).
pub mod subrender_room {
    /// Ring entry count (`u32`), guarded by the queue lock below.
    pub const COUNT_RVA: usize = 0x09C3_BE50;
    /// Subrender queue lock `(lock: usize) -> usize`.
    pub const LOCK_RVA: usize = 0x04E9_B640;
    /// Subrender queue unlock `(lock: usize) -> usize`.
    pub const UNLOCK_RVA: usize = 0x04E9_B630;
    /// Number of places in the retail ring.
    pub const RING_PLACES: u32 = 128;

    /// Bytes immediately before each `mov eax, [COUNT]` read: `mov rcx, rbx; call rel32`.
    pub const LOCKED_PREFIX: [u8; 4] = [0x48, 0x89, 0xD9, 0xE8];
    pub const LOCKED_LEN: usize = 8;
    /// Bytes immediately after each `mov eax, [COUNT]` read: `cmp eax, 80h; je rel32`.
    pub const FULL_TEST: [u8; 7] = [0x3D, 0x80, 0x00, 0x00, 0x00, 0x0F, 0x84];

    /// A retail `mov eax, [COUNT]` push site.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct PushSite {
        /// RVA of the 6-byte `mov eax, [rip + disp32]` instruction.
        pub read_rva: usize,
        /// Exact 6-byte instruction encoding at `read_rva`.
        pub code: [u8; 6],
        /// RVA of the preceding 5-byte `call LOCK_RVA` instruction.
        pub lock_call_rva: usize,
    }

    pub const PUSHES: [PushSite; 2] = [
        // Null sentinel push for a recording thread.
        PushSite {
            read_rva: 0x043C_3B46,
            code: [0x8B, 0x05, 0x04, 0x83, 0x87, 0x05],
            lock_call_rva: 0x043C_3B41,
        },
        // Recording phase job push.
        PushSite {
            read_rva: 0x043C_3C7C,
            code: [0x8B, 0x05, 0xCE, 0x81, 0x87, 0x05],
            lock_call_rva: 0x043C_3C77,
        },
    ];
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rvadb::{apps, retail_va};

    fn decode_rip_target(insn_rva: usize, insn_len: usize, disp_bytes: [u8; 4]) -> usize {
        let disp = i32::from_le_bytes(disp_bytes) as isize;
        insn_rva.wrapping_add(insn_len).wrapping_add_signed(disp)
    }

    #[test]
    fn audio_slots_rip_targets_and_offsets_match_retail() {
        let disp_off = audio_slots::WAIT_RIP_RELATIVE[0];
        let disp: [u8; 4] = audio_slots::WAIT_ENTRY[disp_off..disp_off + 4]
            .try_into()
            .unwrap();
        assert_eq!(
            decode_rip_target(audio_slots::WAIT_RVA, audio_slots::WAIT_ENTRY.len(), disp),
            audio_slots::MIXER_WAIT_CMP_TARGET_RVA
        );
        assert_eq!(audio_slots::CLIENT_COUNT_RVA, audio_slots::CLIENTS_RVA + 8);
        assert_eq!(retail_va(audio_slots::TAKE_RVA), 0x1_443A_6B40);
        assert_eq!(retail_va(audio_slots::WAIT_RVA), 0x1_403A_80B0);
    }

    #[test]
    fn subrender_room_push_sites_read_count_and_match_apps_table() {
        assert_eq!(subrender_room::LOCK_RVA, apps::SUBRENDER_LOCK_QUEUE_RVA);
        assert_eq!(subrender_room::UNLOCK_RVA, apps::SUBRENDER_UNLOCK_QUEUE_RVA);
        assert_eq!(
            u32::from_le_bytes(subrender_room::FULL_TEST[1..5].try_into().unwrap()),
            subrender_room::RING_PLACES
        );
        for push in subrender_room::PUSHES {
            assert_eq!(&push.code[..2], &[0x8B, 0x05]);
            let disp: [u8; 4] = push.code[2..6].try_into().unwrap();
            assert_eq!(
                decode_rip_target(push.read_rva, push.code.len(), disp),
                subrender_room::COUNT_RVA
            );
            assert_eq!(
                push.read_rva - subrender_room::LOCKED_LEN + 3,
                push.lock_call_rva
            );
        }
        assert_ne!(
            subrender_room::PUSHES[0].read_rva,
            subrender_room::PUSHES[1].read_rva
        );
    }
}
