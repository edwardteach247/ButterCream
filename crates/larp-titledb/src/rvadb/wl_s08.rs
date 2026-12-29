//! Retail `1.0.2.1` (`game_scarlett_master.exe`, BLAKE3
//! `b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93`) RVAs,
//! `.pdata` `RuntimeFunction` spans, and BOLT-safe prologue masks for the 7
//! owner-approved `WL-S08` (`NS3-4.1 #4`, clean-room) surgical guest
//! recompilations in `crates/larp-recomp/src/wl_s08.rs`.
//!
//! Kept strictly under `crates/larp-titledb/` so `crates/larp-recomp/` stays at
//! `architecture_lint` `0/0/0`. Every RVA, `.pdata` range, prologue byte,
//! helper callee, and global offset below was verified directly against the
//! retail `1.0.2.1` PE32+ image.

use crate::{PrologueByte, mask_byte_len};

/// BOLT-safe `.pdata` and prologue verification metadata for one `WL-S08`
/// retail `1.0.2.1` recompilation target.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WlS08TargetSpec {
    pub name: &'static str,
    pub rva: usize,
    pub pdata_begin: u32,
    pub pdata_end: u32,
    pub pdata_unwind: u32,
    pub prologue_mask: &'static [PrologueByte],
}

impl WlS08TargetSpec {
    /// Number of entry instruction bytes validated by `prologue_mask`.
    #[inline]
    pub fn prologue_byte_len(&self) -> usize {
        mask_byte_len(self.prologue_mask)
    }

    /// Retail `.pdata` function body byte length (`pdata_end - pdata_begin`).
    #[inline]
    pub const fn body_len(&self) -> u32 {
        self.pdata_end - self.pdata_begin
    }
}

// ---------------------------------------------------------------------------
// 1. `AUDIO_Biquad4WideAvx2` (`+0x04DC_D7D0`, `.pdata [0x04DCD7D0..0x04DCDFBF]`)
// ---------------------------------------------------------------------------

pub mod audio_biquad_4wide {
    use super::WlS08TargetSpec;
    use crate::PrologueByte;

    pub const RVA: usize = 0x04DC_D7D0;
    pub const PDATA_BEGIN: u32 = 0x04DC_D7D0;
    pub const PDATA_END: u32 = 0x04DC_DFBF;
    pub const PDATA_UNWIND: u32 = 0x067D_F7A0;

    /// Fixed retail audio mix frame length (`0x400` bytes = 256 `f32` samples).
    pub const BLOCK_SAMPLES: usize = 256;

    /// First 24 bytes (zero RIP-relative displacements; BOLT-safe).
    /// `push rbp; push rsi; push rdi; push rbx; sub rsp, 0x5b8; lea rbp, [rsp+0x80]; vmovaps [rbp+0x520], xmm12`
    pub const PROLOGUE_MASK: &[PrologueByte] = crate::exact_bytes![
        0x55, 0x56, 0x57, 0x53, 0x48, 0x81, 0xEC, 0xB8, 0x05, 0x00, 0x00, 0x48, 0x8D, 0xAC, 0x24,
        0x80, 0x00, 0x00, 0x00, 0xC5, 0x78, 0x29, 0xA5, 0x20,
    ];

    pub const SPEC: WlS08TargetSpec = WlS08TargetSpec {
        name: "AUDIO_Biquad4WideAvx2",
        rva: RVA,
        pdata_begin: PDATA_BEGIN,
        pdata_end: PDATA_END,
        pdata_unwind: PDATA_UNWIND,
        prologue_mask: PROLOGUE_MASK,
    };
}

// ---------------------------------------------------------------------------
// 2. `AUDIO_BiquadCascade2Tdf2` (`+0x04DC_CDD0`, `.pdata [0x04DCCDD0..0x04DCCEC4]`)
// ---------------------------------------------------------------------------

pub mod audio_biquad_cascade2 {
    use super::WlS08TargetSpec;
    use crate::PrologueByte;

    pub const RVA: usize = 0x04DC_CDD0;
    pub const PDATA_BEGIN: u32 = 0x04DC_CDD0;
    pub const PDATA_END: u32 = 0x04DC_CEC4;
    pub const PDATA_UNWIND: u32 = 0x067A_8244;

    /// Fixed retail audio mix frame length (`0x100` = 256 `f32` samples).
    pub const BLOCK_SAMPLES: usize = 256;

    /// First 24 bytes (zero RIP-relative displacements; BOLT-safe).
    /// `sub rsp, 0x68; vmovaps [rsp+0x50], xmm11; vmovaps [rsp+0x40], xmm10; vmovaps [rsp+0x30], xmm9; ...`
    pub const PROLOGUE_MASK: &[PrologueByte] = crate::exact_bytes![
        0x48, 0x83, 0xEC, 0x68, 0xC5, 0x78, 0x29, 0x5C, 0x24, 0x50, 0xC5, 0x78, 0x29, 0x54, 0x24,
        0x40, 0xC5, 0x78, 0x29, 0x4C, 0x24, 0x30, 0xC5, 0x78,
    ];

    pub const SPEC: WlS08TargetSpec = WlS08TargetSpec {
        name: "AUDIO_BiquadCascade2Tdf2",
        rva: RVA,
        pdata_begin: PDATA_BEGIN,
        pdata_end: PDATA_END,
        pdata_unwind: PDATA_UNWIND,
        prologue_mask: PROLOGUE_MASK,
    };
}

// ---------------------------------------------------------------------------
// 3. `AUDIO_DspCascadeHelper` (`+0x04DC_C8F0`, `.pdata [0x04DCC8F0..0x04DCCAD1]`)
// ---------------------------------------------------------------------------

pub mod audio_dsp_cascade {
    use super::WlS08TargetSpec;
    use crate::PrologueByte;

    pub const RVA: usize = 0x04DC_C8F0;
    pub const PDATA_BEGIN: u32 = 0x04DC_C8F0;
    pub const PDATA_END: u32 = 0x04DC_CAD1;
    pub const PDATA_UNWIND: u32 = 0x0679_D600;

    /// First 24 bytes (zero RIP-relative displacements; BOLT-safe).
    /// `push r15..rbx; sub rsp, 0xc8; mov eax, [rcx+0x234]`
    pub const PROLOGUE_MASK: &[PrologueByte] = crate::exact_bytes![
        0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53, 0x48, 0x81, 0xEC,
        0xC8, 0x00, 0x00, 0x00, 0x8B, 0x81, 0x34, 0x02, 0x00,
    ];

    /// Global send-descriptor pool base (`0x09AB_81C0 + 0x1_0000`, stride `0x20`, max idx `0xFFF`).
    pub const SEND_POOL_ENTRIES_RVA: usize = 0x09AC_81C0;
    pub const SEND_POOL_MAX_IDX: u32 = 0x0FFF;
    pub const SEND_POOL_STRIDE: usize = 0x20;

    /// Global submix manager pointer (`[mgr + 0x14]` = count, `[mgr + 0x18]` = base, stride `0x820`).
    pub const SUBMIX_MGR_PTR_RVA: usize = 0x0A92_4088;
    pub const SUBMIX_MGR_COUNT_OFF: usize = 0x14;
    pub const SUBMIX_MGR_BASE_OFF: usize = 0x18;
    pub const SUBMIX_STRIDE: usize = 0x820;

    /// Shared silent audio buffer used when mute override triggers.
    pub const SILENT_BUF_RVA: usize = 0x09AE_AD80;

    /// Callee: `bool is_submix_muted(submix_id: i32)`.
    pub const IS_MUTED_SUBMIX_RVA: usize = 0x04DC_CB50;
    /// Callee: `void process_send(this, channels, src_buf, submix, cur_gains, prev_gains)`.
    pub const PROCESS_SEND_RVA: usize = 0x04DC_CC10;

    /// Verified retail struct field offsets.
    pub const VOICE_SEND_COUNT_OFF: usize = 0x234;
    pub const VOICE_SEND_ARRAY_OFF: usize = 0x240;
    pub const SEND_ENTRY_STRIDE: usize = 0x90;
    pub const SEND_ENTRY_PREV_GAINS_OFF: usize = 0x40;
    pub const SEND_ENTRY_IDX_OFF: usize = 0x80;
    pub const SEND_OBJ_FLAGS_OFF: usize = 0x18;
    pub const SEND_OBJ_CHANNELS_OFF: usize = 0x1B;
    pub const SUBMIX_ID_OFF: usize = 0x7D4;
    pub const SUBMIX_ACTIVE_SENDS_OFF: usize = 0x7DC;
    pub const SUBMIX_STATE_OFF: usize = 0x7E4;
    pub const PHASE_INVERT_BIT: u32 = 0x4000_0000;

    pub const SPEC: WlS08TargetSpec = WlS08TargetSpec {
        name: "AUDIO_DspCascadeHelper",
        rva: RVA,
        pdata_begin: PDATA_BEGIN,
        pdata_end: PDATA_END,
        pdata_unwind: PDATA_UNWIND,
        prologue_mask: PROLOGUE_MASK,
    };
}

// ---------------------------------------------------------------------------
// 4. `AUDIO_PcmF32ToI16Submit` (`+0x04E6_4B10`, `.pdata [0x04E64B10..0x04E64EAE]`)
// ---------------------------------------------------------------------------

pub mod audio_pcm_f32_to_i16 {
    use super::WlS08TargetSpec;
    use crate::PrologueByte::{self, Exact, Wildcard};

    pub const RVA: usize = 0x04E6_4B10;
    pub const PDATA_BEGIN: u32 = 0x04E6_4B10;
    pub const PDATA_END: u32 = 0x04E6_4EAE;
    pub const PDATA_UNWIND: u32 = 0x067D_21D0;

    /// First 22 bytes with wildcards on the 4-byte RIP-relative displacement of
    /// `lea rdx, [rip + disp32]` (`+15..+22`) so verification succeeds both
    /// pre-BOLT and on BOLT-relocated `.texthot` code.
    pub const PROLOGUE_MASK: &[PrologueByte] = &[
        Exact(0x55),
        Exact(0x56),
        Exact(0x57),
        Exact(0x48),
        Exact(0x89),
        Exact(0xE5),
        Exact(0x48),
        Exact(0x89),
        Exact(0xCE),
        Exact(0x8B),
        Exact(0x89),
        Exact(0x58),
        Exact(0x5B),
        Exact(0x00),
        Exact(0x00),
        Exact(0x48),
        Exact(0x8D),
        Exact(0x15),
        Wildcard,
        Wildcard,
        Wildcard,
        Wildcard,
    ];

    /// Expected retail `1.0.2.1` un-relocated disp32 at `+18..+22` targeting `SLOT_TABLE_BASE_RVA`.
    pub const STOCK_LEA_DISP32: [u8; 4] = [0x3A, 0x3E, 0xC8, 0x04];

    /// Global audio capture/stream slot table base (`buf_idx` at `slot*12 + 0x338`, `byte_len` at `+0x334`).
    pub const SLOT_TABLE_BASE_RVA: usize = 0x09AE_8960;
    /// Global pointer to float PCM pool (`src = pool + buf_idx * 0x1E00 + 0x14000`).
    pub const PCM_POOL_PTR_RVA: usize = 0x09AE_98A8;

    /// Callee: `u32 push_pcm_ring(ring: *mut u8, src: *const i16, byte_len: u32, off: u32, flag: u8)`.
    pub const PUSH_PCM_RING_RVA: usize = 0x04E6_4F00;
    /// Callee: `void set_slot_state(slot: i32, state: u32)`.
    pub const SET_SLOT_STATE_RVA: usize = 0x04EA_A940;
    /// Callee: `void release_slot_buf(slot: i32)`.
    pub const RELEASE_SLOT_BUF_RVA: usize = 0x04E6_4EB0;

    /// Verified retail struct field offsets & constants.
    pub const STREAM_RING_OFF: usize = 0x100;
    pub const STREAM_SLOT_OFF: usize = 0x5B58;
    pub const SLOT_ENTRY_STRIDE: isize = 12;
    pub const SLOT_BYTE_LEN_OFF: isize = 0x334;
    pub const SLOT_BUF_IDX_OFF: isize = 0x338;
    pub const POOL_BUF_STRIDE: usize = 0x1E00;
    pub const POOL_BUF_BASE_OFF: usize = 0x14000;
    pub const PCM_SCALE_F32: f32 = 32767.0;

    pub const SPEC: WlS08TargetSpec = WlS08TargetSpec {
        name: "AUDIO_PcmF32ToI16Submit",
        rva: RVA,
        pdata_begin: PDATA_BEGIN,
        pdata_end: PDATA_END,
        pdata_unwind: PDATA_UNWIND,
        prologue_mask: PROLOGUE_MASK,
    };
}

// ---------------------------------------------------------------------------
// 5. `SYSDEP_BitPlaneDispatch` (`+0x04E5_3EF0`, `.pdata [0x04E53EF0..0x04E546C7]`)
// ---------------------------------------------------------------------------

pub mod sysdep_bitplane_dispatch {
    use super::WlS08TargetSpec;
    use crate::PrologueByte;

    pub const RVA: usize = 0x04E5_3EF0;
    pub const PDATA_BEGIN: u32 = 0x04E5_3EF0;
    pub const PDATA_END: u32 = 0x04E5_46C7;
    pub const PDATA_UNWIND: u32 = 0x067A_3FFC;

    /// First 24 bytes (zero RIP-relative displacements; BOLT-safe).
    /// `push r15..rbx; sub rsp, 0xac8; test r8, r8; je +7`
    pub const PROLOGUE_MASK: &[PrologueByte] = crate::exact_bytes![
        0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53, 0x48, 0x81, 0xEC,
        0xC8, 0x0A, 0x00, 0x00, 0x4D, 0x85, 0xC0, 0x74, 0x07,
    ];

    /// Cold callees invoked only when dispatched job carries flag `0xF8 == 1` or `(flags & 6) == 2`.
    pub const ON_JOB_FLAG_F8_RVA: usize = 0x0003_F890;
    pub const EXPAND_INIT_RVA: usize = 0x04E5_3760;
    pub const EXPAND_RUN_RVA: usize = 0x0005_60B0;
    pub const EXPAND_FINI_RVA: usize = 0x04E5_47D0;

    /// Verified retail 7-plane job-dependency graph offsets (shared layout with `+0x04E5_3AD0`).
    pub const PLANES_OFF: usize = 0x310;
    pub const PLANE_BYTES: usize = 0x220;
    pub const PLANE_WORDS: usize = PLANE_BYTES / 8; // 68 u64s = 4,352 jobs
    pub const COUNT_PLANES: usize = 7;
    pub const WAITING_PLANE_OFF: usize = 0x11F0;
    pub const COMBINED_PLANE_OFF: usize = 0x1410;
    pub const EXTERNAL_MASK_OFF: usize = 0x1630;
    pub const DIRTY_FLAG_OFF: usize = 0x1850;
    pub const USE_COMBINED_OFF: usize = 0x1851;
    pub const ACTIVE_BITMAP_OFF: usize = 0x1870;
    pub const MIN_IDX_OFF: usize = 0x1A90;
    pub const MAX_IDX_OFF: usize = 0x1A92;
    pub const ACTIVE_COUNT_OFF: usize = 0x1A94;
    pub const ROWS_PTR_OFF: usize = 0x1AA0;
    pub const JOB_PTRS_OFF: usize = 0x1AB0;
    pub const PRIO_OVERRIDE_OFF: usize = 0x1B38;

    /// Dispatched job & output queue struct offsets.
    pub const JOB_NODE_OFF: usize = 0x68;
    pub const JOB_AFFINITY_OFF: usize = 0x73;
    pub const JOB_PRIO_OUT_OFF: usize = 0x74;
    pub const JOB_PRIO_IN_OFF: usize = 0xC8;
    pub const JOB_FLAGS_OFF: usize = 0xD8;
    pub const JOB_FLAG_F8_OFF: usize = 0xF8;
    pub const QUEUE_COUNT_OFF: usize = 0x04;
    pub const QUEUE_ITEMS_OFF: usize = 0x08;

    pub const SPEC: WlS08TargetSpec = WlS08TargetSpec {
        name: "SYSDEP_BitPlaneDispatch",
        rva: RVA,
        pdata_begin: PDATA_BEGIN,
        pdata_end: PDATA_END,
        pdata_unwind: PDATA_UNWIND,
        prologue_mask: PROLOGUE_MASK,
    };
}

// ---------------------------------------------------------------------------
// 6. `ENTITY_BucketPartition` (`+0x00D3_1110`, `.pdata [0x00D31110..0x00D312F0]`)
// ---------------------------------------------------------------------------

pub mod entity_bucket_partition {
    use super::WlS08TargetSpec;
    use crate::PrologueByte::{self, Exact, Wildcard};

    pub const RVA: usize = 0x00D3_1110;
    pub const PDATA_BEGIN: u32 = 0x00D3_1110;
    pub const PDATA_END: u32 = 0x00D3_12F0;
    pub const PDATA_UNWIND: u32 = 0x067A_0CEC;

    /// First 27 bytes with wildcards on both RIP-relative disp32 fields
    /// (`mov rax, [RECORDS_NEXT_RVA]` and `lea rcx, [RECORDS_START_RVA]`) so
    /// verification succeeds both pre-BOLT and on BOLT-relocated `.texthot`.
    pub const PROLOGUE_MASK: &[PrologueByte] = &[
        Exact(0x41),
        Exact(0x56),
        Exact(0x56),
        Exact(0x57),
        Exact(0x53),
        Exact(0x48),
        Exact(0x83),
        Exact(0xEC),
        Exact(0x28),
        Exact(0x48),
        Exact(0x8B),
        Exact(0x05),
        Wildcard,
        Wildcard,
        Wildcard,
        Wildcard,
        Exact(0xC5),
        Exact(0xF8),
        Exact(0x57),
        Exact(0xC0),
        Exact(0x48),
        Exact(0x8D),
        Exact(0x0D),
        Wildcard,
        Wildcard,
        Wildcard,
        Wildcard,
    ];

    /// Expected retail `1.0.2.1` un-relocated disp32 values in the prologue.
    pub const STOCK_NEXT_DISP32: [u8; 4] = [0x50, 0xE0, 0x84, 0x08];
    pub const STOCK_START_DISP32: [u8; 4] = [0xC5, 0xAE, 0x6D, 0x08];

    /// Global visible-object instance record array (matches `fn2_p07::INSTANCE_LIST_RECORDS_RVA`).
    pub const RECORDS_START_RVA: usize = 0x0940_BFF0;
    /// Global atomic end-of-list cursor (matches `fn2_p07::INSTANCE_LIST_NEXT_RVA`).
    pub const RECORDS_NEXT_RVA: usize = 0x0957_F170;
    /// Global array of 8 `[start, end)` pointer pairs (`0x076B_8F40..0x076B_8FC0`, 128 B).
    pub const BUCKETS_BASE_RVA: usize = 0x076B_8F40;

    pub const RECORD_STRIDE: usize = 0x20;
    pub const MAX_RECORDS: usize = 47_500;
    pub const BUCKET_PAIR_COUNT: usize = 8;

    pub const SPEC: WlS08TargetSpec = WlS08TargetSpec {
        name: "ENTITY_BucketPartition",
        rva: RVA,
        pdata_begin: PDATA_BEGIN,
        pdata_end: PDATA_END,
        pdata_unwind: PDATA_UNWIND,
        prologue_mask: PROLOGUE_MASK,
    };
}

// ---------------------------------------------------------------------------
// 7. `RENDER_SubmitSubresourceBarriers` (`+0x04E3_B090`, `.pdata [0x04E3B090..0x04E3B3E7]`)
// ---------------------------------------------------------------------------

pub mod render_submit_subres_barriers {
    use super::WlS08TargetSpec;
    use crate::PrologueByte;

    pub const RVA: usize = 0x04E3_B090;
    pub const PDATA_BEGIN: u32 = 0x04E3_B090;
    pub const PDATA_END: u32 = 0x04E3_B3E7;
    pub const PDATA_UNWIND: u32 = 0x067A_1284;

    /// First 23 bytes stopping right before `mov rax, [rip + disp32]` (zero RIP-rel bytes; BOLT-safe).
    /// `push r15..rbx; sub rsp, 0x78; mov rdi, [rcx+8]; mov rbx, rcx`
    pub const PROLOGUE_MASK: &[PrologueByte] = crate::exact_bytes![
        0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xEC,
        0x78, 0x48, 0x8B, 0x79, 0x08, 0x48, 0x89, 0xCB,
    ];

    /// Global resource metadata pointer table (`meta = table[res_idx - 1]`).
    pub const RES_META_TABLE_PTR_RVA: usize = 0x0A94_3AC0;
    /// Global active barrier command context pointer.
    pub const CMD_CTX_PTR_RVA: usize = 0x075D_EFE8;
    /// Global direct-mode flag (`== 1` submits directly without try/flush retry).
    pub const DIRECT_MODE_FLAG_RVA: usize = 0x075D_EFF0;

    /// Callee: `u8 submit_barrier(cmd_ctx, flag, res, range_6b, state, try_only)`.
    pub const SUBMIT_BARRIER_RVA: usize = 0x04DB_D6C0;
    /// Callee: `void flush_barrier_ctx(cmd_ctx)`.
    pub const FLUSH_BARRIER_CTX_RVA: usize = 0x0003_6BC0;

    /// Verified retail struct field offsets.
    pub const ENTRY_RES_OFF: usize = 0x08;
    pub const ENTRY_PACKED_OFF: usize = 0x10;
    pub const RES_META_IDX_OFF: usize = 0x12;
    pub const RES_ARRAY_SIZE_OFF: usize = 0x3C;
    pub const RES_DIM_OFF: usize = 0x3E;
    pub const RES_MIPS_OFF: usize = 0x42;
    pub const META_SUBRES_COUNT_OFF: usize = 0x80;

    pub const SPEC: WlS08TargetSpec = WlS08TargetSpec {
        name: "RENDER_SubmitSubresourceBarriers",
        rva: RVA,
        pdata_begin: PDATA_BEGIN,
        pdata_end: PDATA_END,
        pdata_unwind: PDATA_UNWIND,
        prologue_mask: PROLOGUE_MASK,
    };
}

/// Complete list of all 7 verified retail `1.0.2.1` `WL-S08` targets.
pub const ALL_TARGETS: &[WlS08TargetSpec] = &[
    audio_biquad_4wide::SPEC,
    audio_biquad_cascade2::SPEC,
    audio_dsp_cascade::SPEC,
    audio_pcm_f32_to_i16::SPEC,
    sysdep_bitplane_dispatch::SPEC,
    entity_bucket_partition::SPEC,
    render_submit_subres_barriers::SPEC,
];

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{fn2_p07, verify_prologue_bytes};

    fn decode_rip_target(insn_rva: usize, insn_len: usize, disp: [u8; 4]) -> usize {
        insn_rva
            .wrapping_add(insn_len)
            .wrapping_add_signed(i32::from_le_bytes(disp) as isize)
    }

    #[test]
    fn all_seven_wl_s08_specs_are_unique_valid_and_bolt_safe() {
        assert_eq!(ALL_TARGETS.len(), 7);
        for (i, a) in ALL_TARGETS.iter().enumerate() {
            assert_eq!(a.pdata_begin as usize, a.rva, "pdata_begin mismatch for {}", a.name);
            assert!(a.pdata_end > a.pdata_begin, "empty pdata span for {}", a.name);
            assert!(a.pdata_unwind != 0, "missing unwind info for {}", a.name);
            assert!(
                a.prologue_byte_len() >= 15,
                "prologue mask too short for {}",
                a.name
            );
            assert!(
                a.prologue_byte_len() <= a.body_len() as usize,
                "prologue exceeds body for {}",
                a.name
            );
            for b in &ALL_TARGETS[i + 1..] {
                assert_ne!(a.rva, b.rva, "duplicate RVA between {} and {}", a.name, b.name);
                assert_ne!(a.name, b.name, "duplicate name {}", a.name);
            }
        }
    }

    #[test]
    fn entity_bucket_partition_globals_align_with_fn2_p07_instance_list() {
        assert_eq!(
            entity_bucket_partition::RECORDS_START_RVA,
            fn2_p07::INSTANCE_LIST_RECORDS_RVA
        );
        assert_eq!(
            entity_bucket_partition::RECORDS_NEXT_RVA,
            fn2_p07::INSTANCE_LIST_NEXT_RVA
        );
        assert_eq!(
            entity_bucket_partition::RECORD_STRIDE,
            fn2_p07::INSTANCE_LIST_RECORD_STRIDE
        );
        assert_eq!(
            (entity_bucket_partition::RECORDS_NEXT_RVA - entity_bucket_partition::RECORDS_START_RVA)
                / entity_bucket_partition::RECORD_STRIDE,
            entity_bucket_partition::MAX_RECORDS
        );
    }

    #[test]
    fn rip_relative_prologues_decode_stock_and_survive_bolt_relocation() {
        // fn4: lea rdx, [rip + disp32] at +15 (len 7) -> SLOT_TABLE_BASE_RVA
        assert_eq!(
            decode_rip_target(
                audio_pcm_f32_to_i16::RVA + 15,
                7,
                audio_pcm_f32_to_i16::STOCK_LEA_DISP32
            ),
            audio_pcm_f32_to_i16::SLOT_TABLE_BASE_RVA
        );
        // fn6: mov rax, [rip + disp32] at +9 (len 7) -> RECORDS_NEXT_RVA
        assert_eq!(
            decode_rip_target(
                entity_bucket_partition::RVA + 9,
                7,
                entity_bucket_partition::STOCK_NEXT_DISP32
            ),
            entity_bucket_partition::RECORDS_NEXT_RVA
        );
        // fn6: lea rcx, [rip + disp32] at +20 (len 7) -> RECORDS_START_RVA
        assert_eq!(
            decode_rip_target(
                entity_bucket_partition::RVA + 20,
                7,
                entity_bucket_partition::STOCK_START_DISP32
            ),
            entity_bucket_partition::RECORDS_START_RVA
        );

        // Simulated BOLT-relocated prologue for fn4 with rewritten disp32 must pass.
        let mut fn4_bolt = [
            0x55, 0x56, 0x57, 0x48, 0x89, 0xE5, 0x48, 0x89, 0xCE, 0x8B, 0x89, 0x58, 0x5B, 0x00,
            0x00, 0x48, 0x8D, 0x15, 0x11, 0x22, 0x33, 0x44,
        ];
        assert!(verify_prologue_bytes(
            audio_pcm_f32_to_i16::SPEC.name,
            &fn4_bolt,
            audio_pcm_f32_to_i16::PROLOGUE_MASK,
            None
        )
        .is_ok());
        fn4_bolt[0] ^= 0xFF;
        assert!(verify_prologue_bytes(
            audio_pcm_f32_to_i16::SPEC.name,
            &fn4_bolt,
            audio_pcm_f32_to_i16::PROLOGUE_MASK,
            None
        )
        .is_err());

        // Simulated BOLT-relocated prologue for fn6 with both disp32s rewritten must pass.
        let fn6_bolt = [
            0x41, 0x56, 0x56, 0x57, 0x53, 0x48, 0x83, 0xEC, 0x28, 0x48, 0x8B, 0x05, 0xAA, 0xBB,
            0xCC, 0xDD, 0xC5, 0xF8, 0x57, 0xC0, 0x48, 0x8D, 0x0D, 0x12, 0x34, 0x56, 0x78,
        ];
        assert!(verify_prologue_bytes(
            entity_bucket_partition::SPEC.name,
            &fn6_bolt,
            entity_bucket_partition::PROLOGUE_MASK,
            None
        )
        .is_ok());
    }

    #[test]
    fn sysdep_bitplane_offsets_are_contiguous_and_32b_aligned_span() {
        use sysdep_bitplane_dispatch as s;
        assert_eq!(s::PLANE_BYTES % 32, 0);
        assert_eq!(s::PLANES_OFF + s::COUNT_PLANES * s::PLANE_BYTES, s::WAITING_PLANE_OFF);
        assert_eq!(s::WAITING_PLANE_OFF + s::PLANE_BYTES, s::COMBINED_PLANE_OFF);
        assert_eq!(s::COMBINED_PLANE_OFF + s::PLANE_BYTES, s::EXTERNAL_MASK_OFF);
        assert_eq!(s::EXTERNAL_MASK_OFF + s::PLANE_BYTES, s::DIRTY_FLAG_OFF);
    }
}
