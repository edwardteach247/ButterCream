//! NorthStar V3 `NS3-5.1` Wave 3: Raster Classification Barrier-Explosion Cure
//! for `b8f3f7979d6bbc50` (`CS_WriteRasterClassificationResults`) and
//! `eae3498e6553afa8` (`CS_CalcRasterClassificationListCounts`).
//!
//! ## Root Cause of the `408`/`407` and `422`/`421` Barrier Explosion
//! Both 1024-thread (`16` console waves) shaders allocate 3,584 B LDS (896 dwords) and run
//! under `LanePairs` on Wave32 hosts and native Wave64 on `amd_w64`. In both modes,
//! `lower::lds_wave_ordered` (`RAVANA_LDS_WAVE_FENCE`) inserts a `dx.op.barrier(80, 8)`
//! (`BARRIER_TGSM` fence) around every LDS op whenever a barrier-cut piece has:
//!   - `Write` with `cycles || >1` LDS op in the piece,
//!   - `Read` with `write_near || atomic_near`, or
//!   - `Atomic` with `write_near`.
//!
//! The stock console shaders trigger that rule on 404 / 419 sites even on `amd_w64`:
//!   1. Phase 1 unrolls **400** `ds_write2_b32` clears on thread 0 (`400` fences + ~13.5K IR insts).
//!   2. Phase 2 executes `ds_write_b32` inside a 25-class loop (`cycles == true` -> `1` fence).
//!   3. Phase 3 executes `ds_read_b32` + `ds_write_b32` + `ds_write_b32` in the same piece (`3` fences).
//!   4. `eae3498e` has no `s_barrier` between Phase 3's writes and 15 epilogue `ds_read2`/`ds_read`s
//!      (`write_near == true` -> `15` more fences!).
//!
//! ## Cure (Zero-Fence Parallel GFX10 Rewrites, Default-ON Across All Hosts)
//! Placed after `CODE` and before `WIDE_TILES` in `by_hash::code_rules_for` (so `b8f3f797`'s
//! `0x1068..0x1080` 9-bit wide-tile writer rule stays 100% intact and disjoint):
//!   - **`b8f3f7979d6bbc50`** (`408 -> 5` on Wave32, `407 -> 4` on `amd_w64`, `0` fences):
//!     * Phase 1 (`0x0288..0x0f2c`): parallel `t < 800` clear via a single `ds_write_b32` (`0` fences).
//!     * Phase 2 (`0x0f38`, `0x0f84..0x0fa8`): keep `v0 = tid` intact; replace `ds_write_b32` with
//!       `ds_add_u32` (only `Atomic` in piece, `0 + count == count` -> `0` fences).
//!     * Phase 3 (`0x0fc0 -> 0x1114..0x11c0 -> 0x1058`, inside existing `s_code_end` padding):
//!       - Phase 3A: all 1024 lanes active; branchless clamped `ds_read_b32` of `lds[c*32 + w]`
//!         for `t < 400` (`c = t >> 4`, `w = t & 15`, `addr = ((t + (t & -16)) << 2)`), 4-step
//!         16-lane DPP `row_shr:{1,2,4,8}` exclusive prefix sum, plus `buffer_load_dword` of
//!         `table 1 + 0x40[group * 100 + c * 4]` on `400 <= t < 425`, then `s_barrier` (`0` fences).
//!       - Phase 3B: single unified `ds_write_b32` for all `t < 425` (`t < 400 -> lds[c*32+w]`,
//!         `400..424 -> lds[800+c]`), then existing `0x105c: s_barrier` (`0` fences).
//!     * Phase 4 (`0x1094..0x10b4`): recompute `w = v0 >> 6` into `v3` without touching `WIDE_TILES`
//!       at `0x1068..0x1080`.
//!   - **`eae3498e6553afa8`** (`422 -> 2` on Wave32, `421 -> 2` on `amd_w64`, `0` fences, `0` wave ops):
//!     * Single stretch `0x028c..0x1240` preserving the exact `any_live` contract (empty/OOB groups
//!       never write `table 1 + 0x40`) with zero cross-lane wave ops, zero loops, and zero
//!       wave-divergent barriers across all host wave sizes:
//!       - Phase 1: parallel `t < 26` clear of `lds[0..25]` (counts + `lds[25] = any_live`) via one
//!         `ds_write_b32` + unconditional `s_barrier` (`0` fences).
//!       - Phase 2: since each live tile sets at most two classes (`c0` in `0..15`, `c1` in
//!         `18..21`), extract up to two bits directly via `v_ffbl_b32` + `v1 &= v1 - 1` and issue
//!         only commutative `ds_add_u32` (`lds[25] += 1` if live, `lds[c0] += 1`, `lds[c1] += 1`;
//!         `CommAtomic(Add)` only -> `0` fences and `0` split-LDS meetings) + unconditional
//!         `s_barrier`.
//!       - Phase 3: `t < 25` reads `any_live` (`lds[25]`); exits if `0`; otherwise reads `lds[t]`
//!         and writes `table 1 + 0x40[group * 100 + t * 4]` via `buffer_store_dword idxen offen`
//!         (only `Read` ops -> `0` fences).

use super::Code;

const B8F3_LEN: usize = 4544;
const B8F3_FNV: u64 = 0xd906_e19b_df67_973c;

const EAE3_LEN: usize = 4864;
const EAE3_FNV: u64 = 0x42c4_d6d2_d42c_eca5;

const fn s_branch(at: usize, to: usize) -> u32 {
    0xBF82_0000 | ((to as i64 - at as i64 - 4) / 4) as u16 as u32
}

const fn s_cbranch_execz(at: usize, to: usize) -> u32 {
    0xBF88_0000 | ((to as i64 - at as i64 - 4) / 4) as u16 as u32
}

// `b8f3f7979d6bbc50` Phase 1 (`0x0288..0x0f2c`): parallel `t < 800` clear of `lds[0..799]`.
// Entered immediately after `CODE`'s `0x0284: s_or_saveexec_b64 s[0:1], -1` (`exec == -1`).
const B8F3_PHASE1: &[u32] = &[
    0x7DA8_00FF, 0x0000_0320, // 0288: v_cmpx_gt_u32 800, v0
    0x340A_0082,              // 0290: v_lshlrev_b32 v5, 2, v0
    0x7E0C_0280,              // 0294: v_mov_b32 v6, 0
    0xD834_0000, 0x0000_0605, // 0298: ds_write_b32 v5, v6
    s_branch(0x02a0, 0x0f2c), // 02a0: s_branch 0x0f2c (restore exec = s[0:1], waitcnt, s_barrier)
];

// `b8f3f7979d6bbc50` Phase 2 (`0x0f84..0x0fa8`): keep `v0 = tid`, compute `w = v0 >> 6`,
// and use `ds_add_u32` (atomic-only piece -> 0 LDS fences).
const B8F3_PHASE2_STORE: &[u32] = &[
    0x8F04_8505,              // 0f84: s_lshl_b32 s4, s5, 5
    0xBE80_1000,              // 0f88: s_bcnt1_i32_b64 s0, s[0:1]
    0x2C4A_0086,              // 0f8c: v_lshrrev_b32 v37, 6, v0
    0xD747_0025, 0x0208_0925, // 0f90: v_add_lshl_u32 v37, v37, s4, 2
    0x7E4C_0200,              // 0f98: v_mov_b32 v38, s0
    0xD800_0000, 0x0000_2625, // 0f9c: ds_add_u32 v37, v38
    0xBF80_0000,              // 0fa4: s_nop 0
];

// `b8f3f7979d6bbc50` Phase 3 trampoline (`0x0fc0..0x1058`) into `0x1114..0x11c0`.
const B8F3_PHASE3_JUMP: &[u32] = &[s_branch(0x0fc0, 0x1114)];

// `b8f3f7979d6bbc50` Phase 3 (`0x1114..0x11c0`, 43 dwords inside existing `s_code_end` tail):
// Phase 3A reads `lds[c*32+w]` on `t < 400`, runs a 4-step 16-lane DPP exclusive prefix sum,
// loads `table 1 + 0x40[group*100 + c*4]` on `400 <= t < 425`, then `s_barrier`.
// Phase 3B writes all 425 results (`0..399` and `800..824`) via one `ds_write_b32`, restores
// `exec = s[4:5]`, and branches back to `0x1058` (`s_waitcnt lgkmcnt(0); s_barrier`).
const B8F3_PHASE3: &[u32] = &[
    0xBE84_25C1,                    // 1114: s_or_saveexec_b64 s[4:5], -1
    0xF408_0008, 0xFA00_0040,       // 1118: s_load_dwordx4 s[0:3], s[16:17], 0x40
    0xBE87_03FF, 0x0000_0190,       // 1120: s_mov_b32 s7, 400
    0x364A_00D0,                    // 1128: v_and_b32 v37, -16, v0
    0xD747_0025, 0x020A_4B00,       // 112c: v_add_lshl_u32 v37, v0, v37, 2
    0x7D88_0007,                    // 1134: v_cmp_gt_u32 vcc, s7, v0
    0x024A_4A80,                    // 1138: v_cndmask_b32 v37, 0, v37, vcc
    0xBE88_046A,                    // 113c: s_mov_b64 s[8:9], vcc
    0xD8D8_0000, 0x2600_0025,       // 1140: ds_read_b32 v38, v37
    0xBF8C_C07F,                    // 1148: s_waitcnt lgkmcnt(0)
    0x7E4E_0326,                    // 114c: v_mov_b32 v39, v38
    0x4A4C_4CFA, 0xFF09_1126,       // 1150: v_add_nc_u32_dpp v38, v38, v38 row_shr:1 bc:1
    0x4A4C_4CFA, 0xFF09_1226,       // 1158: v_add_nc_u32_dpp v38, v38, v38 row_shr:2 bc:1
    0x4A4C_4CFA, 0xFF09_1426,       // 1160: v_add_nc_u32_dpp v38, v38, v38 row_shr:4 bc:1
    0x4A4C_4CFA, 0xFF09_1826,       // 1168: v_add_nc_u32_dpp v38, v38, v38 row_shr:8 bc:1
    0x4C4C_4F26,                    // 1170: v_sub_nc_u32 v38, v38, v39
    0x4E50_0007,                    // 1174: v_subrev_nc_u32 v40, s7, v0
    0x7D88_5099,                    // 1178: v_cmp_gt_u32 vcc, 25, v40
    0x3450_5082,                    // 117c: v_lshlrev_b32 v40, 2, v40
    0xBEFE_046A,                    // 1180: s_mov_b64 exec, vcc
    s_cbranch_execz(0x1184, 0x1198),// 1184: s_cbranch_execz 0x1198
    0x7E4E_0206,                    // 1188: v_mov_b32 v39, s6
    0xE030_3000, 0x8000_2627,       // 118c: buffer_load_dword v38, v[39:40], s[0:3], 0 idxen offen
    0xBF8C_3F70,                    // 1194: s_waitcnt vmcnt(0)
    0xBEFE_04C1,                    // 1198: s_mov_b64 exec, -1
    0xBF8A_0000,                    // 119c: s_barrier
    0xD747_0028, 0x0208_0F00,       // 11a0: v_add_lshl_u32 v40, v0, s7, 2
    0x024A_5125,                    // 11a8: v_cndmask_b32 v37, v37, v40, vcc
    0x88FE_6A08,                    // 11ac: s_or_b64 exec, s[8:9], vcc
    0xD834_0000, 0x0000_2625,       // 11b0: ds_write_b32 v37, v38
    0xBEFE_0404,                    // 11b8: s_mov_b64 exec, s[4:5]
    s_branch(0x11bc, 0x1058),       // 11bc: s_branch 0x1058 (waitcnt lgkmcnt(0), s_barrier)
];

// `b8f3f7979d6bbc50` Phase 4 (`0x1094..0x10b4`): recompute `w = v0 >> 6` into `v3` while
// leaving `WIDE_TILES` (`0x1068..0x1080`) completely untouched.
const B8F3_PHASE4_WAVE: &[u32] = &[
    0x8F06_8207,              // 1094: s_lshl_b32 s6, s7, 2
    0x7E02_0207,              // 1098: v_mov_b32 v1, s7
    0x7E04_0206,              // 109c: v_mov_b32 v2, s6
    0x8F06_8507,              // 10a0: s_lshl_b32 s6, s7, 5
    0xBEFC_0307,              // 10a4: s_mov_b32 m0, s7
    0x2C06_0086,              // 10a8: v_lshrrev_b32 v3, 6, v0
    0xD747_0003, 0x0208_0D03, // 10ac: v_add_lshl_u32 v3, v3, s6, 2
];

// `eae3498e6553afa8` (`0x028c..0x1240`): entered immediately after `CODE`'s
// `0x0288: s_or_saveexec_b64 s[0:1], -1` (`s[0:1] = live`, `exec = -1`, `v0 = tid`,
// `v1 = mask` with <= 2 set bits on live lanes, `s6 = group`, `s[16:17] = table 1`,
// `vgprs = 7`, `sgprs = 20`). Uses only `v0..v5`, zero cross-lane wave ops, zero loops,
// and exactly 2 unconditional straight-line `s_barrier`s (0 fences, 0 split-LDS meetings).
const EAE3_BODY: &[u32] = &[
    // Phase 1: mask `v1` and save `v4 = live ? 1 : 0`; parallel clear `lds[0..25] = 0`.
    0xD501_0001, 0x0002_0280,       // 028c: v_cndmask_b32_e64 v1, 0, v1, s[0:1]
    0xD501_0004, 0x0001_0280,       // 0294: v_cndmask_b32_e64 v4, 0, 1, s[0:1]
    0x3404_0082,                    // 029c: v_lshlrev_b32 v2, 2, v0
    0x7E06_0280,                    // 02a0: v_mov_b32 v3, 0
    0x7DA8_009A,                    // 02a4: v_cmpx_gt_u32 26, v0
    0xD834_0000, 0x0000_0302,       // 02a8: ds_write_b32 v2, v3 (lds[0..25] = 0)
    0xBEFE_04C1,                    // 02b0: s_mov_b64 exec, -1
    0xBF8C_C07F,                    // 02b4: s_waitcnt lgkmcnt(0)
    0xBF8A_0000,                    // 02b8: s_barrier (#1)
    // Phase 2: commutative `ds_add_u32` only (`any_live`, bit 0, bit 1 -> 0 fences, 0 splits).
    0x7E0A_0281,                    // 02bc: v_mov_b32 v5, 1
    0x7E04_02FF, 0x0000_0064,       // 02c0: v_mov_b32 v2, 100 (byte offset of lds[25])
    0x7DAA_0880,                    // 02c8: v_cmpx_ne_u32 0, v4 (exec = live)
    0xD800_0000, 0x0000_0502,       // 02cc: ds_add_u32 v2, v5 (lds[25] += 1 -> any_live)
    0xBEFE_04C1,                    // 02d4: s_mov_b64 exec, -1
    // Bit 0 (lowest set bit of `v1`):
    0x7E04_7501,                    // 02d8: v_ffbl_b32 v2, v1
    0x3408_0482,                    // 02dc: v_lshlrev_b32 v4, 2, v2
    0x7DAA_0280,                    // 02e0: v_cmpx_ne_u32 0, v1
    0xD800_0000, 0x0000_0504,       // 02e4: ds_add_u32 v4, v5 (lds[c0] += 1)
    0xBEFE_04C1,                    // 02ec: s_mov_b64 exec, -1
    // Clear lowest set bit (`v1 &= v1 - 1`) and handle Bit 1:
    0x4A06_02C1,                    // 02f0: v_add_nc_u32 v3, -1, v1
    0x3602_0303,                    // 02f4: v_and_b32 v1, v3, v1
    0x7E04_7501,                    // 02f8: v_ffbl_b32 v2, v1
    0x3408_0482,                    // 02fc: v_lshlrev_b32 v4, 2, v2
    0x7DAA_0280,                    // 0300: v_cmpx_ne_u32 0, v1
    0xD800_0000, 0x0000_0504,       // 0304: ds_add_u32 v4, v5 (lds[c1] += 1)
    0xBEFE_04C1,                    // 030c: s_mov_b64 exec, -1
    0xBF8C_C07F,                    // 0310: s_waitcnt lgkmcnt(0)
    0xBF8A_0000,                    // 0314: s_barrier (#2)
    // Phase 3: parallel `t < 25` store to `table 1 + 0x40` iff `any_live != 0` (0 fences).
    0x7DA8_0099,                    // 0318: v_cmpx_gt_u32 25, v0
    s_cbranch_execz(0x031c, 0x1240),// 031c: s_cbranch_execz 0x1240 (s_endpgm)
    0x7E08_02FF, 0x0000_0064,       // 0320: v_mov_b32 v4, 100
    0xD8D8_0000, 0x0500_0004,       // 0328: ds_read_b32 v5, v4 (any_live)
    0xBF8C_C07F,                    // 0330: s_waitcnt lgkmcnt(0)
    0x7DAA_0A80,                    // 0334: v_cmpx_ne_u32 0, v5
    s_cbranch_execz(0x0338, 0x1240),// 0338: s_cbranch_execz 0x1240 (s_endpgm)
    0xF408_0008, 0xFA00_0040,       // 033c: s_load_dwordx4 s[0:3], s[16:17], 0x40
    0x3408_0082,                    // 0344: v_lshlrev_b32 v4, 2, v0
    0xD8D8_0000, 0x0500_0004,       // 0348: ds_read_b32 v5, v4 (counts[c])
    0x7E06_0206,                    // 0350: v_mov_b32 v3, s6 (group)
    0xBF8C_C07F,                    // 0354: s_waitcnt lgkmcnt(0)
    0xE070_3000, 0x8000_0503,       // 0358: buffer_store_dword v5, v[3:4], s[0:3], 0 idxen offen
    s_branch(0x0360, 0x1240),       // 0360: s_branch 0x1240 (s_endpgm)
];

pub(super) const RULES: &[Code] = &[
    // --- b8f3f7979d6bbc50 (`CS_WriteRasterClassificationResults`) ---
    Code {
        len: B8F3_LEN,
        fnv: B8F3_FNV,
        every_host: true,
        from: 0x0288,
        to: 0x0f2c,
        words: B8F3_PHASE1,
    },
    Code {
        len: B8F3_LEN,
        fnv: B8F3_FNV,
        every_host: true,
        from: 0x0f38,
        to: 0x0f3c,
        words: &[0xBF80_0000], // s_nop: preserve v0 = tid
    },
    Code {
        len: B8F3_LEN,
        fnv: B8F3_FNV,
        every_host: true,
        from: 0x0f84,
        to: 0x0fa8,
        words: B8F3_PHASE2_STORE,
    },
    Code {
        len: B8F3_LEN,
        fnv: B8F3_FNV,
        every_host: true,
        from: 0x0fc0,
        to: 0x1058,
        words: B8F3_PHASE3_JUMP,
    },
    Code {
        len: B8F3_LEN,
        fnv: B8F3_FNV,
        every_host: true,
        from: 0x1094,
        to: 0x10b4,
        words: B8F3_PHASE4_WAVE,
    },
    Code {
        len: B8F3_LEN,
        fnv: B8F3_FNV,
        every_host: true,
        from: 0x1114,
        to: 0x11c0,
        words: B8F3_PHASE3,
    },
    // --- eae3498e6553afa8 (`CS_CalcRasterClassificationListCounts`) ---
    Code {
        len: EAE3_LEN,
        fnv: EAE3_FNV,
        every_host: true,
        from: 0x028c,
        to: 0x1240,
        words: EAE3_BODY,
    },
];

#[cfg(test)]
mod tests {
    use super::*;

    fn decode_words(words: &[u32], endpgm: bool) -> Vec<crate::gfx10::Instruction> {
        let mut bytes = Vec::with_capacity((words.len() + usize::from(endpgm)) * 4);
        for &w in words {
            bytes.extend_from_slice(&w.to_le_bytes());
        }
        if endpgm {
            bytes.extend_from_slice(&0xBF81_0000_u32.to_le_bytes());
        }
        crate::gfx10::decode(&bytes).expect("patch words must decode cleanly as GFX10")
    }

    #[test]
    fn rules_are_well_formed_and_disjoint_from_wide_tiles() {
        for r in RULES {
            assert!(r.every_host);
            assert!(r.from < r.to && r.to <= r.len);
            assert_eq!(r.from % 4, 0);
            assert_eq!(r.to % 4, 0);
            assert!(
                r.words.len() * 4 <= r.to - r.from,
                "stretch {:#x}..{:#x} overflows by {} bytes",
                r.from,
                r.to,
                r.words.len() * 4 - (r.to - r.from)
            );
            for tile in super::super::WIDE_TILES {
                let w = &tile.code;
                if (w.len, w.fnv) == (r.len, r.fnv) {
                    assert!(
                        r.to <= w.from || w.to <= r.from,
                        "W3 rule {:#x}..{:#x} overlaps WIDE_TILES {:#x}..{:#x}",
                        r.from,
                        r.to,
                        w.from,
                        w.to
                    );
                }
            }
        }
        assert_eq!(B8F3_PHASE3.len() * 4, 0x11c0 - 0x1114);
        assert_eq!(B8F3_PHASE2_STORE.len() * 4, 0x0fa8 - 0x0f84);
        assert_eq!(B8F3_PHASE4_WAVE.len() * 4, 0x10b4 - 0x1094);
    }

    #[test]
    fn b8f3_and_eae3_stretches_decode_to_exact_expected_instructions() {
        // Phase 1 (drop trailing branch to 0x0f2c for standalone decode)
        let p1 = decode_words(&B8F3_PHASE1[..B8F3_PHASE1.len() - 1], true);
        assert_eq!(p1[0].name(), Some("v_cmpx_gt_u32"));
        assert_eq!(p1[1].name(), Some("v_lshlrev_b32"));
        assert_eq!(p1[2].name(), Some("v_mov_b32"));
        assert_eq!(p1[3].name(), Some("ds_write_b32"));

        // Phase 2 store
        let p2 = decode_words(B8F3_PHASE2_STORE, true);
        assert_eq!(p2[0].name(), Some("s_lshl_b32"));
        assert_eq!(p2[1].name(), Some("s_bcnt1_i32_b64"));
        assert_eq!(p2[2].name(), Some("v_lshrrev_b32"));
        assert_eq!(p2[3].name(), Some("v_add_lshl_u32"));
        assert_eq!(p2[4].name(), Some("v_mov_b32"));
        assert_eq!(p2[5].name(), Some("ds_add_u32"));

        // Phase 3 (drop trailing branch to 0x1058 for standalone decode)
        let p3 = decode_words(&B8F3_PHASE3[..B8F3_PHASE3.len() - 1], true);
        let p3_names: Vec<&str> = p3.iter().map(|i| i.name().expect("named")).collect();
        assert_eq!(p3_names[0], "s_or_saveexec_b64");
        assert_eq!(p3_names[1], "s_load_dwordx4");
        assert!(p3_names.contains(&"ds_read_b32"));
        assert_eq!(p3_names.iter().filter(|&&n| n == "v_add_nc_u32").count(), 4);
        assert!(p3_names.contains(&"buffer_load_dword"));
        assert!(p3_names.contains(&"s_barrier"));
        assert!(p3_names.contains(&"ds_write_b32"));
        assert_eq!(p3_names[p3_names.len() - 2], "s_mov_b64");

        // Phase 4 wave recompute
        let p4 = decode_words(B8F3_PHASE4_WAVE, true);
        assert_eq!(p4[5].name(), Some("v_lshrrev_b32"));
        assert_eq!(p4[6].name(), Some("v_add_lshl_u32"));

        // eae3498e full body embedded at 0x028c with s_endpgm at 0x1240
        let mut buf = vec![0xBF80_0000_u32; 0x1244 / 4];
        buf[0x028c / 4..0x028c / 4 + EAE3_BODY.len()].copy_from_slice(EAE3_BODY);
        buf[0x1240 / 4] = 0xBF81_0000;
        let bytes: Vec<u8> = buf.iter().flat_map(|w| w.to_le_bytes()).collect();
        let insns = crate::gfx10::decode(&bytes).expect("decode eae3 body");
        let eae_names: Vec<&str> = insns
            .iter()
            .filter(|i| i.offset >= 0x028c)
            .map(|i| i.name().expect("named"))
            .collect();
        assert_eq!(eae_names.iter().filter(|&&n| n == "s_barrier").count(), 2);
        assert_eq!(eae_names.iter().filter(|&&n| n == "v_ffbl_b32").count(), 2);
        assert_eq!(eae_names.iter().filter(|&&n| n == "ds_write_b32").count(), 1);
        assert_eq!(eae_names.iter().filter(|&&n| n == "ds_add_u32").count(), 3);
        assert_eq!(eae_names.iter().filter(|&&n| n == "ds_read_b32").count(), 2);
        assert_eq!(eae_names.iter().filter(|&&n| n == "buffer_store_dword").count(), 1);
        assert!(
            !EAE3_BODY.contains(&0xBEFE_0400),
            "EAE3_BODY must not emit `s_mov_b64 exec, s[0:1]` in block 0x0288 (would trigger wave::sections)"
        );
    }
}
