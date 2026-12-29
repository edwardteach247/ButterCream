//! Retail `1.0.2.1` (`game_scarlett_master.exe`, BLAKE3
//! `b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93`) RVAs,
//! `.pdata` `RuntimeFunction` spans, and exact verified byte tables for the
//! `NS4-4C` Guest RAGE top-hotspot clean-room recompilations & in-place
//! patches in `crates/larp-recomp/src/ns4_4c.rs`.
//!
//! Kept strictly under `crates/larp-titledb/` so `crates/larp-recomp/` stays at
//! `architecture_lint` `0/0/0`. Every RVA, `.pdata` range, constant, and byte
//! below was verified read-only directly against retail `1.0.2.1` PE32+.

use crate::{PrologueByte, mask_byte_len};

/// BOLT-safe `.pdata` and prologue verification metadata for an `NS4-4C`
/// retail `1.0.2.1` detour target.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Ns44cTargetSpec {
    pub name: &'static str,
    pub rva: usize,
    pub pdata_begin: u32,
    pub pdata_end: u32,
    pub pdata_unwind: u32,
    pub prologue_mask: &'static [PrologueByte],
}

impl Ns44cTargetSpec {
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
// 1. `CRIT_SECTION_LOCK` (`+0x0000_4B40`, `.pdata [0x00004B40..0x00004C09]`)
//    In-place 43-byte TTAS + inline `pause` patch at `+0x0000_4B8A..0x0000_4BB5`.
//    Leaves 12-byte `.pdata` prolog (`0x4B40..0x4B4C`) and `tls.rs` signature
//    window (`0x4B52..0x4B5B`) completely untouched, zero cross-module detour.
// ---------------------------------------------------------------------------

pub mod crit_section_lock {
    pub const RVA: usize = 0x0000_4B40;
    pub const PDATA_BEGIN: u32 = 0x0000_4B40;
    pub const PDATA_END: u32 = 0x0000_4C09;
    pub const PDATA_UNWIND: u32 = 0x067A_0D64;
    pub const BODY_LEN: usize = (PDATA_END - PDATA_BEGIN) as usize; // 201 bytes

    /// Exact offset and RVA of the hoisted `mov r14, UNLOCKED` + TTAS spin loop.
    pub const PATCH_OFF: usize = 0x4A;
    pub const PATCH_RVA: usize = RVA + PATCH_OFF; // 0x0000_4B8A
    pub const PATCH_LEN: usize = 43; // 0x4B8A..0x4BB5

    /// Out-of-line `pause; ret` helper eliminated by the inline `pause`.
    pub const PAUSE_HELPER_RVA: usize = 0x04F4_B620;

    /// Exact 201-byte stock `1.0.2.1` body of `0x4B40..0x4C09`.
    /// Bytes `[0x12..0x1B]` (`mov rax, gs:[0x58]`) are matched via `same_code`,
    /// tolerating both `LARP_TLS_DIRECT=1` and VIper hybrid thunk rewrites.
    pub const STOCK_BODY: &[u8; BODY_LEN] = &[
        0x41, 0x57, 0x41, 0x56, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xEC, 0x28, 0x8B, 0x69, 0x1C, 0x48,
        0x8B, 0x19, 0x65, 0x48, 0x8B, 0x04, 0x25, 0x58, 0x00, 0x00, 0x00, 0x48, 0x89, 0xCE, 0x48, 0x8B,
        0x00, 0x8B, 0xB8, 0x54, 0x14, 0x00, 0x00, 0x83, 0xFF, 0xFF, 0x0F, 0x84, 0x83, 0x00, 0x00, 0x00,
        0x48, 0x89, 0xD8, 0x48, 0xC1, 0xE8, 0x20, 0x39, 0xC7, 0x75, 0x05, 0xFF, 0x46, 0x10, 0xEB, 0x66,
        0x49, 0x89, 0xFF, 0x49, 0xC1, 0xE7, 0x20, 0x49, 0xFF, 0xC7, 0x85, 0xED, 0x74, 0x1D, 0x49, 0xBE,
        0x00, 0x00, 0x00, 0x00, 0xFF, 0xFF, 0xFF, 0xFF, 0x4C, 0x89, 0xF0, 0xF0, 0x4C, 0x0F, 0xB1, 0x3E,
        0x74, 0x3D, 0xE8, 0x79, 0x6A, 0xF4, 0x04, 0xFF, 0xCD, 0x75, 0xED, 0x49, 0xBE, 0x00, 0x00, 0x00,
        0x00, 0xFF, 0xFF, 0xFF, 0xFF, 0x4C, 0x39, 0xF3, 0x75, 0x0F, 0x4C, 0x89, 0xF0, 0xF0, 0x4C, 0x0F,
        0xB1, 0x3E, 0x48, 0x89, 0xC3, 0x74, 0x18, 0xEB, 0xEC, 0x48, 0x89, 0xF1, 0x89, 0xFA, 0x49, 0x89,
        0xD8, 0xE8, 0x5A, 0x77, 0xA7, 0x00, 0x84, 0xC0, 0x75, 0x0C, 0x48, 0x8B, 0x1E, 0xEB, 0xD6, 0xC7,
        0x46, 0x10, 0x01, 0x00, 0x00, 0x00, 0x48, 0x83, 0xC4, 0x28, 0x5B, 0x5D, 0x5F, 0x5E, 0x41, 0x5E,
        0x41, 0x5F, 0xC3, 0x4C, 0x8D, 0xB0, 0x54, 0x14, 0x00, 0x00, 0xE8, 0xA1, 0x19, 0x0D, 0x01, 0x89,
        0xC7, 0x41, 0x89, 0x06, 0xE9, 0x67, 0xFF, 0xFF, 0xFF,
    ];

    /// Exact 43-byte stock window at `0x4B8A..0x4BB5` (`STOCK_BODY[0x4A..0x75]`).
    pub const STOCK_PATCH: &[u8; PATCH_LEN] = &[
        0x85, 0xED, 0x74, 0x1D, 0x49, 0xBE, 0x00, 0x00, 0x00, 0x00, 0xFF, 0xFF, 0xFF, 0xFF, 0x4C, 0x89,
        0xF0, 0xF0, 0x4C, 0x0F, 0xB1, 0x3E, 0x74, 0x3D, 0xE8, 0x79, 0x6A, 0xF4, 0x04, 0xFF, 0xCD, 0x75,
        0xED, 0x49, 0xBE, 0x00, 0x00, 0x00, 0x00, 0xFF, 0xFF, 0xFF, 0xFF,
    ];

    /// In-place 43-byte replacement at `0x4B8A..0x4BB5` (verified via `dumpbin /DISASM:BYTES`):
    /// - Hoists `mov r14, 0xFFFFFFFF00000000` once ahead of `test ebp, ebp; je 0x4BB5`
    /// - TTAS shared read `mov rax, [rsi]; cmp rax, r14; jne pause` before `lock cmpxchg`
    /// - Replaces 80 MiB out-of-line `call 0x4F4B620` with inline `pause` (`F3 90`)
    /// - Stores freshest observed `[rsi]` into `rbx` on spin exhaustion before `0x4BB5`
    /// - 5-byte NOP pads cleanly to `0x4BB5` (`cmp rbx, r14`)
    pub const NEW_PATCH: &[u8; PATCH_LEN] = &[
        0x49, 0xBE, 0x00, 0x00, 0x00, 0x00, 0xFF, 0xFF, 0xFF, 0xFF, // mov r14, 0xffffffff00000000
        0x85, 0xED,                                                 // test ebp, ebp
        0x74, 0x1D,                                                 // je 0x4bb5
        0x48, 0x8B, 0x06,                                           // mov rax, [rsi]
        0x4C, 0x39, 0xF0,                                           // cmp rax, r14
        0x75, 0x07,                                                 // jne 0x4ba7
        0xF0, 0x4C, 0x0F, 0xB1, 0x3E,                               // lock cmpxchg [rsi], r15
        0x74, 0x38,                                                 // je 0x4bdf
        0xF3, 0x90,                                                 // pause
        0xFF, 0xCD,                                                 // dec ebp
        0x75, 0xEB,                                                 // jne 0x4b98
        0x48, 0x89, 0xC3,                                           // mov rbx, rax
        0x0F, 0x1F, 0x44, 0x00, 0x00,                               // nop dword ptr [rax+rax]
    ];
}

// ---------------------------------------------------------------------------
// 2. `MATH_BestAxisSelect` (`+0x04DA_09D0`, `.pdata [0x04DA09D0..0x04DA0C9B]`)
//    715-byte pure leaf (`0` calls, `0` globals, `0` atomics).
// ---------------------------------------------------------------------------

pub mod best_axis_select {
    use super::Ns44cTargetSpec;
    use crate::PrologueByte;

    pub const RVA: usize = 0x04DA_09D0;
    pub const PDATA_BEGIN: u32 = 0x04DA_09D0;
    pub const PDATA_END: u32 = 0x04DA_0C9B;
    pub const PDATA_UNWIND: u32 = 0x067B_04D0;

    /// First 24 bytes (zero RIP-relative displacements; BOLT-safe).
    /// `push rsi; push rdi; sub rsp, 0x68; vmovaps [rsp+0x50], xmm11; vmovaps [rsp+0x40], xmm10; vmovaps [rsp+0x30], xmm9`
    pub const PROLOGUE_MASK: &[PrologueByte] = crate::exact_bytes![
        0x56, 0x57, 0x48, 0x83, 0xEC, 0x68, 0xC5, 0x78, 0x29, 0x5C, 0x24, 0x50,
        0xC5, 0x78, 0x29, 0x54, 0x24, 0x40, 0xC5, 0x78, 0x29, 0x4C, 0x24, 0x30,
    ];

    pub const SPEC: Ns44cTargetSpec = Ns44cTargetSpec {
        name: "MATH_BestAxisSelect",
        rva: RVA,
        pdata_begin: PDATA_BEGIN,
        pdata_end: PDATA_END,
        pdata_unwind: PDATA_UNWIND,
        prologue_mask: PROLOGUE_MASK,
    };

    /// Verified `.rdata` float constants read by `0x4DA09D0..0x4DA0C9B`.
    pub const NEG_FLT_MAX_BITS: u32 = 0xFF7F_FFFF; // -3.4028235e38 (RVA 0x5FC6F54)
    pub const THREE_BITS: u32 = 0x4040_0000;       // 3.0           (RVA 0x614F808)
    pub const ONE_BITS: u32 = 0x3F80_0000;         // 1.0           (RVA 0x5FC6ED8)
    pub const NEG_HALF_BITS: u32 = 0xBF00_0000;    // -0.5          (RVA 0x5FC6F08)
    pub const FLT_MIN_BITS: u32 = 0x0080_0000;     // 1.17549435e-38 (RVA 0x6159BFC)
    pub const SIGN_MASK_BITS: u32 = 0x8000_0000;   // -0.0          (RVA 0x5FC6F10)
    pub const EPS_1E6_BITS: u32 = 0x3586_37BD;     // 9.99999997e-7 (RVA 0x5FC6F00)
}

// ---------------------------------------------------------------------------
// 3. `STREAM_TestResidencyBit` (`+0x04E5_1F40`, `.pdata [0x04E51F40..0x04E51FB3]`)
//    Read-only 115-byte twin of `vic_MarkStreamingBit`. In-place rewrite keeps
//    exact 5-byte `.pdata` prolog (`push rsi; sub rsp, 0x20`) and single epilog,
//    inlines `mov rax, [0x764B240]` (eliminating `call 0x4D9EDA0`), and replaces
//    `mov 1; shlx; and; test; setne` with `xor eax, eax; bt ecx, edx; setc al`.
// ---------------------------------------------------------------------------

pub mod streaming_bit_test {
    pub const RVA: usize = 0x04E5_1F40;
    pub const PDATA_BEGIN: u32 = 0x04E5_1F40;
    pub const PDATA_END: u32 = 0x04E5_1FB3;
    pub const PDATA_UNWIND: u32 = 0x067A_0CC4;
    pub const BODY_LEN: usize = (PDATA_END - PDATA_BEGIN) as usize; // 115 bytes

    pub const HELPER_GET_MGR_RVA: usize = 0x04D9_EDA0;
    pub const STREAMING_MGR_PTR_RVA: usize = 0x0764_B240;

    /// Exact 115-byte stock `1.0.2.1` body of `0x4E51F40..0x4E51FB3` (zero TLS reads).
    pub const STOCK_BODY: &[u8; BODY_LEN] = &[
        0x56, 0x48, 0x83, 0xEC, 0x20, 0x89, 0xCE, 0xE8, 0x54, 0xCE, 0xF4, 0xFF, 0x81, 0xE6, 0xFF, 0xFF,
        0xFF, 0x0F, 0x81, 0xFE, 0xFF, 0xFF, 0xFF, 0x0F, 0x74, 0x45, 0x89, 0xF1, 0x48, 0x69, 0xC9, 0xCD,
        0x49, 0x49, 0x10, 0x48, 0x89, 0xCA, 0x48, 0xC1, 0xE9, 0x2A, 0x48, 0xC1, 0xEA, 0x25, 0x44, 0x69,
        0xC2, 0xF7, 0x01, 0x00, 0x00, 0x44, 0x29, 0xC6, 0x4C, 0x8D, 0x04, 0xB6, 0x49, 0xC1, 0xE0, 0x05,
        0x4A, 0x8B, 0x44, 0x00, 0x68, 0x8B, 0x0C, 0x88, 0xB8, 0x01, 0x00, 0x00, 0x00, 0xC4, 0xE2, 0x69,
        0xF7, 0xC0, 0x21, 0xC8, 0x85, 0xC0, 0x0F, 0x95, 0xC0, 0x48, 0x83, 0xC4, 0x20, 0x5E, 0xC3, 0x48,
        0x8B, 0x80, 0x88, 0x76, 0x00, 0x00, 0x8B, 0x80, 0x48, 0x49, 0x10, 0x00, 0x25, 0x00, 0x40, 0x00,
        0x00, 0xEB, 0xE1,
    ];

    /// In-place 115-byte replacement at `0x4E51F40..0x4E51FB3` (verified via `dumpbin /DISASM:BYTES`).
    pub const NEW_BODY: &[u8; BODY_LEN] = &[
        0x56,                                     // push rsi (matches .pdata UWOP_PUSH_NONVOL)
        0x48, 0x83, 0xEC, 0x20,                   // sub rsp, 20h (matches .pdata UWOP_ALLOC_SMALL)
        0x48, 0x8B, 0x05, 0xF4, 0x92, 0x7F, 0x02, // mov rax, [rip+0x027f92f4] (-> 0x764b240)
        0x81, 0xE1, 0xFF, 0xFF, 0xFF, 0x0F,       // and ecx, 0fffffffh
        0x81, 0xF9, 0xFF, 0xFF, 0xFF, 0x0F,       // cmp ecx, 0fffffffh
        0x74, 0x3C,                               // je 0x4e51f96 (sentinel)
        0x89, 0xCE,                               // mov esi, ecx
        0x48, 0x69, 0xC9, 0xCD, 0x49, 0x49, 0x10, // imul rcx, rcx, 104949cdh
        0x48, 0x89, 0xCA,                         // mov rdx, rcx
        0x48, 0xC1, 0xE9, 0x2A,                   // shr rcx, 2ah
        0x48, 0xC1, 0xEA, 0x25,                   // shr rdx, 25h
        0x44, 0x69, 0xC2, 0xF7, 0x01, 0x00, 0x00, // imul r8d, edx, 1f7h
        0x44, 0x29, 0xC6,                         // sub esi, r8d
        0x4C, 0x8D, 0x04, 0xB6,                   // lea r8, [rsi+rsi*4]
        0x49, 0xC1, 0xE0, 0x05,                   // shl r8, 5
        0x4A, 0x8B, 0x44, 0x00, 0x68,             // mov rax, [rax+r8+68h]
        0x8B, 0x0C, 0x88,                         // mov ecx, [rax+rcx*4]
        0x31, 0xC0,                               // xor eax, eax
        0x0F, 0xA3, 0xD1,                         // bt ecx, edx
        0x0F, 0x92, 0xC0,                         // setc al
        0x48, 0x83, 0xC4, 0x20,                   // add rsp, 20h
        0x5E,                                     // pop rsi
        0xC3,                                     // ret
        0x48, 0x8B, 0x80, 0x88, 0x76, 0x00, 0x00, // sentinel: mov rax, [rax+7688h]
        0x8B, 0x80, 0x48, 0x49, 0x10, 0x00,       // mov eax, [rax+104948h]
        0x25, 0x00, 0x40, 0x00, 0x00,             // and eax, 4000h
        0xC1, 0xE8, 0x0E,                         // shr eax, 0eh
        0xEB, 0xE3,                               // jmp 0x4e51f90 (shared epilog)
        0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC,       // int3 padding
    ];
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rvadb::retail_va;

    #[test]
    fn ns4_4c_rvas_and_patch_tables_are_consistent() {
        assert_eq!(retail_va(crit_section_lock::RVA), 0x1_4000_4B40);
        assert_eq!(retail_va(best_axis_select::RVA), 0x1_44DA_09D0);
        assert_eq!(retail_va(streaming_bit_test::RVA), 0x1_44E5_1F40);

        // #1 slice integrity and TLS window preservation.
        assert_eq!(
            &crit_section_lock::STOCK_BODY[crit_section_lock::PATCH_OFF
                ..crit_section_lock::PATCH_OFF + crit_section_lock::PATCH_LEN],
            crit_section_lock::STOCK_PATCH
        );
        // Stock TLS read sits at offset 0x12..0x1B (0x4B52..0x4B5B), well before PATCH_OFF (0x4A).
        assert_eq!(
            &crit_section_lock::STOCK_BODY[0x12..0x1B],
            &[0x65, 0x48, 0x8B, 0x04, 0x25, 0x58, 0x00, 0x00, 0x00]
        );
        assert!(0x1B < crit_section_lock::PATCH_OFF);
        // Verify relative jumps inside #1 NEW_PATCH (signed isize math avoids debug overflow).
        let p = crit_section_lock::NEW_PATCH;
        assert_eq!(
            (crit_section_lock::PATCH_RVA + 14) as isize + (p[13] as i8 as isize),
            0x0000_4BB5
        );
        assert_eq!(
            (crit_section_lock::PATCH_RVA + 22) as isize + (p[21] as i8 as isize),
            0x0000_4BA7
        );
        assert_eq!(
            (crit_section_lock::PATCH_RVA + 29) as isize + (p[28] as i8 as isize),
            0x0000_4BDF
        );
        assert_eq!(
            (crit_section_lock::PATCH_RVA + 35) as isize + (p[34] as i8 as isize),
            0x0000_4B98
        );

        // #4 prologue mask length.
        assert_eq!(best_axis_select::SPEC.prologue_byte_len(), 24);
        assert_eq!(best_axis_select::SPEC.body_len(), 715);

        // #19 RIP-relative load and prolog preservation.
        let b19 = streaming_bit_test::NEW_BODY;
        assert_eq!(&b19[..5], &streaming_bit_test::STOCK_BODY[..5]);
        let disp = i32::from_le_bytes(b19[8..12].try_into().unwrap()) as isize;
        assert_eq!(
            (streaming_bit_test::RVA + 12) as isize + disp,
            streaming_bit_test::STREAMING_MGR_PTR_RVA as isize
        );
        assert_eq!(
            (streaming_bit_test::RVA + 0x1A) as isize + (b19[0x19] as i8 as isize),
            (streaming_bit_test::RVA + 0x56) as isize
        );
        assert_eq!(
            (streaming_bit_test::RVA + 0x6D) as isize + (b19[0x6C] as i8 as isize),
            (streaming_bit_test::RVA + 0x50) as isize
        );
    }
}
