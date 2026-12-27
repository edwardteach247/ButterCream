// The entries of `by_hash::FOG_TILE_BOUNDS`. From larpcity/larp PR #2998 (GPL-3.0-or-later).
//
// `W22D-3` reconciliation (`72-kittygasm-mogasmic` `e1b4195f2`, `344d95a200f626b7`):
// `72-kittygasm` guarded the same tile-edge overrun at `0x708` using last-pixel scalars `(s64, s65)`
// after relocating the `image_store` coords at `0x6d4..0x6dc`/`0x6f8..0x6fc` to `v[9:10]`. Live BC
// already loads the exact tile-grid dimensions `(s12, s13)` at `0x708`, guards `v0 < s12 && v5 < s13`
// at `0x750` (`FOG_TILE_GUARD`, branching to the same exit `0x7b4`), and fixes the list stride
// `s12 * s13` at `0x798`. Overwriting `0x708` with `72-kittygasm`'s guard would break `0x750` and
// `0x798`, so live BC's `PR #2998` entries are preserved as superseding.
&[
    Code { len: 2240, fnv: 0x344d95a200f626b7, every_host: true, from: 0x708, to: 0x718,
        words: &[
            0xBF88_002A,              // s_cbranch_execz 0x7b4 (same exit, after the last barrier)
            0xF424_0318, 0xFA00_0B90, // s_buffer_load_dwordx2 s[12:13], s[48:51], 0xb90
            0xBF8C_C07F,              // s_waitcnt lgkmcnt(0)
        ],
    },
    Code { len: 2240, fnv: 0x344d95a200f626b7, every_host: true, from: 0x750, to: 0x75c,
        words: FOG_TILE_GUARD,
    },
    Code { len: 2240, fnv: 0x344d95a200f626b7, every_host: true, from: 0x76c, to: 0x780,
        words: &[
            0xD501_0002, 0x0011_0081, // v_cndmask_b32 v2, 1, 0, s4 (fold the list-select XOR)
            0xD76F_0000, 0x0415_2100, // v_lshl_or_b32 v0, v0, 16, v5 (pack x:y)
            0x7E02_0280,              // v_mov_b32 v1, 0 (unused output channel)
        ],
    },
    Code { len: 2240, fnv: 0x344d95a200f626b7, every_host: true, from: 0x798, to: 0x79c,
        words: &[0x9304_0D0C] }, // s_mul_i32 s4, s12, s13 (the list stride)
]
