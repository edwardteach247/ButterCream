// The entries of `by_hash::LOOP_LIMITS`: data only, read by the code there (which says what
// an entry means); not part of the translator's identity (`crate::sources`): each
// program's cache key takes what applies to it (`crate::emit::rules_for`).
// Ported from `05-larp-dilih` `feee6b6` (`ParkerMcI`, GPL-3.0-or-later, `W12D-3`).
//
// Compute programs whose own legitimate march bound (10,000 steps, `0x270f`) exceeds the
// default compute loop cap (4,096 = `1 << 12`): raising the guard to the next power of two
// (`1 << 14` = 16,384) lets their own exit test terminate normally while still guarding hangs.
&[
    (0x1369_8681_2880_cead, 1 << 14), // CS_GatherDensityAreaForReadBack
    (0x7c14_19b5_888b_6d38, 1 << 14), // CS_Gather_Classified_4
]
