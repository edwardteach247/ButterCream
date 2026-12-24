// The entries of `by_hash::FIRE_LISTS`: data only, read by the code there (which says what
// an entry means); not part of the translator's identity (`crate::sources`): each
// program's cache key takes what applies to it (`crate::emit::rules_for`).
// Ported from `05-larp-dilih` `feee6b6`/`eec2485` (`ParkerMcI`, GPL-3.0-or-later, `W12D-3`).
&[
    // Each walks the fire volumes' linked list in its only loops that are not counted (title
    // build 1.0.2.1): the next node's low 16 bits are compared with 0xFFFF behind the body,
    // and nothing else but the intensity reaching 1 leaves the loop. Capped at 64 rounds
    // (`FIRE_LIST_ROUNDS`) instead of 4096 to prevent burning-car GPU stalls in Tour-Explosion.
    0x2e92_491c_2ae5_472b, // firevbuffer:CS_EntityFireResolve_Scalarized
    0xf8b9_b39e_20d5_9780, // firevbuffer:CS_EntityFireResolve_Vectorized
    0xda90_3250_b26c_2b55, // firevbuffer_emissive:CS_EntityFireResolve_Scalarized
    0xe906_7a02_d77c_7de4, // firevbuffer_emissive:CS_EntityFireResolve_Vectorized
    0xff8f_e948_b132_510f, // firevbuffer:CS_EntityFireReduceClassification_Scalarized
    0xe5ac_0f57_2b96_838e, // firevbuffer:CS_EntityFireReduceClassification_Vectorized
    0xe99d_19aa_c5b0_bcb4, // smh_modify:CS_CalculateFireVolumes (two walks)
    0x369c_be90_6ea7_2764, // CS_Visibility (W18D-3, Mangrove 557362c2e2, credit Marsietiss: 64-round loop cap vs 4096 TDR)
]
