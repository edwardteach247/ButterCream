// The entries of `by_hash::LATCHES_KEPT`: data only, read by the code there (which says what
// an entry means); not part of the translator's identity (`crate::sources`): each
// program's cache key takes what applies to it (`crate::emit::rules_for`).
// Ported from `05-larp-dilih` `eec2485` (`ParkerMcI`, GPL-3.0-or-later, `W12D-3`).
//
// The six ray-traced reflection V-buffer programs translated with host ray queries (`sites`).
// AMD's RDNA 3 D3D12 compiler (`amdxc64.dll+0xe6c340`) crashes when their two post-walk
// loop latches are folded into loop exits (`LARP_LOOP_EXIT`); keeping their latches intact
// on AMD avoids the crash while leaving NVIDIA/Intel untouched.
&[
    0x08e5_0a38_1bf0_a55d, // RaytraceVBuffer_RayBinning_ShaderBinning_Shared
    0x8e5d_070d_8d47_93ea, // RaytraceVBuffer_RayBinning_ShaderBinning_Shared_WithFar
    0x41d9_4341_5588_0e8a, // RaytraceVBuffer_RayBinning_ShaderBinning_Mixed
    0x6d7f_e774_5ab9_c6d8, // RaytraceVBuffer_RayBinning_ShaderBinning_Mixed_WithFar
    0x0fa0_a1fc_b90a_8d21, // RaytraceVBuffer_ShaderBinning
    0x381e_f164_94cc_782d, // RaytraceVBuffer_ShaderBinning_WithFar
]
