//! Retail `1.0.2.1` RVA definitions owned by `larp-gpu` (`NS3-4.4`).
//!
//! All addresses are relative to [`super::RETAIL_1_0_2_1_IMAGE_BASE`] (`0x1_4000_0000`).

// ----- Barriers (`crates/larp-gpu/src/barriers.rs`) -----

/// `gctx_state_code_to_barrier_sync`
pub const GCTX_STATE_CODE_TO_BARRIER_SYNC_RVA: usize = 0x04E3_A780;
/// `gctx_state_code_to_barrier_access`
pub const GCTX_STATE_CODE_TO_BARRIER_ACCESS_RVA: usize = 0x04E3_A820;

// ----- Buffer Objects, Rings & WC Heap (`bufobj.rs`, `bufobj/rings.rs`, `wcheap.rs`) -----

/// `gbuf_create_resource`
pub const GBUF_CREATE_RESOURCE_RVA: usize = 0x0006_DC20;
/// `xmem_alloc_gpu_memory`
pub const XMEM_ALLOC_GPU_MEMORY_RVA: usize = 0x0247_4690;
/// `gbuf_ring_fill`
pub const GBUF_RING_FILL_RVA: usize = 0x0249_59D0;
/// `gbuf_release`
pub const GBUF_RELEASE_RVA: usize = 0x04FA_FDB0;
/// `gbuf_release_parts`
pub const GBUF_RELEASE_PARTS_RVA: usize = 0x04FA_FE10;
/// `gbuf_ring_lock_write`
pub const GBUF_RING_LOCK_WRITE_RVA: usize = 0x0512_1550;
/// `gbuf_ring_lock_write` TLS flags check start
pub const GBUF_RING_LOCK_WRITE_TLS_START_RVA: usize = 0x0512_1579;
/// `gbuf_ring_lock_write` TLS flags check end
pub const GBUF_RING_LOCK_WRITE_TLS_END_RVA: usize = 0x0512_1585;
/// Ring live frame counter (`g_gbuf_ring_live_count`)
pub const GBUF_RING_LIVE_COUNT_RVA: usize = 0x0ABC_E29C;
/// Ring snapshot frame counter pointer (`g_gbuf_ring_snapshot_count_ptr`)
pub const GBUF_RING_SNAPSHOT_COUNT_PTR_RVA: usize = 0x0ABC_E2A8;

// ----- Locks, Copyback & Readbacks (`copyback.rs`, `copyback/readbacks.rs`, `texevents.rs`) -----

/// `gbuf_readback_create`
pub const GBUF_READBACK_CREATE_RVA: usize = 0x01D4_0F90;
/// `tex_unlock`
pub const TEX_UNLOCK_RVA: usize = 0x04E8_ABE0;
/// `tex_lock`
pub const TEX_LOCK_RVA: usize = 0x0512_1690;
/// `tex_lock` Map callsite (`r9 = rsi = lock`)
pub const TEX_LOCK_MAP_CALLSITE_RVA: usize = 0x0512_1863;

// ----- Subrender Recording Context Slots (`cpus.rs`) -----

/// Context-slot 12-bit mask init patch site (`V7-E6b`)
pub const SUBRENDER_CTX_SLOT_INIT_RVA: usize = 0x0247_116E;
/// 12-bit context-slot mask global (`0x0FFF`, slots `0..=11`)
pub const SUBRENDER_CTX_SLOT_MASK_RVA: usize = 0x075E_7EB8;

// ----- Textures, Mips & Colour Ramp (`mips.rs`, `resource.rs`, `rampkeep.rs`, `texevents.rs`) -----

/// `tex_colour_ramp_sample_cpu_q` null-address branch
pub const TEX_COLOUR_RAMP_NULL_CHECK_RVA: usize = 0x0077_A76A;
/// `tex_colour_ramp_sample_cpu_q` format byte (`0x1C`) check
pub const TEX_COLOUR_RAMP_FORMAT_CHECK_RVA: usize = 0x0077_A770;
/// `tex_create_d3d_resource` no-swizzle layout description site
pub const TEX_CREATE_D3D_RESOURCE_NOSWIZZLE_RVA: usize = 0x0193_E066;
/// `tex_mip_commit_levels_q`
pub const TEX_MIP_COMMIT_LEVELS_RVA: usize = 0x043C_4850;
/// `desc_rewrite_texture_srv_mip_range`
pub const DESC_REWRITE_TEXTURE_SRV_MIP_RANGE_RVA: usize = 0x04EC_C510;
/// `desc_rewrite_texture_srv_mip_range` shifted-mip layout site
pub const DESC_REWRITE_TEXTURE_SRV_MIP_SHIFT_RVA: usize = 0x04EC_C6C6;
/// `tex_mip_slot_texture_create_unplaced`
pub const TEX_MIP_SLOT_TEXTURE_CREATE_UNPLACED_RVA: usize = 0x0501_F1A0;
/// `tex_bink_writeback_frame_planes`
pub const TEX_BINK_WRITEBACK_FRAME_PLANES_RVA: usize = 0x0532_F140;
/// `tex_ensure_d3d_resource_at_address`
pub const TEX_ENSURE_D3D_RESOURCE_AT_ADDRESS_RVA: usize = 0x056F_7FC0;

// ----- Regions, Shadow Views & Streamed Pager (`regions.rs`, `shadow.rs`, `streamed.rs`) -----

/// `desc_create_buffer_srv_r16_q`
pub const DESC_CREATE_BUFFER_SRV_R16_RVA: usize = 0x015E_6C70;
/// Write-combined heap `XMemVirtualAlloc` callsite (memtype 2)
pub const XMEM_WC_HEAP_ALLOC_SITE_RVA: usize = 0x01E1_D4D6;
/// `desc_create_buffer_srv_raw_q`
pub const DESC_CREATE_BUFFER_SRV_RAW_RVA: usize = 0x04EC_5A70;
/// `xmem_resource_map_release_q`
pub const XMEM_RESOURCE_MAP_RELEASE_RVA: usize = 0x04F8_EA40;
/// `xmem_stream_free_single_chunk_q`
pub const XMEM_STREAM_FREE_SINGLE_CHUNK_RVA: usize = 0x04F8_EB60;
/// `xmem_pager_writeback_ranges_if_unaliased_q`
pub const XMEM_PAGER_WRITEBACK_RANGES_RVA: usize = 0x050F_75C0;
/// `xmem_aliaspool_reserve_va`
pub const XMEM_ALIASPOOL_RESERVE_VA_RVA: usize = 0x05EB_1FA0;
/// `xmem_pager_cpu_window_A`
pub const XMEM_PAGER_CPU_WINDOW_A_RVA: usize = 0x09E1_DAC0;
/// `xmem_pager_window_size`
pub const XMEM_PAGER_WINDOW_SIZE_RVA: usize = 0x09E1_DAC8;
/// `xmem_pager_gpu_window_B`
pub const XMEM_PAGER_GPU_WINDOW_B_RVA: usize = 0x09E1_DAD0;
