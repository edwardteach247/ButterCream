use super::*;

fn make_cbv(sx: f32, tx: f32, sy: f32, ty: f32) -> [u8; 32] {
    let mut buf = [0u8; 32];
    buf[0..4].copy_from_slice(&sx.to_le_bytes());
    buf[12..16].copy_from_slice(&tx.to_le_bytes());
    buf[20..24].copy_from_slice(&sy.to_le_bytes());
    buf[28..32].copy_from_slice(&ty.to_le_bytes());
    buf
}

#[test]
fn hud_radar_group_exits_on_top_left_heart_sprite_not_bottom_left_clock() {
    // Bottom-left clock/mouse glyph (ty < 0): stays in radar group.
    let clock = make_cbv(0.08, -0.82, 0.12, -0.78);
    assert!(!should_exit_hud_radar_group(2, &clock));
    // Top-left health heart sprite (tx < -0.1, ty > 0.1, small scale): exits radar group!
    let heart = make_cbv(0.06, -0.88, 0.09, 0.84);
    assert!(should_exit_hud_radar_group(2, &heart));
    // State 0 or 1 never exits via this heuristic.
    assert!(!should_exit_hud_radar_group(0, &heart));
    assert!(!should_exit_hud_radar_group(1, &heart));
    // Fullscreen quad covering top-left corner does not trigger exit.
    let fullscreen = make_cbv(1.0, -0.5, 1.0, 0.5);
    assert!(!should_exit_hud_radar_group(2, &fullscreen));
}

#[test]
fn reflection_rates_and_size_packing_match_lower_reflections_abi() {
    assert_eq!(pack_reflection_rates(7, 7, 7), 0x777);
    assert_eq!(pack_reflection_rates(5, 6, 7), 0x765);
    assert_eq!(parse_reflection_rates(None), 0x777);
    assert_eq!(parse_reflection_rates(Some("5,6,7")), 0x765);
    assert_eq!(parse_reflection_rates(Some("6")), 0x666);
    assert_eq!(parse_reflection_rates(Some("bad")), 0x777);
    assert_eq!(pack_reflection_size(2560, 1440), 2560 | (1440 << 16));
}

#[test]
fn fsr_alpha_blend_state_distinguishes_alpha_from_additive_and_opaque() {
    assert!(!is_fsr_alpha_blend_state(""));
    assert!(!is_fsr_alpha_blend_state("depth true write 1 func 4; blend false src 2 dst 1 op 1 mask 0xf"));
    assert!(!is_fsr_alpha_blend_state("depth true write 0 func 4; blend true src 2 dst 2 op 1 mask 0xf"));
    assert!(is_fsr_alpha_blend_state("depth true write 0 func 4; blend true src 5 dst 6 op 1 mask 0xf"));
}

#[test]
fn sync_packed_shifts_repacks_stale_slots_and_preserves_heap_bytes() {
    use larp_shader::emit::{
        BYTES_IN_HEAP, BYTES_PLACE, SHIFT_STRUCTURE, TABLE_SHIFT_SHIFT, TABLE_STRUCTURE,
    };

    let mut built = Built::default();
    built.word_len = 4;
    // slot 0: dynamic slot 100 with initial shift 4
    // slot 1: dynamic slot 101 with initial shift 0
    // slot 2: BYTES_IN_HEAP with off-16 BYTES_PLACE=2 (8 bytes)
    // slot 3: UNBUILT deferred slot
    let w0_init = 100u32 | (1u32 << TABLE_SHIFT_SHIFT);
    let w1_init = 101u32;
    let w2_heap = BYTES_IN_HEAP | (2u32 << BYTES_PLACE.trailing_zeros()) | 0x42;
    built.words = vec![w0_init, w1_init, w2_heap, 0];
    built.entries = vec![
        0 | ENTRY_CARRIABLE | ENTRY_PACKED_SHIFT,
        1 | ENTRY_CARRIABLE,
        2 | ENTRY_CARRIABLE | ENTRY_BYTES,
        3 | UNBUILT | OWED,
    ];
    built.slot_chunk = 0x1234;
    built.slot_mask = 0x1;
    built.has_packed_shift = true;
    built.shift_epoch = 1;

    // Epoch bumped due to unrelated slot: no words changed, `shift_epoch` advances cleanly.
    let changed = sync_packed_shifts_with(&mut built, 2, |slot| match slot {
        100 => 4,
        101 => 0,
        _ => 0,
    });
    assert!(!changed);
    assert_eq!(built.shift_epoch, 2);
    assert_eq!(built.slot_chunk, 0);
    assert_eq!(built.slot_mask, 0);
    assert!(built.has_packed_shift);
    assert_eq!(built.words[0], w0_init);
    assert_eq!(built.words[2], w2_heap);

    // Slot 100 changes shift 4 -> 12 and slot 101 becomes SHIFT_STRUCTURE.
    let changed2 = sync_packed_shifts_with(&mut built, 3, |slot| match slot {
        100 => 12,
        101 => SHIFT_STRUCTURE,
        _ => 0,
    });
    assert!(changed2);
    assert_eq!(built.shift_epoch, 3);
    assert_eq!(built.words[0], 100u32 | (3u32 << TABLE_SHIFT_SHIFT));
    assert_eq!(built.words[1], 101u32 | TABLE_STRUCTURE);
    assert_eq!(built.words[2], w2_heap);
    assert_ne!(built.entries[0] & ENTRY_PACKED_SHIFT, 0);
    assert_ne!(built.entries[1] & ENTRY_PACKED_SHIFT, 0);
    assert!(built.has_packed_shift);

    // Both return to shift 0 -> `has_packed_shift` clears cleanly.
    let changed3 = sync_packed_shifts_with(&mut built, 4, |_| 0);
    assert!(changed3);
    assert_eq!(built.words[0], 100u32);
    assert_eq!(built.words[1], 101u32);
    assert_eq!(built.entries[0] & ENTRY_PACKED_SHIFT, 0);
    assert_eq!(built.entries[1] & ENTRY_PACKED_SHIFT, 0);
    assert!(!built.has_packed_shift);
}

#[test]
fn null_const_slot_entry_is_carriable_yet_list_owned() {
    let entry = Entry {
        word: 42,
        owed: false,
        lasts: Lasts::List,
        own: Own::None,
        domain: 0,
        list_dynamic: true,
    };
    let packed_e = walked(0, &entry, false, false);
    assert_ne!(packed_e & ENTRY_CARRIABLE, 0, "null_const_slot must carry within the same list");
    assert_ne!(packed_e & ENTRY_LIST_DYNAMIC, 0, "null_const_slot must mark ENTRY_LIST_DYNAMIC");
    assert!(entry_is_list_owned(packed_e), "null_const_slot must prevent cross-list persistent reuse");

    let staged_e = walked(
        0,
        &Entry {
            word: 99,
            owed: false,
            lasts: Lasts::List,
            own: Own::None,
            domain: 1,
            list_dynamic: false,
        },
        false,
        false,
    );
    assert!(!entry_is_list_owned(staged_e), "staged entry remains cross-list reusable");
}

#[test]
fn small_inline_copy_and_zero_helpers_match_std() {
    const SENTINEL32: u32 = 0xDEAD_BEEF;
    const SENTINEL16: u16 = 0xBEEF;
    const SENTINEL64: u64 = 0xDEAD_BEEF_CAFE_BABE;
    for n in 0..=40usize {
        let src: Vec<u32> = (0..n).map(|i| 0x1000_0000 ^ (i as u32).wrapping_mul(0x9E37_79B1)).collect();
        let mut dst = vec![SENTINEL32; n + 2];
        unsafe { copy_u32_seq_inline(src.as_ptr(), dst.as_mut_ptr().add(1), n) };
        assert_eq!(dst[0], SENTINEL32);
        assert_eq!(&dst[1..=n], src.as_slice(), "copy_u32_seq_inline n={n}");
        assert_eq!(dst[n + 1], SENTINEL32);

        let mut z32 = vec![SENTINEL32; n + 2];
        unsafe { zero_u32_inline(z32.as_mut_ptr().add(1), n) };
        assert_eq!(z32[0], SENTINEL32);
        assert!(z32[1..=n].iter().all(|&v| v == 0), "zero_u32_inline n={n}");
        assert_eq!(z32[n + 1], SENTINEL32);

        let mut f32v = vec![SENTINEL32; n + 2];
        fill_u32_inline(&mut f32v[1..=n], 0x1234_5678);
        assert_eq!(f32v[0], SENTINEL32);
        assert!(f32v[1..=n].iter().all(|&v| v == 0x1234_5678), "fill_u32_inline n={n}");
        assert_eq!(f32v[n + 1], SENTINEL32);

        let mut z16 = vec![SENTINEL16; n + 2];
        unsafe { zero_u16_inline(z16.as_mut_ptr().add(1), n) };
        assert_eq!(z16[0], SENTINEL16);
        assert!(z16[1..=n].iter().all(|&v| v == 0), "zero_u16_inline n={n}");
        assert_eq!(z16[n + 1], SENTINEL16);

        let mut z64 = vec![SENTINEL64; n + 2];
        zero_u64_inline(&mut z64[1..=n]);
        assert_eq!(z64[0], SENTINEL64);
        assert!(z64[1..=n].iter().all(|&v| v == 0), "zero_u64_inline n={n}");
        assert_eq!(z64[n + 1], SENTINEL64);
    }
}

#[test]
fn fsr_reactive_capture_only_active_when_amd_fsr_can_run() {
    use crate::dlss::{DITTO, DLSS, DLSS_RR, FSR, OWN, XESS};
    assert!(!fsr_reactive_upscaler_needs_capture(DLSS, true, true));
    assert!(!fsr_reactive_upscaler_needs_capture(DLSS_RR, true, true));
    assert!(!fsr_reactive_upscaler_needs_capture(XESS, false, true));
    assert!(!fsr_reactive_upscaler_needs_capture(DITTO, false, true));
    assert!(!fsr_reactive_upscaler_needs_capture(FSR, true, false));
    assert!(fsr_reactive_upscaler_needs_capture(FSR, true, true));
    assert!(fsr_reactive_upscaler_needs_capture(FSR, false, true));
    // `OWN` only falls back to AMD FSR inside `dlss::create_context` when NGX is absent.
    assert!(!fsr_reactive_upscaler_needs_capture(OWN, true, true));
    assert!(fsr_reactive_upscaler_needs_capture(OWN, false, true));
    assert!(!fsr_reactive_upscaler_needs_capture(OWN, false, false));
}

#[test]
fn omm_ia_input_and_alpha_format_selection_matches_bake_contract() {
    use crate::pipeline::host::Input;
    use crate::rt::omm::bake::UvFormat;
    use windows::Win32::Graphics::Dxgi::Common::*;

    let inputs = [
        Input { slot: 1, offset: 0, format: DXGI_FORMAT_R16G16_UNORM.0 as u32, per_instance: false },
        Input { slot: 0, offset: 12, format: DXGI_FORMAT_R16G16B16A16_SNORM.0 as u32, per_instance: false },
        Input { slot: 0, offset: 0, format: DXGI_FORMAT_R32G32B32_FLOAT.0 as u32, per_instance: false },
        Input { slot: 2, offset: 0, format: DXGI_FORMAT_R32G32_FLOAT.0 as u32, per_instance: true },
    ];
    let (pos, uv, fmt) = omm_pick_ia_inputs(&inputs).expect("pos + uv2");
    assert_eq!((pos.slot, pos.offset), (0, 0));
    assert_eq!((uv.slot, uv.offset, fmt), (1, 0, UvFormat::U16Unorm2));

    // Packed UV0+UV1 fallback when no 2-component UV exists (ignores SNORM tangent).
    let packed = [
        Input { slot: 0, offset: 0, format: DXGI_FORMAT_R32G32B32_FLOAT.0 as u32, per_instance: false },
        Input { slot: 0, offset: 12, format: DXGI_FORMAT_R16G16B16A16_SNORM.0 as u32, per_instance: false },
        Input { slot: 0, offset: 20, format: DXGI_FORMAT_R16G16B16A16_FLOAT.0 as u32, per_instance: false },
    ];
    let (_, uv_p, fmt_p) = omm_pick_ia_inputs(&packed).expect("packed uv4 fallback");
    assert_eq!((uv_p.offset, fmt_p), (20, UvFormat::F16x2));

    // Rejects 2D-only UI inputs with no 3D/4D position.
    let ui = [
        Input { slot: 0, offset: 0, format: DXGI_FORMAT_R32G32_FLOAT.0 as u32, per_instance: false },
        Input { slot: 0, offset: 8, format: DXGI_FORMAT_R32G32_FLOAT.0 as u32, per_instance: false },
    ];
    assert!(omm_pick_ia_inputs(&ui).is_none());

    assert!(omm_format_has_alpha(DXGI_FORMAT_BC1_UNORM));
    assert!(omm_format_has_alpha(DXGI_FORMAT_BC3_UNORM_SRGB));
    assert!(omm_format_has_alpha(DXGI_FORMAT_BC7_UNORM));
    assert!(omm_format_has_alpha(DXGI_FORMAT_R8G8B8A8_UNORM));
    assert!(omm_format_has_alpha(DXGI_FORMAT_A8_UNORM));
    assert!(!omm_format_has_alpha(DXGI_FORMAT_BC5_UNORM));
    assert!(!omm_format_has_alpha(DXGI_FORMAT_BC4_UNORM));
    assert!(!omm_format_has_alpha(DXGI_FORMAT_R8G8_UNORM));
    assert!(!omm_format_has_alpha(DXGI_FORMAT_B8G8R8X8_UNORM));

    let g1 = omm_source_generation(16, 0x1000, 0x2000, 512, 8, 0, 1, 10, 20, 30, false);
    let g2 = omm_source_generation(16, 0x1000, 0x2000, 512, 8, 0, 1, 11, 20, 30, false);
    let g3 = omm_source_generation(16, 0x1000, 0x2000, 512, 8, 0, 1, 10, 20, 30, true);
    assert_ne!(g1, 0);
    assert_ne!(g2, 0);
    assert_ne!(g1, g2);
    assert_ne!(g1, g3);
}

#[test]
fn omm_inspect_buffer_view_and_sampler_clamp_match_mesh_foliage_contract() {
    use windows::Win32::Graphics::Dxgi::Common::*;

    let placed_srv = |base_va: u64, fmt: DXGI_FORMAT, first_elem: u64, num_elems: u32, stride: u32, raw: bool| {
        let mut resource = [0u32; 14];
        resource[0] = D3D12_RESOURCE_DIMENSION_BUFFER.0 as u32;
        let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: fmt,
            ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_SRV {
                    FirstElement: first_elem,
                    NumElements: num_elems,
                    StructureByteStride: stride,
                    Flags: if raw { D3D12_BUFFER_SRV_FLAG_RAW } else { D3D12_BUFFER_SRV_FLAG_NONE },
                },
            },
        };
        let mut words = [0u32; 16];
        // SAFETY: 40-byte copy of `D3D12_SHADER_RESOURCE_VIEW_DESC` into first 10 dwords.
        let src = unsafe { std::slice::from_raw_parts(std::ptr::from_ref(&desc).cast::<u32>(), 10) };
        words[..10].copy_from_slice(src);
        words[10] = base_va as u32;
        words[11] = (base_va >> 32) as u32;
        View::Placed(false, resource, words)
    };

    let base = 0x7000_1000u64;
    assert_eq!(
        omm_inspect_buffer_view(&placed_srv(base, DXGI_FORMAT_R16G16_UNORM, 10, 100, 0, false)),
        Some((base + 40, 400, DXGI_FORMAT_R16G16_UNORM.0 as u32, 4, false))
    );
    assert_eq!(
        omm_inspect_buffer_view(&placed_srv(base, DXGI_FORMAT_UNKNOWN, 2, 64, 12, false)),
        Some((base + 24, 768, DXGI_FORMAT_UNKNOWN.0 as u32, 12, false))
    );
    assert_eq!(
        omm_inspect_buffer_view(&placed_srv(base, DXGI_FORMAT_R32_TYPELESS, 8, 256, 0, true)),
        Some((base + 32, 1024, DXGI_FORMAT_R32_TYPELESS.0 as u32, 4, true))
    );
    assert_eq!(
        omm_inspect_buffer_view(&placed_srv(base, DXGI_FORMAT_R16_UINT, 0, 120, 0, false)),
        Some((base, 240, DXGI_FORMAT_R16_UINT.0 as u32, 2, false))
    );

    // Sampler clamp preference: CLAMP-only => true; any WRAP or none => false.
    // CANONICAL_SAMPLERS[0] has AddressU/V = 3 (CLAMP); [1] has AddressU/V = 1 (WRAP).
    assert!(omm_ps_prefers_clamp(&[], 1 << 0, &[]));
    assert!(!omm_ps_prefers_clamp(&[], 1 << 1, &[]));
    assert!(!omm_ps_prefers_clamp(&[], (1 << 0) | (1 << 1), &[]));
    assert!(omm_ps_prefers_clamp(&[], 0, &[3, 3]));
    assert!(!omm_ps_prefers_clamp(&[], 0, &[3, 1]));
    assert!(!omm_ps_prefers_clamp(&[], 0, &[]));
}

#[test]
fn workgraph_cull_mesh_bridge_gate_skips_when_off_or_ineligible() {
    // Eligible only when all preconditions hold.
    assert!(should_try_workgraph_cull_mesh_bridge(true, 1, true, 12, 12, true, true, false));
    assert!(should_try_workgraph_cull_mesh_bridge(true, 1, true, 12, 64, true, true, false));
    // `LARP_WORK_GRAPHS=off` (`workgraphs_ready == false`): never runs or emits barriers.
    assert!(!should_try_workgraph_cull_mesh_bridge(true, 1, true, 12, 64, false, true, false));
    assert!(!should_try_workgraph_cull_mesh_bridge(false, 1, true, 12, 64, true, true, false));
    assert!(!should_try_workgraph_cull_mesh_bridge(true, 2, true, 12, 64, true, true, false));
    assert!(!should_try_workgraph_cull_mesh_bridge(true, 1, false, 12, 64, true, true, false));
    assert!(!should_try_workgraph_cull_mesh_bridge(true, 1, true, 16, 64, true, true, false));
    assert!(!should_try_workgraph_cull_mesh_bridge(true, 1, true, 12, 8, true, true, false));
    assert!(!should_try_workgraph_cull_mesh_bridge(true, 1, true, 12, 64, true, false, false));
    assert!(!should_try_workgraph_cull_mesh_bridge(true, 1, true, 12, 64, true, true, true));
}

#[test]
fn workgraph_cull_mesh_draw_gate_strictly_gated_on_mesh_nodes_ready() {
    assert!(should_try_workgraph_cull_mesh_draw(true, true, 0x1000, 0x2000, 8));
    assert!(!should_try_workgraph_cull_mesh_draw(false, true, 0x1000, 0x2000, 8));
    assert!(!should_try_workgraph_cull_mesh_draw(true, false, 0x1000, 0x2000, 8));
    assert!(!should_try_workgraph_cull_mesh_draw(true, true, 0, 0x2000, 8));
    assert!(!should_try_workgraph_cull_mesh_draw(true, true, 0x1000, 0, 8));
    assert!(!should_try_workgraph_cull_mesh_draw(true, true, 0x1000, 0x2000, 0));
}

#[test]
fn ia_dedup_flag_defaults_on_and_rejects_off_words() {
    assert!(ia_dedup_for(None));
    assert!(ia_dedup_for(Some("1")));
    assert!(ia_dedup_for(Some("on")));
    assert!(ia_dedup_for(Some("true")));
    assert!(ia_dedup_for(Some("yes")));
    assert!(!ia_dedup_for(Some("0")));
    assert!(!ia_dedup_for(Some("off")));
    assert!(!ia_dedup_for(Some("FALSE")));
    assert!(!ia_dedup_for(Some(" no ")));
}

#[test]
fn host_ia_mirror_dedups_and_invalidates_cleanly() {
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R16_UINT, DXGI_FORMAT_R32_UINT};
    let vb0 = D3D12_VERTEX_BUFFER_VIEW { BufferLocation: 0x1000, SizeInBytes: 64, StrideInBytes: 16 };
    let vb0_alt = D3D12_VERTEX_BUFFER_VIEW { BufferLocation: 0x1000, SizeInBytes: 64, StrideInBytes: 32 };
    let vb1 = D3D12_VERTEX_BUFFER_VIEW { BufferLocation: 0x2000, SizeInBytes: 128, StrideInBytes: 8 };
    let ib0 = D3D12_INDEX_BUFFER_VIEW { BufferLocation: 0x3000, SizeInBytes: 32, Format: DXGI_FORMAT_R16_UINT };
    let ib1 = D3D12_INDEX_BUFFER_VIEW { BufferLocation: 0x3000, SizeInBytes: 32, Format: DXGI_FORMAT_R32_UINT };

    let mut m = HostIaMirror::default();
    assert!(m.need_vb(1, &[vb0]));
    assert!(!m.need_vb(1, &[vb0]));
    assert!(m.need_ib(1, &ib0));
    assert!(!m.need_ib(1, &ib0));

    // Stride or format changes re-emit.
    assert!(m.need_vb(1, &[vb0_alt]));
    assert!(!m.need_vb(1, &[vb0_alt]));
    assert!(m.need_ib(1, &ib1));
    assert!(!m.need_ib(1, &ib1));

    // Growing active VB range re-emits, then shrinking to an identical prefix stays deduped.
    assert!(m.need_vb(1, &[vb0_alt, vb1]));
    assert!(!m.need_vb(1, &[vb0_alt, vb1]));
    assert!(!m.need_vb(1, &[vb0_alt]));

    // Selective invalidation preserves the other binding.
    m.forget_vb();
    assert!(m.need_vb(1, &[vb0_alt]));
    assert!(!m.need_ib(1, &ib1));
    m.forget_ib();
    assert!(!m.need_vb(1, &[vb0_alt]));
    assert!(m.need_ib(1, &ib1));

    // Full forget and host-list ID switch invalidate both.
    m.forget();
    assert!(m.need_vb(1, &[vb0]));
    assert!(m.need_ib(1, &ib0));
    assert!(m.need_vb(2, &[vb0]));
    assert!(m.need_ib(2, &ib0));
    assert!(!m.need_vb(2, &[vb0]));
    assert!(!m.need_ib(2, &ib0));

    // Simple 1-argument `ExecuteIndirect` (DRAW 0, INDEXED 1, DISPATCH 2, MESH 10)
    // takes no vertex/index buffer view arguments and must preserve IA cache.
    for kind in [0u32, 1, 2, 10] {
        assert!(!simple_indirect_invalidates_ia_cache(kind));
        m.after_simple_indirect(kind);
        assert!(!m.need_vb(2, &[vb0]));
        assert!(!m.need_ib(2, &ib0));
    }
}

#[test]
fn blackwell_dof_barrier_requires_native_windows_blackwell() {
    assert!(blackwell_dof_barrier_for(true, false));
    assert!(!blackwell_dof_barrier_for(true, true));
    assert!(!blackwell_dof_barrier_for(false, false));
    assert!(!blackwell_dof_barrier_for(false, true));
}

#[test]
fn seen_epoch_and_wrap_coherency() {
    let mut seen = Seen::default();
    seen.live = 1;
    seen.list = 10;

    // Untouched slot misses cleanly without allocating a page.
    assert_eq!(seen.named_and_ready(5, ResourceType::Srv), (false, None));
    assert_eq!(seen.alloc_pages, 0);

    let n1 = 5usize;
    let n2 = 5usize + (1 << (SEEN_PAGE_SHIFT + 3));
    assert_ne!(n1 >> SEEN_PAGE_SHIFT, n2 >> SEEN_PAGE_SHIFT);

    seen.mark_named(n1, false);
    assert_eq!(seen.named_and_ready(n1, ResourceType::Srv), (true, None));
    seen.made_ready_fast(n1, Steady::Read);
    assert_eq!(seen.named_and_ready(n1, ResourceType::Srv), (true, Some(Lasts::Counts)));
    assert_eq!(seen.named_and_ready(n1, ResourceType::Uav), (true, None));

    seen.mark_named_and_ready(n2, true, Some(Steady::Texture));
    assert_eq!(seen.named_and_ready(n2, ResourceType::Srv), (true, Some(Lasts::Counts)));
    assert_eq!(seen.named_and_ready(n2, ResourceType::Uav), (true, None));
    assert_eq!(seen.named_and_ready(n1, ResourceType::Srv), (true, Some(Lasts::Counts)));

    // Upgrade `n1` via `made_ready_fast(Held { writes: true })` and verify both SRV & UAV.
    seen.made_ready_fast(n1, Steady::Held { writes: true });
    assert_eq!(seen.named_and_ready(n1, ResourceType::Srv), (true, Some(Lasts::List)));
    assert_eq!(seen.named_and_ready(n1, ResourceType::Uav), (true, Some(Lasts::List)));

    // Buffer refresh invalidates `Steady::Read` (`buf_epoch`), including across `BUF_EPOCH_MASK` wrap.
    let n_read = 100usize;
    seen.mark_named_and_ready(n_read, false, Some(Steady::Read));
    assert_eq!(seen.named_and_ready(n_read, ResourceType::Srv), (true, Some(Lasts::Counts)));
    seen.refreshes_clear_cold(1);
    assert_eq!(seen.named_and_ready(n_read, ResourceType::Srv), (true, None));
    assert_eq!(seen.named_and_ready(n1, ResourceType::Srv), (true, Some(Lasts::List)));

    seen.buf_epoch = BUF_EPOCH_MASK;
    seen.made_ready_fast(n_read, Steady::Read);
    assert_eq!(seen.named_and_ready(n_read, ResourceType::Srv), (true, Some(Lasts::Counts)));
    seen.refreshes_clear_cold(2);
    assert_eq!(seen.buf_epoch, 1);
    assert_eq!(seen.named_and_ready(n_read, ResourceType::Srv), (true, None));

    // Texture writes invalidate `Steady::Texture` (including wrap) without touching `ListTexture` or `Object`.
    let n_list_tex = 101usize;
    let n_obj = 102usize;
    seen.mark_named_and_ready(n_list_tex, true, Some(Steady::ListTexture));
    seen.mark_named_and_ready(n_obj, false, Some(Steady::Object));
    seen.tex_epoch = u16::MAX;
    seen.made_ready_fast(n2, Steady::Texture);
    assert_eq!(seen.named_and_ready(n2, ResourceType::Srv), (true, Some(Lasts::Counts)));
    seen.textures_clear_cold(1);
    assert_eq!(seen.tex_epoch, 1);
    assert_eq!(seen.named_and_ready(n2, ResourceType::Srv), (true, None));
    assert_eq!(seen.named_and_ready(n_list_tex, ResourceType::Srv), (true, Some(Lasts::List)));
    assert_eq!(seen.named_and_ready(n_obj, ResourceType::Srv), (true, Some(Lasts::Opening)));

    // Object lock invalidates `Steady::Object` (including wrap) without touching texture `aux_gen`.
    seen.made_ready_fast(n2, Steady::Texture);
    seen.obj_epoch = u16::MAX;
    seen.made_ready_fast(n_obj, Steady::Object);
    assert_eq!(seen.named_and_ready(n_obj, ResourceType::Srv), (true, Some(Lasts::Opening)));
    seen.objects_clear_cold(1);
    assert_eq!(seen.obj_epoch, 1);
    assert_eq!(seen.named_and_ready(n_obj, ResourceType::Srv), (true, None));
    assert_eq!(seen.named_and_ready(n2, ResourceType::Srv), (true, Some(Lasts::Counts)));

    // Normal `clear()` bumps `live_epoch` in O(1).
    seen.clear();
    seen.live = 2;
    assert_eq!(seen.named_and_ready(n1, ResourceType::Srv), (false, None));
    assert_eq!(seen.named_and_ready(n2, ResourceType::Srv), (false, None));
    assert_eq!(seen.named_and_ready(n_list_tex, ResourceType::Srv), (false, None));

    // `live_epoch` wrap past `LIVE_EPOCH_MASK` zeroes pages cleanly.
    seen.live_epoch = LIVE_EPOCH_MASK;
    seen.mark_named_and_ready(n1, false, Some(Steady::Held { writes: false }));
    assert_eq!(seen.named_and_ready(n1, ResourceType::Srv), (true, Some(Lasts::List)));
    seen.clear();
    assert_eq!(seen.live_epoch, 1);
    assert_eq!(seen.named_and_ready(n1, ResourceType::Srv), (false, None));
}

#[test]
fn batch_rect_expand_records_covers_draw_and_indexed_strides() {
    const DRAW: u32 = 0;
    const INDEXED: u32 = 1;
    const DISPATCH: u32 = 2;

    // Standard 16B and padded 20B..=64B (4B-aligned) DRAW records batch up to 128.
    assert_eq!(batch_rect_expand_records(DRAW, 16, 1, false, true, 16 * 10), 10);
    assert_eq!(batch_rect_expand_records(DRAW, 32, 1, false, true, 32 * 200), 128);
    assert_eq!(batch_rect_expand_records(DRAW, 64, 1, false, true, 64 * 4), 4);
    // INDEXED 20B records batch up to 128.
    assert_eq!(batch_rect_expand_records(INDEXED, 20, 1, false, true, 20 * 12), 12);
    assert_eq!(batch_rect_expand_records(INDEXED, 20, 1, false, true, 20 * 300), 128);
    // Unsupported strides, kinds, count buffers, CPU-owned buffers, max > 1, or < 2 records stay unbatched.
    assert_eq!(batch_rect_expand_records(DRAW, 12, 1, false, true, 12 * 10), 1);
    assert_eq!(batch_rect_expand_records(DRAW, 18, 1, false, true, 18 * 10), 1);
    assert_eq!(batch_rect_expand_records(DRAW, 68, 1, false, true, 68 * 10), 1);
    assert_eq!(batch_rect_expand_records(INDEXED, 24, 1, false, true, 24 * 10), 1);
    assert_eq!(batch_rect_expand_records(DISPATCH, 16, 1, false, true, 16 * 10), 1);
    assert_eq!(batch_rect_expand_records(DRAW, 16, 1, true, true, 16 * 10), 1);
    assert_eq!(batch_rect_expand_records(DRAW, 16, 1, false, false, 16 * 10), 1);
    assert_eq!(batch_rect_expand_records(DRAW, 16, 4, false, true, 16 * 10), 4);
    assert_eq!(batch_rect_expand_records(DRAW, 16, 1, false, true, 16), 1);
}

#[test]
fn heap_mirror_reclaim_unclaimed_tickets_avoids_blocking_on_idle_helpers() {
    let shared = std::sync::Arc::new(HeapMirrorShared {
        dispatch: std::sync::Mutex::new(HeapMirrorDispatch { epoch: 1, tickets: 3 }),
        work_cv: std::sync::Condvar::new(),
        done_lock: std::sync::Mutex::new(()),
        done_cv: std::sync::Condvar::new(),
        active_helpers: std::sync::atomic::AtomicUsize::new(3),
        job: std::cell::UnsafeCell::new(HeapMirrorJob {
            heap: std::ptr::null(),
            host: std::ptr::null(),
            slots_ptr: std::ptr::null(),
            slots_len: 0,
            chunk: 128,
            out_ptr: std::ptr::null_mut(),
            next: std::sync::atomic::AtomicUsize::new(0),
        }),
    });

    // Case 1: all 3 helpers never woke up -> caller reclaims all 3 tickets and returns immediately.
    reclaim_and_wait_helpers(&shared);
    assert_eq!(shared.active_helpers.load(Ordering::Acquire), 0);
    assert_eq!(shared.dispatch.lock().unwrap().tickets, 0);

    // Case 2: 3 woken, 1 claimed and still running, 2 still sleeping -> reclaims 2, waits for 1.
    {
        let mut g = shared.dispatch.lock().unwrap();
        g.epoch = 2;
        g.tickets = 2; // 1 helper already decremented `tickets` from 3 to 2
    }
    shared.active_helpers.store(3, Ordering::Release);
    let shared_worker = std::sync::Arc::clone(&shared);
    let worker = std::thread::spawn(move || {
        std::thread::sleep(std::time::Duration::from_millis(5));
        if shared_worker.active_helpers.fetch_sub(1, Ordering::AcqRel) == 1 {
            let _done = shared_worker.done_lock.lock().unwrap();
            shared_worker.done_cv.notify_one();
        }
    });
    reclaim_and_wait_helpers(&shared);
    worker.join().unwrap();
    assert_eq!(shared.active_helpers.load(Ordering::Acquire), 0);
    assert_eq!(shared.dispatch.lock().unwrap().tickets, 0);
}

#[test]
fn stale_watch_bool_cache_conflict_free_beyond_32_interleaved_ranges() {
    let mut backing = crate::host::FastMap::default();
    let mut cache = StaleWatchBoolCache::new(&mut backing);
    let mut calls = 0usize;
    // 64 distinct watches spaced by 64 KiB (exceeds old 32-entry direct-mapped cache)
    // queried in interleaved rounds plus consecutive duplicates for the MRU fast path.
    for _round in 0..5 {
        for i in 0..64u64 {
            let from = 0x1_0000_0000u64 + (i << 16);
            let to = from + 0x1000;
            let expected = (i & 1) == 0;
            let got1 = cache.get_or_compute(from, to, |_, _| {
                calls += 1;
                expected
            });
            let got2 = cache.get_or_compute(from, to, |_, _| {
                calls += 1;
                !expected
            });
            assert_eq!(got1, expected);
            assert_eq!(got2, expected);
        }
    }
    assert_eq!(calls, 64, "every unique watch range must be computed exactly once");
}

#[test]
fn rrspec_find_triplet_covers_named_indexed_mixed_and_rejects_incomplete_or_readonly() {
    let uav_tex = |r: usize| View::Unordered(r, 0, None);
    let srv_tex = |r: usize| View::Shader(r, None);
    let is_uav = |v: &View| matches!(v, View::Unordered(r, _, _) if *r != 0);
    let uav_res = |v: &View| match v {
        View::Unordered(r, _, _) => Some(*r),
        _ => None,
    };
    let mut lookups = 0usize;

    // 1. Missing entry in bitmask skips `view_at` entirely (0 descriptor reads).
    let incomplete_bits = [(1u64 << 17) | (1u64 << 18)];
    let miss = rrspec_find_triplet(
        "cs",
        3,
        &incomplete_bits,
        [0, 5, 20, u32::MAX],
        |_| {
            lookups += 1;
            Some(uav_tex(0x1000))
        },
        is_uav,
    );
    assert!(miss.is_none());
    assert_eq!(lookups, 0, "incomplete triplet mask must perform zero descriptor lookups");

    // 2. Full named_bits hit reads ONLY entries 17..=19 and returns exact stack triplet.
    let full_bits = [(1u64 << 17) | (1u64 << 18) | (1u64 << 19)];
    let mut seen_entries = Vec::new();
    let hit = rrspec_find_triplet(
        "cs",
        4,
        &full_bits,
        std::iter::empty(),
        |k| {
            seen_entries.push(k);
            Some(uav_tex(0x2000 + k as usize))
        },
        is_uav,
    )
    .expect("named triplet hit");
    assert_eq!(seen_entries, vec![17, 18, 19]);
    assert_eq!(hit.each_ref().map(|tv| (tv.slot, tv.entry)), [(4, 17), (4, 18), (4, 19)]);
    assert_eq!(uav_res(&hit[1].view), Some(0x2000 + 18));

    // 3. Mixed named_bits + dynamic indexed entry completes triplet.
    let mixed = rrspec_find_triplet(
        "cs",
        2,
        &[(1u64 << 17) | (1u64 << 19)],
        [99, 18, 20],
        |k| Some(uav_tex(0x3000 + k as usize)),
        is_uav,
    )
    .expect("mixed named + indexed triplet hit");
    assert_eq!(uav_res(&mixed[1].view), Some(0x3000 + 18));

    // 4. All-indexed triplet (empty named_bits) succeeds cleanly.
    let indexed_only = rrspec_find_triplet(
        "cs",
        1,
        &[],
        [19, 17, 18],
        |k| Some(uav_tex(0x4000 + k as usize)),
        is_uav,
    )
    .expect("indexed-only triplet hit");
    assert_eq!(uav_res(&indexed_only[1].view), Some(0x4000 + 18));

    // 5. Read-only SRV or missing view at any of 17..=19 rejects cleanly.
    let ro_reject = rrspec_find_triplet(
        "cs",
        4,
        &full_bits,
        std::iter::empty(),
        |k| Some(if k == 18 { srv_tex(0x5018) } else { uav_tex(0x5000 + k as usize) }),
        is_uav,
    );
    assert!(ro_reject.is_none());
    let missing_reject = rrspec_find_triplet(
        "cs",
        4,
        &full_bits,
        std::iter::empty(),
        |k| (k != 19).then(|| uav_tex(0x6000 + k as usize)),
        is_uav,
    );
    assert!(missing_reject.is_none());
}

#[test]
fn direct_groups_clamp_and_overflow_safe_split_loop() {
    const PART: u32 = crate::indirect::PART;
    const EXT_1D: u32 = 16_777_215;

    // Legacy 65535 ceiling matches `63-sixseven fb10fca` across all axes.
    for split in [false, true] {
        assert_eq!(direct_groups([0, 4, PART], split, PART), [0, 4, PART]);
        for axis in 0..3 {
            let mut requested = [1; 3];
            requested[axis] = u32::MAX;
            let mut expected = [1; 3];
            expected[axis] = if split && axis == 0 { u32::MAX } else { PART };
            assert_eq!(direct_groups(requested, split, PART), expected);
        }
    }
    assert_eq!(direct_groups([PART + 1; 3], true, PART), [PART + 1, PART, PART]);

    // Extended 1D dispatch limit (`D3D12_OPTIONS22.Max1DDispatchSize`) is preserved ONLY
    // when `dy == 1 && dz == 1`; 2D/3D unsplit dispatches clamp X to 65535.
    assert_eq!(direct_groups([100_000, 1, 1], false, EXT_1D), [100_000, 1, 1]);
    assert_eq!(direct_groups([u32::MAX, 1, 1], false, EXT_1D), [EXT_1D, 1, 1]);
    assert_eq!(direct_groups([100_000, 2, 1], false, EXT_1D), [PART, 2, 1]);
    assert_eq!(direct_groups([100_000, 1, 2], false, EXT_1D), [PART, 1, 2]);
    assert_eq!(direct_groups([100_000, PART + 9, 1], true, EXT_1D), [100_000, PART, 1]);
    // A degenerate max_1d_x < PART never shrinks below 65535.
    assert_eq!(direct_groups([PART, 1, 1], false, 0), [PART, 1, 1]);

    // Overflow-safe split loop: exact partition for small/medium counts and `u32::MAX`.
    let mut parts = Vec::new();
    for_each_dispatch_x_part(PART * 2 + 17, |b, c| parts.push((b, c)));
    assert_eq!(parts, vec![(0, PART), (PART, PART), (PART * 2, 17)]);

    let mut total = 0u64;
    let mut next_base = 0u64;
    let mut chunks = 0u64;
    for_each_dispatch_x_part(u32::MAX, |base, count| {
        assert_eq!(u64::from(base), next_base);
        assert!(count >= 1 && count <= PART);
        next_base += u64::from(count);
        total += u64::from(count);
        chunks += 1;
    });
    assert_eq!(total, u64::from(u32::MAX));
    assert_eq!(next_base, u64::from(u32::MAX));
    assert_eq!(chunks, u64::from(u32::MAX).div_ceil(u64::from(PART)));
}

#[test]
fn rt_drop_clear_bits_formats_layouts_and_per_frame_suppression() {
    use windows::Win32::Graphics::Dxgi::Common::*;

    // 1. Directional-light distant shadow traces clear entry 10 to 255 on 1-channel 16/32-bit
    //    formats; all other programs, entries, and multi-channel formats clear to 0.
    assert_eq!(rt_drop_clear_bits("6d7fe7745ab9c6d8", 10, DXGI_FORMAT_R32_UINT), 0);
    assert_eq!(rt_drop_clear_bits("a1b20bc47e3c9597", 10, DXGI_FORMAT_R32_UINT), 255);
    assert_eq!(rt_drop_clear_bits("17829ac71aab4e8d", 10, DXGI_FORMAT_R16_UINT), 255);
    assert_eq!(rt_drop_clear_bits("e8c962358d862e3f", 10, DXGI_FORMAT_R32_FLOAT), 255);
    assert_eq!(rt_drop_clear_bits("afeea48bbb9913ad", 10, DXGI_FORMAT_R16_SINT), 255);
    assert_eq!(rt_drop_clear_bits("e8c962358d862e3f", 11, DXGI_FORMAT_R32_UINT), 0);
    assert_eq!(rt_drop_clear_bits("afeea48bbb9913ad", 10, DXGI_FORMAT_R8G8B8A8_UNORM), 0);

    // 2. UAV texture compatibility checks (dimensions, flags, sRGB->linear, typeless, depth, MSAA).
    let tex2d = |fmt: DXGI_FORMAT, flags: D3D12_RESOURCE_FLAGS, samples: u32| D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Format: fmt,
        Flags: flags,
        SampleDesc: DXGI_SAMPLE_DESC { Count: samples, Quality: 0 },
        ..Default::default()
    };
    let uav2d = |fmt: DXGI_FORMAT| D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: fmt,
        ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
        ..Default::default()
    };
    let allow_uav = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;

    // Valid RGBA8 UAV with sRGB view format normalizes to linear UNORM.
    let mut srgb_view = uav2d(DXGI_FORMAT_R8G8B8A8_UNORM_SRGB);
    assert!(rt_drop_uav_fits_desc(&tex2d(DXGI_FORMAT_R8G8B8A8_TYPELESS, allow_uav, 1), Some(&mut srgb_view), |_| true));
    assert_eq!(srgb_view.Format, DXGI_FORMAT_R8G8B8A8_UNORM);

    // Missing ALLOW_UNORDERED_ACCESS, MSAA, typed depth, typeless null-desc, buffer dim, cross-family reject.
    assert!(!rt_drop_uav_fits_desc(&tex2d(DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_NONE, 1), None, |_| true));
    assert!(!rt_drop_uav_fits_desc(&tex2d(DXGI_FORMAT_R8G8B8A8_UNORM, allow_uav, 4), None, |_| true));
    assert!(!rt_drop_uav_fits_desc(&tex2d(DXGI_FORMAT_D32_FLOAT, allow_uav, 1), None, |_| true));
    assert!(!rt_drop_uav_fits_desc(&tex2d(DXGI_FORMAT_R32_TYPELESS, allow_uav, 1), None, |_| true));
    let mut cross = uav2d(DXGI_FORMAT_R16G16B16A16_FLOAT);
    assert!(!rt_drop_uav_fits_desc(&tex2d(DXGI_FORMAT_R8G8B8A8_TYPELESS, allow_uav, 1), Some(&mut cross), |_| true));
    let mut buf_uav = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: DXGI_FORMAT_R32_UINT,
        ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
        ..Default::default()
    };
    assert!(!rt_drop_uav_fits_desc(&tex2d(DXGI_FORMAT_R32_UINT, allow_uav, 1), Some(&mut buf_uav), |_| true));
    // Unsupported typed UAV store rejects cleanly.
    assert!(!rt_drop_uav_fits_desc(&tex2d(DXGI_FORMAT_R8G8B8A8_UNORM, allow_uav, 1), None, |_| false));

    // 3. Barrier layout filter accepts Direct/Compute UAV, COMMON, and UNDEFINED; rejects SRV/RTV/COPY_SOURCE.
    assert!(rt_drop_clear_layout_ok(D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS.0 as u32));
    assert!(rt_drop_clear_layout_ok(D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_UNORDERED_ACCESS.0 as u32));
    assert!(rt_drop_clear_layout_ok(D3D12_BARRIER_LAYOUT_COMMON.0 as u32));
    assert!(rt_drop_clear_layout_ok(D3D12_BARRIER_LAYOUT_UNDEFINED.0 as u32));
    assert!(!rt_drop_clear_layout_ok(D3D12_BARRIER_LAYOUT_SHADER_RESOURCE.0 as u32));
    assert!(!rt_drop_clear_layout_ok(D3D12_BARRIER_LAYOUT_RENDER_TARGET.0 as u32));
    assert!(!rt_drop_clear_layout_ok(D3D12_BARRIER_LAYOUT_COPY_SOURCE.0 as u32));

    // 4. Per-frame suppression: a program that ran in frame N is not cleared if dropped later in frame N,
    //    but becomes clearable again on frame N+1 (and frame 0 never suppresses).
    let mut ran = Vec::new();
    let prog = 0xA1B2_0BC4_7E3C_9597u64;
    assert!(rt_drop_clear_is_due_in(&ran, prog, 0));
    assert!(rt_drop_clear_is_due_in(&ran, prog, 42));
    rt_drop_clear_note_ran_in(&mut ran, prog, 42);
    assert!(!rt_drop_clear_is_due_in(&ran, prog, 42));
    assert!(rt_drop_clear_is_due_in(&ran, prog, 43));
    assert!(rt_drop_clear_is_due_in(&ran, prog ^ 1, 42));
    rt_drop_clear_note_ran_in(&mut ran, prog, 43);
    assert_eq!(ran.len(), 1, "updating existing program reuses slot");
    assert!(!rt_drop_clear_is_due_in(&ran, prog, 43));

    // 5. Eligibility: explicit/RDNA2 HW-RT-off without EmptyFallback (`false, true`) clears
    //    UAV outputs to lit neutral values; pre-init (`false, false`) remains `Drop`.
    assert!(rt_drop_clear_eligible(false, true));
    assert!(!rt_drop_clear_eligible(false, false));
    assert!(rt_drop_clear_eligible(true, false));
    assert!(rt_drop_clear_eligible(true, true));

    // 6. Unmade reason totals aggregate all 5 split counters cleanly.
    let unmade = RtDropUnmade {
        view: 2,
        twin: 3,
        bad_layout: 5,
        bad_desc: 7,
        out_of_texture: 11,
    };
    assert_eq!(unmade.total(), 28);
    assert_eq!(RtDropUnmade::view_only(4).total(), 4);
    assert_eq!(RtDropUnmade::default().total(), 0);

    // 7. Checkerboard shadow trace (`559d9f0184e15fe3`) clears entries 10 & 11 to 255 on
    //    R8/R16/R32 single-channel formats; entry 12 stays 0.
    assert_eq!(rt_drop_clear_bits("559d9f0184e15fe3", 10, DXGI_FORMAT_R8_UINT), 255);
    assert_eq!(rt_drop_clear_bits("559d9f0184e15fe3", 11, DXGI_FORMAT_R8_UNORM), 255);
    assert_eq!(rt_drop_clear_bits("559d9f0184e15fe3", 10, DXGI_FORMAT_R16_UINT), 255);
    assert_eq!(rt_drop_clear_bits("559d9f0184e15fe3", 11, DXGI_FORMAT_R32_UINT), 255);
    assert_eq!(rt_drop_clear_bits("559d9f0184e15fe3", 12, DXGI_FORMAT_R8_UINT), 0);
    // `6d7fe7745ab9c6d8`: k=18 (preserves .yzw) & k=20 (read-only) skipped; k=19 clears 0xFFFF.
    assert!(rt_drop_skip_texture("6d7fe7745ab9c6d8", 18, DXGI_FORMAT_R16_UINT));
    assert!(rt_drop_skip_texture("6d7fe7745ab9c6d8", 20, DXGI_FORMAT_R32_UINT));
    assert!(!rt_drop_skip_texture("6d7fe7745ab9c6d8", 17, DXGI_FORMAT_R32_UINT));
    assert!(!rt_drop_skip_texture("6d7fe7745ab9c6d8", 19, DXGI_FORMAT_R16_UINT));
    assert!(rt_drop_skip_texture("6d7fe7745ab9c6d8", 19, DXGI_FORMAT_R8G8B8A8_UNORM));
    assert_eq!(rt_drop_clear_bits("6d7fe7745ab9c6d8", 19, DXGI_FORMAT_R16_UINT), 0xFFFF);
    assert_eq!(rt_drop_clear_bits("6d7fe7745ab9c6d8", 19, DXGI_FORMAT_R32_UINT), 0xFFFF);

    // 8. Non-UAV layout transitions: SRV / COPY_SOURCE / GENERIC_READ transition cleanly and
    //    restore; depth/stencil layouts and direct-only layouts on compute queues stay rejected.
    let srv_t = rt_drop_clear_layout_transition(
        D3D12_BARRIER_LAYOUT_SHADER_RESOURCE.0 as u32,
        false,
    )
    .expect("SHADER_RESOURCE transitions on direct queue");
    assert_eq!(srv_t.original_layout, D3D12_BARRIER_LAYOUT_SHADER_RESOURCE);
    assert_eq!(srv_t.uav_layout, D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS);
    assert_eq!(srv_t.layout_access, D3D12_BARRIER_ACCESS_SHADER_RESOURCE);
    let copy_t = rt_drop_clear_layout_transition(
        D3D12_BARRIER_LAYOUT_COPY_SOURCE.0 as u32,
        true,
    )
    .expect("COPY_SOURCE transitions on compute queue");
    assert_eq!(copy_t.original_layout, D3D12_BARRIER_LAYOUT_COPY_SOURCE);
    assert_eq!(copy_t.uav_layout, D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_UNORDERED_ACCESS);
    assert_eq!(copy_t.layout_access, D3D12_BARRIER_ACCESS_COPY_SOURCE);
    assert!(rt_drop_clear_layout_transition(
        D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_SHADER_RESOURCE.0 as u32,
        false,
    )
    .is_some());
    assert!(rt_drop_clear_layout_transition(
        D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_SHADER_RESOURCE.0 as u32,
        true,
    )
    .is_none());
    assert!(rt_drop_clear_layout_transition(
        D3D12_BARRIER_LAYOUT_RENDER_TARGET.0 as u32,
        true,
    )
    .is_none());
    assert!(rt_drop_clear_layout_transition(
        D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE.0 as u32,
        false,
    )
    .is_none());
    assert!(rt_drop_clear_layout_transition(
        D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_READ.0 as u32,
        false,
    )
    .is_none());

    // 9. Buffer-UAV miss-value lookup & safe element clamping (`5.0.3`, `#28`).
    assert_eq!(rt_drop_buffer_clear_bits("f607780aa8e502d0", 6), Some(0x3F00_0000));
    assert_eq!(rt_drop_buffer_clear_bits("f607780aa8e502d0", 5), None);
    assert_eq!(rt_drop_buffer_clear_bits("32ed072b9f845048", 2), Some(0x7F7F_FFFF));
    assert_eq!(rt_drop_buffer_clear_bits("32ed072b9f845048", 0), None);
    assert_eq!(rt_drop_buffer_clear_bits("f22a76fcb967ee59", 8), None);
    assert_eq!(rt_drop_buffer_clear_bits("6d7fe7745ab9c6d8", 11), None);
    assert_eq!(rt_drop_buffer_clear_bits("0873f80dd84a3c5c", 8), None);
    assert_eq!(rt_drop_buffer_uav_elements(0, 64, 64), Some((0, 16)));
    assert_eq!(rt_drop_buffer_uav_elements(16, 100, 48), Some((4, 8)));
    assert_eq!(rt_drop_buffer_uav_elements(0, 11, 64), Some((0, 2)));
    assert_eq!(rt_drop_buffer_uav_elements(2, 16, 64), None);
    assert_eq!(rt_drop_buffer_uav_elements(64, 16, 64), None);
    assert_eq!(rt_drop_buffer_uav_elements(0, 3, 64), None);
}

#[test]
fn v5_d4_mirror_range_fresh_fast_path_and_overflow_fallback() {
    let ring = crate::descriptor::mirror::MirrorDirtyRing::new();
    let e0 = ring.epoch();
    // Unchanged heap -> O(1) 1-load clean.
    assert!(mirror_range_fresh(&ring, 128, 128, 32, e0));
    // Empty/out-of-heap span (saved_count == 0) defers to existing checks.
    assert!(mirror_range_fresh(&ring, 128, 0, 0, e0));
    // Mismatched base slot -> dirty.
    assert!(!mirror_range_fresh(&ring, 192, 128, 32, e0));

    // Disjoint 64-slot block mutation -> clean via block_gen.
    ring.record_dirty(512);
    assert!(mirror_range_fresh(&ring, 128, 128, 32, e0));

    // Same 64-slot block sibling outside [128..160) -> clean via exact ring scan.
    ring.record_dirty(165);
    assert!(mirror_range_fresh(&ring, 128, 128, 32, e0));

    // In-range slot mutation -> dirty (forces safe fallback).
    ring.record_dirty(140);
    assert!(!mirror_range_fresh(&ring, 128, 128, 32, e0));

    // After advancing epoch, clean again.
    let e1 = ring.epoch();
    assert!(mirror_range_fresh(&ring, 128, 128, 32, e1));

    // Ring wrap/overflow (> RING_LEN mutations) touching our block -> safe fallback!
    for i in 0..(crate::descriptor::mirror::RING_LEN as u32 + 8) {
        ring.record_dirty(160 + (i & 15));
    }
    assert!(!mirror_range_fresh(&ring, 128, 128, 32, e1));
    // Untouched distant block still verifies clean via block_gen.
    assert!(mirror_range_fresh(&ring, 8192, 8192, 32, e1));
}

#[test]
fn v5_d3_stage_mdei_run_splits_multi_source_and_coalesces_plan() {
    let mut batch = crate::indirect::PassGatherBatch::new();
    let buf_raws = [0x1000usize, 0x2000usize];
    let entries = [(0u16, 0u64), (0, 20), (1, 64), (0, 40)];
    let prefixes = [1u32, 2, 3, 4, 5, 6, 7, 8];
    let mut scratch = Vec::new();
    assert!(stage_mdei_run_into_pass_batch(
        &mut batch,
        7,
        0x9000,
        256,
        8,
        2,
        5,
        &buf_raws,
        &entries,
        &prefixes,
        &mut scratch,
    ));
    assert_eq!(batch.run_count(), 3);
    assert_eq!(batch.job_count(), 4);
    let plan = batch.build_plan(false).expect("plan");
    // Both runs from src 0x1000 coalesce into 1 dispatch; src 0x2000 gets 1 dispatch.
    assert_eq!(plan.dispatches.len(), 2);
    assert_eq!(plan.total_jobs, 4);
    assert_eq!(plan.pre_barriers.len(), 3); // 2 src + 1 dst
    assert_eq!(plan.post_barriers.len(), 1); // 1 dst
}

#[test]
fn v6_e2_pass_hoist_mode_parsing_and_hazard_latch_semantics() {
    assert_eq!(parse_pass_hoist_mode(false, None), PassHoistMode::Off);
    assert_eq!(parse_pass_hoist_mode(false, Some("1")), PassHoistMode::Off);
    assert_eq!(parse_pass_hoist_mode(true, Some("0")), PassHoistMode::Off);
    assert_eq!(parse_pass_hoist_mode(true, Some("off")), PassHoistMode::Off);
    assert_eq!(parse_pass_hoist_mode(true, Some("FALSE")), PassHoistMode::Off);
    assert_eq!(parse_pass_hoist_mode(true, Some("no")), PassHoistMode::Off);
    assert_eq!(parse_pass_hoist_mode(true, Some("legacy")), PassHoistMode::Legacy);
    assert_eq!(parse_pass_hoist_mode(true, Some("LEGACY")), PassHoistMode::Legacy);
    assert_eq!(parse_pass_hoist_mode(true, Some("multirun")), PassHoistMode::MultiRun);
    assert_eq!(parse_pass_hoist_mode(true, Some("MULTI")), PassHoistMode::MultiRun);
    assert_eq!(parse_pass_hoist_mode(true, Some("prepass")), PassHoistMode::PrePass);
    assert_eq!(parse_pass_hoist_mode(true, Some("PRE")), PassHoistMode::PrePass);
    assert_eq!(parse_pass_hoist_mode(true, None), PassHoistMode::PrePass);
    assert_eq!(parse_pass_hoist_mode(true, Some("1")), PassHoistMode::PrePass);

    // `MultiRun` keeps `pass_has_drawn` open across non-UAV draws; latches only on UAV/store writes.
    assert!(!pass_hoist_should_latch_drawn(PassHoistMode::MultiRun, false));
    assert!(pass_hoist_should_latch_drawn(PassHoistMode::MultiRun, true));
    // `PrePass`, `Legacy`, and `Off` latch on Draw #0 regardless of UAV writes so
    // ZERO mid-pass `Gfx -> Compute -> Gfx` switches can fire after Draw #0.
    assert!(pass_hoist_should_latch_drawn(PassHoistMode::PrePass, false));
    assert!(pass_hoist_should_latch_drawn(PassHoistMode::PrePass, true));
    assert!(pass_hoist_should_latch_drawn(PassHoistMode::Legacy, false));
    assert!(pass_hoist_should_latch_drawn(PassHoistMode::Legacy, true));
    assert!(pass_hoist_should_latch_drawn(PassHoistMode::Off, false));

    // Epoch boundary gate: `u64::MAX` arms on first draw; same epoch stays open; bumped epoch blocks.
    assert!(pass_hoist_epoch_allows(u64::MAX, 42, false));
    assert!(pass_hoist_epoch_allows(42, 42, false));
    assert!(!pass_hoist_epoch_allows(42, 43, false));
    assert!(!pass_hoist_epoch_allows(42, 42, true));
    assert!(!pass_hoist_epoch_allows(u64::MAX, 42, true));
}

#[test]
fn v6_e2_pass_gather_batch_accumulates_multi_pso_runs_without_wipe_or_midpass_hazard() {
    let mut batch = crate::indirect::PassGatherBatch::new();
    let mut scratch = Vec::new();
    let buf_raws_a = [0x1000usize];
    let entries_a = [(0u16, 0u64), (0, 20)];
    let prefixes_a = [1u32, 2, 3, 4];

    // PSO A run at epoch 7 -> dst offset 0 (2 draws * 8 dw * 4 B = 64 B).
    assert!(stage_mdei_run_into_pass_batch(
        &mut batch,
        7,
        0x9000,
        0,
        8,
        2,
        5,
        &buf_raws_a,
        &entries_a,
        &prefixes_a,
        &mut scratch,
    ));
    assert_eq!(batch.run_count(), 1);
    assert_eq!(batch.job_count(), 2);

    // PSO B run at same epoch 7 -> dst offset 256 (disjoint), same src 0x1000.
    // MUST accumulate (NOT wipe PSO A's run!).
    let entries_b = [(0u16, 64u64), (0, 84), (0, 104)];
    let prefixes_b = [11u32, 12, 13, 14, 15, 16];
    assert!(stage_mdei_run_into_pass_batch(
        &mut batch,
        7,
        0x9000,
        256,
        8,
        2,
        5,
        &buf_raws_a,
        &entries_b,
        &prefixes_b,
        &mut scratch,
    ));
    assert_eq!(batch.run_count(), 2);
    assert_eq!(batch.job_count(), 5);

    // PSO C run at same epoch 7 reading a second src 0x2000 -> dst offset 512.
    let buf_raws_c = [0x2000usize];
    let entries_c = [(0u16, 32u64)];
    let prefixes_c = [21u32, 22];
    assert!(stage_mdei_run_into_pass_batch(
        &mut batch,
        7,
        0x9000,
        512,
        8,
        2,
        5,
        &buf_raws_c,
        &entries_c,
        &prefixes_c,
        &mut scratch,
    ));
    assert_eq!(batch.run_count(), 3);
    assert_eq!(batch.job_count(), 6);

    // Mid-pass write (src_write_epoch 8 > pass_boundary_epoch 7) MUST be rejected
    // WITHOUT wiping the 3 already-accumulated valid runs!
    assert!(!stage_mdei_run_into_pass_batch_with_epoch(
        &mut batch,
        7,
        8,
        0x9000,
        768,
        8,
        2,
        5,
        &buf_raws_c,
        &entries_c,
        &prefixes_c,
        &mut scratch,
        false,
    ));
    assert_eq!(batch.run_count(), 3);
    assert_eq!(batch.job_count(), 6);

    // Overlapping destination range MUST be rejected without wiping prior runs.
    assert!(!stage_mdei_run_into_pass_batch_with_epoch(
        &mut batch,
        7,
        7,
        0x9000,
        260,
        8,
        2,
        5,
        &buf_raws_c,
        &entries_c,
        &prefixes_c,
        &mut scratch,
        false,
    ));
    assert_eq!(batch.run_count(), 3);
    assert_eq!(batch.job_count(), 6);

    // Coalesced plan emits ONE dispatch for src 0x1000 (PSO A + PSO B = 5 jobs)
    // and ONE dispatch for src 0x2000 (PSO C = 1 job), with deduplicated barriers.
    let plan = batch.build_plan(false).expect("plan");
    assert_eq!(plan.total_jobs, 6);
    assert_eq!(plan.dispatches.len(), 2);
    assert_eq!(plan.pre_barriers.len(), 3); // 2 src + 1 dst
    assert_eq!(plan.post_barriers.len(), 1); // 1 dst
    assert_eq!(plan.dispatches[0].job_count, 5);
    assert_eq!(plan.dispatches[1].job_count, 1);

    // Legacy mode (`reset_per_run = true`) reproduces old wipe-per-run behavior for A/B.
    assert!(stage_mdei_run_into_pass_batch_with_epoch(
        &mut batch,
        7,
        7,
        0x9000,
        1024,
        8,
        2,
        5,
        &buf_raws_c,
        &entries_c,
        &prefixes_c,
        &mut scratch,
        true,
    ));
    assert_eq!(batch.run_count(), 1);
    assert_eq!(batch.job_count(), 1);
}

#[test]
fn v6_e2_prepass_hoist_coalesces_multi_pso_before_draw0_and_forbids_midpass_switch() {
    #[derive(Debug, PartialEq, Eq)]
    enum Ev {
        GatherBatch { runs: usize, jobs: u32, dispatches: usize },
        ExecDraw { pso: usize, n: u32 },
        FallbackPlain { pso: usize },
    }

    let mut batch = crate::indirect::PassGatherBatch::new();
    let mut scratch = Vec::new();
    let mut staged: Vec<(usize, u32)> = Vec::new();
    let mut events: Vec<Ev> = Vec::new();
    let mut pass_has_drawn = false;
    let epoch = 11u64;
    let mode = PassHoistMode::PrePass;

    let flush_prepass = |batch: &mut crate::indirect::PassGatherBatch,
                         staged: &mut Vec<(usize, u32)>,
                         pass_has_drawn: &mut bool,
                         events: &mut Vec<Ev>| {
        if staged.is_empty() {
            return;
        }
        let plan = batch.build_plan(false).expect("prepass gather plan");
        events.push(Ev::GatherBatch {
            runs: batch.run_count(),
            jobs: plan.total_jobs,
            dispatches: plan.dispatches.len(),
        });
        for (pso, n) in staged.drain(..) {
            events.push(Ev::ExecDraw { pso, n });
        }
        batch.clear();
        *pass_has_drawn = pass_hoist_should_latch_drawn(mode, false);
    };

    // Stage 3 distinct PSOs while strictly pre-pass (`!pass_has_drawn`).
    let runs: [(usize, &[usize], &[(u16, u64)], &[u32], u64); 3] = [
        (0xA000, &[0x1000], &[(0, 0), (0, 20)], &[1, 2, 3, 4], 0),
        (0xB000, &[0x1000], &[(0, 64), (0, 84), (0, 104)], &[5, 6, 7, 8, 9, 10], 256),
        (0xC000, &[0x2000], &[(0, 32), (0, 52)], &[11, 12, 13, 14], 512),
    ];
    for (pso, bufs, entries, prefixes, dst_off) in runs {
        assert!(pass_hoist_epoch_allows(epoch, epoch, pass_has_drawn));
        assert!(stage_mdei_run_into_pass_batch(
            &mut batch, epoch, 0x9000, dst_off, 8, 2, 5, bufs, entries, prefixes, &mut scratch,
        ));
        staged.push((pso, entries.len() as u32));
    }
    // Flush strictly before Draw #0.
    flush_prepass(&mut batch, &mut staged, &mut pass_has_drawn, &mut events);
    assert!(pass_has_drawn, "PrePass MUST latch pass_has_drawn after flushing Draw #0..#K");

    // Post-Draw #0 hazardous indirect PSO D MUST NOT hoist mid-pass.
    assert!(!pass_hoist_epoch_allows(epoch, epoch, pass_has_drawn));
    events.push(Ev::FallbackPlain { pso: 0xD000 });

    assert_eq!(
        events,
        vec![
            Ev::GatherBatch { runs: 3, jobs: 7, dispatches: 2 },
            Ev::ExecDraw { pso: 0xA000, n: 2 },
            Ev::ExecDraw { pso: 0xB000, n: 3 },
            Ev::ExecDraw { pso: 0xC000, n: 2 },
            Ev::FallbackPlain { pso: 0xD000 },
        ]
    );
    // Verify ZERO `GatherBatch` events occur after the first `ExecDraw` (Draw #0).
    let first_draw = events.iter().position(|e| matches!(e, Ev::ExecDraw { .. })).unwrap();
    assert!(!events[first_draw + 1..].iter().any(|e| matches!(e, Ev::GatherBatch { .. })));
}

#[test]
fn v6_e2_can_defer_prepass_matches_snapshot_prepass_entry() {
    let assert_equiv = |s: &State| {
        let can = s.can_defer_prepass_state(1, s.mdei_run.pso_raw, s.mdei_run.root_raw);
        let snap = s.snapshot_prepass_entry(0xCAFE, 0xBEEF, 0, 2, 1, false, false, 0).is_some();
        if can {
            assert!(snap, "can_defer_prepass_state accepted state rejected by snapshot_prepass_entry");
        }
    };

    // Baseline valid state with inline constants.
    let mut s = State::default();
    s.mdei_run.list_id = 1;
    s.mdei_run.pso_raw = 0x1000;
    s.mdei_run.root_raw = 0x2000;
    s.sent.kinds[0][3] = Arg::Constants as u8;
    s.sent.const_slot[0][3] = 0;
    s.sent.inline_consts[0][0].len = 4;
    assert!(s.can_defer_prepass_state(1, s.mdei_run.pso_raw, s.mdei_run.root_raw));
    assert!(s.snapshot_prepass_entry(0xCAFE, 0xBEEF, 0, 2, 1, false, false, 0).is_some());

    // Zero PSO / root rejected by both.
    s.mdei_run.pso_raw = 0;
    assert!(!s.can_defer_prepass_state(1, s.mdei_run.pso_raw, s.mdei_run.root_raw));
    assert!(s.snapshot_prepass_entry(0xCAFE, 0xBEEF, 0, 2, 1, false, false, 0).is_none());
    s.mdei_run.pso_raw = 0x1000;
    s.mdei_run.root_raw = 0;
    assert!(!s.can_defer_prepass_state(1, s.mdei_run.pso_raw, s.mdei_run.root_raw));
    assert!(s.snapshot_prepass_entry(0xCAFE, 0xBEEF, 0, 2, 1, false, false, 0).is_none());
    s.mdei_run.root_raw = 0x2000;

    // `Arg::Constants` with missing `const_slot` (`u8::MAX`) and no spilled words rejected by both.
    s.sent.const_slot[0][3] = u8::MAX;
    assert!(!s.can_defer_prepass_state(1, s.mdei_run.pso_raw, s.mdei_run.root_raw));
    assert_eq!(
        s.prepass_defer_reject_reason(1, s.mdei_run.pso_raw, s.mdei_run.root_raw),
        Some(crate::indirect::CornerPrepassReject::StateWords)
    );
    assert_equiv(&s);

    // Spilled `Arg::Constants` (`>24` dwords or `>4` constant slots) IS accepted and snapshotted.
    s.sent.words[0].resize_with(4, Vec::new);
    s.sent.words[0][3] = (0..28u32).collect();
    assert!(s.can_defer_prepass_state(1, s.mdei_run.pso_raw, s.mdei_run.root_raw));
    let spilled = s
        .snapshot_prepass_entry(0xCAFE, 0xBEEF, 0, 2, 1, false, false, 0)
        .expect("spilled constants accepted");
    assert_eq!(
        spilled.root_args[0].spill_words.as_deref(),
        Some((0..28u32).collect::<Vec<_>>().as_slice())
    );
    assert_eq!(spilled.root_args[0].const_len, 0);
    s.sent.words[0].clear();

    // `Arg::Constants` with out-of-range `const_slot` rejected by both.
    s.sent.const_slot[0][3] = SENT_CONST_SLOTS as u8;
    assert!(!s.can_defer_prepass_state(1, s.mdei_run.pso_raw, s.mdei_run.root_raw));
    assert_eq!(
        s.prepass_defer_reject_reason(1, s.mdei_run.pso_raw, s.mdei_run.root_raw),
        Some(crate::indirect::CornerPrepassReject::StateWords)
    );
    assert_equiv(&s);

    // `Arg::Constants` exceeding `SENT_WORDS_INLINE` rejected by both.
    s.sent.const_slot[0][3] = 0;
    s.sent.inline_consts[0][0].len = (SENT_WORDS_INLINE + 1) as u8;
    assert!(!s.can_defer_prepass_state(1, s.mdei_run.pso_raw, s.mdei_run.root_raw));
    assert_equiv(&s);
    s.sent.inline_consts[0][0].len = 4;

    // Stale cleared `(0, 0)` left by `Sent::begin(false)` in `sent.extra[0]` and stale
    // `sent.words[0]` on an inactive param MUST NOT block PrePass!
    s.sent.extra[0].push((0, 0));
    assert!(s.can_defer_prepass_state(1, s.mdei_run.pso_raw, s.mdei_run.root_raw));
    // Live root param `>= SENT_INLINE` IS rejected with `StateExtra`.
    s.sent.extra[0][0] = (Arg::Srv as u8, 0x1234);
    assert!(!s.can_defer_prepass_state(1, s.mdei_run.pso_raw, s.mdei_run.root_raw));
    assert_eq!(
        s.prepass_defer_reject_reason(1, s.mdei_run.pso_raw, s.mdei_run.root_raw),
        Some(crate::indirect::CornerPrepassReject::StateExtra)
    );
    assert_equiv(&s);
    s.sent.extra[0].clear();

    s.sent.words[0].push(vec![1]);
    assert!(s.can_defer_prepass_state(1, s.mdei_run.pso_raw, s.mdei_run.root_raw));
    s.sent.words[0].clear();

    // Viewport / scissor accept >4 (e.g. 6 cascades and full D3D12 max 16), reject 17.
    s.viewports.resize(6, D3D12_VIEWPORT { TopLeftX: 3.0, ..Default::default() });
    s.scissors.resize(6, RECT { left: 1, top: 2, right: 3, bottom: 4 });
    assert!(s.can_defer_prepass_state(1, s.mdei_run.pso_raw, s.mdei_run.root_raw));
    let vp6 = s
        .snapshot_prepass_entry(0xCAFE, 0xBEEF, 0, 2, 1, false, false, 0)
        .expect("6 viewports/scissors accepted");
    assert_eq!(vp6.viewport_len, 6);
    assert_eq!(vp6.scissor_len, 6);
    assert_eq!(vp6.viewports[5].TopLeftX, 3.0);
    assert_eq!(vp6.scissors[5].right, 3);

    s.viewports.resize(PREPASS_MAX_VIEWPORTS + 1, D3D12_VIEWPORT::default());
    assert!(!s.can_defer_prepass_state(1, s.mdei_run.pso_raw, s.mdei_run.root_raw));
    assert_eq!(
        s.prepass_defer_reject_reason(1, s.mdei_run.pso_raw, s.mdei_run.root_raw),
        Some(crate::indirect::CornerPrepassReject::StateVpSc)
    );
    assert_equiv(&s);
    s.viewports.clear();

    s.scissors.resize(PREPASS_MAX_SCISSORS + 1, RECT::default());
    assert!(!s.can_defer_prepass_state(1, s.mdei_run.pso_raw, s.mdei_run.root_raw));
    assert_eq!(
        s.prepass_defer_reject_reason(1, s.mdei_run.pso_raw, s.mdei_run.root_raw),
        Some(crate::indirect::CornerPrepassReject::StateVpSc)
    );
    assert_equiv(&s);
    s.scissors.clear();

    // `depth_bounds` and `shading_rate` are now snapshotted cleanly instead of blocking PrePass.
    s.depth_bounds = Some([0.1, 0.9]);
    s.shading_rate = Some((5, Some([1, 2])));
    assert!(s.can_defer_prepass_state(1, s.mdei_run.pso_raw, s.mdei_run.root_raw));
    let ff_entry = s
        .snapshot_prepass_entry(0xCAFE, 0xBEEF, 0, 2, 1, false, false, 384)
        .expect("depth_bounds + shading_rate accepted");
    assert_eq!(ff_entry.depth_bounds, Some([0.1, 0.9]));
    assert_eq!(ff_entry.shading_rate, Some((5, Some([1, 2]))));
    assert!(ff_entry.vrs_bound.is_none());
    s.depth_bounds = None;
    s.shading_rate = None;

    // Already-flushed `shading_rate_image` is accepted; un-flushed `FF_SHADING_RATE_IMG` is rejected.
    s.shading_rate_image = 0x5555;
    assert!(s.can_defer_prepass_state(1, s.mdei_run.pso_raw, s.mdei_run.root_raw));
    s.ff_dirty |= FF_SHADING_RATE_IMG;
    assert!(!s.can_defer_prepass_state(1, s.mdei_run.pso_raw, s.mdei_run.root_raw));
    assert_eq!(
        s.prepass_defer_reject_reason(1, s.mdei_run.pso_raw, s.mdei_run.root_raw),
        Some(crate::indirect::CornerPrepassReject::StateVrsDirty)
    );
    assert_equiv(&s);
    s.ff_dirty &= !FF_SHADING_RATE_IMG;
    s.shading_rate_image = 0;

    // Non-empty `prepass_queue` rejects heap/list mismatch and full queue (64 runs).
    let mut q = PrepassMdeiQueue {
        list_id: 1,
        heaps: HeapPair([0x11, 0x22]),
        entries: Vec::new(),
    };
    let entry = s
        .snapshot_prepass_entry(0xCAFE, 0xBEEF, 0, 2, 1, false, false, 0)
        .expect("baseline entry");
    q.entries.push(entry);
    s.host_heaps = HeapPair([0x11, 0x22]);
    s.heaps = HeapPair([0x11, 0x22]);
    s.prepass_queue = Some(Box::new(q));
    assert!(s.can_defer_prepass_state(1, s.mdei_run.pso_raw, s.mdei_run.root_raw));
    assert!(!s.can_defer_prepass_state(2, s.mdei_run.pso_raw, s.mdei_run.root_raw));
    assert_eq!(
        s.prepass_defer_reject_reason(2, s.mdei_run.pso_raw, s.mdei_run.root_raw),
        Some(crate::indirect::CornerPrepassReject::StateQueue)
    );
    s.heaps = HeapPair([0x33, 0x22]);
    assert!(!s.can_defer_prepass_state(1, s.mdei_run.pso_raw, s.mdei_run.root_raw));
    s.heaps = HeapPair([0x11, 0x22]);
    s.host_heaps = HeapPair([0x33, 0x22]);
    assert!(!s.can_defer_prepass_state(1, s.mdei_run.pso_raw, s.mdei_run.root_raw));
    s.host_heaps = HeapPair([0x11, 0x22]);
    assert_eq!(PREPASS_MAX_RUNS, 64);
    while s.prepass_queue.as_ref().unwrap().entries.len() < PREPASS_MAX_RUNS {
        let e = s
            .snapshot_prepass_entry(0xCAFE, 0xBEEF, 0, 2, 1, false, false, 0)
            .unwrap();
        s.prepass_queue.as_mut().unwrap().entries.push(e);
    }
    assert!(!s.can_defer_prepass_state(1, s.mdei_run.pso_raw, s.mdei_run.root_raw));
    assert_eq!(
        s.prepass_defer_reject_reason(1, s.mdei_run.pso_raw, s.mdei_run.root_raw),
        Some(crate::indirect::CornerPrepassReject::StateQueue)
    );
}

#[test]
fn c7_prepass_dispatch_flush_and_epoch_invalidation_ordering() {
    // Compute dispatch with `window_visibility_barrier` MUST flush `prepass_queue`
    // (never `OnlyRun`!) so staged graphics draws cannot run after the compute dispatch.
    assert_eq!(
        classify_append_fallback_flush(true, true, PassHoistMode::PrePass, true, true, false, false, true, false),
        PreMdeiFlush::RunAndPrepass
    );
    // Any regular compute dispatch flushes everything (`All`).
    assert_eq!(
        classify_append_fallback_flush(true, false, PassHoistMode::PrePass, true, true, false, false, true, false),
        PreMdeiFlush::All
    );
    // Consecutive eligible PrePass graphics runs preserve `prepass_queue` (`OnlyRun`).
    assert_eq!(
        classify_append_fallback_flush(false, false, PassHoistMode::PrePass, true, true, false, false, true, false),
        PreMdeiFlush::OnlyRun
    );
    // Graphics run that writes UAV or arrives after Draw #0 flushes everything (`All`).
    assert_eq!(
        classify_append_fallback_flush(false, false, PassHoistMode::PrePass, true, true, false, true, true, false),
        PreMdeiFlush::All
    );
    assert_eq!(
        classify_append_fallback_flush(false, false, PassHoistMode::PrePass, true, true, true, false, true, false),
        PreMdeiFlush::All
    );

    // `pass_boundary_epoch != u64::MAX` closes `CornerVs` PrePass as soon as `indirect_epoch` bumps.
    assert!(corner_prepass_allowed(true, PassHoistMode::PrePass, 10, 10, false, false, false));
    assert!(!corner_prepass_allowed(true, PassHoistMode::PrePass, 10, 11, false, false, false));
    assert!(!pass_hoist_epoch_allows(10, 11, false));
}

#[test]
fn v6_e2_prepass_queue_preserves_staged_entries_on_guard_and_capacity_reject() {
    // Immediate non-deferred stage or epoch/legacy reset must never bypass or wipe staged entries.
    assert!(prepass_guard_allows_immediate_stage(false, false, true, true, 1, 2));
    assert!(prepass_guard_allows_immediate_stage(true, true, false, false, 1, 7));
    assert!(prepass_guard_allows_immediate_stage(true, true, false, true, 7, 7));
    assert!(!prepass_guard_allows_immediate_stage(true, false, false, true, 7, 7));
    assert!(!prepass_guard_allows_immediate_stage(true, true, true, true, 7, 7));
    assert!(!prepass_guard_allows_immediate_stage(true, true, false, true, 7, 8));

    // Failed staging on overlapping dst (same contract as CapacityExceeded in `push_run`)
    // leaves already-staged `batch` runs and `prepass_queue` entries completely intact.
    let mut batch = crate::indirect::PassGatherBatch::new();
    let mut scratch = Vec::new();
    let bufs = [0x1000usize];
    let entries_a = [(0u16, 0u64), (0, 20)];
    let prefixes_a = [1u32, 2, 3, 4];
    assert!(stage_mdei_run_into_pass_batch(
        &mut batch, 9, 0x9000, 0, 8, 2, 5, &bufs, &entries_a, &prefixes_a, &mut scratch,
    ));
    assert_eq!(batch.run_count(), 1);
    assert_eq!(batch.job_count(), 2);

    // Second run hits rejection (overlap on dst_off 0); batch must retain run 1 verbatim.
    assert!(!stage_mdei_run_into_pass_batch(
        &mut batch, 9, 0x9000, 0, 8, 2, 5, &bufs, &entries_a, &prefixes_a, &mut scratch,
    ));
    assert_eq!(batch.run_count(), 1);
    assert_eq!(batch.job_count(), 2);
    let plan = batch.build_plan(false).expect("prior batch still valid");
    assert_eq!(plan.total_jobs, 2);

    // Unflushed `SetTargets` clears `prepass_queue` — documenting why `encode.rs::SetTargets`
    // (and `list.rs::set_targets`) must flush pending MDEI before calling `set_targets_resolved`.
    let mut s = State::default();
    s.mdei_run.pso_raw = 0x1000;
    s.mdei_run.root_raw = 0x2000;
    let e = s
        .snapshot_prepass_entry(0xCAFE, 0x9000, 0, 2, 1, false, false, 0)
        .expect("entry");
    s.prepass_queue = Some(Box::new(PrepassMdeiQueue {
        list_id: 1,
        heaps: HeapPair([0, 0]),
        entries: vec![e],
    }));
    s.mdei_run.prepass_pending = true;
    assert!(s.has_pending_mdei());
    assert_eq!(s.prepass_queue.as_ref().unwrap().entries.len(), 1);
    s.set_targets_resolved(&[0x1000], 0, &[], None);
    assert!(!s.has_pending_mdei());
    assert!(s.prepass_queue.as_ref().unwrap().entries.is_empty());
}

#[test]
fn ultrawide_bink_pillarbox_geometry_and_yuv_signature() {
    assert_eq!(centred_16_9_viewport((3440.0, 1440.0)), Some((440.0, 2560.0)));
    assert_eq!(centred_16_9_viewport((5120.0, 1440.0)), Some((1280.0, 2560.0)));
    assert_eq!(centred_16_9_viewport((2560.0, 1440.0)), None);
    assert_eq!(centred_16_9_viewport((3840.0, 2160.0)), None);

    // 3-plane 1080p YUV (padded to 1088) matches Bink movie draw.
    assert!(srvs_look_like_bink_movie(&[
        (1920, 1088, 61),
        (960, 544, 61),
        (960, 544, 61),
    ]));
    // NV12 16:9 video matches.
    assert!(srvs_look_like_bink_movie(&[(1920, 1080, 103)]));
    // Single RGBA UI quad does NOT match.
    assert!(!srvs_look_like_bink_movie(&[(3440, 1440, 28)]));
    assert!(!srvs_look_like_bink_movie(&[(1920, 1080, 28)]));

    // Quiet frame detection tracks per-frame draw counts cleanly.
    QUIET_FRAME_SEEN.store(u64::MAX, Ordering::Relaxed);
    QUIET_DRAWS_AT_START.store(0, Ordering::Relaxed);
    LAST_FRAME_DRAWS.store(u64::MAX, Ordering::Relaxed);
    assert!(!is_quiet_frame());
    note_draw_frame(100, 5000);
    note_draw_frame(101, 5024);
    assert!(is_quiet_frame());
    note_draw_frame(102, 14_024);
    assert!(!is_quiet_frame());
}

#[test]
fn parts_cover_every_group_once_within_host_limit() {
    const PART: u32 = crate::indirect::PART;
    assert_eq!(parts(0).count(), 0);
    assert_eq!(parts(1).collect::<Vec<_>>(), [(0, 1)]);
    assert_eq!(parts(PART).collect::<Vec<_>>(), [(0, PART)]);
    assert_eq!(parts(PART + 1).collect::<Vec<_>>(), [(0, PART), (PART, 1)]);
    assert_eq!(
        parts(140_000).collect::<Vec<_>>(),
        [(0, PART), (PART, PART), (PART * 2, 140_000 - PART * 2)]
    );
    for groups in [1, PART - 1, PART, PART + 1, PART * 2, PART * 2 + 1] {
        let mut next = 0u64;
        for (first, count) in parts(groups) {
            assert_eq!(u64::from(first), next);
            assert!((1..=PART).contains(&count));
            next += u64::from(count);
        }
        assert_eq!(next, u64::from(groups));
    }
    // Check `u32::MAX` terminates cleanly without overflow.
    let mut total = 0u64;
    for (first, count) in parts(u32::MAX) {
        assert_eq!(u64::from(first), total);
        total += u64::from(count);
    }
    assert_eq!(total, u64::from(u32::MAX));
}

#[test]
fn peg7_ff_deferral_during_active_mdei_run() {
    // Precomputed 3-bit `HostPipeline::ff_reads` mapping (works in Release and diagnostics builds).
    use crate::pipeline::host::{FF_READ_BLEND, FF_READ_DEPTH_BOUNDS, FF_READ_STENCIL};
    assert_eq!(pso_ff_reads_from_bits(0), PsoFfReads::NONE);
    assert_eq!(pso_ff_reads_from_bits(FF_READ_BLEND), PsoFfReads(FF_BLEND));
    assert_eq!(pso_ff_reads_from_bits(FF_READ_STENCIL), PsoFfReads(FF_STENCIL));
    assert_eq!(pso_ff_reads_from_bits(FF_READ_DEPTH_BOUNDS), PsoFfReads(FF_DEPTH_BOUNDS));
    assert_eq!(
        pso_ff_reads_from_bits(FF_READ_BLEND | FF_READ_STENCIL | FF_READ_DEPTH_BOUNDS),
        PsoFfReads::ALL
    );
    assert_eq!(pso_ff_reads_from_bits(0xFF), PsoFfReads::ALL);

    // (a) Non-reading PSO keeps active MdeiRun unbroken across changing and duplicate FF setters.
    let mut s = State::default();
    s.pipeline = 1;
    s.mdei_run.active = true;
    s.mdei_run.pso_raw = 0x100;
    s.ff_host_set = FF_BLEND | FF_STENCIL | FF_DEPTH_BOUNDS;
    s.blend = Some([1.0, 1.0, 1.0, 1.0]);
    s.stencil = Some(1);
    s.depth_bounds = Some([0.0, 1.0]);
    #[cfg(not(feature = "diagnostics"))]
    let gen0 = s.draw_state_gen;

    s.set_stencil_ref_with_reads(7, PsoFfReads::NONE);
    s.set_stencil_ref_with_reads(7, PsoFfReads::NONE); // duplicate must NOT clear dirty bit
    s.set_blend_factor_with_reads(Some(&[0.25, 0.5, 0.75, 1.0]), PsoFfReads::NONE);
    s.set_depth_bounds_with_reads(0.2, 0.8, PsoFfReads::NONE);
    #[cfg(not(feature = "diagnostics"))]
    assert_eq!(s.draw_state_gen, gen0, "non-reading PSO must not bump draw_state_gen");
    assert_eq!(s.mdei_ff_deferred, FF_BLEND | FF_STENCIL | FF_DEPTH_BOUNDS);
    assert_eq!(s.ff_dirty & !s.mdei_ff_deferred, 0);
    assert_eq!(s.stencil, Some(7));
    assert_eq!(s.blend, Some([0.25, 0.5, 0.75, 1.0]));
    assert_eq!(s.depth_bounds, Some([0.2, 0.8]));

    // (b) Reading PSO (or fail-closed unknown PSO) does NOT defer and bumps draw_state_gen.
    s.set_stencil_ref_with_reads(9, PsoFfReads::ALL);
    #[cfg(not(feature = "diagnostics"))]
    assert!(s.draw_state_gen > gen0);
    assert_eq!(s.mdei_ff_deferred & FF_STENCIL, 0);
    assert_ne!(s.ff_dirty & FF_STENCIL, 0);
    assert_ne!(s.ff_dirty & !s.mdei_ff_deferred, 0);
    assert_eq!(s.stencil, Some(9));

    // Duplicate setter when active PSO now reads a previously deferred register un-defers it.
    s.set_blend_factor_with_reads(Some(&[0.25, 0.5, 0.75, 1.0]), PsoFfReads(FF_BLEND));
    assert_eq!(s.mdei_ff_deferred & FF_BLEND, 0);
    assert_ne!(s.ff_dirty & FF_BLEND, 0);

    // (c) PSO switch clears `mdei_ff_deferred` while preserving dirty exact values for flush.
    // Use null target handle (0 != 1) so unit test never dereferences a fake pipeline object.
    assert_ne!(s.mdei_ff_deferred & FF_DEPTH_BOUNDS, 0);
    assert!(s.set_pipeline(std::ptr::null_mut()));
    assert_eq!(s.mdei_ff_deferred, 0);
    assert_eq!(s.ff_dirty & FF_DEFERRABLE_MASK, FF_DEFERRABLE_MASK);
    assert_eq!(s.stencil, Some(9));
    assert_eq!(s.blend, Some([0.25, 0.5, 0.75, 1.0]));
    assert_eq!(s.depth_bounds, Some([0.2, 0.8]));

    // Run-end cleanup un-defers cleanly and bumps draw_state_gen while preserving exact values.
    s.mdei_run.active = true;
    s.set_stencil_ref_with_reads(42, PsoFfReads::NONE);
    assert_ne!(s.mdei_ff_deferred & FF_STENCIL, 0);
    #[cfg(not(feature = "diagnostics"))]
    let gen_before_end = s.draw_state_gen;
    s.clear_mdei_ff_deferred();
    #[cfg(not(feature = "diagnostics"))]
    assert!(s.draw_state_gen > gen_before_end);
    assert_eq!(s.mdei_ff_deferred, 0);
    assert_ne!(s.ff_dirty & FF_STENCIL, 0);
    assert_eq!(s.stencil, Some(42));
}

#[test]
fn peg8_direct_memo_end_key_normalization_and_bounds_safety() {
    let mut memo = DirectMemo::default();
    let list = (1, 1);
    let addr = 0x1_0000_0000u64;
    let size = 4096u32;
    let gpu_va = 0x2_0000_0000u64;

    // First PSO reading static span `0..256` from constant buffer SRV (`size = 4096 >= 256`).
    let k1 = (addr, size, direct_memo_end_key(true, false, size, 256));
    assert_eq!(k1.2, 0);
    assert_eq!(memo.get(list, k1), None);
    memo.put(k1, Some(gpu_va));

    // Second PSO reading different in-bounds span `0..1024` shares the normalized slot.
    let k2 = (addr, size, direct_memo_end_key(true, false, size, 1024));
    assert_eq!(k2.2, 0);
    assert_eq!(memo.get(list, k2), Some(Some(gpu_va)));

    // Out-of-range span (`8192 > 4096`) MUST NOT normalize or alias the in-bounds slot.
    let k_oob = (addr, size, direct_memo_end_key(true, false, size, 8192));
    assert_eq!(k_oob.2, 8192);
    assert_eq!(memo.get(list, k_oob), None);

    // Root CBV keeps `d_end | DIRECT_CBV_KEY` and never aliases the SRV slot.
    let k_cbv = (addr, size, direct_memo_end_key(true, true, size, 256));
    assert_eq!(k_cbv.2, 256 | DIRECT_CBV_KEY);
    assert_eq!(memo.get(list, k_cbv), None);

    // Non-constant buffer keeps `d_end` and never aliases the constant slot.
    let k_buf = (addr, size, direct_memo_end_key(false, false, size, 256));
    assert_eq!(k_buf.2, 256);
    assert_eq!(memo.get(list, k_buf), None);
}

#[test]
fn root_uav_store_evicts_uploaded_copy_and_rebuilds_cached_read_only_slot() {
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum CopyKind {
        Uploaded,
        Mirror,
    }
    let backing = Box::new([0u8; 64]);
    let start = std::ptr::from_ref(&*backing) as usize;
    let addr = start as u64;
    let guard = crate::bufobj::TestUploaded::register(start, backing.len());
    assert!(crate::bufobj::in_one(start, backing.len()));

    let mut cache = Vec::new();
    let mut next_slot = 0u32;
    let mut bind = |writes: bool| {
        super::resolve_root_uav_slot(
            &mut cache,
            (1usize, addr, 0u64),
            Some(addr),
            writes,
            |s| *s == CopyKind::Uploaded,
            || {
                let kind = if crate::bufobj::in_one(start, 1) {
                    CopyKind::Uploaded
                } else {
                    CopyKind::Mirror
                };
                let slot = next_slot;
                next_slot += 1;
                Some((slot, Some(kind)))
            },
        )
        .expect("slot built")
    };

    assert_eq!(bind(false), (0, Some((addr, CopyKind::Uploaded))));
    assert!(crate::bufobj::in_one(start, 1));
    assert_eq!(bind(false), (0, Some((addr, CopyKind::Uploaded))));

    assert_eq!(bind(true), (1, Some((addr, CopyKind::Mirror))));
    assert!(!crate::bufobj::in_one(start, 1));
    assert_eq!(bind(true), (1, Some((addr, CopyKind::Mirror))));
    assert_eq!(next_slot, 2);
    drop(guard);
    assert!(crate::bufobj::at(start).is_none());
}

#[test]
fn mesh_run_honors_1d_and_2d_3d_d3d12_limits() {
    assert_eq!(super::mesh_run([100_000, 1, 1], 4_194_303), super::MeshRun { groups: [100_000, 1, 1], cut_x: false, cut_yz: false });
    assert_eq!(super::mesh_run([70_000, 1, 1], 65_535), super::MeshRun { groups: [65_535, 1, 1], cut_x: true, cut_yz: false });
    assert_eq!(super::mesh_run([65_535, 65_535, 1], 4_194_303), super::MeshRun { groups: [65_535, 64, 1], cut_x: false, cut_yz: true });
    assert_eq!(super::mesh_run([16, 16, 65_535], 4_194_303), super::MeshRun { groups: [16, 16, 16_384], cut_x: false, cut_yz: true });
    assert_eq!(super::mesh_run([100_000, 100_000, 100_000], 4_194_303), super::MeshRun { groups: [65_535, 64, 1], cut_x: true, cut_yz: true });
}

#[test]
fn singles_at_once_parses_defaults_and_clamps() {
    assert_eq!(super::parse_singles_at_once(None), 16);
    assert_eq!(super::parse_singles_at_once(Some("64")), 64);
    assert_eq!(super::parse_singles_at_once(Some(" 32 ")), 32);
    assert_eq!(super::parse_singles_at_once(Some("0")), 16);
    assert_eq!(super::parse_singles_at_once(Some("bad")), 16);
    assert_eq!(super::parse_singles_at_once(Some("999")), 256);
}

#[test]
fn recycled_pipeline_bind_and_dirty_reset_start_with_empty_bindings() {
    for pristine in [false, true] {
        let mut state = super::State::default();
        state.graphics.push(super::Root::Table(1));
        state.compute.push(super::Root::View(2, 32));
        state.heaps = super::HeapPair([3, 4]);
        state.host_roots = [5, 6];
        state.host_heaps = super::HeapPair([7, 8]);
        state.host_pipeline = 9;
        state.viewports.push(Default::default());
        state.scissors.push(Default::default());
        state.targets.push(10);
        state.depth = 11;
        state.set_quad_mask(0x55);
        state.v2_bind.set_topology(4);
        let pipeline = 0x1234usize as super::This;
        if pristine {
            state.clear();
            state.reset(pipeline);
        } else {
            state.dirty = true;
            state.reset(pipeline);
        }
        assert_eq!(state.pipeline, pipeline as usize);
        assert!(state.graphics.is_empty() && state.compute.is_empty());
        assert_eq!((state.heaps, state.host_roots, state.host_heaps), (super::HeapPair([0; 2]), [0; 2], super::HeapPair([0; 2])));
        assert_eq!(state.host_pipeline, 0);
        assert!(state.viewports.is_empty() && state.scissors.is_empty());
        assert!(state.targets.is_empty() && state.depth == 0);
        assert!(state.quad_mask.is_none());
        assert!(state.v2_bind.check_and_update_topology(4));
    }
}

#[test]
fn incomplete_descriptor_heap_bind_is_not_cached() {
    let mut state = super::State::default();
    state.host_heaps = super::HeapPair([1, 2]);
    state.host_roots = [3, 4];
    state.heaps = super::HeapPair([5, 6]);
    for missing in [5, 6] {
        assert!(!state.bind_heaps_with(
            |_, h| (h != missing).then_some(h),
            |_| panic!("partial SetDescriptorHeaps must not run"),
        ));
        assert_eq!(state.host_heaps, super::HeapPair([1, 2]));
        assert_eq!(state.host_roots, [3, 4]);
    }
    assert!(state.bind_heaps_with(
        |_, h| Some(h),
        |heaps| assert_eq!(heaps, &[Some(5), Some(6)]),
    ));
    assert_eq!(state.host_heaps, super::HeapPair([5, 6]));
    assert_eq!(state.host_roots, [0; 2]);
}

#[test]
fn before_sized_for_checks_record_and_table_lengths() {
    assert!(super::before_sized_for(4, 3, 3, 4, 4));
    assert!(super::before_sized_for(0, 0, 0, 1, 1));
    assert!(!super::before_sized_for(4, 3, 2, 4, 4));
    assert!(!super::before_sized_for(5, 3, 3, 4, 4));
    assert!(!super::before_sized_for(4, 3, 3, 4, 3));
}

#[test]
fn corner_triangle_topology_elides_repeats_and_restores_non_triangles() {
    let mut state = super::State::default();
    // Title topology already mapped to TRIANGLELIST: first emits, repeat elides.
    state.set_topology(4);
    assert!(state.apply_corner_triangle_topology());
    assert_eq!(state.host_topology, 4);
    assert_ne!(state.ff_host_set & super::FF_TOPOLOGY, 0);
    assert_eq!(state.ff_dirty & super::FF_TOPOLOGY, 0);
    let before = crate::indirect::corner_indirect_stats().0;
    assert!(!state.apply_corner_triangle_topology());
    assert_eq!(state.ff_dirty & super::FF_TOPOLOGY, 0);
    assert!(crate::indirect::corner_indirect_stats().0 > before);

    // Console triangle-equivalent topologies also stay clean after CornerVs.
    for topo in [
        super::RECTANGLES,
        super::TRIANGLE_FAN,
        super::LINE_LOOP,
        super::QUADS,
        super::QUAD_STRIP,
    ] {
        state.set_topology(topo);
        assert!(!state.apply_corner_triangle_topology());
        assert_eq!(state.ff_dirty & super::FF_TOPOLOGY, 0);
    }

    // Non-triangle title topology (LINELIST / POINTLIST): CornerVs switches to 4 and
    // marks FF_TOPOLOGY dirty so the next non-corner draw restores cleanly.
    for topo in [1u32, 2u32, 5u32] {
        state.set_topology(topo);
        state.v2_bind.set_topology(topo as i32);
        state.host_topology = topo;
        state.ff_dirty &= !super::FF_TOPOLOGY;
        assert!(state.apply_corner_triangle_topology());
        assert_eq!(state.host_topology, 4);
        assert_ne!(state.ff_host_set & super::FF_TOPOLOGY, 0);
        assert_ne!(state.ff_dirty & super::FF_TOPOLOGY, 0);
    }

    // Unset title topology: does not dirty FF_TOPOLOGY with undefined 0, yet updates
    // host_topology so a later set_topology(2) dirties and set_topology(4) stays clean.
    let mut unset = super::State::default();
    assert!(unset.apply_corner_triangle_topology());
    assert_eq!(unset.host_topology, 4);
    assert_eq!(unset.ff_dirty & super::FF_TOPOLOGY, 0);
    assert!(!unset.apply_corner_triangle_topology());
    unset.set_topology(2);
    assert_ne!(unset.ff_dirty & super::FF_TOPOLOGY, 0);
    unset.set_topology(4);
    assert_eq!(unset.ff_dirty & super::FF_TOPOLOGY, 0);

    // Invalidated v2_bind forces re-emit.
    unset.v2_bind.invalidate_topology();
    assert!(unset.apply_corner_triangle_topology());
}

#[test]
fn corner_indirect_cache_key_distinguishes_every_field() {
    let base = super::CornerIndirectKey {
        list_id: 7,
        epoch: 3,
        stride: 12,
        records: 64,
        arguments: 0x1000,
        count: Some(0x2000),
        vertices_per_group: 384,
    };
    assert_eq!(base, base);
    assert_ne!(base, super::CornerIndirectKey { list_id: 8, ..base });
    assert_ne!(base, super::CornerIndirectKey { epoch: 4, ..base });
    assert_ne!(base, super::CornerIndirectKey { stride: 16, ..base });
    assert_ne!(base, super::CornerIndirectKey { records: 65, ..base });
    assert_ne!(base, super::CornerIndirectKey { arguments: 0x1004, ..base });
    assert_ne!(base, super::CornerIndirectKey { count: None, ..base });
    assert_ne!(base, super::CornerIndirectKey { count: Some(0x2004), ..base });
    assert_ne!(base, super::CornerIndirectKey { vertices_per_group: 192, ..base });
}

#[test]
fn corner_mdei_flush_preserves_cache_and_uav_or_dispatch_invalidates() {
    // Non-UAV graphics corner-mesh flush preserves `indirect_epoch` and `corner_indirect_cache`.
    assert!(!super::State::mdei_flush_bumps_indirect_epoch(10, false, 384, false));
    // Non-UAV regular draw preserves cache.
    assert!(!super::State::mdei_flush_bumps_indirect_epoch(0, false, 0, false));
    assert!(!super::State::mdei_flush_bumps_indirect_epoch(1, false, 0, false));
    // Corner mesh with UAV write, non-corner mesh, compute, and DISPATCH MUST invalidate.
    assert!(super::State::mdei_flush_bumps_indirect_epoch(10, false, 384, true));
    assert!(super::State::mdei_flush_bumps_indirect_epoch(10, false, 0, false));
    assert!(super::State::mdei_flush_bumps_indirect_epoch(2, false, 0, false));
    assert!(super::State::mdei_flush_bumps_indirect_epoch(2, true, 0, false));
    assert!(super::State::mdei_flush_bumps_indirect_epoch(10, true, 384, false));
    assert!(super::State::mdei_flush_bumps_indirect_epoch(0, false, 0, true));

    // Cache clearing is split: clearing rect cache never wipes corner cache.
    let mut s = State::default();
    s.has_rect_indirect_cache = true;
    s.has_corner_indirect_cache = true;
    s.clear_rect_indirect_cache();
    assert!(!s.has_rect_indirect_cache);
    assert!(s.has_corner_indirect_cache);
    assert!(s.has_any_indirect_cache());
    s.clear_corner_indirect_cache();
    assert!(!s.has_corner_indirect_cache);
    assert!(!s.has_any_indirect_cache());
}

#[test]
fn corner_mdei_eligibility_enforces_all_guards() {
    let ok = |corner_mdei_on,
              corner_opt_on,
              mdei_on,
              max,
              has_count,
              stride,
              offset,
              left,
              vpg,
              uav,
              stores,
              quad,
              upload,
              diag,
              fsr| {
        super::corner_mdei_eligible(
            corner_mdei_on,
            corner_opt_on,
            mdei_on,
            max,
            has_count,
            stride,
            offset,
            left,
            vpg,
            uav,
            stores,
            quad,
            upload,
            diag,
            fsr,
        )
    };
    assert!(ok(true, true, true, 1, false, 12, 0x100, 12, 384, false, false, false, false, false, false));
    assert!(ok(true, true, true, 1, false, 16, 0x104, 16, 192, false, false, false, false, false, false));
    // Kill-switches (LARP_CORNER_MDEI=0, LARP_CORNER_INDIRECT_OPT=0, LARP_MDEI=0).
    assert!(!ok(false, true, true, 1, false, 12, 0x100, 12, 384, false, false, false, false, false, false));
    assert!(!ok(true, false, true, 1, false, 12, 0x100, 12, 384, false, false, false, false, false, false));
    assert!(!ok(true, true, false, 1, false, 12, 0x100, 12, 384, false, false, false, false, false, false));
    // Indirect layout & count guards.
    assert!(!ok(true, true, true, 2, false, 12, 0x100, 24, 384, false, false, false, false, false, false));
    assert!(!ok(true, true, true, 1, true, 12, 0x100, 12, 384, false, false, false, false, false, false));
    assert!(!ok(true, true, true, 1, false, 8, 0x100, 12, 384, false, false, false, false, false, false));
    assert!(!ok(true, true, true, 1, false, 14, 0x100, 14, 384, false, false, false, false, false, false));
    assert!(!ok(true, true, true, 1, false, 12, 0x102, 12, 384, false, false, false, false, false, false));
    assert!(!ok(true, true, true, 1, false, 12, 0x100, 8, 384, false, false, false, false, false, false));
    assert!(!ok(true, true, true, 1, false, 12, u64::from(u32::MAX) - 8, 12, 384, false, false, false, false, false, false));
    assert!(!ok(true, true, true, 1, false, 12, 0x100, 12, 0, false, false, false, false, false, false));
    // UAV/store/MDEI hazard guards.
    assert!(!ok(true, true, true, 1, false, 12, 0x100, 12, 384, true, false, false, false, false, false));
    assert!(!ok(true, true, true, 1, false, 12, 0x100, 12, 384, false, true, false, false, false, false));
    assert!(!ok(true, true, true, 1, false, 12, 0x100, 12, 384, false, false, true, false, false, false));
    assert!(!ok(true, true, true, 1, false, 12, 0x100, 12, 384, false, false, false, true, false, false));
    assert!(!ok(true, true, true, 1, false, 12, 0x100, 12, 384, false, false, false, false, true, false));
    assert!(!ok(true, true, true, 1, false, 12, 0x100, 12, 384, false, false, false, false, false, true));
}

#[test]
fn corner_mdei_append_breaks_on_state_epoch_vpg_and_src_cap() {
    let cap = crate::indirect::MDEI_MAX_INLINE_SRCS;
    let check = |list_id, part, epoch, kind, stride, pso, root, run_vpg, cur_vpg, srcs, interned| {
        super::corner_mdei_can_append_state(
            10, list_id, 0, part, 5, epoch, 0, kind, 16, stride, 0xAAA, pso, 0xBBB, root,
            run_vpg, cur_vpg, srcs, interned,
        )
    };
    assert!(check(10, 0, 5, 0, 16, 0xAAA, 0xBBB, 384, 384, 1, false));
    // Break conditions: list, part, indirect_epoch, kind, stride, PSO, root, vpg.
    assert!(!check(11, 0, 5, 0, 16, 0xAAA, 0xBBB, 384, 384, 1, false));
    assert!(!check(10, 1, 5, 0, 16, 0xAAA, 0xBBB, 384, 384, 1, false));
    assert!(!check(10, 0, 6, 0, 16, 0xAAA, 0xBBB, 384, 384, 1, false));
    assert!(!check(10, 0, 5, 1, 16, 0xAAA, 0xBBB, 384, 384, 1, false));
    assert!(!check(10, 0, 5, 0, 20, 0xAAA, 0xBBB, 384, 384, 1, false));
    assert!(!check(10, 0, 5, 0, 16, 0xCCC, 0xBBB, 384, 384, 1, false));
    assert!(!check(10, 0, 5, 0, 16, 0xAAA, 0xDDD, 384, 384, 1, false));
    assert!(!check(10, 0, 5, 0, 16, 0xAAA, 0xBBB, 384, 192, 1, false));
    assert!(!check(10, 0, 5, 0, 16, 0xAAA, 0xBBB, 0, 384, 1, false));
    assert!(!check(10, 0, 5, 0, 16, 0xAAA, 0xBBB, 384, 0, 1, false));
    // Distinct source cap for CornerVs inline gather.
    assert!(check(10, 0, 5, 0, 16, 0xAAA, 0xBBB, 384, 384, cap - 1, false));
    assert!(check(10, 0, 5, 0, 16, 0xAAA, 0xBBB, 384, 384, cap, true));
    assert!(!check(10, 0, 5, 0, 16, 0xAAA, 0xBBB, 384, 384, cap, false));
    // Non-corner runs keep existing behavior unaffected by inline source cap.
    assert!(check(10, 0, 5, 0, 16, 0xAAA, 0xBBB, 0, 0, cap, false));
}

#[test]
fn corner_prepass_gating_order_topology_and_fallbacks() {
    const TRI: u32 =
        windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST.0 as u32;
    const STRIP: u32 =
        windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP.0 as u32;

    // 1. `corner_prepass_allowed` enforces kill-switch, PrePass mode, epoch, !pass_has_drawn, !uav, !window_vis.
    assert!(corner_prepass_allowed(true, PassHoistMode::PrePass, 7, 7, false, false, false));
    assert!(corner_prepass_allowed(true, PassHoistMode::PrePass, u64::MAX, 42, false, false, false));
    assert!(!corner_prepass_allowed(false, PassHoistMode::PrePass, 7, 7, false, false, false));
    assert!(!corner_prepass_allowed(true, PassHoistMode::Legacy, 7, 7, false, false, false));
    assert!(!corner_prepass_allowed(true, PassHoistMode::MultiRun, 7, 7, false, false, false));
    assert!(!corner_prepass_allowed(true, PassHoistMode::Off, 7, 7, false, false, false));
    assert!(!corner_prepass_allowed(true, PassHoistMode::PrePass, 7, 8, false, false, false));
    assert!(!corner_prepass_allowed(true, PassHoistMode::PrePass, 7, 7, true, false, false));
    assert!(!corner_prepass_allowed(true, PassHoistMode::PrePass, 7, 7, false, true, false));
    assert!(!corner_prepass_allowed(true, PassHoistMode::PrePass, 7, 7, false, false, true));

    // 2. `mdei_defer_prepass_ok` allows solo (`n == 1`) and MDEI (`n >= 2`) CornerVs when ON,
    //    restricts deferral to `DRAW | INDEXED` (`0 | 1`), and cleanly falls back when
    //    `LARP_CORNER_PREPASS=0` or `pass_has_drawn == true`.
    assert!(mdei_defer_prepass_ok(384, true, true, PassHoistMode::PrePass, false, 0, false, false, false, 1, 1, true, true));
    assert!(mdei_defer_prepass_ok(384, true, true, PassHoistMode::PrePass, false, 0, false, false, false, 4, 1, true, true));
    assert!(!mdei_defer_prepass_ok(384, false, true, PassHoistMode::PrePass, false, 0, false, false, false, 1, 1, true, true));
    assert!(!mdei_defer_prepass_ok(384, false, true, PassHoistMode::PrePass, false, 0, false, false, false, 4, 2, true, true));
    assert!(!mdei_defer_prepass_ok(384, true, true, PassHoistMode::PrePass, false, 0, false, true, false, 1, 1, true, true));
    assert!(!mdei_defer_prepass_ok(384, true, true, PassHoistMode::PrePass, false, 0, false, false, false, 1, 1, false, true));
    assert!(!mdei_defer_prepass_ok(384, true, true, PassHoistMode::PrePass, false, 0, false, false, false, 1, 1, true, false));
    // Regular draws keep `min_run` independent of `corner_prepass_on`, and reject non-IA kinds (`MESH = 10`, `DISPATCH = 2`).
    assert!(mdei_defer_prepass_ok(0, false, true, PassHoistMode::PrePass, false, 0, false, false, false, 2, 2, true, true));
    assert!(mdei_defer_prepass_ok(0, false, true, PassHoistMode::PrePass, false, 1, false, false, false, 2, 2, true, true));
    assert!(!mdei_defer_prepass_ok(0, false, true, PassHoistMode::PrePass, false, 1, false, false, false, 1, 2, true, true));
    assert!(!mdei_defer_prepass_ok(0, false, true, PassHoistMode::PrePass, false, 10, false, false, false, 4, 2, true, true));
    assert!(!mdei_defer_prepass_ok(0, false, true, PassHoistMode::PrePass, false, 2, false, false, false, 4, 2, true, true));

    // 3. Interleaved regular -> CornerVs solo -> CornerVs MDEI -> regular inside `prepass_queue`
    //    preserves exact draw order, retains PSO switches without flushing, and preserves TRIANGLELIST.
    let mut s = State::default();
    s.mdei_run.list_id = 1;
    s.host_heaps = HeapPair([0x11, 0x22]);
    s.heaps = HeapPair([0x11, 0x22]);
    let mut batch = crate::indirect::PassGatherBatch::new();
    let mut offsets = Vec::new();
    let bufs = [0x1000usize];
    let mut q = PrepassMdeiQueue { list_id: 1, heaps: s.host_heaps, entries: Vec::new() };

    // Draw 0: regular indexed run (TRIANGLESTRIP)
    s.mdei_run.pso_raw = 0xA000;
    s.mdei_run.root_raw = 0x2000;
    s.host_topology = STRIP;
    assert!(stage_mdei_run_into_pass_batch_with_corner(
        &mut batch, 9, 9, 0x9000, 0, 7, 2, 5, &bufs, &[(0, 0), (0, 20)], &[1, 2, 3, 4], &mut offsets, false, 0,
    ));
    q.entries.push(s.snapshot_prepass_entry(0xC001, 0x9000, 0, 2, 1, false, false, 0).unwrap());

    // Draw 1: solo CornerVs (vpg=384, prefix_dw=0, args_dw=4, stride_dw=4, 16 B slice)
    s.mdei_run.pso_raw = 0xB000;
    s.mdei_run.root_raw = 0x2100;
    s.host_topology = STRIP; // CornerVs snapshot MUST force TRIANGLELIST.
    assert!(s.can_queue_prepass_with_current_state(1));
    assert!(stage_mdei_run_into_pass_batch_with_corner(
        &mut batch, 9, 9, 0x9000, 256, 4, 0, 4, &bufs, &[(0, 64)], &[], &mut offsets, false, 384,
    ));
    q.entries.push(s.snapshot_prepass_entry(0xC002, 0x9000, 256, 1, 0, false, false, 384).unwrap());

    // Draw 2: multi-draw CornerVs (vpg=192, n=3, prefix_dw=2, args_dw=4, stride_dw=6)
    s.mdei_run.pso_raw = 0xC000;
    s.mdei_run.root_raw = 0x2200;
    assert!(s.can_defer_prepass_state(1, s.mdei_run.pso_raw, s.mdei_run.root_raw));
    assert!(stage_mdei_run_into_pass_batch_with_corner(
        &mut batch, 9, 9, 0x9000, 512, 6, 2, 4, &bufs, &[(0, 96), (0, 108), (0, 120)], &[10, 11, 20, 21, 30, 31], &mut offsets, false, 192,
    ));
    q.entries.push(s.snapshot_prepass_entry(0xC003, 0x9000, 512, 3, 0, false, false, 192).unwrap());

    // Draw 3: regular run (TRIANGLESTRIP) after CornerVs
    s.mdei_run.pso_raw = 0xD000;
    s.mdei_run.root_raw = 0x2300;
    s.host_topology = STRIP;
    assert!(stage_mdei_run_into_pass_batch_with_corner(
        &mut batch, 9, 9, 0x9000, 768, 7, 2, 5, &bufs, &[(0, 200), (0, 220)], &[5, 6, 7, 8], &mut offsets, false, 0,
    ));
    q.entries.push(s.snapshot_prepass_entry(0xC004, 0x9000, 768, 2, 1, false, false, 0).unwrap());

    // Draw order, topology, and corner_vpg metadata match verbatim.
    let order: Vec<(usize, u32, u32, u32)> = q
        .entries
        .iter()
        .map(|e| (e.pso_raw, e.n, e.corner_vpg, e.host_topology))
        .collect();
    assert_eq!(
        order,
        vec![
            (0xA000, 2, 0, STRIP),
            (0xB000, 1, 384, TRI),
            (0xC000, 3, 192, TRI),
            (0xD000, 2, 0, STRIP),
        ]
    );
    // Single coalesced plan: 1 pre-barrier group (1 src + 1 dst), 1 post-barrier group,
    // 1 regular dispatch (4 jobs) + 2 corner dispatches (vpg=192: 3 jobs, vpg=384: 1 job).
    let plan = batch.build_plan(false).expect("mixed prepass plan");
    assert_eq!(plan.pre_barriers.len(), 2);
    assert_eq!(plan.post_barriers.len(), 1);
    assert_eq!(plan.dispatches.len(), 3);
    assert_eq!(plan.dispatches[0].corner_vpg, 0);
    assert_eq!(plan.dispatches[0].job_count, 4);
    assert_eq!(plan.dispatches[1].corner_vpg, 192);
    assert_eq!(plan.dispatches[1].job_count, 3);
    assert_eq!(plan.dispatches[2].corner_vpg, 384);
    assert_eq!(plan.dispatches[2].job_count, 1);

    // Failed overlapping CornerVs push leaves all prior staged runs intact.
    assert!(!stage_mdei_run_into_pass_batch_with_corner(
        &mut batch, 9, 9, 0x9000, 256, 4, 0, 4, &bufs, &[(0, 64)], &[], &mut offsets, false, 384,
    ));
    assert_eq!(batch.job_count(), 8);
}

#[test]
fn prepass_diff_rebind_tracks_d3d12_state_and_invariants() {
    let make_vp = |x: f32, y: f32, w: f32, h: f32| D3D12_VIEWPORT {
        TopLeftX: x,
        TopLeftY: y,
        Width: w,
        Height: h,
        MinDepth: 0.0,
        MaxDepth: 1.0,
    };
    let make_sc = |l: i32, t: i32, r: i32, b: i32| RECT { left: l, top: t, right: r, bottom: b };
    let make_vbv = |loc: u64, size: u32, stride: u32| D3D12_VERTEX_BUFFER_VIEW {
        BufferLocation: loc,
        SizeInBytes: size,
        StrideInBytes: stride,
    };
    let make_ibv = |loc: u64, size: u32, fmt: i32| D3D12_INDEX_BUFFER_VIEW {
        BufferLocation: loc,
        SizeInBytes: size,
        Format: DXGI_FORMAT(fmt),
    };
    let make_srv = |param: u8, val: u64| PrepassGfxRootArg {
        param,
        kind: Arg::Srv as u8,
        val,
        const_words: [0; SENT_WORDS_INLINE],
        const_len: 0,
        spill_words: None,
    };
    let make_const = |param: u8, words: &[u32]| {
        let mut const_words = [0u32; SENT_WORDS_INLINE];
        const_words[..words.len()].copy_from_slice(words);
        PrepassGfxRootArg {
            param,
            kind: Arg::Constants as u8,
            val: 0,
            const_words,
            const_len: words.len() as u8,
            spill_words: None,
        }
    };
    let make_spill = |param: u8, words: &[u32]| PrepassGfxRootArg {
        param,
        kind: Arg::Constants as u8,
        val: 0,
        const_words: [0; SENT_WORDS_INLINE],
        const_len: 0,
        spill_words: Some(words.to_vec().into_boxed_slice()),
    };
    let make_entry = || {
        let mut viewports = [D3D12_VIEWPORT::default(); PREPASS_MAX_VIEWPORTS];
        viewports[0] = make_vp(0.0, 0.0, 1280.0, 720.0);
        let mut scissors = [RECT::default(); PREPASS_MAX_SCISSORS];
        scissors[0] = make_sc(0, 0, 1280, 720);
        let mut vbvs = [D3D12_VERTEX_BUFFER_VIEW::default(); MDEI_VBV_SLOTS_TRACKED];
        vbvs[0] = make_vbv(0x1000, 64, 16);
        vbvs[2] = make_vbv(0x2000, 128, 32);
        PrepassDrawEntry {
            pso_raw: 0xA000,
            root_raw: 0x1000,
            mdei_sig_raw: 0xC000,
            dst_buf_raw: 0x9000,
            dst_off: 0,
            n: 2,
            kind: 1,
            corner_vpg: 0,
            host_topology: 4,
            blend: Some([0.0, 1.0, 0.5, 1.0]),
            stencil: Some(7),
            depth_bounds: Some([0.0, 1.0]),
            shading_rate: Some((1, Some([2, 2]))),
            vrs_bound: None,
            viewports,
            viewport_len: 1,
            scissors,
            scissor_len: 1,
            vbvs,
            vbv_mask: MDEI_VBV_TRACKED_MASK,
            ibv: Some(make_ibv(0x3000, 256, 57)),
            root_args: vec![make_srv(0, 0xAAAA), make_const(2, &[1, 2, 3]), make_spill(5, &[9, 8, 7])],
            modifies_vb: false,
            modifies_ib: false,
            modifies_root_mask: 0,
        }
    };

    // 1. First entry binds 100% of fields and logs 0 skips.
    let e0 = make_entry();
    let mut applied = PrepassAppliedState::default();
    let p0 = plan_prepass_rebind_with_vrs(&mut applied, &e0, 0x5555);
    assert_eq!(
        p0,
        PrepassRebindPlan {
            bind_root: true,
            bind_pso: true,
            bind_topology: true,
            bind_viewports: true,
            bind_scissors: true,
            bind_blend: true,
            bind_stencil: true,
            reset_depth_bounds: false,
            bind_depth_bounds: true,
            reset_shading_rate: false,
            bind_shading_rate: true,
            reset_vrs_image: false,
            bind_vrs_image: true,
            root_arg_mask: (1 << 0) | (1 << 2) | (1 << 5),
            vbv_bind_mask: (1 << 0) | (1 << 2),
            bind_ibv: true,
            state_skips: 0,
            root_arg_skips: 0,
        }
    );

    // 2. Identical consecutive entry skips every field and matching root arg.
    let e1 = make_entry();
    let p1 = plan_prepass_rebind_with_vrs(&mut applied, &e1, 0x5555);
    assert_eq!(
        p1,
        PrepassRebindPlan {
            bind_root: false,
            bind_pso: false,
            bind_topology: false,
            bind_viewports: false,
            bind_scissors: false,
            bind_blend: false,
            bind_stencil: false,
            reset_depth_bounds: false,
            bind_depth_bounds: false,
            reset_shading_rate: false,
            bind_shading_rate: false,
            reset_vrs_image: false,
            bind_vrs_image: false,
            root_arg_mask: 0,
            vbv_bind_mask: 0,
            bind_ibv: false,
            state_skips: 13,
            root_arg_skips: 3,
        }
    );

    // 3. `root_changed == true` forces ALL `root_args` to rebind even with identical values.
    let mut e2 = make_entry();
    e2.root_raw = 0x2000;
    let p2 = plan_prepass_rebind_with_vrs(&mut applied, &e2, 0x5555);
    assert!(p2.bind_root);
    assert_eq!(p2.root_arg_mask, (1 << 0) | (1 << 2) | (1 << 5));
    assert_eq!(p2.root_arg_skips, 0);
    assert!(!p2.bind_pso);
    assert!(!p2.bind_viewports);
    assert_eq!(p2.vbv_bind_mask, 0);
    assert!(!p2.bind_ibv);

    // 4. `Some(A) -> None -> Some(A)` and `Some(A) -> None -> Some(B)`:
    //    depth_bounds/shading_rate/vrs reset on `Some -> None` and rebind on next `Some(A)`;
    //    blend/stencil are not reset on `Some -> None`, so `Some(A) -> None -> Some(A)` skips
    //    and `Some(A) -> None -> Some(B)` rebinds.
    let mut e_none = make_entry();
    e_none.root_raw = 0x2000;
    e_none.blend = None;
    e_none.stencil = None;
    e_none.depth_bounds = None;
    e_none.shading_rate = None;
    let p_none = plan_prepass_rebind_with_vrs(&mut applied, &e_none, 0);
    assert!(p_none.reset_depth_bounds);
    assert!(p_none.reset_shading_rate);
    assert!(p_none.reset_vrs_image);
    assert!(!p_none.bind_blend);
    assert!(!p_none.bind_stencil);

    let mut e_same = make_entry();
    e_same.root_raw = 0x2000;
    let p_same = plan_prepass_rebind_with_vrs(&mut applied, &e_same, 0x5555);
    assert!(p_same.bind_depth_bounds);
    assert!(p_same.bind_shading_rate);
    assert!(p_same.bind_vrs_image);
    assert!(!p_same.bind_blend);
    assert!(!p_same.bind_stencil);

    let mut e_none2 = make_entry();
    e_none2.root_raw = 0x2000;
    e_none2.blend = None;
    e_none2.stencil = None;
    e_none2.depth_bounds = None;
    e_none2.shading_rate = None;
    let _ = plan_prepass_rebind_with_vrs(&mut applied, &e_none2, 0);

    let mut e_b = make_entry();
    e_b.root_raw = 0x2000;
    e_b.blend = Some([0.25, 1.0, 0.5, 1.0]);
    e_b.stencil = Some(9);
    e_b.depth_bounds = Some([0.1, 0.9]);
    e_b.shading_rate = Some((2, None));
    let p_b = plan_prepass_rebind_with_vrs(&mut applied, &e_b, 0x6666);
    assert!(p_b.bind_blend);
    assert!(p_b.bind_stencil);
    assert!(p_b.bind_depth_bounds);
    assert!(p_b.bind_shading_rate);
    assert!(p_b.bind_vrs_image);

    // 5. Float comparison uses `.to_bits()`: `-0.0` != `+0.0` and distinct NaN payloads differ.
    let mut e_neg0 = make_entry();
    e_neg0.root_raw = 0x2000;
    e_neg0.blend = Some([-0.0, 1.0, 0.5, 1.0]);
    e_neg0.depth_bounds = Some([-0.0, 1.0]);
    e_neg0.viewports[0] = make_vp(-0.0, 0.0, 1280.0, 720.0);
    let p_neg0 = plan_prepass_rebind_with_vrs(&mut applied, &e_neg0, 0x6666);
    assert!(p_neg0.bind_blend);
    assert!(p_neg0.bind_depth_bounds);
    assert!(p_neg0.bind_viewports);

    let mut e_nan1 = make_entry();
    e_nan1.root_raw = 0x2000;
    e_nan1.blend = Some([f32::from_bits(0x7fc0_0001), 1.0, 0.5, 1.0]);
    let p_nan1 = plan_prepass_rebind_with_vrs(&mut applied, &e_nan1, 0x6666);
    assert!(p_nan1.bind_blend);
    let mut e_nan1_dup = make_entry();
    e_nan1_dup.root_raw = 0x2000;
    e_nan1_dup.blend = Some([f32::from_bits(0x7fc0_0001), 1.0, 0.5, 1.0]);
    assert!(!plan_prepass_rebind_with_vrs(&mut applied, &e_nan1_dup, 0x6666).bind_blend);
    let mut e_nan2 = make_entry();
    e_nan2.root_raw = 0x2000;
    e_nan2.blend = Some([f32::from_bits(0x7fc0_0002), 1.0, 0.5, 1.0]);
    assert!(plan_prepass_rebind_with_vrs(&mut applied, &e_nan2, 0x6666).bind_blend);

    // 6. `ExecuteIndirect` invalidation forces rebind of modified VBVs, IBV, and root params only.
    let mut e_mod = make_entry();
    e_mod.root_raw = 0x2000;
    e_mod.modifies_vb = true;
    e_mod.modifies_ib = true;
    e_mod.modifies_root_mask = 1u64 << 2;
    applied.invalidate_after_execute_indirect(&e_mod);
    let mut e_after = make_entry();
    e_after.root_raw = 0x2000;
    let p_after = plan_prepass_rebind_with_vrs(&mut applied, &e_after, 0x6666);
    assert!(!p_after.bind_root);
    assert!(!p_after.bind_pso);
    assert_eq!(p_after.root_arg_mask, 1u64 << 2);
    assert_eq!(p_after.root_arg_skips, 2);
    assert_eq!(p_after.vbv_bind_mask, (1 << 0) | (1 << 2));
    assert!(p_after.bind_ibv);

    // 7. Viewport length `2 -> 1 -> 2` rebinds, `viewport_len == 0` / `scissor_len == 0`
    //    leaves applied state intact, and zero-BufferLocation VBVs leave slot intact.
    let mut e_vp2 = make_entry();
    e_vp2.root_raw = 0x2000;
    e_vp2.viewport_len = 2;
    e_vp2.viewports[1] = make_vp(10.0, 20.0, 640.0, 360.0);
    assert!(plan_prepass_rebind_with_vrs(&mut applied, &e_vp2, 0x6666).bind_viewports);
    let mut e_vp0 = make_entry();
    e_vp0.root_raw = 0x2000;
    e_vp0.viewport_len = 0;
    e_vp0.scissor_len = 0;
    e_vp0.vbvs[0].BufferLocation = 0;
    let p_vp0 = plan_prepass_rebind_with_vrs(&mut applied, &e_vp0, 0x6666);
    assert!(!p_vp0.bind_viewports);
    assert!(!p_vp0.bind_scissors);
    assert_eq!(p_vp0.vbv_bind_mask, 0);
    let mut e_vp2_again = make_entry();
    e_vp2_again.root_raw = 0x2000;
    e_vp2_again.viewport_len = 2;
    e_vp2_again.viewports[1] = make_vp(10.0, 20.0, 640.0, 360.0);
    let p_vp2_again = plan_prepass_rebind_with_vrs(&mut applied, &e_vp2_again, 0x6666);
    assert!(!p_vp2_again.bind_viewports);
    assert!(!p_vp2_again.bind_scissors);
    assert_eq!(p_vp2_again.vbv_bind_mask, 0);

    // 8. Spill root constant mutation and empty constant arg handling.
    let mut e_spill_diff = make_entry();
    e_spill_diff.root_raw = 0x2000;
    e_spill_diff.root_args[2] = make_spill(5, &[9, 8, 99]);
    e_spill_diff.root_args.push(make_const(7, &[]));
    let p_spill = plan_prepass_rebind_with_vrs(&mut applied, &e_spill_diff, 0x6666);
    assert_eq!(p_spill.root_arg_mask, 1u64 << 5);
    assert_eq!(p_spill.root_arg_skips, 2);

    // 9. Fresh `PrepassAppliedState::default()` (kill-switch OFF) binds 100% every time.
    let p_kill = plan_prepass_rebind_with_vrs(&mut PrepassAppliedState::default(), &e1, 0x5555);
    assert_eq!(p_kill, p0);
}

#[test]
fn prepass_snapshot_and_rebind_skip_ia_state_for_non_draw_kinds() {
    let mut s = State::default();
    s.mdei_run.pso_raw = 0xA000;
    s.mdei_run.root_raw = 0x2000;
    s.host_topology = 4;
    s.mdei_run.last_bound_vbvs[0] = D3D12_VERTEX_BUFFER_VIEW {
        BufferLocation: 0x1000,
        SizeInBytes: 64,
        StrideInBytes: 16,
    };
    s.mdei_run.last_bound_ibv = D3D12_INDEX_BUFFER_VIEW {
        BufferLocation: 0x3000,
        SizeInBytes: 256,
        Format: DXGI_FORMAT(57),
    };

    let draw = s.snapshot_prepass_entry(0xC001, 0x9000, 0, 2, 0, false, false, 0).unwrap();
    assert_eq!(draw.vbv_mask, MDEI_VBV_TRACKED_MASK);
    assert!(draw.ibv.is_none());

    let indexed = s.snapshot_prepass_entry(0xC001, 0x9000, 0, 2, 1, false, false, 0).unwrap();
    assert_eq!(indexed.vbv_mask, MDEI_VBV_TRACKED_MASK);
    assert!(indexed.ibv.is_some());

    let mesh = s.snapshot_prepass_entry(0xC001, 0x9000, 0, 2, 10, false, false, 0).unwrap();
    assert_eq!(mesh.vbv_mask, 0);
    assert!(mesh.ibv.is_none());

    // Even if a caller populates IA fields on a `MESH (10)` entry, rebind planning skips all IA binds.
    let mut mesh_dirty = mesh;
    mesh_dirty.vbv_mask = MDEI_VBV_TRACKED_MASK;
    mesh_dirty.ibv = Some(s.mdei_run.last_bound_ibv);
    let mut applied = PrepassAppliedState::default();
    let plan_mesh = plan_prepass_rebind_with_vrs(&mut applied, &mesh_dirty, 0);
    assert!(!plan_mesh.bind_topology);
    assert_eq!(plan_mesh.vbv_bind_mask, 0);
    assert!(!plan_mesh.bind_ibv);
    assert_eq!(applied.host_topology, 0);
    assert_eq!(applied.vbvs[0], None);
    assert_eq!(applied.ibv, None);
}

#[test]
fn mdei_fsr_and_mesh_allowed_matrix() {
    // Compute and CornerVs are always allowed even under FSR or on AMD.
    for (fsr, is_amd, opt_in) in [(false, false, false), (true, false, false), (true, true, false), (true, true, true)] {
        assert!(mdei_fsr_and_mesh_allowed(true, false, false, fsr, is_amd, opt_in));
        assert!(mdei_fsr_and_mesh_allowed(false, true, false, fsr, is_amd, opt_in));
        assert!(mdei_fsr_and_mesh_allowed(false, true, true, fsr, is_amd, opt_in));
    }
    // Native mesh on non-AMD (NVIDIA) is allowed regardless of FSR reactive mask.
    assert!(mdei_fsr_and_mesh_allowed(false, false, true, false, false, false));
    assert!(mdei_fsr_and_mesh_allowed(false, false, true, true, false, false));
    // Native mesh on AMD defaults OFF unless `LARP_AMD_MESH_MDEI=1` opts in.
    assert!(!mdei_fsr_and_mesh_allowed(false, false, true, false, true, false));
    assert!(!mdei_fsr_and_mesh_allowed(false, false, true, true, true, false));
    assert!(mdei_fsr_and_mesh_allowed(false, false, true, false, true, true));
    assert!(mdei_fsr_and_mesh_allowed(false, false, true, true, true, true));
    // Regular DRAW/INDEXED indirect keeps `!fsr_reactive` guard on both vendors.
    assert!(mdei_fsr_and_mesh_allowed(false, false, false, false, false, false));
    assert!(!mdei_fsr_and_mesh_allowed(false, false, false, true, false, false));
    assert!(mdei_fsr_and_mesh_allowed(false, false, false, false, true, true));
    assert!(!mdei_fsr_and_mesh_allowed(false, false, false, true, true, true));
}

#[test]
fn classify_shadow_cascade_distinguishes_near_far_and_non_shadow() {
    // 1280x5120 4-cascade vertical sun atlas: cascades 0/1 kept, 2/3 far.
    assert_eq!(super::classify_shadow_cascade(true, true, 0.0, 0.0, 1280.0, 1280.0, 1280, 5120, 0), Some((0, true)));
    assert_eq!(super::classify_shadow_cascade(true, true, 0.0, 1280.0, 1280.0, 1280.0, 1280, 5120, 0), Some((1, true)));
    assert_eq!(super::classify_shadow_cascade(true, true, 0.0, 2560.0, 1280.0, 1280.0, 1280, 5120, 0), Some((2, true)));
    assert_eq!(super::classify_shadow_cascade(true, true, 0.0, 3840.0, 1280.0, 1280.0, 1280, 5120, 0), Some((3, true)));
    // 2x2 grid atlas.
    assert_eq!(super::classify_shadow_cascade(true, true, 1024.0, 1024.0, 1024.0, 1024.0, 2048, 2048, 0), Some((3, true)));
    // Local-light array slice.
    assert_eq!(super::classify_shadow_cascade(true, true, 0.0, 0.0, 512.0, 512.0, 512, 512, 2), Some((2, false)));
    // Single-slice 1536x1536 local light is cascade 0 (kept).
    assert_eq!(super::classify_shadow_cascade(true, true, 0.0, 0.0, 1536.0, 1536.0, 1536, 1536, 0), Some((0, false)));
    // Color-targeted or non-square passes are never skipped.
    assert_eq!(super::classify_shadow_cascade(false, true, 0.0, 2560.0, 1280.0, 1280.0, 1280, 5120, 0), None);
    assert_eq!(super::classify_shadow_cascade(true, false, 0.0, 2560.0, 1280.0, 1280.0, 1280, 5120, 0), None);
    assert_eq!(super::classify_shadow_cascade(true, true, 0.0, 0.0, 1280.0, 720.0, 1280, 720, 0), None);
}

#[test]
fn prepass_entry_uses_draw0_ff_snapshot_not_next_draw_mutations() {
    let mut s = State::default();
    s.mdei_run.active = true;
    s.mdei_run.pso_raw = 0x1000;
    s.mdei_run.root_raw = 0x2000;
    s.host_topology = 4;
    s.viewports.push(D3D12_VIEWPORT {
        TopLeftX: 0.0,
        TopLeftY: 0.0,
        Width: 1280.0,
        Height: 720.0,
        MinDepth: 0.0,
        MaxDepth: 1.0,
    });
    s.scissors.push(RECT { left: 0, top: 0, right: 1280, bottom: 720 });
    s.blend = Some([0.25, 0.5, 0.75, 1.0]);
    s.stencil = Some(0x11);
    s.depth_bounds = Some([0.1, 0.9]);
    s.shading_rate = Some((0, Some([0, 0])));
    // Capture Draw #0's exact state before Draw #(K+1) mutates `State`.
    s.capture_mdei_ff_snap();

    // Simulate title `with_state_only` mutations for Draw #(K+1) before `flush_mdei` runs.
    s.set_viewports(&[D3D12_VIEWPORT {
        TopLeftX: 100.0,
        TopLeftY: 50.0,
        Width: 320.0,
        Height: 180.0,
        MinDepth: 0.0,
        MaxDepth: 1.0,
    }]);
    s.set_scissors(&[RECT { left: 923, top: 105, right: 1227, bottom: 334 }]);
    s.blend = Some([0.0, 0.0, 0.0, 0.0]);
    s.stencil = Some(0x7F);
    s.depth_bounds = Some([0.4, 0.6]);
    s.shading_rate = Some((1, None));
    s.host_topology = 2;

    // Draw #0's `PrepassDrawEntry` must keep Draw #0's exact state.
    let d0 = s
        .snapshot_prepass_entry_inner(0xCAFE, 0xBEEF, 0, 2, 0, false, false, 384, true)
        .expect("valid ff_snap");
    assert_eq!(d0.viewport_len, 1);
    assert_eq!(d0.viewports[0].Width, 1280.0);
    assert_eq!(d0.viewports[0].Height, 720.0);
    assert_eq!(d0.scissor_len, 1);
    assert_eq!(
        (d0.scissors[0].left, d0.scissors[0].top, d0.scissors[0].right, d0.scissors[0].bottom),
        (0, 0, 1280, 720)
    );
    assert_eq!(d0.blend, Some([0.25, 0.5, 0.75, 1.0]));
    assert_eq!(d0.stencil, Some(0x11));
    assert_eq!(d0.depth_bounds, Some([0.1, 0.9]));
    assert_eq!(d0.shading_rate, Some((0, Some([0, 0]))));

    // Baseline snapshot for the NEW Draw #(K+1) (`use_mdei_ff_snap = false`) must use live `State`.
    let next = s
        .snapshot_prepass_entry_inner(0, 0, 0, 0, 0, false, false, 0, false)
        .expect("live baseline");
    assert_eq!(next.viewports[0].Width, 320.0);
    assert_eq!(
        (next.scissors[0].left, next.scissors[0].top, next.scissors[0].right, next.scissors[0].bottom),
        (923, 105, 1227, 334)
    );
    assert_eq!(next.stencil, Some(0x7F));
    assert_eq!(next.host_topology, 2);

    // `clear_for_reuse` invalidates `ff_snap` so stale Draw #0 state cannot leak or return live state.
    s.mdei_run.clear_for_reuse();
    assert!(
        s.snapshot_prepass_entry_inner(0xCAFE, 0xBEEF, 0, 2, 0, false, false, 384, true)
            .is_none()
    );

    // `ui_halved` scales snapshotted viewport/scissor rectangles to match `emit_viewports`/`emit_scissors`.
    s.ui_halved = true;
    s.set_viewports(&[D3D12_VIEWPORT {
        TopLeftX: 0.0,
        TopLeftY: 0.0,
        Width: 3840.0,
        Height: 2160.0,
        MinDepth: 0.0,
        MaxDepth: 1.0,
    }]);
    s.set_scissors(&[RECT { left: 0, top: 0, right: 3840, bottom: 2160 }]);
    s.capture_mdei_ff_snap();
    s.ui_halved = false;
    s.set_scissors(&[RECT { left: 10, top: 20, right: 30, bottom: 40 }]);
    let halved = s
        .snapshot_prepass_entry_inner(0xCAFE, 0xBEEF, 0, 1, 0, false, false, 384, true)
        .expect("halved ff_snap");
    assert_eq!(halved.viewports[0].Width, 1920.0);
    assert_eq!(halved.viewports[0].Height, 1080.0);
    assert_eq!((halved.scissors[0].right, halved.scissors[0].bottom), (1920, 1080));
}
