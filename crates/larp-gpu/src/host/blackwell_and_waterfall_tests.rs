use super::*;

#[test]
fn blackwell_description_excludes_quadro_and_ada() {
    assert!(is_nvidia_blackwell_description("NVIDIA GeForce RTX 5090"));
    assert!(is_nvidia_blackwell_description("NVIDIA GeForce RTX 5080"));
    assert!(is_nvidia_blackwell_description("NVIDIA RTX PRO 6000 Blackwell"));
    assert!(!is_nvidia_blackwell_description("NVIDIA GeForce RTX 3080 Ti"));
    assert!(!is_nvidia_blackwell_description("NVIDIA GeForce RTX 4090"));
    assert!(!is_nvidia_blackwell_description("NVIDIA RTX 5000 Ada Generation"));
    assert!(!is_nvidia_blackwell_description("NVIDIA Quadro RTX 5000"));
}

#[test]
fn ps_keep_waterfall_default_is_windows_amd_without_barycentrics_only() {
    assert!(!ps_keep_waterfall_default_for(false, false, false));
    assert!(!ps_keep_waterfall_default_for(false, false, true));
    assert!(!ps_keep_waterfall_default_for(true, true, true));
    assert!(!ps_keep_waterfall_default_for(true, false, false));
    assert!(ps_keep_waterfall_default_for(true, false, true));
}

#[test]
fn w12e_6b_unsupported_adapter_tokens_format_exact_missing_requirements() {
    use super::format_unsupported_adapter_tokens;
    use windows::Win32::Graphics::Direct3D12::{D3D_SHADER_MODEL_6_5, D3D_SHADER_MODEL_6_6};

    // Fully capable device -> None.
    assert_eq!(
        format_unsupported_adapter_tokens(
            Some(true),
            Some(1),
            Some(D3D_SHADER_MODEL_6_6.0),
            false,
            "32.0.15.7283",
        ),
        None
    );

    // GTX 10-series / Pascal missing barycentrics + mesh_tier + SM 6.6.
    assert_eq!(
        format_unsupported_adapter_tokens(
            Some(false),
            Some(0),
            Some(D3D_SHADER_MODEL_6_5.0),
            false,
            "32.0.15.6636",
        )
        .as_deref(),
        Some("missing=barycentrics|mesh_tier|shader_model sm=6.5 mesh_tier=0 driver=32.0.15.6636")
    );

    // RDNA 1 missing barycentrics + mesh_tier on SM 6.6.
    assert_eq!(
        format_unsupported_adapter_tokens(
            Some(false),
            Some(0),
            Some(D3D_SHADER_MODEL_6_6.0),
            false,
            "31.0.24033.1003",
        )
        .as_deref(),
        Some("missing=barycentrics|mesh_tier sm=6.6 mesh_tier=0 driver=31.0.24033.1003")
    );

    // Missing enhanced barriers alone.
    assert_eq!(
        format_unsupported_adapter_tokens(
            Some(true),
            Some(1),
            Some(D3D_SHADER_MODEL_6_6.0),
            true,
            "",
        )
        .as_deref(),
        Some("missing=enhanced_barriers sm=6.6 mesh_tier=1 driver=unknown")
    );
}

#[test]
fn list_wait_covers_both_dependencies_and_prefers_shared_on_ties() {
    assert_eq!(Host::list_wait(12, None), (12, crate::queues::WHY_SHARED));
    assert_eq!(Host::list_wait(12, Some((10, [1, 0]))), (12, crate::queues::WHY_SHARED));
    assert_eq!(Host::list_wait(12, Some((12, [1, 0]))), (12, crate::queues::WHY_SHARED));
    assert_eq!(Host::list_wait(12, Some((15, [1, 0]))), (15, crate::queues::WHY_UNTOLD));
}

#[test]
fn upload_pool_buckets_cover_64k_to_32m_power_of_two() {
    assert_eq!(upload_bucket(0), None);
    assert_eq!(upload_bucket(1), Some((0, 64 << 10)));
    assert_eq!(upload_bucket(64 << 10), Some((0, 64 << 10)));
    assert_eq!(upload_bucket((64 << 10) + 1), Some((1, 128 << 10)));
    assert_eq!(upload_bucket(32 << 20), Some((9, 32 << 20)));
    assert_eq!(upload_bucket((32 << 20) + 1), None);
}

#[test]
fn zero_pieces_splits_tail_into_64kib_chunks() {
    assert_eq!(zero_pieces(100, 0).collect::<Vec<_>>(), Vec::<(u64, u64)>::new());
    assert_eq!(zero_pieces(0, ZEROS_LEN).collect::<Vec<_>>(), [(0, ZEROS_LEN)]);
    assert_eq!(
        zero_pieces(100, 2 * ZEROS_LEN + 7).collect::<Vec<_>>(),
        [(100, ZEROS_LEN), (100 + ZEROS_LEN, ZEROS_LEN), (100 + 2 * ZEROS_LEN, 7)]
    );
}

#[test]
fn zero_chunks_splits_large_buffers_into_source_sized_copies() {
    let src = crate::ownedslab::LARGEST;
    assert_eq!(zero_chunks(0, src).collect::<Vec<_>>(), Vec::<(u64, u64)>::new());
    assert_eq!(zero_chunks(src, src).collect::<Vec<_>>(), [(0, src)]);
    assert_eq!(
        zero_chunks(2 * src + 65536, src).collect::<Vec<_>>(),
        [(0, src), (src, src), (2 * src, 65536)]
    );
}

#[test]
fn only_a_present_the_swap_chain_took_is_counted() {
    use windows::core::HRESULT;
    for refused in [HRESULT(0x087A_0001), HRESULT(0x087A_0008), HRESULT(0x887A_0005_u32 as i32)] {
        assert!(!took_present(refused));
        assert!(!presented(refused));
    }
    assert!(took_present(HRESULT(0)));
    let before = crate::overlay::perf::presents();
    assert!(presented(HRESULT(0)));
    assert!(crate::overlay::perf::presents() > before);
}

#[test]
fn borderless_and_restored_styles_handle_wine_and_visibility() {
    let initial = (WS_OVERLAPPEDWINDOW | WS_VISIBLE).0 as isize;
    let wine = borderless_style(initial, true);
    assert_eq!(wine & (WS_OVERLAPPEDWINDOW.0 as isize), 0);
    assert_ne!(wine & (WS_POPUP.0 as isize), 0);
    assert_ne!(wine & (WS_VISIBLE.0 as isize), 0);
    let native = borderless_style(initial, false);
    assert_eq!(native & (WS_POPUP.0 as isize), 0);
    let restored = restored_style(WS_OVERLAPPEDWINDOW.0 as isize, (WS_POPUP | WS_VISIBLE).0 as isize);
    assert_ne!(restored & (WS_VISIBLE.0 as isize), 0);
}

#[test]
fn close_target_tracks_presentation_window_and_ignores_late_destroy() {
    use std::sync::atomic::AtomicUsize;
    let old = HWND(std::ptr::without_provenance_mut(1));
    let new = HWND(std::ptr::without_provenance_mut(2));
    let shown = AtomicUsize::new(old.0 as usize);
    clear_if_shown(&shown, old);
    assert!(matches_title_window(new, &shown, || Some(new)));
    assert!(!matches_title_window(old, &shown, || Some(new)));
    shown.store(new.0 as usize, Ordering::Release);
    clear_if_shown(&shown, old);
    assert!(matches_title_window(new, &shown, || None));
}

#[test]
fn landable_respects_queue_order() {
    assert_eq!(landable(&[], [0, 0]), 0);
    let line = [
        Some((0, 1)),
        None,
        Some((1, 2)),
        None,
        Some((0, 2)),
    ];
    assert_eq!(landable(&line, [0, 2]), 0);
    assert_eq!(landable(&line, [1, 1]), 2);
    assert_eq!(landable(&line, [2, 1]), 2);
    assert_eq!(landable(&line, [1, 2]), 4);
    assert_eq!(landable(&line, [2, 2]), 5);
}
