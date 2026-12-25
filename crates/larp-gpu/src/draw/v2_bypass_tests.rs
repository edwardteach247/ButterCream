use super::*;
use crate::descriptor::indirection::{
    BYPASS_KIND_BUFFER, BYPASS_KIND_TEX2D, RawDesc32, SlotTableBypassEntry,
};
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32_TYPELESS;

#[test]
fn verify_bypass_entry_matches_and_decision_semantics() {
    let null_slot = 770_622;
    let va = 0xFFFF_0001_2345_6000u64;
    let raw = RawDesc32::new_entry(va, 0x2000, 128, BYPASS_KIND_BUFFER, 41, 16);
    let decoded = raw.decode_to_bypass_entry(null_slot, None);
    assert_eq!(
        verify_bypass_entry_matches(raw, decoded, va, BYPASS_KIND_BUFFER, 41, 16, null_slot),
        Some(128)
    );
    // Any field mismatch or null entry rejects cleanly.
    assert_eq!(
        verify_bypass_entry_matches(raw, decoded, va + 4, BYPASS_KIND_BUFFER, 41, 16, null_slot),
        None
    );
    assert_eq!(
        verify_bypass_entry_matches(raw, decoded, va, BYPASS_KIND_TEX2D, 41, 16, null_slot),
        None
    );
    assert_eq!(
        verify_bypass_entry_matches(raw, decoded, va, BYPASS_KIND_BUFFER, 42, 16, null_slot),
        None
    );
    assert_eq!(
        verify_bypass_entry_matches(raw, decoded, va, BYPASS_KIND_BUFFER, 41, 32, null_slot),
        None
    );
    assert_eq!(
        verify_bypass_entry_matches(
            raw,
            SlotTableBypassEntry::null(null_slot),
            va,
            BYPASS_KIND_BUFFER,
            41,
            16,
            null_slot
        ),
        None
    );

    let dom = crate::descriptor::stage::DOMAIN_PLACED;
    // Unread slot bypasses even before first read (`owed: true`).
    let unread = bypass_entry_decision(false, false, None, 128, dom).unwrap();
    assert!(unread.owed && unread.word == 128 && unread.domain == dom);
    // Read slot requires both `named` and steady `ready` so `readable_staged` is never skipped.
    assert!(bypass_entry_decision(true, false, None, 128, dom).is_none());
    assert!(bypass_entry_decision(true, true, None, 128, dom).is_none());
    let hit = bypass_entry_decision(true, true, Some(Lasts::Counts), 128, dom).unwrap();
    assert!(!hit.owed && hit.word == 128 && hit.lasts == Lasts::Counts);

    // Only read-only placed buffers are eligible.
    let mut resource = [0u32; 14];
    resource[0] = 1; // BUFFER
    let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_R32_TYPELESS,
        ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Buffer: D3D12_BUFFER_SRV {
                FirstElement: 4,
                NumElements: 64,
                StructureByteStride: 0,
                Flags: D3D12_BUFFER_SRV_FLAG_RAW,
            },
        },
    };
    let mut words = [0u32; 16];
    // SAFETY: 40-byte copy of `D3D12_SHADER_RESOURCE_VIEW_DESC` into `words[..10]`.
    let src = unsafe { std::slice::from_raw_parts(std::ptr::from_ref(&desc).cast::<u32>(), 10) };
    words[..10].copy_from_slice(src);
    let base = 0x0000_0070_0010_0000u64;
    words[10] = base as u32;
    words[11] = (base >> 32) as u32;
    assert_eq!(
        extract_bypass_buffer_srv_info(&View::Placed(false, resource, words), base),
        Some((DXGI_FORMAT_R32_TYPELESS.0 as u8, 4, 16 + 256))
    );
    assert_eq!(
        extract_bypass_buffer_srv_info(&View::Placed(true, resource, words), base),
        None
    );
}

#[test]
fn left_out_accounting_separates_policy_skips_from_dropped() {
    assert_eq!(classify_missing_pipeline(true, true), DropClass::LeftOut);
    assert_eq!(classify_missing_pipeline(true, false), DropClass::Dropped);
    assert_eq!(classify_missing_pipeline(false, true), DropClass::Dropped);
    assert_eq!(classify_missing_pipeline(false, false), DropClass::Dropped);

    // Drain any prior test increments, then verify independent atomic counters.
    let _ = take_dropped();
    let _ = take_left_out();
    let drop_total_before = dropped_total();
    let left_total_before = left_out_total();

    note_left_out();
    note_left_out();
    assert_eq!(dropped_now(), 0);
    assert_eq!(dropped_total(), drop_total_before);
    assert_eq!(take_left_out(), 2);
    assert_eq!(left_out_total(), left_total_before + 2);
    assert_eq!(take_left_out(), 0);

    note_dropped();
    assert_eq!(take_dropped(), 1);
    assert_eq!(dropped_total(), drop_total_before + 1);
    assert_eq!(left_total_before + 2, left_out_total());
}
