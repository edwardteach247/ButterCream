//! Optional expansion of the title's fixed 500 MiB `RtBvhHeap` (`qword_148420808`)
//! and its backing Heap 2 WC slab (`P6D`, adapted from ReVIctory `c6f7cbb`/`70624b8`).
//!
//! Policy (`LARP_RT_BVH_HEAP_MB`):
//! - Unset: auto-scales on `>=16 GiB` VRAM + `>=32 GiB` RAM hosts (`1024 MiB`
//!   for 16–23 GiB, `1536 MiB` for `>=24 GiB`), staying at stock 500 MiB Series X
//!   / 250 MiB Series S on `<=12 GiB` GPUs to avoid extra Heap 2 WC commit overhead.
//! - `"0"` / `"off"` / `"false"` / `"500"`: explicitly disabled (no-op; zero
//!   bytes patched).
//! - Explicit `501..=1536` (MiB): expands `RtBvhHeap` to the requested size and
//!   grows Heap 2 WC by the exact same `delta = target_mb - 500` MiB, preserving
//!   all non-BVH Heap 2 headroom. Recommended for 16+ GB GPUs / 32+ GB RAM.
//!
//! Verifies all four retail v1.0.2.1 byte signatures before modifying any byte,
//! leaving non-matching builds completely untouched.

#[cfg(windows)]
use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
#[cfg(windows)]
use windows_sys::Win32::System::Memory::{PAGE_READWRITE, VirtualProtect};
#[cfg(windows)]
use windows_sys::Win32::System::Threading::GetCurrentProcess;

/// Stock Series X `RtBvhHeap` size (500 MiB = `0x1F400000`).
pub const STOCK_SERIES_X_BVH_MB: u64 = 500;
/// Stock Series S `RtBvhHeap` size (250 MiB = `0x0FA00000`).
pub const STOCK_SERIES_S_BVH_MB: u64 = 250;
/// Stock Tier 3 `RtBvhHeap` size (700 MiB = `0x2BC00000`).
pub const STOCK_TIER3_BVH_MB: u64 = 700;
/// Stock Series X Heap 2 WC size (2,199 MiB = `0x89700000`).
pub const STOCK_SERIES_X_HEAP2_MB: u64 = 2199;
/// Stock Series S Heap 2 WC size (1,277 MiB = `0x4FD00000`).
pub const STOCK_SERIES_S_HEAP2_MB: u64 = 1277;

/// Upper bound (MiB): keeps Series X Heap 2 WC <= 3,235 MiB (< 4 GiB u32
/// limit in `sub_14554F680`) and Tier 3 `imm32` <= 1,536 MiB (< 2 GiB i32).
pub const MAX_RT_BVH_HEAP_MB: u64 = 1536;

pub(crate) struct Site {
    pub(crate) at: usize,
    pub(crate) what: &'static str,
    pub(crate) bytes: &'static [u8],
    pub(crate) is_code: bool,
}

/// `sub_14325E740` Tier 1/2 (`+0x325e7da`, 17 B):
/// `call sub_140075140; test al, al; mov eax, 0x0FA00000; mov ecx, 0x1F400000`.
pub(crate) const TIER12_SITE: Site = Site {
    at: 0x325e7da,
    what: "RtSetQualityTierBudgets Tier 1/2 RtBvhHeap size",
    bytes: &[
        0xe8, 0x61, 0x69, 0xe1, 0xfc, // call sub_140075140
        0x84, 0xc0, // test al, al
        0xb8, 0x00, 0x00, 0xa0, 0x0f, // mov eax, 0FA00000h (Series S 250 MiB)
        0xb9, 0x00, 0x00, 0x40, 0x1f, // mov ecx, 1F400000h (Series X 500 MiB)
    ],
    is_code: true,
};

/// `sub_14325E740` Tier 3 (`+0x325e79d`, 11 B):
/// `mov cs:qword_1484207E0, 0x2BC00000` (700 MiB).
pub(crate) const TIER3_SITE: Site = Site {
    at: 0x325e79d,
    what: "RtSetQualityTierBudgets Tier 3 RtBvhHeap size",
    bytes: &[
        0x48, 0xc7, 0x05, 0x38, 0x20, 0x1c, 0x05, // mov qword_1484207E0, imm32
        0x00, 0x00, 0xc0, 0x2b, // 2BC00000h (700 MiB)
    ],
    is_code: true,
};

/// Series X heap config table `.rdata` header (`+0x61862a0`, 32 B):
/// `[0] 13312 MiB, [1] Heap0 1172 MiB, [2] 0, [3] Heap2 WC 2199 MiB`.
pub(crate) const SERIES_X_HEAP2_SITE: Site = Site {
    at: 0x61862a0,
    what: "Series X Heap 2 WC table size",
    bytes: &[
        0x00, 0x00, 0x00, 0x40, 0x03, 0x00, 0x00, 0x00, // 0x340000000 (13312 MiB)
        0x00, 0x00, 0x40, 0x49, 0x00, 0x00, 0x00, 0x00, // 0x49400000  (1172 MiB)
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, // 0
        0x00, 0x00, 0x70, 0x89, 0x00, 0x00, 0x00, 0x00, // 0x89700000  (2199 MiB)
    ],
    is_code: false,
};

/// Series S heap config table `.rdata` header (`+0x6186250`, 32 B):
/// `[0] 8572 MiB, [1] Heap0 1162 MiB, [2] 0, [3] Heap2 WC 1277 MiB`.
pub(crate) const SERIES_S_HEAP2_SITE: Site = Site {
    at: 0x6186250,
    what: "Series S Heap 2 WC table size",
    bytes: &[
        0x00, 0x00, 0xc0, 0x17, 0x02, 0x00, 0x00, 0x00, // 0x217c00000 (8572 MiB)
        0x00, 0x00, 0xa0, 0x48, 0x00, 0x00, 0x00, 0x00, // 0x48a00000  (1162 MiB)
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, // 0
        0x00, 0x00, 0xd0, 0x4f, 0x00, 0x00, 0x00, 0x00, // 0x4fd00000  (1277 MiB)
    ],
    is_code: false,
};

/// Parses `LARP_RT_BVH_HEAP_MB`:
/// - `None` (unset) / `"0"` / `"off"` / `"false"` / `"500"`: `None` (keep stock 500 MiB).
/// - `501..=MAX_RT_BVH_HEAP_MB`: `Some(mb)`.
/// - anything else: `None`.
pub(crate) fn parse_bvh_heap_mb(spec: Option<&str>) -> Option<u64> {
    let raw = spec?;
    let s = raw.trim();
    if s.is_empty()
        || s.eq_ignore_ascii_case("off")
        || s.eq_ignore_ascii_case("false")
        || s == "0"
    {
        return None;
    }
    let mb = s.parse::<u64>().ok()?;
    if mb <= STOCK_SERIES_X_BVH_MB {
        return None;
    }
    (mb <= MAX_RT_BVH_HEAP_MB).then_some(mb)
}

/// Auto-scales `RtBvhHeap` on high-VRAM GPUs (>= 24 GiB dedicated VRAM) when
/// `LARP_RT_BVH_HEAP_MB` is unset (`>= 30 GiB` -> `1536 MiB` for RTX 5090,
/// `>= 22 GiB` -> `1024 MiB` for 24 GB GPUs, `< 22 GiB` -> `None` keeping stock
/// 500 MiB so 12–16 GB cards pay zero extra Heap 2 WC overhead).
pub(crate) fn resolve_bvh_heap_mb(spec: Option<&str>, vram_bytes: Option<u64>) -> Option<u64> {
    if let Some(raw) = spec {
        let s = raw.trim();
        if !s.is_empty() && !s.eq_ignore_ascii_case("auto") {
            return parse_bvh_heap_mb(Some(s));
        }
    }
    let gib = vram_bytes? >> 30;
    if gib >= 30 {
        Some(MAX_RT_BVH_HEAP_MB)
    } else if gib >= 22 {
        Some(1024)
    } else {
        None
    }
}

#[cfg(windows)]
pub fn asked_bvh_heap_mb() -> Option<u64> {
    asked_bvh_heap_mb_for_vram(None)
}

#[cfg(windows)]
pub fn asked_bvh_heap_mb_for_vram(vram_bytes: Option<u64>) -> Option<u64> {
    let raw = std::env::var("LARP_RT_BVH_HEAP_MB").ok();
    let parsed = resolve_bvh_heap_mb(raw.as_deref(), vram_bytes);
    if let Some(ref spec) = raw
        && parsed.is_none()
        && !matches!(
            spec.trim().to_ascii_lowercase().as_str(),
            "" | "0" | "off" | "false" | "500" | "auto"
        )
    {
        tracing::warn!(
            value = %spec,
            min = STOCK_SERIES_X_BVH_MB + 1,
            max = MAX_RT_BVH_HEAP_MB,
            "LARP_RT_BVH_HEAP_MB: expected auto, 0/off, or MiB in 501..=1536"
        );
    }
    parsed
}

pub(crate) fn tier12_code(target_mb: u64) -> Vec<u8> {
    let delta_mb = target_mb.saturating_sub(STOCK_SERIES_X_BVH_MB);
    let series_s_bytes = ((STOCK_SERIES_S_BVH_MB + delta_mb) << 20) as u32;
    let series_x_bytes = (target_mb << 20) as u32;
    let mut code = TIER12_SITE.bytes.to_vec();
    code[8..12].copy_from_slice(&series_s_bytes.to_le_bytes());
    code[13..17].copy_from_slice(&series_x_bytes.to_le_bytes());
    code
}

pub(crate) fn tier3_code(target_mb: u64) -> Vec<u8> {
    let eff_mb = target_mb.max(STOCK_TIER3_BVH_MB);
    let bytes = (eff_mb << 20) as u32;
    let mut code = TIER3_SITE.bytes.to_vec();
    code[7..11].copy_from_slice(&bytes.to_le_bytes());
    code
}

pub(crate) fn heap2_table_code(site: &Site, stock_heap2_mb: u64, delta_mb: u64) -> Vec<u8> {
    let new_bytes = (stock_heap2_mb + delta_mb) << 20;
    let mut code = site.bytes.to_vec();
    code[24..32].copy_from_slice(&new_bytes.to_le_bytes());
    code
}

/// Checks whether `site` fits inside `image` and matches its expected bytes.
#[cfg(test)]
pub(crate) fn site_matches_slice(image: &[u8], site: &Site) -> bool {
    let Some(end) = site.at.checked_add(site.bytes.len()) else {
        return false;
    };
    image.get(site.at..end) == Some(site.bytes)
}

#[cfg(windows)]
unsafe fn site_matches(base: usize, size: usize, site: &Site) -> bool {
    let Some(end) = site.at.checked_add(site.bytes.len()) else {
        return false;
    };
    if end > size {
        return false;
    }
    // SAFETY: caller guarantees `[base, base + size)` is mapped.
    let slice = unsafe { std::slice::from_raw_parts((base + site.at) as *const u8, site.bytes.len()) };
    slice == site.bytes
}

#[cfg(windows)]
unsafe fn write_rdata(target: usize, old: &[u8], new: &[u8]) -> Result<(), crate::DetourError> {
    let len = old.len();
    if len == 0 || new.len() != len {
        return Err(crate::DetourError::Length(new.len()));
    }
    // SAFETY: caller guarantees mapped image and single-threaded pre-launch.
    unsafe {
        if std::slice::from_raw_parts(target as *const u8, len) != old {
            return Err(crate::DetourError::OtherCode(target));
        }
        let mut before = 0u32;
        if VirtualProtect(target as *const _, len, PAGE_READWRITE, &mut before) == 0 {
            return Err(crate::DetourError::Protect(target));
        }
        std::ptr::copy_nonoverlapping(new.as_ptr(), target as *mut u8, len);
        VirtualProtect(target as *const _, len, before, &mut before);
        FlushInstructionCache(GetCurrentProcess(), target as *const _, len);
    }
    Ok(())
}

/// Opt-in expansion of `RtBvhHeap` and its backing Heap 2 WC slab when
/// `LARP_RT_BVH_HEAP_MB=501..=1536` is explicitly set. Verifies all four
/// retail 1.0.2.1 sites before patching any byte so non-matching builds are
/// left completely untouched. Returns the active Series X `RtBvhHeap` size in
/// MiB if patched.
///
/// # Safety
/// The image of `size` bytes at `base` stays mapped and no title thread has
/// started yet.
#[cfg(windows)]
pub unsafe fn apply_asked(base: usize, size: usize) -> Option<u64> {
    unsafe { apply_asked_for_vram(base, size, None) }
}

#[cfg(windows)]
pub unsafe fn apply_asked_for_vram(base: usize, size: usize, vram_bytes: Option<u64>) -> Option<u64> {
    let target_mb = asked_bvh_heap_mb_for_vram(vram_bytes)?;
    let delta_mb = target_mb - STOCK_SERIES_X_BVH_MB;

    for site in [&TIER12_SITE, &TIER3_SITE, &SERIES_X_HEAP2_SITE, &SERIES_S_HEAP2_SITE] {
        // SAFETY: caller guarantees mapped image.
        if !unsafe { site_matches(base, size, site) } {
            tracing::warn!(
                site = %format!("{:#x}", site.at),
                what = site.what,
                "rt bvh heap: skipped expansion (bytes differ from retail 1.0.2.1)"
            );
            return None;
        }
    }

    let patches = [
        (
            &SERIES_X_HEAP2_SITE,
            heap2_table_code(&SERIES_X_HEAP2_SITE, STOCK_SERIES_X_HEAP2_MB, delta_mb),
        ),
        (
            &SERIES_S_HEAP2_SITE,
            heap2_table_code(&SERIES_S_HEAP2_SITE, STOCK_SERIES_S_HEAP2_MB, delta_mb),
        ),
        (&TIER12_SITE, tier12_code(target_mb)),
        (&TIER3_SITE, tier3_code(target_mb)),
    ];
    for (site, code) in &patches {
        let target = base + site.at;
        // SAFETY: caller guarantees mapped image and single-threaded pre-launch.
        let res = if site.is_code {
            unsafe { crate::detour::patch(target, site.bytes, code) }
        } else {
            unsafe { write_rdata(target, site.bytes, code) }
        };
        if let Err(err) = res {
            tracing::warn!(
                site = %format!("{:#x}", site.at),
                what = site.what,
                %err,
                "rt bvh heap: patch write failed"
            );
            return None;
        }
    }

    tracing::info!(
        rt_bvh_heap_mb = target_mb,
        stock_mb = STOCK_SERIES_X_BVH_MB,
        series_x_heap2_mb = STOCK_SERIES_X_HEAP2_MB + delta_mb,
        series_s_heap2_mb = STOCK_SERIES_S_HEAP2_MB + delta_mb,
        "rt bvh heap: expanded RtBvhHeap and backing Heap 2 WC slab (LARP_RT_BVH_HEAP_MB)"
    );
    Some(target_mb)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_bvh_heap_mb_is_opt_in_and_validates_bounds() {
        assert_eq!(parse_bvh_heap_mb(None), None);
        assert_eq!(parse_bvh_heap_mb(Some("")), None);
        assert_eq!(parse_bvh_heap_mb(Some("0")), None);
        assert_eq!(parse_bvh_heap_mb(Some("off")), None);
        assert_eq!(parse_bvh_heap_mb(Some("false")), None);
        assert_eq!(parse_bvh_heap_mb(Some("500")), None);
        assert_eq!(parse_bvh_heap_mb(Some("501")), Some(501));
        assert_eq!(parse_bvh_heap_mb(Some("750")), Some(750));
        assert_eq!(parse_bvh_heap_mb(Some("1000")), Some(1000));
        assert_eq!(parse_bvh_heap_mb(Some("1536")), Some(1536));
        assert_eq!(parse_bvh_heap_mb(Some("1537")), None);
        assert_eq!(parse_bvh_heap_mb(Some("huge")), None);
    }

    #[test]
    fn generated_patches_round_trip_stock_and_stay_within_u32_and_i32_limits() {
        assert_eq!(tier12_code(STOCK_SERIES_X_BVH_MB), TIER12_SITE.bytes);
        assert_eq!(tier3_code(STOCK_SERIES_X_BVH_MB), TIER3_SITE.bytes);
        assert_eq!(
            heap2_table_code(&SERIES_X_HEAP2_SITE, STOCK_SERIES_X_HEAP2_MB, 0),
            SERIES_X_HEAP2_SITE.bytes
        );
        assert_eq!(
            heap2_table_code(&SERIES_S_HEAP2_SITE, STOCK_SERIES_S_HEAP2_MB, 0),
            SERIES_S_HEAP2_SITE.bytes
        );

        let t12 = tier12_code(1000);
        assert_eq!(u32::from_le_bytes(t12[8..12].try_into().unwrap()), 750 << 20);
        assert_eq!(u32::from_le_bytes(t12[13..17].try_into().unwrap()), 1000 << 20);

        let t3 = tier3_code(1000);
        let t3_imm = u32::from_le_bytes(t3[7..11].try_into().unwrap());
        assert_eq!(t3_imm, 1000 << 20);
        assert!(t3_imm < 0x8000_0000, "Tier 3 imm32 must sign-extend positively");

        let max_h2 = heap2_table_code(
            &SERIES_X_HEAP2_SITE,
            STOCK_SERIES_X_HEAP2_MB,
            MAX_RT_BVH_HEAP_MB - STOCK_SERIES_X_BVH_MB,
        );
        let max_h2_bytes = u64::from_le_bytes(max_h2[24..32].try_into().unwrap());
        assert!(
            max_h2_bytes < u64::from(u32::MAX),
            "Heap 2 WC must fit in sub_14554F680 32-bit block size field"
        );
    }

    #[test]
    fn site_match_rejects_short_or_mismatched_buffer() {
        let short = vec![0u8; 16];
        let small_site = Site { at: 4, what: "test", bytes: &[1, 2, 3, 4], is_code: true };
        assert!(!site_matches_slice(&short, &small_site));

        let mut matching = vec![0u8; 16];
        matching[4..8].copy_from_slice(&[1, 2, 3, 4]);
        assert!(site_matches_slice(&matching, &small_site));

        matching[6] = 9;
        assert!(!site_matches_slice(&matching, &small_site));

        let oob_site = Site { at: 14, what: "oob", bytes: &[0, 0, 0, 0], is_code: true };
        assert!(!site_matches_slice(&matching, &oob_site));
    }
}
