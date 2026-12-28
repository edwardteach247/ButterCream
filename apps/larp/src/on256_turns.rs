// SPDX-License-Identifier: GPL-3.0-or-later
// Adapted from `09-darner` (`49ed2156`, `native/crates/darner-pc/src/render/on256.rs`)
// and `121-cointosser` (`Hustler v2.1`, `3d9f4b95a2`, `crates/hustler-pc/src/render/{hooks.rs,turns.rs}`),
// both GPL-3.0-or-later.
//! Extended `on256` CBV alignment (`6 -> 18` retail `1.0.2.1` sites, gated strictly
//! on `poolfix.rs` bumping `0xA94_3918` / `sizes[7]` by `+46 MiB` so the material
//! constant pool grows `18 -> 64 MiB`) and frame-turn snapshot hooks (`0x30_2810`
//! `counts` + `0x267_8250` `FRAME_DONE`) for `LARP_CONTIGUOUS_GFX_HEAP` (auto-ON
//! on full-ReBAR GPUs once `Host` initializes; `=0|off|false|no` kill-switch).
//!
//! Kill-switches:
//! - `LARP_ON256_EXTENDED=0|off|false|no`: disable the 12 extra `on256` sites
//!   and the `+46 MiB` material constant pool expansion (keeps base 6 sites).
//! - `LARP_CONTIGUOUS_GFX_HEAP=0|off|false|no`: disable the contiguous 4 GiB
//!   split and skip installing the `0x30_2810` / `0x267_8250` turn hooks.

use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use larp_game::hooks::On256Extended;
use larp_hle::heapfeed;

const ON256_SWITCH: &str = "LARP_ON256_EXTENDED";
const CONTIGUOUS_HEAP_SWITCH: &str = "LARP_CONTIGUOUS_GFX_HEAP";
const BASE_ON256_SITES: u64 = 6;

static ALLOCATE_FN: AtomicUsize = AtomicUsize::new(0);
static ORIG_COUNTS: AtomicUsize = AtomicUsize::new(0);
static ORIG_FRAME_DONE: AtomicUsize = AtomicUsize::new(0);

/// Saved rollback record for every patched extended `on256` site so either a
/// mid-install failure or a tight-RAM boot-fail in `poolfix::hook_gpu_slabs_init`
/// restores stock bytes cleanly (never leaving 256 B stride over an 18 MiB pool).
struct PatchedRollback {
    sites: Vec<(usize, [u8; 6], [u8; 6])>,
    call_site: Option<(usize, [u8; 5], [u8; 5])>,
}

static ROLLBACK: Mutex<Option<PatchedRollback>> = Mutex::new(None);

/// Parses `LARP_ON256_EXTENDED` (default ON unless `0|off|false|no`).
pub fn on256_extended_enabled() -> bool {
    !matches!(
        std::env::var(ON256_SWITCH).ok().as_deref().map(|s| s.trim().to_ascii_lowercase()).as_deref(),
        Some("0" | "off" | "false" | "no")
    )
}

const fn mov_r8d(align: u32) -> [u8; 6] {
    let b = align.to_le_bytes();
    [0x41, 0xB8, b[0], b[1], b[2], b[3]]
}

/// Replaces the `0x39F_2261` call to thunk `0x4E3_19C0(bytes, whose, heap)` so
/// it invokes allocator `0x3_1E30(bytes, from_top=1, whose, align=256, heap)`.
extern "system" fn alloc_from_top_256(bytes: usize, whose: u32, heap: u32) -> usize {
    let ptr = ALLOCATE_FN.load(Ordering::Acquire);
    // SAFETY: verified retail `1.0.2.1` allocator `0x3_1E30` signature.
    let allocate: extern "system" fn(usize, u8, u32, usize, u32) -> usize =
        unsafe { std::mem::transmute(ptr) };
    allocate(bytes, 1, whose, 256, heap)
}

/// Restores all extended `on256` code patches back to stock bytes.
/// Registered with `poolfix::set_on256_rollback` for tight-RAM boot-fail fallback.
pub fn rollback_on256_extended(_base: usize) {
    let Some(rb) = ROLLBACK.lock().unwrap_or_else(|e| e.into_inner()).take() else {
        return;
    };
    if let Some((addr, old_bytes, new_bytes)) = rb.call_site {
        // SAFETY: restoring verified stock call-site bytes during boot failure fallback.
        if let Err(e) = unsafe { larp_loader::patch(addr, &new_bytes, &old_bytes) } {
            tracing::error!(addr = format_args!("{addr:#x}"), error = %e, "on256: failed to restore call-site");
        }
    }
    for (addr, old_bytes, new_bytes) in rb.sites.into_iter().rev() {
        // SAFETY: restoring verified stock `mov r8d, <1|16>` bytes during boot failure fallback.
        if let Err(e) = unsafe { larp_loader::patch(addr, &new_bytes, &old_bytes) } {
            tracing::error!(addr = format_args!("{addr:#x}"), error = %e, "on256: failed to restore site");
        }
    }
    heapfeed::record_on256_sites_patched(BASE_ON256_SITES);
    tracing::warn!("on256: rolled back 12 extended sites to stock bytes (base 6 active)");
}

fn patch_extended(base: usize, ext: &On256Extended) -> Result<usize, String> {
    // Verify allocator `0x3_1E30` prologue before touching any code bytes.
    // SAFETY: mapped title image before title threads run.
    let alloc_got = unsafe {
        std::slice::from_raw_parts((base + ext.allocator_rva) as *const u8, ext.allocator_entry.len())
    };
    if alloc_got != ext.allocator_entry {
        return Err(format!("allocator at title+{:#x} prologue mismatch", ext.allocator_rva));
    }
    ALLOCATE_FN.store(base + ext.allocator_rva, Ordering::Release);

    let align256 = mov_r8d(256);
    let mut rb = PatchedRollback { sites: Vec::with_capacity(ext.sites.len()), call_site: None };
    for s in ext.sites {
        let addr = base + s.rva;
        let old = mov_r8d(u32::from(s.from_align));
        // SAFETY: mapped retail `1.0.2.1` image before title threads run.
        if let Err(e) = unsafe { larp_loader::patch(addr, &old, &align256) } {
            *ROLLBACK.lock().unwrap_or_else(|e| e.into_inner()) = Some(rb);
            rollback_on256_extended(base);
            return Err(format!("site title+{:#x}: {e}", s.rva));
        }
        rb.sites.push((addr, old, align256));
    }

    let call_addr = base + ext.call_site_rva;
    // SAFETY: mapped retail `1.0.2.1` image before title threads run.
    if let Err(e) = unsafe {
        larp_loader::call_site(call_addr, &ext.call_site_bytes, alloc_from_top_256 as *const () as usize)
    } {
        *ROLLBACK.lock().unwrap_or_else(|e| e.into_inner()) = Some(rb);
        rollback_on256_extended(base);
        return Err(format!("call site title+{:#x}: {e}", ext.call_site_rva));
    }
    let mut patched_call = [0u8; 5];
    // SAFETY: read back exact 5 bytes written by `call_site` for exact rollback.
    unsafe {
        std::ptr::copy_nonoverlapping(call_addr as *const u8, patched_call.as_mut_ptr(), 5);
    }
    rb.call_site = Some((call_addr, ext.call_site_bytes, patched_call));
    let count = rb.sites.len() + 1;
    *ROLLBACK.lock().unwrap_or_else(|e| e.into_inner()) = Some(rb);
    Ok(count)
}

/// Installs the 12 extended `on256` CBV sites (`6 -> 18` total), strictly gated
/// on `poolfix::material_pool_armed()` (`+46 MiB` `r3_slab_size` / `sizes[7]` expansion).
pub fn install_on256_extended(blake3_hex: &str, base: usize) {
    if !on256_extended_enabled() {
        crate::poolfix::disarm_material_pool();
        heapfeed::record_on256_sites_patched(BASE_ON256_SITES);
        tracing::info!("on256: extended 12 sites disabled ({ON256_SWITCH}=0); base 6 active");
        return;
    }
    let Some(ext) = larp_game::hooks::hooks(blake3_hex).and_then(|h| h.on256_extended) else {
        crate::poolfix::disarm_material_pool();
        heapfeed::record_on256_sites_patched(BASE_ON256_SITES);
        return;
    };
    if !crate::poolfix::material_pool_armed() {
        heapfeed::record_on256_sites_patched(BASE_ON256_SITES);
        tracing::warn!(
            "on256: poolfix did not arm +46 MiB material pool expansion; keeping base 6 sites to prevent 18 MiB overflow"
        );
        return;
    }
    crate::poolfix::set_on256_rollback(rollback_on256_extended);
    match patch_extended(base, &ext) {
        Ok(added) => {
            let total = BASE_ON256_SITES + added as u64;
            heapfeed::record_on256_sites_patched(total);
            tracing::info!(
                "on256: patched {added} extended CBV alignment sites ({total} total; paired with +46 MiB -> 64 MiB material pool)"
            );
        }
        Err(why) => {
            crate::poolfix::disarm_material_pool();
            heapfeed::record_on256_sites_patched(BASE_ON256_SITES);
            tracing::warn!("on256: extended patch failed ({why}); keeping base 6 sites");
        }
    }
}

/// Detour for `+0x30_2810` (`counts`): snapshots FH1–FH3 *before* `orig()` and
/// `frameheap_flip`, then unconditionally runs RAGE's original `+0x30_2810` so
/// RAGE updates its own frame-count and internal queue state.
extern "system" fn hook_counts(a0: usize, a1: usize, a2: usize, a3: usize) {
    let _ = heapfeed::turns_on_count();
    let orig: extern "system" fn(usize, usize, usize, usize) =
        unsafe { std::mem::transmute(ORIG_COUNTS.load(Ordering::Acquire)) };
    orig(a0, a1, a2, a3);
}

/// Detour for `+0x267_8250` (`FRAME_DONE`): drains oldest snapshot + `LASTING`
/// to the contiguous DEFAULT tiles, guards the immediately following `orig()`
/// call on this thread so redundant `Event::WriteBack` calls skip re-copying,
/// and unconditionally runs RAGE's original `+0x267_8250` so RAGE signals its
/// own GPU completion fence/event.
extern "system" fn hook_frame_done(a0: usize, a1: usize, a2: usize, a3: usize) -> u64 {
    let _guard = heapfeed::turns_on_frame_done_guard();
    let orig: extern "system" fn(usize, usize, usize, usize) -> u64 =
        unsafe { std::mem::transmute(ORIG_FRAME_DONE.load(Ordering::Acquire)) };
    orig(a0, a1, a2, a3)
}

/// Pure boot-order policy for installing the `+0x30_2810` (`counts`) and
/// `+0x267_8250` (`FRAME_DONE`) turn hooks *before* `Host` initializes.
///
/// `run.rs` calls `on256_turns::install()` before `Host` exists, so
/// `heapfeed::contiguous_gfx_heap_enabled()` sees `adapter_vram_bytes == 0`
/// and returns `false` on unset/`auto`. Install whenever
/// `LARP_CONTIGUOUS_GFX_HEAP` is not explicitly disabled (`0|off|false|no`);
/// at runtime, `turns_on_count()` / `turns_on_frame_done_guard()` /
/// `turns_on_flip_*()` fast-path straight through on `CONTIGUOUS_ACTIVE` when
/// the host is non-ReBAR or unknown-VRAM.
fn should_install_turns(raw: Option<&str>) -> bool {
    !matches!(
        raw.map(str::trim).map(str::to_ascii_lowercase).as_deref(),
        Some("0" | "off" | "false" | "no")
    )
}

/// Installs the `+0x30_2810` (`counts`) and `+0x267_8250` (`FRAME_DONE`) snapshot
/// hooks unless `LARP_CONTIGUOUS_GFX_HEAP` is explicitly disabled (`0|off|false|no`).
pub fn install_turns(blake3_hex: &str, base: usize) {
    let raw = std::env::var(CONTIGUOUS_HEAP_SWITCH).ok();
    if !should_install_turns(raw.as_deref()) {
        tracing::info!(
            "turns: snapshot hooks disabled ({CONTIGUOUS_HEAP_SWITCH}={})",
            raw.as_deref().unwrap_or("0")
        );
        return;
    }
    let Some(ft) = larp_game::hooks::hooks(blake3_hex).and_then(|h| h.frame_turns) else {
        tracing::debug!("turns: no frame_turns hook spec for this build");
        return;
    };
    heapfeed::turns_init(
        base,
        ft.count_global,
        ft.frame_heaps_cur,
        ft.frame_heaps_at,
        ft.lasting_global,
    );
    // SAFETY: verified retail `1.0.2.1` prologues before title threads run.
    let c_res = unsafe {
        larp_loader::detour(
            base + ft.counts.rva,
            ft.counts.entry,
            ft.counts.rip_relative,
            hook_counts as *const () as usize,
            &ORIG_COUNTS,
        )
    };
    if let Err(e) = c_res {
        tracing::warn!("turns: counts detour at title+{:#x} failed: {e}", ft.counts.rva);
        return;
    }
    // SAFETY: verified retail `1.0.2.1` prologue before title threads run.
    let fd_res = unsafe {
        larp_loader::detour(
            base + ft.frame_done.rva,
            ft.frame_done.entry,
            ft.frame_done.rip_relative,
            hook_frame_done as *const () as usize,
            &ORIG_FRAME_DONE,
        )
    };
    if let Err(e) = fd_res {
        tracing::warn!("turns: frame_done detour at title+{:#x} failed: {e}", ft.frame_done.rva);
        return;
    }
    tracing::info!(
        "turns: installed +0x{:x} (counts) and +0x{:x} (FRAME_DONE) snapshot hooks",
        ft.counts.rva,
        ft.frame_done.rva
    );
}

/// Coordinator entry point (`apps/larp/src/main.rs`, right after `poolfix::install`).
pub fn install(blake3_hex: &str, base: usize) {
    install_on256_extended(blake3_hex, base);
    install_turns(blake3_hex, base);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mov_r8d_encodes_exact_x64_immediates() {
        assert_eq!(mov_r8d(1), [0x41, 0xB8, 0x01, 0x00, 0x00, 0x00]);
        assert_eq!(mov_r8d(16), [0x41, 0xB8, 0x10, 0x00, 0x00, 0x00]);
        assert_eq!(mov_r8d(256), [0x41, 0xB8, 0x00, 0x01, 0x00, 0x00]);
    }

    #[test]
    fn turns_boot_order_install_policy_and_pre_host_noop() {
        // Default / auto / explicit enable install pre-Host so turns arm once Host enables CGFH.
        for val in [None, Some(""), Some("  "), Some("auto"), Some("AUTO"), Some("1"), Some("on"), Some("true"), Some("yes"), Some(" YES ")] {
            assert!(should_install_turns(val), "expected install for {val:?}");
        }
        // Explicit kill-switches skip detour installation entirely.
        for val in [Some("0"), Some(" 0 "), Some("off"), Some("OFF"), Some("false"), Some("False"), Some("no"), Some("NO")] {
            assert!(!should_install_turns(val), "expected skip for {val:?}");
        }
        // Pre-Host / non-ReBAR runtime path (`CONTIGUOUS_ACTIVE == false`) safely no-ops.
        assert_eq!(heapfeed::turns_on_count(), 0);
        let _guard = heapfeed::turns_on_frame_done_guard();
    }
}
